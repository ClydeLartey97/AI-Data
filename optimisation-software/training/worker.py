"""The program that does one training run. Started by `training/runs.py`.

It waits for each planned section, trains until that section's share of the job
is done, saves, and waits for the next one.
"""
from __future__ import annotations

import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from hardware.mac_power import EnergyMeter
from training.runs import _write

#: A gap shorter than this is not worth stopping for.
SHORT_GAP = 60
#: The model is dropped from memory for gaps longer than this.
LONG_GAP = 300
WRITE_EVERY = 1.0
SEGMENT = 60.0


class Stopped(Exception):
    """Someone pressed Stop."""


class Worker:
    def __init__(self, folder: Path, trainer, meter=None, clock=time.time,
                 timer=time.monotonic, sleep=time.sleep) -> None:
        self.folder, self.trainer, self.meter = folder, trainer, meter
        self.clock, self.timer, self.sleep = clock, timer, sleep
        self.run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        self.shares = {row["label"]: row["share"] for row in self.run["stages"]}
        self.done = 0.0  # share of the job in finished stages
        self.section = 0
        self.stage = self.since = self.energy = self.began = None
        self.written = -1e9
        self.state = {"status": "waiting", "progress": 0.0, "stages": {},
                      "segments": [], "test_losses": [], "samples": {},
                      "pauses": 0}

    # ---- what is recorded

    def write(self, **changes) -> None:
        self.state.update(changes)
        self.written = self.timer()
        _write(self.folder / "state.json", self.state)

    def begin(self, label: str) -> None:
        self.stage, self.since, self.began = label, self.timer(), self.clock()
        self.energy = self.meter.read() if self.meter else None

    def flush(self) -> None:
        """Add the time and energy since the last flush to this stage."""
        if self.stage is None:
            return
        now = self.timer()
        row = self.state["stages"].setdefault(
            self.stage, {"seconds": 0.0, "joules": None})
        row["seconds"] += now - self.since
        reading = self.meter.read() if self.meter else None
        if reading and self.energy:
            joules = sum(reading[part] - self.energy[part] for part in reading)
            row["joules"] = (row["joules"] or 0.0) + joules
            # Samples are extra, so they are not part of the job's cost.
            if self.stage != "sample":
                self.state["segments"].append([self.began, self.clock(), joules])
        self.since, self.energy, self.began = now, reading, self.clock()

    def end(self) -> None:
        self.flush()
        self.stage = None

    # ---- when it runs

    def check_stop(self) -> None:
        if (self.folder / "stop").exists():
            raise Stopped

    def wait_until(self, when: float, status: str) -> None:
        self.write(status=status, next_start=when)
        while self.clock() < when:
            self.check_stop()
            self.sleep(min(1.0, max(0.05, when - self.clock())))

    def progress(self, share: float) -> None:
        """Note how much is done, and pause if this section is finished."""
        progress = self.done + share
        if self.since is not None and self.timer() - self.since >= SEGMENT:
            self.flush()
        if self.timer() - self.written >= WRITE_EVERY:
            self.write(status="running", progress=progress, stage=self.stage)
        self.check_stop()
        sections = self.run["sections"]
        while (self.section < len(sections) - 1
               and progress >= sections[self.section]["until"] - 1e-9):
            self.section += 1
            upcoming = sections[self.section]["start"]
            gap = upcoming - self.clock()
            if gap > SHORT_GAP:
                self.pause(upcoming, gap > LONG_GAP, progress)

    def pause(self, until: float, unload: bool, progress: float) -> None:
        label = self.stage
        self.trainer.save()
        self.end()
        if unload:
            self.trainer.unload()
        self.state["pauses"] += 1
        self.write(progress=progress)
        self.wait_until(until, "paused")
        if unload:
            self.begin("restarting")
            self.trainer.resume()
            self.end()
        self.begin(label)
        self.write(status="running")

    # ---- the job

    def sample(self, name: str) -> None:
        self.begin("sample")
        self.state["samples"][name] = self.trainer.sample()
        self.end()

    def finish_stage(self, label: str) -> None:
        self.end()
        self.done += self.shares[label]
        self.write(progress=min(1.0, self.done))

    def work(self) -> None:
        self.check_stop()
        self.wait_until(self.run["sections"][0]["start"], "waiting")
        self.begin("loading")
        self.write(status="running", stage="loading")
        self.trainer.load()
        self.state["tokens"] = self.trainer.tokens
        self.finish_stage("loading")
        self.check_stop()
        self.sample("before")
        for number in range(1, self.run["setup"]["passes"] + 1):
            for kind, steps, step in (
                    ("training", self.trainer.train_steps, self.trainer.train),
                    ("testing", self.trainer.test_steps, self.trainer.test)):
                label = f"{kind}, pass {number}"
                if label not in self.shares or not steps:
                    continue
                self.begin(label)
                total = weight = 0.0
                for index in range(steps):
                    loss, tokens = step(number, index)
                    total, weight = total + loss * tokens, weight + tokens
                    if kind == "training":
                        self.state["loss"] = loss
                    if index < steps - 1:
                        self.progress(self.shares[label] * (index + 1) / steps)
                self.finish_stage(label)
                if kind == "testing":
                    self.state["test_losses"].append(total / weight)
                    self.trainer.save()
                self.check_stop()
        self.trainer.save()
        self.state["tokens"] = self.trainer.tokens
        self.state["memory_gb"] = self.trainer.peak_memory_gb()
        self.sample("after")
        self.write(status="finished", progress=1.0, stage=None,
                   finished=self.clock())


def _trainer(run: dict, folder: Path):
    place = os.environ.get("TRAINING_TRAINER", "training.mlx_trainer:Trainer")
    module, _, name = place.partition(":")
    return getattr(importlib.import_module(module), name)(run, folder)


def main(folder: Path) -> int:
    lock = (folder / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if sys.platform == "darwin":  # keep the Mac awake until this ends
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        meter = EnergyMeter()
    except OSError:
        meter = None
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    worker = Worker(folder, _trainer(run, folder), meter)
    try:
        worker.work()
    except Stopped:
        worker.end()
        worker.write(status="stopped", message="You stopped it.")
    except Exception as exc:
        traceback.print_exc()
        worker.write(status="failed", message=f"{type(exc).__name__}: {exc}"[:400])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
