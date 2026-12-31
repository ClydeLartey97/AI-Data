"""The program that does one run. Started by `training/runs.py`.

It waits for each planned section, trains until that section's share of the job
is done, saves, and waits for the next one. If `plan.json` appears or changes,
the sections in it are used from then on.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path

from hardware import makers
from training.runs import RUNNING, SAVED, _write, left_off, root

#: A gap shorter than this is not worth stopping for.
SHORT_GAP = 60
#: The model is dropped from memory for gaps longer than this.
LONG_GAP = 300
WRITE_EVERY = 1.0
SEGMENT = 60.0
#: Seconds between saves while training, so that little is lost if it is cut off.
#: After full fine-tuning a save is three times the size of the model.
SAVE_EVERY = {"lora": 120.0, "fine_tuning": 600.0}
#: The power shown is the average over this many seconds.
POWER_OVER = 10.0
#: Points kept for the chart of the error, however long the run.
MOST_POINTS = 150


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
        self.planned = None  # when the plan in use was written
        self.stage = self.since = self.energy = self.began = None
        self.written = -1e9
        self.state = {"status": "waiting", "progress": 0.0, "stages": {},
                      "segments": [], "test_losses": [], "samples": {},
                      "pauses": 0, "losses": []}
        self.place: dict | None = None  # how far the training is, once it has begun
        self.kept = self.timer()  # when that was last saved
        self.unloaded = False  # whether the model is out of memory, in a long pause
        self.point = [None, 0.0, 0.0]  # the chart point being filled
        self.readings: deque = deque()  # (time, joules) for the power now

    # ---- what is recorded

    def write(self, **changes) -> None:
        self.state.update(changes)
        self.written = self.timer()
        _write(self.folder / "state.json", self.state)

    def begin(self, label: str) -> None:
        self.stage, self.since, self.began = label, self.timer(), self.clock()
        self.energy = self.meter.read() if self.meter else None
        self.readings.clear()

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
                self.segment(joules)
            self.power(now, joules)
        self.since, self.energy, self.began = now, reading, self.clock()

    def segment(self, joules: float) -> None:
        """Add to the last segment, or start one if it is a minute long or
        there has been a gap."""
        segments, now = self.state["segments"], self.clock()
        if (segments and abs(segments[-1][1] - self.began) < 1
                and now - segments[-1][0] <= SEGMENT):
            segments[-1][1] = now
            segments[-1][2] += joules
        else:
            segments.append([self.began, now, joules])

    def power(self, now: float, joules: float) -> None:
        total = joules + (self.readings[-1][1] if self.readings else 0.0)
        if not self.readings:
            self.readings.append((self.since, 0.0))
        self.readings.append((now, total))
        while now - self.readings[0][0] > POWER_OVER and len(self.readings) > 2:
            self.readings.popleft()
        first = self.readings[0]
        if now > first[0]:
            self.state["watts"] = (total - first[1]) / (now - first[0])

    def note_loss(self, progress: float, loss: float) -> None:
        """Average the error into evenly spaced points for the chart."""
        at = int(progress * MOST_POINTS)
        if at != self.point[0]:
            self.point = [at, 0.0, 0.0]
            self.state["losses"].append(None)
        self.point[1] += loss
        self.point[2] += 1
        self.state["losses"][-1] = [progress, self.point[1] / self.point[2]]

    def end(self) -> None:
        self.flush()
        self.stage = None

    # ---- when it runs

    def check_stop(self) -> None:
        if (self.folder / "stop").exists():
            raise Stopped

    def next_start(self, progress: float) -> float:
        """When the section that follows this much progress starts."""
        try:
            written = (self.folder / "plan.json").stat().st_mtime_ns
        except FileNotFoundError:
            written = None
        if written != self.planned:
            self.planned = written
            self.run["sections"] = json.loads(
                (self.folder / "plan.json").read_text(encoding="utf-8"))["sections"]
        sections = self.run["sections"]
        return next((row["start"] for row in sections
                     if progress < row["until"] - 1e-9), sections[-1]["start"])

    def wait(self, status: str, progress: float = 0.0) -> bool:
        """Wait for the next section. The plan can change meanwhile. Returns
        whether the model was dropped from memory."""
        shown, self.unloaded = None, False
        while (when := self.next_start(progress)) > self.clock():
            self.check_stop()
            if status == "paused" and not self.unloaded and when - self.clock() > LONG_GAP:
                self.trainer.unload()
                self.unloaded = True
            if when != shown:
                self.write(status=status, next_start=when)
                shown = when
            self.sleep(min(1.0, max(0.05, when - self.clock())))
        return self.unloaded

    def progress(self, share: float) -> None:
        """Note how much is done, and pause if this section is finished."""
        progress = self.done + share
        if self.timer() - self.written >= WRITE_EVERY:
            self.flush()
            self.write(status="running", progress=progress, stage=self.stage,
                       reading=self.trainer.reading())
        self.check_stop()
        if self.next_start(progress) - self.clock() > SHORT_GAP:
            self.pause(progress)
        elif self.place and self.timer() - self.kept >= SAVE_EVERY[
                self.run["setup"]["method"]]:
            label = self.stage
            self.end()
            try:
                self.keep()
            except Exception:  # a full disk, for example, must not end the training
                traceback.print_exc()
                self.end()
                self.kept = self.timer()
            self.begin(label)

    def keep(self) -> None:
        """Save the training and how far it is. The save before is only removed when
        this one is whole, because the Mac can go off at any time."""
        self.begin("saving")
        folder = self.folder / SAVED
        draft, old = folder.with_suffix(".tmp"), folder.with_suffix(".old")
        shutil.rmtree(draft, ignore_errors=True)
        draft.mkdir()
        self.trainer.save(draft)
        _write(draft / "place.json", {
            **self.place, "steps": self.trainer.train_steps,
            "test_losses": self.state["test_losses"],
            "samples": self.state["samples"]})
        if folder.exists():
            shutil.rmtree(old, ignore_errors=True)
            folder.rename(old)
        draft.rename(folder)
        shutil.rmtree(old, ignore_errors=True)
        if self.run.get("carries_on"):  # its save is no longer needed
            for name in (SAVED, old.name):
                shutil.rmtree(root() / self.run["carries_on"] / name, ignore_errors=True)
        self.kept = self.timer()
        self.end()

    def pause(self, progress: float) -> None:
        label = self.stage
        self.end()
        if self.place:
            self.keep()
        else:
            self.trainer.save()
        self.state["pauses"] += 1
        self.write(progress=progress, reading=None, watts=None)
        if self.wait("paused", progress):
            self.begin("restarting")
            self.trainer.resume(*([self.folder / SAVED] if self.place else []))
            self.unloaded = False
            self.end()
        self.begin(label)
        self.write(status="running")

    # ---- the job

    def sample(self, name: str) -> None:
        self.begin("sample")
        self.write(stage="sample", reading=None)
        self.state["samples"][name] = self.trainer.sample()
        self.end()

    def finish_stage(self, label: str) -> None:
        self.end()
        self.state["data_seconds"] = getattr(self.trainer, "data_seconds", 0.0)
        self.done += self.shares[label]
        self.write(progress=min(1.0, self.done))

    def work(self) -> None:
        self.check_stop()
        self.wait("waiting")
        self.begin("loading")
        self.write(status="running", stage="loading")
        self.trainer.load()
        self.state["tokens"] = self.trainer.tokens
        self.finish_stage("loading")
        self.check_stop()
        if self.run["setup"]["method"] in RUNNING:
            self.use(RUNNING[self.run["setup"]["method"]])
            return
        start = self.run.get("place") or {"pass": 1, "step": 0}
        if "steps" in start:
            if start["steps"] != self.trainer.train_steps:
                raise RuntimeError("The data has changed since this was stopped, so it "
                                   "cannot be carried on. Start it again.")
            self.trainer.take_over(left_off(root() / self.run["carries_on"]))
            self.state["test_losses"] = list(start["test_losses"])
            self.state["samples"] = {"before": start["samples"]["before"]}
        else:
            self.sample("before")
        self.place, self.kept = {"pass": start["pass"], "step": start["step"]}, self.timer()
        for number in range(start["pass"], self.run["setup"]["passes"] + 1):
            for kind, steps, step in (
                    ("training", self.trainer.train_steps, self.trainer.train),
                    ("testing", self.trainer.test_steps, self.trainer.test)):
                label = f"{kind}, pass {number}"
                if label not in self.shares or not steps:
                    continue
                self.begin(label)
                total = weight = 0.0
                first = (start["step"] if kind == "training"
                         and number == start["pass"] else 0)
                for index in range(first, steps):
                    loss, tokens = step(number, index)
                    total, weight = total + loss * tokens, weight + tokens
                    if kind == "training":
                        self.state["loss"] = loss
                        self.place = {"pass": number, "step": index + 1}
                        self.note_loss(self.done + self.shares[label]
                                       * (index - first) / (steps - first), loss)
                    if index < steps - 1:
                        self.progress(
                            self.shares[label] * (index + 1 - first) / (steps - first))
                self.finish_stage(label)
                if kind == "testing":
                    self.state["test_losses"].append(total / weight)
                    self.place = {"pass": number + 1, "step": 0}
                self.check_stop()
        self.trainer.save()
        self.state["tokens"] = self.trainer.tokens
        if not self.run["data"].get("link"):  # those are counted as they are read
            before = (start["pass"] - 1) * self.trainer.train_steps + start["step"]
            self.state["tokens"] *= 1 - before / (
                self.run["setup"]["passes"] * self.trainer.train_steps)
        self.state["memory_gb"] = self.trainer.peak_memory_gb()
        self.sample("after")
        self.write(status="finished", progress=1.0, stage=None, watts=None,
                   finished=self.clock())
        # Only needed to go on after a pause, and twice the model after full training.
        (self.folder / "optimiser.safetensors").unlink(missing_ok=True)
        for folder in (self.folder, *([root() / self.run["carries_on"]]
                                      if self.run.get("carries_on") else [])):
            shutil.rmtree(folder / SAVED, ignore_errors=True)


    def use(self, label: str) -> None:
        """Run the model over the data, or test it, a little at a time."""
        self.begin(label)
        while (share := self.trainer.step()) < 1:
            if self.timer() - self.written >= WRITE_EVERY:
                self.state["results"] = self.trainer.results()
            self.progress(self.shares[label] * share)
        self.trainer.finish()
        self.finish_stage(label)
        self.write(status="finished", progress=1.0, stage=None, watts=None,
                   finished=self.clock(), tokens=self.trainer.tokens,
                   results=self.trainer.results(),
                   memory_gb=self.trainer.peak_memory_gb())


def _trainer(run: dict, folder: Path):
    running = run["setup"]["method"] in RUNNING
    place = os.environ.get("TRAINING_TRAINER") or (
        makers.here().runner if running else makers.here().trainer)
    return makers.load(place)(run, folder)


def main(folder: Path) -> int:
    lock = (folder / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if sys.platform == "darwin":  # keep the Mac awake until this ends
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    meter = makers.open_meter()
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    worker = Worker(folder, _trainer(run, folder), meter)
    try:
        worker.work()
    except Stopped:
        worker.end()
        if run["setup"]["method"] in RUNNING:
            worker.trainer.finish()  # what it has done so far is kept
            worker.state["results"] = worker.trainer.results()
        elif worker.place and not worker.unloaded:
            worker.keep()  # it is saved already in a long pause
        worker.write(status="stopped", message="You stopped it.", watts=None,
                     reading=None)
    except Exception as exc:
        traceback.print_exc()
        worker.write(status="failed", message=f"{type(exc).__name__}: {exc}"[:400],
                     watts=None, reading=None)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
