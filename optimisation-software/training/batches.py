"""Runs several jobs on this computer, one after another.

Each batch has a folder. `batch.json` holds the jobs and never changes.
`plan.json` has their order and times, which can change while the batch waits.
This file is also the program that starts each job when its time comes. It
is separate from the server, so the batch carries on if the server is closed.
It writes `state.json`, and stops when a file called `stop` appears.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path

from hardware import saved
from hardware.saved import Dataset, ModelSetup, SavedDevice
from training import runs
from training.runs import ACTIVE, RunError

#: Seconds between looks. Tests make it shorter.
LOOK_EVERY = float(os.environ.get("BATCH_LOOK_EVERY") or 2)
#: Other apps may give memory back, so a training that does not fit is tried
#: again this many times, a minute apart, before the next one is started.
TRIES, TRY_EVERY = 10, 60.0


def root() -> Path:
    return runs.root() / "batches"


def _load(path: Path, missing=None):
    return (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
            else missing)


def _alive(folder: Path) -> bool:
    if runs._alive(folder):
        return True
    # Its program may not have begun yet.
    return (not (folder / "state.json").is_file()
            and time.time() - _load(folder / "batch.json")["created"] < 20)


def busy(but: str | None = None) -> bool:
    """Whether a batch is going, other than this one."""
    return any(_alive(path.parent) for path in root().glob("*/batch.json")
               if path.parent.name != but)


def start(name: str, items: list[dict], order: list[int], sections: list[list],
          prices: list, currency: str, market: str | None = None) -> str:
    """Start a batch and return its id. Each item has the `device`, `setup`,
    `data` and `estimate` of one job, what to call it, and its `pue`. `after` is
    the number of the one whose trained model it uses, if any, and `reads` of the one
    whose answers are its data.
    `sections` has the times of each, in the order the items were given."""
    for item in items:
        reason = runs.problem(item["device"], item["setup"], item["data"],
                              item["estimate"]["fits"])
        if reason:
            raise RunError(f"{item['what']}: {reason}")
    largest = max(items, key=lambda item: item["estimate"]["memory_required_gb"])
    if short := runs.short_of_memory(largest["estimate"]):
        raise RunError(f"{largest['what']}: {short}")
    if busy() or any(run["status"] in ACTIVE for run in runs._all()):
        raise RunError("Another run is still going. Stop it first.")
    batch_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    folder = root() / batch_id
    folder.mkdir(parents=True)
    _plan(folder, order, sections, prices)
    runs._write(folder / "batch.json", {
        "id": batch_id, "name": str(name)[:120], "created": time.time(),
        "currency": currency, "market": market,
        "items": [{"what": item["what"], "pue": item["pue"],
                   "device": item["device"].stored(), "setup": item["setup"].stored(),
                   "data": item["data"].stored(), "estimate": item["estimate"],
                   "after": item.get("after"), "reads": item.get("reads")}
                  for item in items]})
    with (folder / "log.txt").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "training.batches", str(folder)],
            cwd=runs.PROJECT, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
    threading.Thread(target=process.wait, daemon=True).start()
    return batch_id


def _plan(folder: Path, order, sections, prices) -> None:
    runs._write(folder / "plan.json", {
        "order": list(order), "sections": sections, "prices": prices})


def follow(batch_id: str, order, sections, prices) -> None:
    """Give a batch new times, the training under way included."""
    folder = root() / batch_id
    _plan(folder, order, sections, prices)
    for number, item in enumerate(_load(folder / "state.json", {}).get("items", [])):
        run = runs.find(item.get("run_id") or "")
        if run and run["status"] in ACTIVE:
            runs.follow(run["id"], sections[number], prices)


def stop(batch_id: str) -> None:
    folder = root() / str(batch_id)
    if folder.parent != root() or not (folder / "batch.json").is_file():
        raise RunError("that batch was not found")
    (folder / "stop").touch()


def find(batch_id: str) -> dict | None:
    """How a batch is going, in the same words as one run."""
    folder = root() / str(batch_id)
    batch = _load(folder / "batch.json") if batch_id else None
    if batch is None:
        return None
    state = _load(folder / "state.json", {"status": "starting"})
    plan = _load(folder / "plan.json")
    kept = state.get("items") or [{} for _ in batch["items"]]
    hours = [item["estimate"]["runtime_hours"] for item in batch["items"]]
    items, done, now = [], 0.0, None
    for item, each, length in zip(batch["items"], kept, hours):
        run = runs.find(each.get("run_id") or "")
        status = each.get("status") or (run["status"] if run else "waiting")
        progress = run["progress"] if run else 0.0
        items.append({"what": item["what"], "status": status, "progress": progress,
                      "run_id": each.get("run_id"),
                      "message": each.get("message") or (run and run["message"])})
        # One that failed is over too, so no more time is kept for it.
        done += length * (1.0 if status == "failed" else progress)
        if run and run["status"] in ACTIVE:
            now = run
    status, message = state["status"], state.get("message")
    if status in ACTIVE and not _alive(folder):
        # The state may have been written just before the program ended.
        state = _load(folder / "state.json", state)
        status, message = state["status"], state.get("message")
        if status in ACTIVE:
            status, message = "failed", ("It ended unexpectedly, for example because "
                                         "the Mac restarted.")
    if status in ACTIVE and now:
        status = now["status"]
    waiting = [plan["sections"][number][0]["start"] for number in plan["order"]
               if not kept[number].get("run_id") and not kept[number].get("status")]
    return {"id": batch["id"], "status": status, "message": message, "items": items,
            "progress": done / sum(hours),
            "next_start": (now["next_start"] if now else
                           runs.moment(waiting[0]) if waiting else None)}


class Runner:
    def __init__(self, folder: Path, clock=time.time, sleep=time.sleep) -> None:
        self.folder, self.clock, self.sleep = folder, clock, sleep
        self.batch = _load(folder / "batch.json")
        self.items = [{} for _ in self.batch["items"]]

    def write(self, status: str, message: str | None = None) -> None:
        runs._write(self.folder / "state.json",
                    {"status": status, "message": message, "items": self.items})

    def stopped(self) -> bool:
        return (self.folder / "stop").exists()

    def next(self) -> tuple[int, dict] | None:
        """The next training in the latest order, with the latest plan."""
        plan = _load(self.folder / "plan.json")
        return next(((number, plan) for number in plan["order"]
                     if not self.items[number]), None)

    def begin(self, number: int, plan: dict) -> bool:
        """Start one training. False if it could not be."""
        item = self.batch["items"][number]
        before = sum(bool(kept) for at, kept in enumerate(self.items) if at != number)
        name = f"{self.batch['name']}, {before + 1} of {len(self.items)}"
        needed = {}
        for key, what in (("after", "the model from a training"),
                          ("reads", "the answers from a job")):
            source = item.get(key)
            if source is None:
                continue
            if self.items[source].get("status") != "finished":
                self.items[number] = {"status": "failed", "message": (
                    f"It needs {what} that did not finish.")}
                return False
            needed[key] = self.items[source]["run_id"]
        device = SavedDevice(**item["device"], source="detected")
        setup, data = ModelSetup(**item["setup"]), Dataset(**item["data"])
        estimate = item["estimate"]
        if "reads" in needed:
            data, estimate = self._answers(item, needed["reads"], device, setup, data)
        for tried in range(TRIES):
            if tried:
                until = self.clock() + TRY_EVERY
                while self.clock() < until and not self.stopped():
                    self.sleep(LOOK_EVERY)
            if self.stopped():
                return False
            try:
                run = runs.start(
                    name, device, setup, data, estimate,
                    plan["sections"][number], plan["prices"],
                    self.batch["currency"], item["pue"], self.batch["market"],
                    days=31, batch=self.batch["id"], uses=needed.get("after"))
            except RunError as error:
                self.items[number] = {"status": "failed", "message": str(error)}
            else:
                self.items[number] = {"run_id": run["id"]}
                return True
        return False

    def _answers(self, item: dict, run_id: str, device: SavedDevice,
                 setup: ModelSetup, planned: Dataset) -> tuple[Dataset, dict]:
        """The answers of an earlier job as data, and what this job takes now that
        their length is known."""
        source = self.batch["items"][item["reads"]]
        data = runs.as_data(ModelSetup(**source["setup"]), Dataset(**source["data"]),
                            setup.trains, run_id)
        data = replace(data, examples=min(data.examples, planned.examples))
        try:
            return data, saved.estimate(device, setup, data)
        except saved.DeviceError:
            return data, item["estimate"]

    def work(self) -> None:
        self.write("waiting")
        while (found := self.next()) and not self.stopped():
            number, plan = found
            if self.clock() < runs.moment(plan["sections"][number][0]["start"]):
                self.sleep(LOOK_EVERY)  # the plan can change until it is time
                continue
            began = self.begin(number, plan)
            self.write("running")
            if not began:
                continue
            run_id = self.items[number]["run_id"]
            while (run := runs.find(run_id))["status"] in ACTIVE:
                if self.stopped():
                    runs.stop(run_id)
                self.sleep(LOOK_EVERY)
            self.items[number]["status"] = run["status"]
            if run["status"] == "stopped":
                (self.folder / "stop").touch()
            self.write("running")
        self.finish()

    def finish(self) -> None:
        names = [item["what"] for item in self.batch["items"]]
        failed = [name for name, item in zip(names, self.items)
                  if item.get("status") == "failed"]
        left = sum(not item for item in self.items)
        if self.stopped():
            self.write("stopped", "You stopped it." + (
                f" {left} of the jobs had not started." if left > 1 else
                " One job had not started." if left else ""))
        elif failed:
            self.write("failed", "These did not finish: " + ", ".join(failed) + ".")
        else:
            self.write("finished")


def main(folder: Path) -> int:
    lock = (folder / "lock").open("a")
    runs.fcntl.flock(lock, runs.fcntl.LOCK_EX | runs.fcntl.LOCK_NB)
    if sys.platform == "darwin":  # keep the Mac awake between trainings too
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    Runner(folder).work()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
