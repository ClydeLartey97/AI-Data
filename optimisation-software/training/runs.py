"""Starts training runs and says how they are going.

Each run has a folder. `run.json` holds what was started and never changes. If
the times change later, `plan.json` has the new ones. The worker
(`training/worker.py`) is a separate program, so it carries on if the server is
restarted. It writes `state.json`, and stops when a file called `stop` appears.
"""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows, where runs cannot be started
    fcntl = None
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import psutil

from core import models
from hardware import dataset_file, makers
from hardware.saved import MOST_ROUNDS, Dataset, ModelSetup, SavedDevice
from training import files, learned, own, results, stream

PROJECT = Path(__file__).resolve().parents[1]
ACTIVE = ("starting", "waiting", "running", "paused")
#: Methods that use a model as it is, and what the page calls the main stage.
RUNNING = {"inference": "answering", "evaluation": "scoring"}
_LOCK = threading.Lock()


class RunError(ValueError):
    """The run could not start. The message is shown to the user."""


#: Where a training run keeps itself while it is going, in its folder.
SAVED = "saved"


def root() -> Path:
    return Path(os.environ.get("TRAINING_RUNS") or PROJECT / "data" / "runs")


def _practice() -> bool:
    """Tests swap in a trainer that needs no model, files or Mac."""
    return bool(os.environ.get("TRAINING_TRAINER"))


def setup_problem(setup: ModelSetup) -> str | None:
    """Why this setup cannot be run here with any data, or None if it can."""
    running = setup.method in RUNNING
    if not running and setup.method not in ("lora", "fine_tuning"):
        return "Training from scratch cannot be started from here so far."
    if setup.method == "inference" and not setup.answer_tokens:
        return "Set how long an answer can be first, in the model setup."
    if running and setup.passes > 1:
        return "A model that is only run or tested needs one pass over the data."
    if setup.passes > MOST_ROUNDS:
        return f"Up to {MOST_ROUNDS} passes can be run from here."
    if setup.model not in files.MODELS:
        names = ", ".join(source["name"] for source in files.MODELS.values())
        return (f"{models.CATALOGUE[setup.model].name} cannot be "
                f"{'run' if running else 'trained'} from here yet. Available: {names}.")
    return None


def problem(device: SavedDevice, setup: ModelSetup, data: Dataset,
            fits: bool = True) -> str | None:
    """Why this job cannot run here, or None if it can."""
    if device.source != "detected":
        return "Only jobs on this computer can be started from here."
    if not fits:
        return "This setup does not fit this computer."
    return _missing(setup, data)


def _missing(setup: ModelSetup, data: Dataset) -> str | None:
    """What this computer lacks to run this setup on this data, or None."""
    if reason := setup_problem(setup):
        return reason
    running = setup.method in RUNNING
    if setup.trained and (reason := _cannot_use(setup.trained, setup)):
        return reason
    if data.id not in files.DATASETS and not data.link and not data.own:
        return ("This data can be planned with but not used from here. Add "
                "a file and keep a copy of it, use a Hugging Face link, or pick "
                "an example such as MusicCaps or GSM8K.")
    if data.own and not own.here(data.own):
        return ("The copy of this data is no longer on this computer. Add the "
                "file again on Components.")
    if data.link and setup.batch_size > stream.MOST_ROWS:
        return f"Data from a link needs batches of {stream.MOST_ROWS} or fewer."
    if _practice():
        return None
    maker = makers.here()
    if maker is None or not (maker.runner if running else maker.trainer):
        return "Starting a job from here needs a Mac with an Apple chip."
    if missing := makers.not_installed(maker):
        return missing
    todo = files.missing(files.MODELS[setup.model],
                         *([] if data.link or data.own else [files.DATASETS[data.id]]))
    if todo:
        size = sum(row[2] for row in todo) / 1e6
        return (f"The model and data need downloading first ({size:,.0f} MB). "
                f"Run: python -m training.files {setup.model}")
    return None


def _write(path: Path, body: dict) -> None:
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(body), encoding="utf-8")
    os.replace(draft, path)


def moment(when: str) -> float:
    return datetime.fromisoformat(when).timestamp()


def short_of_memory(estimate: dict) -> str | None:
    """What to say if this computer has too little free memory now, or None."""
    if _practice():
        return None
    # Over 56 runs, each left out of the fit in turn, the most used was 12%
    # more than the estimate.
    needed = 1.15 * estimate["memory_required_gb"]
    free = psutil.virtual_memory().available / 1e9
    return None if free >= needed else (
        f"This needs about {needed:.1f} GB of free memory and "
        f"this Mac has {free:.1f} GB. Close some apps first.")


def _sections(rows, now: float, days: float = 8) -> list[dict]:
    """The planned sections, each with the share of the job done by its end."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 2000:
        raise RunError("the plan has no sections to run")
    found, total = [], 0.0
    for row in rows:
        try:
            start = datetime.fromisoformat(row["start"])
            hours = float(row["hours"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RunError("the plan's sections could not be read") from exc
        if start.tzinfo is None or not math.isfinite(hours) or hours <= 0:
            raise RunError("the plan's sections could not be read")
        begins = start.timestamp()
        if found and begins < found[-1]["start"]:
            raise RunError("the plan's sections are out of order")
        if begins > now + days * 86400:
            raise RunError("the plan starts too far ahead")
        total += hours
        found.append({"start": begins, "until": total})
    for section in found:
        section["until"] /= total
    found[-1]["until"] = 1.0
    return found


def _stages(estimate: dict) -> list[dict]:
    """Estimated seconds and joules for each stage of the job."""
    rows = estimate["section_profile"]
    weight = sum(row["share"] * row["coefficient"] for row in rows)
    seconds = estimate["runtime_hours"] * 3600
    joules = seconds * estimate["it_power_kw"] * 1000
    return [{"label": row["label"], "share": row["share"],
             "seconds": seconds * row["share"],
             "joules": joules * row["share"] * row["coefficient"] / weight}
            for row in rows]


def start(job_id: str, device: SavedDevice, setup: ModelSetup, data: Dataset,
          estimate: dict, sections, prices: list, currency: str,
          pue: float = 1.0, market: str | None = None, days: float = 8,
          batch: str | None = None, uses: str | None = None) -> dict:
    """Start a run and return its summary. `sections` is None to start now, and
    otherwise all of them have to start within this many days. `batch` is the
    batch it belongs to, and `uses` the finished training whose model it takes.
    Each price is when it starts and the price, with True added if it is a
    forecast and not a published price."""
    reason = problem(device, setup, data, estimate["fits"])
    if reason:
        raise RunError(reason)
    if short := short_of_memory(estimate):
        raise RunError(short)
    uses = uses or setup.trained
    if uses and (reason := _cannot_use(uses, setup)):
        raise RunError(reason)
    from training import batches  # it needs this file first

    if batches.busy(but=batch):
        raise RunError("Several jobs are lined up. Stop them on Long jobs first.")
    now = time.time()
    return _launch({
        "job_id": str(job_id)[:120],
        "setup": setup.stored(), "data": data.stored(),
        "device": device.description, "trainer": learned.TRAINER,
        "sections": (_sections(sections, now, days) if sections is not None
                     else [{"start": now, "until": 1.0}]),
        "stages": _stages(estimate), "tokens": estimate["tokens"],
        "seconds_range": [3600 * estimate["runtime_low_hours"],
                          3600 * estimate["runtime_high_hours"]],
        "memory_gb": estimate["memory_required_gb"],
        "prices": prices, "currency": currency, "pue": pue,
        "market": market, "uses": uses,
        "learned_runs": (estimate["learned"]["runs"] if estimate.get("learned")
                         and estimate["learned"]["applied"] else 0),
    }, now)


def _launch(run: dict, now: float) -> dict:
    """Start the program that does the work, and return the run's summary."""
    with _LOCK:
        if any(run["status"] in ACTIVE for run in _all()):
            raise RunError("Another run is still going. Stop it first.")
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = root() / run_id
        folder.mkdir(parents=True)
        _write(folder / "run.json", {"id": run_id, "created": now, **run})
        with (folder / "log.txt").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "training.worker", str(folder)],
                cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
        # Collects the finished worker, so it does not linger.
        threading.Thread(target=process.wait, daemon=True).start()
    return summary(folder)


def left_off(folder: Path) -> Path | None:
    """The last whole save of a training run, or of the one it carried on from."""
    for name in (SAVED, SAVED + ".old"):
        if (folder / name / "place.json").is_file():
            return folder / name
    try:
        before = json.loads((folder / "run.json").read_text("utf-8")).get("carries_on")
    except OSError:
        return None
    return left_off(root() / before) if before else None


def _rest(run: dict, place: dict) -> list[dict]:
    """The stages of a training run that are left from this place."""
    first, found = run.get("place") or {"pass": 1, "step": 0}, []
    for stage in run["stages"]:
        kind, _, number = stage["label"].partition(", pass ")
        left = 1.0
        if number and int(number) < place["pass"]:
            left = 0.0
        elif kind == "training" and int(number) == place["pass"]:
            begun = first["step"] if first["pass"] == place["pass"] else 0
            left = (place["steps"] - place["step"]) / max(1, place["steps"] - begun)
        if left > 0:
            found.append({**stage, "seconds": stage["seconds"] * left,
                          "joules": stage["joules"] * left})
    return found


def carry_on(run_id, prices: list, currency: str, market: str | None = None) -> dict:
    """Start again where a job was stopped or ended by itself. The new run takes over
    the answers it had or what it had learned, and only does the rest."""
    folder = root() / str(run_id)
    if folder.parent != root() or not (folder / "run.json").is_file():
        raise RunError("that run was not found")
    run = _read(folder)
    if not summary(folder)["can_carry_on"]:
        raise RunError("Only a job that did not finish and has saved something can "
                       "be carried on.")
    setup, data = ModelSetup(**run["setup"]), Dataset(**run["data"])
    if reason := (_missing(setup, data) or short_of_memory(
            {"memory_required_gb": run["memory_gb"]})
            or run["uses"] and _cannot_use(run["uses"], setup)):
        raise RunError(reason)
    from training import batches  # it needs this file first

    if batches.busy():
        raise RunError("Several jobs are lined up. Stop them on Long jobs first.")
    already, place = 0, None
    if setup.trains:
        saved = left_off(folder)
        folder = saved.parent
        place = json.loads((saved / "place.json").read_text(encoding="utf-8"))
        stages = _rest(run, place)
    else:
        already = len(own.answered(folder / "answers.jsonl"))
        if run.get("carries_on") and already < run["kept"]:
            # It ended before it had taken over the answers of the run before it.
            folder, already = root() / run["carries_on"], run["kept"]
        # The estimate it had was for the rows left when it started.
        left = (max(1, data.examples - already)
                / max(1, data.examples - run.get("kept", 0)))
        stages = [{**stage, **({key: stage[key] * left for key in ("seconds", "joules")}
                               if _main(stage["label"]) else {})}
                  for stage in run["stages"]]
    seconds = [sum(row["seconds"] for row in rows) for rows in (run["stages"], stages)]
    # Of the whole job, as it was first started.
    work = [sum(row["seconds"] for row in rows if row["label"] != "loading")
            for rows in (run["stages"], stages)]
    part = run.get("part", 1.0) * work[1] / work[0] if work[0] else 0.0
    for stage in stages:
        stage["share"] = stage["seconds"] / seconds[1]
    now = time.time()
    return _launch({
        **{key: run.get(key) for key in (
            "job_id", "setup", "data", "device", "memory_gb", "pue", "uses",
            "learned_runs")},
        "trainer": learned.TRAINER, "carries_on": folder.name, "kept": already,
        "place": place, "part": part,
        "sections": [{"start": now, "until": 1.0}], "stages": stages,
        "tokens": run["tokens"] * part / run.get("part", 1.0) if part else 0.0,
        "seconds_range": [edge * seconds[1] / seconds[0]
                          for edge in run["seconds_range"]],
        "prices": prices, "currency": currency, "market": market}, now)


def _cannot_use(run_id: str, setup: ModelSetup) -> str | None:
    """Why the model from this run cannot be run with this setup, if it cannot."""
    source = root() / run_id
    if source.parent != root() or not (source / "run.json").is_file():
        return "The training this needs was not found."
    if not (source / "weights.safetensors").is_file() and not _practice():
        return "The model from that training is no longer on this computer."
    if _read(source)["setup"]["model"] != setup.model or setup.trains:
        return "That training was of another model."
    return None


def stop(run_id) -> dict:
    folder = root() / str(run_id)
    if folder.parent != root() or not (folder / "run.json").is_file():
        raise RunError("that run was not found")
    (folder / "stop").touch()
    return summary(folder)


def _read(folder: Path) -> dict:
    """What was started, with the latest times and prices."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    try:
        run.update(json.loads((folder / "plan.json").read_text(encoding="utf-8")))
    except FileNotFoundError:
        pass
    return run


def follow(run_id: str, sections, prices: list, days: float = 31) -> None:
    """Give a run new times. `sections` covers the whole job, the part that is
    done included. The new prices are added to the ones the run has."""
    folder = root() / run_id
    known = {row[0]: row for row in _read(folder)["prices"]}
    known.update((row[0], row) for row in prices)
    _write(folder / "plan.json", {
        "sections": _sections(sections, time.time(), days),
        "prices": [known[when] for when in sorted(known)]})


def answers(run_id: str) -> str | None:
    """What the model wrote, as a CSV file, or None if that run has none."""
    folder = root() / run_id
    path = folder / "answers.jsonl"
    if folder.parent != root() or not path.is_file():
        return None
    out = io.StringIO()
    sheet = csv.writer(out)
    sheet.writerow(["row", "text", "answer"])
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            try:
                found = json.loads(line)
            except ValueError:
                continue  # the last line of a run that is still going
            sheet.writerow([found["row"] + 1, found["text"], found["answer"]])
    return out.getvalue()


def measured_answers(run_id: str) -> dict | None:
    """What a finished run wrote, counted like a file someone adds as data, or None."""
    found = find(run_id)
    path = root() / run_id / "answers.jsonl"
    if not found or found["status"] != "finished" or not path.is_file():
        return None
    with path.open("rb") as lines:
        counted = dataset_file.measure(lines, path.name, path.stat().st_size)
    return {**counted, "copy": run_id,
            "columns": [{**row, "use": True} for row in counted["columns"]
                        if row["name"] in ("text", "answer")],
            "name": f"{found['model_name']} answers to {found['data_name']}"[:80]}


def as_data(setup: ModelSetup, data: Dataset, trains: bool,
            run_id: str | None = None) -> Dataset:
    """What this setup writes about this data, as data for another job. A model that is
    trained on it reads each example with its answer, and any other job the answer
    alone. Before there is a run, the length of the answers is what is expected."""
    length, count = None, data.examples
    if run_id:
        used = json.loads((root() / run_id / "state.json").read_text(
            encoding="utf-8"))["results"]
        length, count = used["written"] / used["examples"], used["examples"]
    length = length or learned.answer_length(setup, data.id) or setup.answer_tokens
    length = max(1.0, length / models.TEXT_TOKENS.get(setup.model, 1.0))
    said = "|".join((setup.model, setup.goal, setup.trained or "", data.id))
    return Dataset(
        f"answers-{hashlib.md5(said.encode()).hexdigest()[:12]}",
        f"Answers of {setup.name} to {data.name}"[:80], count,
        round(length + (data.tokens_each if trains else 0), 1), data.test_share,
        own={"files": [run_id] if run_id else [],
             "columns": ["text", "answer"] if trains else ["answer"]})


def find(run_id: str) -> dict | None:
    folder = root() / run_id
    return summary(folder) if run_id and (folder / "run.json").is_file() else None


def using(copies: dict) -> bool:
    """Whether a run that has not ended trains on these copies of a file."""
    for run in _all():
        if run["status"] in ACTIVE:
            kept = json.loads((root() / run["id"] / "run.json").read_text(
                encoding="utf-8"))["data"].get("own") or {}
            if set(kept.get("files", ())) & set(copies["files"]):
                return True
    return False


def _alive(folder: Path) -> bool:
    """The worker holds a lock for as long as it is running."""
    try:
        with (folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True


def _main(label: str) -> bool:
    """Whether a stage is the job itself, and not loading or testing."""
    return label.startswith(("training", *RUNNING.values()))


def _finishes(run: dict, state: dict, now: float) -> float | None:
    """When the run should end, from its own pace so far and its planned
    sections. Before there is a pace, the estimate is used."""
    progress, used = state.get("progress", 0.0), state.get("stages", {})
    done = expected = taken = left = 0.0
    for stage in run["stages"]:
        part = min(1.0, max(0.0, (progress - done) / stage["share"]))
        done += stage["share"]
        left += (1 - part) * stage["seconds"]
        if _main(stage["label"]):
            expected += part * stage["seconds"]
            taken += used.get(stage["label"], {}).get("seconds", 0.0)
    if progress >= 1:
        return now
    if taken > 5 and expected:
        left *= taken / expected
    begins, when = progress, now
    for section in run["sections"]:
        if section["until"] > begins:
            when = max(when, section["start"])
            when += left * (section["until"] - begins) / (1 - progress)
            begins = section["until"]
    return when


def summary(folder: Path) -> dict:
    run = _read(folder)
    path = folder / "state.json"
    state = (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
             else {"status": "starting"})
    if state["status"] in ACTIVE and time.time() - run["created"] > 20 \
            and not _alive(folder):
        # The state may have been written just before the worker ended.
        if path.is_file():
            state = json.loads(path.read_text(encoding="utf-8"))
        if state["status"] in ACTIVE:
            state = {**state, "status": "failed", "message":
                     "It ended unexpectedly, for example because the Mac restarted."}
    used = state.get("stages", {})
    stages = [{
        "label": stage["label"],
        "estimated_seconds": stage["seconds"], "estimated_joules": stage["joules"],
        "seconds": used.get(stage["label"], {}).get("seconds"),
        "joules": used.get(stage["label"], {}).get("joules"),
    } for stage in run["stages"]]
    return {
        "id": run["id"], "job_id": run["job_id"], "status": state["status"],
        "created": run["created"], "message": state.get("message"),
        "progress": state.get("progress", 0.0), "stage": state.get("stage"),
        "next_start": state.get("next_start", run["sections"][0]["start"]),
        "sections": len(run["sections"]), "pauses": state.get("pauses", 0),
        "goal": run["setup"]["goal"], "model": run["setup"]["model"],
        # A run may be from a newer copy of the app, with a model this one lacks.
        "model_name": (known.name if (known := models.CATALOGUE.get(
            run["setup"]["model"])) else run["setup"]["model"]),
        "setup_name": run["setup"]["name"], "method": run["setup"]["method"],
        "passes": run["setup"]["passes"],
        "batch_size": run["setup"]["batch_size"], "device": run["device"],
        "data_name": run["data"]["name"], "examples": run["data"]["examples"],
        "test_share": run["data"]["test_share"],
        "finishes": (_finishes(run, state, time.time())
                     if state["status"] in ACTIVE else None),
        "watts": state.get("watts"), "reading": state.get("reading"),
        "losses": state.get("losses", []),
        "stages": stages, "loss": state.get("loss"),
        "test_losses": state.get("test_losses", []),
        "data_seconds": state.get("data_seconds") or 0.0,
        "restart_seconds": used.get("restarting", {}).get("seconds", 0.0),
        "seconds_range": run.get("seconds_range"),
        "estimated_tokens": run["tokens"], "tokens": state.get("tokens"),
        "samples": state.get("samples", {}),
        "results": state.get("results"), "uses": run.get("uses"),
        # Answers taken over from an earlier run, how much of the job was done before
        # this one, and the tests that were.
        "kept": run.get("kept", 0), "before": 1 - run.get("part", 1.0),
        "tests_before": len((run.get("place") or {}).get("test_losses", ())),
        "can_carry_on": (state["status"] in ("failed", "stopped")
                         and _can_carry_on(folder, run)),
        "answer_tokens": run["setup"].get("answer_tokens"),
        "estimated_memory_gb": run.get("memory_gb"),
        "memory_gb": state.get("memory_gb"),
        "money": results.money(run, state.get("segments", []),
                               used.get("restarting", {}).get("joules") or 0.0),
        "currency": run["currency"], "learned_runs": run.get("learned_runs", 0),
        "finished": state.get("finished"), "folder": str(folder),
    }


def _can_carry_on(folder: Path, run: dict) -> bool:
    if run["setup"]["method"] in ("lora", "fine_tuning"):
        return left_off(folder) is not None
    answers = folder / "answers.jsonl"
    return run["setup"]["method"] == "inference" and (
        bool(run.get("carries_on")) or answers.is_file() and answers.stat().st_size > 0)


#: Runs that have ended, by folder: (its files' times, when it was read, summary).
_ended: dict[Path, tuple[tuple, float, dict]] = {}
#: Seconds until an ended run is read again. A price it lacked may have come out.
READ_AGAIN = 600


def _summary_once(folder: Path) -> dict:
    """`summary`, without reading a run that has ended every time. Overview asks
    every two seconds, also while a job is training."""
    def changed(name: str) -> int:
        try:
            return (folder / name).stat().st_mtime_ns
        except FileNotFoundError:
            return 0

    times = tuple(changed(name) for name in ("run.json", "plan.json", "state.json"))
    kept = _ended.get(folder)
    if not kept or kept[0] != times or time.time() - kept[1] > READ_AGAIN:
        found = summary(folder)
        if found["status"] in ACTIVE or found["status"] == "failed":
            return found
        kept = _ended[folder] = times, time.time(), found
    return dict(kept[2])


def _all(most: int | None = 20) -> list[dict]:
    if not root().is_dir():
        return []
    return [_summary_once(path.parent) for path in
            sorted(root().glob("*/run.json"), reverse=True)[:most]]


def history() -> list[dict]:
    """What each finished run took, next to its estimate, newest first."""
    rows = []
    for run in _all(None):
        if run["status"] != "finished":
            continue
        training = [stage for stage in run["stages"]
                    if _main(stage["label"])]
        seconds = (sum(stage["seconds"] or 0 for stage in training)
                   - run["data_seconds"])
        # Each pass trains on what is not held back for testing.
        tested = sum(stage["label"].startswith("testing") for stage in run["stages"])
        share = 1 - run["test_share"] if tested else 1.0
        measured = [stage["joules"] for stage in run["stages"]]
        whole = all(joules is not None for joules in measured)
        if not whole:
            run["money"] = None  # it would leave some of the energy out
        rows.append({
            **{key: run[key] for key in (
                "id", "job_id", "finished", "model", "model_name", "data_name",
                "examples", "passes", "batch_size", "method", "device", "tokens",
                "memory_gb", "estimated_memory_gb", "test_losses", "money",
                "seconds_range",
                "currency", "pauses", "learned_runs", "results", "kept",
                "before")},
            "seconds": sum(stage["seconds"] or 0 for stage in run["stages"]),
            "estimated_seconds": sum(stage["estimated_seconds"]
                                     for stage in run["stages"]),
            "joules": sum(measured) if whole else None,
            "estimated_joules": sum(stage["estimated_joules"]
                                    for stage in run["stages"]),
            "training_tokens_per_second": (run["tokens"] * share / seconds
                                           if run["tokens"] and seconds else None),
        })
    return rows


def trained() -> list[dict]:
    """The models trained on this computer that can still be run, newest first."""
    return [{key: run[key] for key in ("id", "model", "method", "data_name", "examples",
                                       "passes", "finished")}
            for run in _all(None)
            if run["status"] == "finished" and run["method"] in ("lora", "fine_tuning")
            and ((root() / run["id"] / "weights.safetensors").is_file() or _practice())]


def latest() -> dict | None:
    found = _all(1)
    return found[0] if found else None


def power_method() -> str | None:
    meter = makers.open_meter()
    if meter is None:
        return None
    meter.close()
    return makers.here().meter_reads
