"""Corrects estimates with what finished runs took on the same device.

Each finished run is compared with what today's estimate would say for it. If the
latest runs agree that the device is faster or slower than estimated, the next
estimate is corrected. A single run changes nothing, and no run counts as more
than twice or less than half its estimate.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from functools import lru_cache
from pathlib import Path

#: The trainer's speed, counted up when a change to it makes the same job quicker
#: or slower. Runs from before that say nothing about the next one.
TRAINER = 2
DATA = Path(__file__).resolve().parents[1] / "data"
#: Finished runs used, newest first.
MOST_RUNS = 20
#: Runs needed before they change anything.
FEWEST_RUNS = 2
#: The furthest one run can count as being from its estimate.
FURTHEST = 2.0
#: Runs shorter than this many seconds are mostly loading, so they are left out.
SHORTEST = 60.0
#: The share of answers a run may have cut short and still show how long they are.
MOST_CUT = 0.05
#: The range shown around an estimate is meant to hold this share of runs. It is
#: set from the latest runs, once there are enough, and is never tighter than
#: the least miss, because the same job varies from one run to the next.
RANGE_HOLDS, RANGE_RUNS, FEWEST_FOR_RANGE, LEAST_MISS = 0.8, 40, 8, 0.05


def root() -> Path:
    return Path(os.environ.get("TRAINING_RUNS") or DATA / "runs")


def _counted(run: dict, state: dict) -> dict:
    """The run's dataset with the length of its examples as the run counted it.
    Otherwise text that is longer than expected would look like a slow device."""
    from core import models
    from hardware import saved  # it needs this module too

    setup, data, tokens = run["setup"], run["data"], state.get("tokens")
    if setup["method"] == "inference":
        used = state["results"]
        asked = saved.ModelSetup(**setup).asked_tokens
        return {**data, "spread": 0.0, "examples": used["examples"], "tokens_each": max(
            1.0, used["read"] / used["examples"] - asked)
            / models.TEXT_TOKENS.get(setup["model"], 1.0)}
    # Older runs did not keep how uneven their text was.
    spread = data.get("spread") or next(
        (item.spread for item in saved.EXAMPLE_DATASETS if item.id == data["id"]), 0.0)
    if not tokens:
        return {**data, "spread": spread}
    each = saved.Dataset(**{**data, "spread": spread}).counted(
        tokens / setup["passes"] / data["examples"], setup["sequence_length"])
    # The estimate counts the model's own way of splitting text again.
    return {**data, "spread": spread,
            "tokens_each": each / models.TEXT_TOKENS.get(setup["model"], 1.0)}


@lru_cache(maxsize=2000)
def _read(folder: str, changed: int) -> dict | None:
    """What a finished run took. `changed` is when its state was written, so
    the file is read again only if it is new."""
    try:
        state = json.loads((Path(folder) / "state.json").read_text(encoding="utf-8"))
        if state["status"] != "finished":
            return None
        run = json.loads((Path(folder) / "run.json").read_text(encoding="utf-8"))
        if run.get("trainer", 1) != TRAINER or run.get("place"):
            return None  # by another trainer, or only the end of a training run
        rows = [state["stages"].get(stage["label"], {}) for stage in run["stages"]]
        # Waiting for data to arrive says nothing about the computer.
        seconds = (sum(row.get("seconds") or 0.0 for row in rows)
                   - (state.get("data_seconds") or 0.0))
        joules = [row.get("joules") for row in rows if row.get("seconds")]
        if not math.isfinite(seconds) or seconds < SHORTEST:
            return None
        used, answer = state.get("results"), None
        if run["setup"]["method"] == "inference":  # as long as they really were
            answer = max(1.0, used["written"] / used["examples"])
        return {"finished": state["finished"], "device": run["device"],
                "setup": run["setup"], "data": _counted(run, state), "answer": answer,
                "asked": run["data"],
                "seconds": seconds,
                "watts": sum(joules) / seconds
                if joules and None not in joules and sum(joules) > 0 else None}
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            ZeroDivisionError):  # a run that was carried on may have had none left
        return None  # one bad run must not stop an estimate


def _every(device: str) -> list[dict]:
    """The finished runs on this device, newest first."""
    found = []
    for path in root().glob("*/state.json"):
        try:
            row = _read(str(path.parent), path.stat().st_mtime_ns)
        except OSError:
            continue
        if row and row["device"] == device:
            found.append(row)
    return sorted(found, key=lambda row: row["finished"], reverse=True)


@lru_cache(maxsize=2000)
def _answers(folder: str, changed: int) -> dict | None:
    """How long the answers of a finished run were."""
    try:
        run = json.loads((Path(folder) / "run.json").read_text(encoding="utf-8"))
        if run["setup"]["method"] != "inference":
            return None
        state = json.loads((Path(folder) / "state.json").read_text(encoding="utf-8"))
        used = state["results"]
        if state["status"] != "finished":
            return None
        return {"finished": state["finished"], "data": run["data"]["id"],
                "setup": run["setup"], "uses": run.get("uses"), "length": used["written"] / used["examples"],
                "examples": used["examples"],
                "cut": used["cut"] / used["examples"]}
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def answer_length(setup, data_id: str) -> float | None:
    """How long this model's answers were when it was asked to do the same with the
    same data, or None. The run that answered the most counts, and the newest of those.
    A run that cut many of its answers short says nothing about a longer limit."""
    found = []
    for path in root().glob("*/state.json"):
        try:
            row = _answers(str(path.parent), path.stat().st_mtime_ns)
        except OSError:
            continue
        if row and row["data"] == data_id and row["uses"] == setup.trained and all(
                row["setup"].get(key, default) == getattr(setup, key)
                for key, default in (("model", None), ("goal", ""))) and (
                    row["cut"] < MOST_CUT
                    or row["setup"]["answer_tokens"] >= setup.answer_tokens):
            found.append(row)
    if not found:
        return None
    return min(setup.answer_tokens, max(
        found, key=lambda row: (row["examples"], row["finished"]))["length"])


def _finished(device: str, model: str | None, method: str) -> list[dict]:
    return [row for row in _every(device)
            if row["setup"].get("method") == method
            and model in (None, row["setup"].get("model"))][:MOST_RUNS]


def usual_miss(device: str, estimate, learned: float = 1.0,
               trains: bool = True) -> tuple[float, int] | None:
    """How far off 8 in 10 estimates are on this device, as a share, and how many
    finished runs say so. None until there are enough. Runs of every model count, but
    jobs that train a model and jobs that use one are kept apart.
    `estimate` gives today's hours for a stored setup, the dataset as it was
    asked for and the length of its answers, so text that was longer than expected counts as a miss too.
    `learned` is how much longer than that jobs are now taken to be."""
    misses = []
    alike = [run for run in _every(device)
             if trains == (run["setup"]["method"] not in ("inference", "evaluation"))]
    for run in alike[:RANGE_RUNS]:
        try:
            hours = estimate(run["setup"], run["asked"], run["answer"])
        except (ValueError, KeyError, TypeError):
            continue
        misses.append(abs(math.log(run["seconds"] / 3600 / hours / learned)))
    if len(misses) < FEWEST_FOR_RANGE:
        return None
    # Counting one more run than there are allows for the next one being worse.
    place = min(len(misses), math.ceil(RANGE_HOLDS * (len(misses) + 1)))
    return max(LEAST_MISS, math.expm1(sorted(misses)[place - 1])), len(misses)


def _agreed(ratios: list[float]) -> float:
    """What the runs agree on, against 1 for as estimated. They count for less
    the more they differ from each other, and for nothing if chance alone could
    explain it."""
    if len(ratios) < FEWEST_RUNS:
        return 1.0
    edge = math.log(FURTHEST)
    logs = [max(-edge, min(edge, math.log(ratio))) for ratio in ratios]
    middle = statistics.median(logs)
    # 1.48 turns the middle distance into a standard deviation.
    apart = max(LEAST_MISS, 1.48 * statistics.median(
        abs(value - middle) for value in logs))
    if not middle:
        return 1.0
    return math.exp(middle * max(0.0, 1 - 2 * apart ** 2 / len(logs) / middle ** 2))


def correction(device: str, model: str | None, method: str, estimate) -> dict | None:
    """How much longer jobs take on this device than estimated, and how much more
    power they draw. Both are 1 until there are enough runs that agree. `model`
    is None to learn from runs of every model. `estimate` gives the uncorrected
    hours and kW for a stored setup, its dataset and the length of its answers."""
    times, powers = [], []
    for run in _finished(device, model, method):
        try:
            hours, kilowatts = estimate(run["setup"], run["data"], run["answer"])
        except (ValueError, KeyError, TypeError):
            continue
        times.append(run["seconds"] / 3600 / hours)
        if run["watts"]:
            powers.append(run["watts"] / 1000 / kilowatts)
    if not times:
        return None
    return {"runs": len(times), "power_runs": len(powers),
            "applied": len(times) >= FEWEST_RUNS, "every_model": model is None,
            "time": _agreed(times), "power": _agreed(powers)}
