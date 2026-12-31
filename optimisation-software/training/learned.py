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
        if run.get("trainer", 1) != TRAINER:
            return None
        rows = [state["stages"].get(stage["label"], {}) for stage in run["stages"]]
        # Waiting for data to arrive says nothing about the computer.
        seconds = (sum(row.get("seconds") or 0.0 for row in rows)
                   - (state.get("data_seconds") or 0.0))
        joules = [row.get("joules") for row in rows if row.get("seconds")]
        if not math.isfinite(seconds) or seconds < SHORTEST:
            return None
        return {"finished": state["finished"], "device": run["device"],
                "setup": run["setup"], "data": _counted(run, state),
                "asked": run["data"],
                "seconds": seconds,
                "watts": sum(joules) / seconds
                if joules and None not in joules and sum(joules) > 0 else None}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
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


def _finished(device: str, model: str | None, method: str) -> list[dict]:
    return [row for row in _every(device)
            if row["setup"].get("method") == method
            and model in (None, row["setup"].get("model"))][:MOST_RUNS]


def usual_miss(device: str, estimate, learned: float = 1.0) -> tuple[float, int] | None:
    """How far off 8 in 10 estimates are on this device, as a share, and how many
    finished runs say so. None until there are enough. Runs of every model count.
    `estimate` gives today's hours for a stored setup and the dataset as it was
    asked for, so text that was longer than expected counts as a miss too.
    `learned` is how much longer than that jobs are now taken to be."""
    misses = []
    for run in _every(device)[:RANGE_RUNS]:
        try:
            hours = estimate(run["setup"], run["asked"])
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
    hours and kW for a stored setup and dataset."""
    times, powers = [], []
    for run in _finished(device, model, method):
        try:
            hours, kilowatts = estimate(run["setup"], run["data"])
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
