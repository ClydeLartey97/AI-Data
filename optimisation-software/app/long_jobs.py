"""Long jobs page: plan up to 30 days ahead, and keep saved plans up to date.

A plan can be for a training job saved on this computer, or for several. Then the
app can start them, and they follow the plan, later changes included. Several are
planned as one job, then put in the order that costs least (`core.batch`).
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from app import control, gb_month, template
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav
from core import batch, long_plan
from core import long_jobs as rules
from core import price_forecast as pf
from core import track_record
from hardware import saved
from training import batches
from training import runs as training_runs

_PAGE = template.load("long.html")
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "long-jobs.sqlite"
RECORD_PATH = DEFAULT_PATH.with_name("forecasts.sqlite")
ROUTES = {f"/api/v1/long-jobs/{name}" for name in ("plan", "save", "seen", "stop", "remove",
                                               "report", "start", "end")}
#: Prices come out once a day and demand forecasts a few times.
MONTH_LASTS = 20 * 60
CHECK_EVERY = 20 * 60
#: How far a job on a cluster may be from its plan, in hours of work, before the
#: rest is planned again.
OFF_PLAN = 0.5
#: Prices this close, in £ per MWh, are taken to be the same.
SAME_PRICE = 1.0
#: The controller's count is used only while it is this fresh.
COUNT_LASTS = timedelta(minutes=10)
#: What a training job names, and how long it takes to carry on after a pause.
TRAINING = {"device_id", "setup_id", "dataset_id", "most_examples", "pue"}
#: One of several can also use the model that an earlier one trains, or have the
#: answers that an earlier one writes as its data.
ONE_OF_SEVERAL = TRAINING | {"after", "reads"}
RELOAD_MINUTES = 1
#: What a request for several training jobs has.
SEVERAL = {"jobs", "pue", "keep_order"}
#: A day more than the longest job, so a month fetched a little earlier still
#: reaches its deadline.
MONTH_DAYS = rules.MOST_DAYS + 1


class PricesUnavailable(RuntimeError):
    """The month of prices could not be fetched."""


class _Month:
    """The latest month of prices, fetched again when it is old."""

    def __init__(self) -> None:
        self._lock, self._held, self._at = threading.Lock(), None, 0.0

    def get(self) -> tuple:
        with self._lock:
            if self._held is None or time.monotonic() - self._at > MONTH_LASTS:
                try:
                    self._held = gb_month.load(days=MONTH_DAYS)
                except (RuntimeError, OSError, ValueError) as error:
                    raise PricesUnavailable(
                        f"GB prices could not be fetched: {error}") from error
                self._at = time.monotonic()
                with contextlib.suppress(sqlite3.Error, OSError):
                    with _record() as kept:
                        track_record.keep(kept, self._held[0], _now())
            return self._held


def _record() -> contextlib.closing:
    """Every day's forecast as it was made."""
    path = Path(os.environ.get("FORECAST_RECORD") or RECORD_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return contextlib.closing(sqlite3.connect(path, timeout=10))


def record() -> dict | None:
    """How the forecasts kept so far have done."""
    try:
        with _record() as kept:
            return track_record.score(kept, MONTH.get()[1])
    except (sqlite3.Error, OSError):
        return None


def keep_forecast() -> None:
    """Make today's forecast if nobody has opened the page to make it. Prices
    for the next day are out by about noon."""
    now = _now()
    due = now.date() + timedelta(days=2 if now.hour >= 13 else 1)
    with _record() as kept:
        last = track_record.newest(kept)
    if last is None or last < due:
        MONTH.get()


MONTH = _Month()
_LOCK = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _open() -> sqlite3.Connection:
    path = Path(os.environ.get("LONG_JOBS_STORE") or DEFAULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = sqlite3.connect(path, timeout=10)
    kept.execute("CREATE TABLE IF NOT EXISTS job (id TEXT PRIMARY KEY, "
                 "created TEXT, body TEXT)")
    return kept


def _read(kept: sqlite3.Connection, job_id: str | None = None) -> list[rules.LongJob]:
    rows = kept.execute("SELECT body FROM job WHERE ? IS NULL OR id = ? "
                        "ORDER BY created DESC", (job_id, job_id)).fetchall()
    # A plan saved by a newer version can have more in it.
    known = {part.name for part in fields(rules.LongJob)}
    return [rules.LongJob(**{key: value for key, value in json.loads(body).items()
                             if key in known}) for (body,) in rows]


def _write(kept: sqlite3.Connection, job: rules.LongJob) -> None:
    kept.execute("INSERT OR REPLACE INTO job VALUES (?, ?, ?)",
                 (job.id, job.created, json.dumps(job.as_dict())))
    kept.commit()


def _basis(job: rules.LongJob, month) -> list[dict]:
    """The hours the job runs, by what their prices are based on."""
    offset = int((job.start - month.start) / rules.SLOT)
    groups: dict[tuple, dict] = {}
    for slot in np.flatnonzero(np.array(job.running) > 0):
        hours = job.running[slot] / 2
        day = (month.basis(slot + offset)
               if job.estimated[slot] and 0 <= slot + offset < len(month) else None)
        key = ((-1, 0) if day is None else  # the best based come first
               (pf.score_group(day.ahead), -day.forecasts))
        row = groups.setdefault(key, {"hours": 0.0, "confidence": "published"}
                                if day is None else {
            "hours": 0.0, "confidence": day.confidence, "basis": day.basis,
            "days_ahead": day.score.get("days_ahead"), "miss": day.score["average_miss"],
            "found": day.score["share_of_possible"]})
        row["hours"] += hours
    for (group, used), row in groups.items():
        if group >= 0:
            first, stop = pf.SCORE_GROUPS[group]
            if used == -2:
                stop = min(stop, pf.WIND_DAYS)
            row["days_ahead"] = [first + 1, stop]
    return [groups[key] for key in sorted(groups)]


def _runs(job: rules.LongJob) -> list[dict]:
    """Stretches without a pause."""
    on = np.flatnonzero(np.array(job.running) > 0)
    found = []
    for part in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
        energy = np.array(job.kw)[part] * 0.5
        price = np.array(job.price)[part]
        cost = float((energy * price).sum()) / 1000
        found.append({
            "start": job.stamp(int(part[0])).isoformat(),
            "end": (job.stamp(int(part[-1])) + rules.SLOT * job.running[part[-1]]).isoformat(),
            "power": float((np.array(job.level)[part] * energy).sum() / energy.sum()),
            "price": float((energy * price).sum() / energy.sum()),
            "cost": cost, "estimated": bool(np.array(job.estimated)[part].any())})
    return found


def _run(job: rules.LongJob) -> dict | None:
    """How the training run that follows this plan is going."""
    run = (batches if several(job) else training_runs).find(job.run_id)
    return run and {key: run[key] for key in (
        "id", "status", "progress", "next_start", "message")}


def several(job: rules.LongJob) -> bool:
    return bool(job.training and "jobs" in job.training)


def _ended(run: dict) -> str:
    """What a plan becomes once its run is over."""
    return "finished" if run["status"] == "finished" else "stopped"


def _trained(given: object, picked) -> tuple[dict, tuple, dict]:
    """The training job a request names: what to keep, the saved device, setup
    and data, and the estimate for them."""
    if picked is None or not isinstance(given, dict):
        raise ValueError("the job could not be read")
    if "jobs" in given:
        return _several(given, picked)
    if set(given) - TRAINING:
        raise ValueError("the job could not be read")
    pue = given.get("pue", 1.0)
    if isinstance(pue, bool) or not isinstance(pue, (int, float)) or not 1 <= pue <= 5:
        raise ValueError("pue must be from 1 to 5")
    device, setup, data = found = picked(given)
    estimate = saved.estimate(device, setup, data)
    reason = training_runs.problem(device, setup, data, estimate["fits"])
    return ({**given, "pue": pue, "what": f"{setup.name} on {data.name}",
             "problem": reason}, found, estimate)


def _several(given: dict, picked) -> tuple[dict, list, dict]:
    """The same for several training jobs, with one estimate for all the work."""
    wanted = given["jobs"]
    if set(given) - SEVERAL or not isinstance(wanted, list) or not all(
            isinstance(item, dict) and not set(item) - ONE_OF_SEVERAL for item in wanted):
        raise ValueError("the jobs could not be read")
    if not 2 <= len(wanted) <= batch.MOST_JOBS:
        raise ValueError(f"pick from 2 to {batch.MOST_JOBS} jobs")
    keep = given.get("keep_order", False)
    if not isinstance(keep, bool):
        raise ValueError("keep_order must be true or false")
    rows = []
    for at, item in enumerate(wanted):
        kept = {**{key: item[key] for key in TRAINING & set(item)},
                "pue": given.get("pue", 1.0)}
        source = item.get("reads")
        rows.append(_trained(kept, picked if source is None else
                             _reading(source, at, rows, picked)))
        if source is not None:
            rows[at][0].update(reads=source, dataset_id=rows[source][0]["dataset_id"],
                               what=f"{rows[at][1][1].name} on the "
                               f"answers from job {source + 1}")
        if (source := item.get("after")) is not None:
            _joined(source, at, rows)
            rows[at][0].update(after=source, what=f"{rows[at][0]['what']}, with the "
                               f"model from job {source + 1}")
    pue = rows[0][0]["pue"]
    hours = [row[2]["runtime_hours"] for row in rows]
    jobs = [{**kept, "hours": each, "kw": estimate["it_power_kw"] * pue}
            for (kept, _, estimate), each in zip(rows, hours)]
    return ({"jobs": jobs, "pue": pue, "keep_order": keep,
             "what": f"{len(jobs)} models one after another",
             "problem": next((f"{item['what']}: {item['problem']}" for item in jobs
                              if item["problem"]), None)},
            [row[1:] for row in rows], {
        "runtime_hours": sum(hours),
        "runtime_high_hours": sum(row[2]["runtime_high_hours"] for row in rows),
        "it_power_kw": sum(row[2]["it_power_kw"] * each
                           for row, each in zip(rows, hours)) / sum(hours)})


def _reading(source, at: int, rows: list, picked):
    """Picks what job `at` names, with what job `source` writes as its data."""
    if isinstance(source, bool) or not isinstance(source, int) or not 0 <= source < at:
        raise ValueError(f"job {at + 1} can only use answers from a job above it")
    _, writes, asked = rows[source][1]
    if writes.trains or not writes.answer_tokens:
        raise ValueError(f"job {source + 1} writes no answers for job {at + 1} to use")

    def pick(given: dict) -> tuple:
        # Its own dataset is not used, so any that is still saved will do.
        device, setup, _ = picked({**given, "dataset_id": rows[source][0]["dataset_id"],
                                   "most_examples": None})
        data = training_runs.as_data(writes, asked, setup.trains)
        most = given.get("most_examples")
        if most is not None:
            if isinstance(most, bool) or not isinstance(most, int) or most < 1:
                raise ValueError("most_examples must be a whole number above 0")
            data = replace(data, examples=min(most, data.examples))
        return device, setup, data
    return pick


def _joined(source, at: int, rows: list) -> None:
    """Check that job `at` can use the model job `source` trains."""
    if isinstance(source, bool) or not isinstance(source, int) or not 0 <= source < at:
        raise ValueError(f"job {at + 1} can only use a model from a job above it")
    trains, uses = rows[source][1][1], rows[at][1][1]
    if not trains.trains or uses.trains:
        raise ValueError(f"job {at + 1} has to run or test a model, and job "
                         f"{source + 1} has to train it")
    if trains.model != uses.model:
        raise ValueError(f"job {at + 1} uses the model from job {source + 1}, so both "
                         "need the same model in their setups")


def _parts(job: rules.LongJob) -> list[batch.Part]:
    """The jobs in a batch. A plan is at least half an hour, so short ones are
    given a little longer."""
    rows = job.training["jobs"]
    longer = job.work_hours / sum(row["hours"] for row in rows)
    return [batch.Part(row["hours"] * longer, row["kw"]) for row in rows]


def _arrange(job: rules.LongJob, started: list[int]) -> None:
    """Put the jobs of a batch in the cheapest order for the plan's half-hours,
    after the ones that have started, and note the power in each half-hour."""
    parts, line = _parts(job), batch.Timeline(job.work, job.price)
    left = [number for number in range(len(parts)) if number not in started]
    if not job.training["keep_order"]:
        begin = sum(parts[number].hours for number in started)
        after = {left.index(number): {
            left.index(source) for key in ("after", "reads")
            if (source := job.training["jobs"][number].get(key)) in left}
            for number in left}
        found = batch.cheapest_order([parts[number] for number in left], line, begin,
                                     job.restart_hours, after)
        left = [left[at] for at in found]
    job.training["order"] = [*started, *left]
    power, begin = np.zeros(job.slots), 0.0
    for number in job.training["order"]:
        for slot, _, hours in line.pieces(begin, parts[number].hours):
            power[slot] += parts[number].kw * hours
        begin += parts[number].hours
    work = np.array(job.work)
    job.kw = np.divide(power * job.running, work, out=np.zeros(job.slots),
                       where=work > 0).tolist()


def _level(job: rules.LongJob) -> None:
    """Take the power back to the average of the batch, which is what new plans
    are compared at. The order is worked out again afterwards."""
    job.kw = [job.power_kw * share for share in job.running]


def _started(job: rules.LongJob) -> list[int]:
    """The jobs of a batch that have begun or are over, in that order."""
    found = batches.find(job.run_id) if job.run_id else None
    if not found:
        return []
    return [number for number in job.training["order"]
            if found["items"][number]["run_id"]
            or found["items"][number]["status"] == "failed"]


def _shares(job: rules.LongJob) -> list[list[dict]]:
    """The times of each job in a batch, in the order they were given."""
    parts, line, begin = _parts(job), batch.Timeline(job.work, job.price), 0.0
    found: list[list[dict]] = [[] for _ in parts]
    order = job.training["order"]
    for number in order:
        rows, last = found[number], None
        for slot, _, hours in line.pieces(begin, parts[number].hours):
            if last is not None and slot == last + 1:
                rows[-1]["hours"] += hours
            else:
                # One that follows straight on may begin as soon as it can.
                first = slot
                while not rows and first and job.work[first - 1] > 0:
                    first -= 1
                rows.append({"start": job.stamp(first).isoformat(), "hours": hours})
            last = slot
        # What no longer fits before the deadline runs straight after the rest.
        if not rows:
            rows.append({"start": job.stamp(int(line.slots[-1])).isoformat(), "hours": 0.0})
        rows[-1]["hours"] += parts[number].hours - sum(row["hours"] for row in rows)
        begin += parts[number].hours
    if job.early:
        found[order[0]][0]["start"] = min(job.early, found[order[0]][0]["start"])
    return found


def _follow(job: rules.LongJob, month) -> None:
    """Pass the latest times on to what is running."""
    if several(job):
        batches.follow(job.run_id, job.training["order"], _shares(job),
                       _prices(job, month))
    else:
        training_runs.follow(job.run_id, sections(job), _prices(job, month))


def _jobs_view(job: rules.LongJob) -> list[dict]:
    """Each job in a batch, in the order they run."""
    parts, line, begin = _parts(job), batch.Timeline(job.work, job.price), 0.0
    going = batches.find(job.run_id) if job.run_id else None
    rows = []
    for number in job.training["order"]:
        part, pieces = parts[number], line.pieces(begin, parts[number].hours)
        starts = ends = job.finish
        if pieces:
            (first, before, _), (last, skipped, hours) = pieces[0], pieces[-1]
            starts = job.stamp(first) + timedelta(hours=before)
            ends = job.stamp(last) + timedelta(hours=skipped + hours)
        state = going["items"][number] if going else {}
        rows.append({
            "what": job.training["jobs"][number]["what"], "place": number,
            "hours": job.training["jobs"][number]["hours"], "kw": part.kw,
            "start": starts.isoformat(), "end": ends.isoformat(),
            "price": line.price_hours(begin, begin + part.hours) / part.hours,
            "cost": line.cost(part, begin, job.restart_hours),
            **{key: state.get(key) for key in ("status", "progress", "message")}})
        begin += part.hours
    return rows


def _batch_at_once(job: rules.LongJob) -> float:
    """The cost of the same jobs in the order given, all started now."""
    parts = _parts(job)
    line = batch.Timeline(long_plan.run_now(
        np.array(job.price), job.work_hours, job.power_kw).work, job.price)
    return batch.order_cost(parts, range(len(parts)), line)


def sections(job: rules.LongJob) -> list[dict]:
    """The whole plan as a training run reads it, what is done included."""
    rows, last = [], None
    for slot in np.flatnonzero(np.array(job.work) > 0):
        if last is not None and slot == last + 1:
            rows[-1]["hours"] += job.work[slot]
        else:
            rows.append({"start": job.stamp(slot).isoformat(), "hours": job.work[slot]})
        last = slot
    rows[-1]["hours"] += job.short
    if job.early:
        rows[0]["start"] = min(job.early, rows[0]["start"])
    return rows


def _starts(job: rules.LongJob, month) -> datetime:
    """When the job would start. A plan is made of whole half-hours, so one that
    begins with the next half-hour starts at once, unless the price now is higher."""
    first, now = datetime.fromisoformat(sections(job)[0]["start"]), _now()
    if not now < first <= rules.next_slot(now):
        return first
    price = next((row[1] for row in reversed(_prices(job, month))
                  if row[0] <= now.timestamp() < row[0] + rules.SLOT.total_seconds()), None)
    then = job.price[int((first - job.start) / rules.SLOT)]
    return now if price is not None and price <= then + SAME_PRICE else first


def _prices(job: rules.LongJob, month) -> list[list]:
    """When each half-hour starts, its price, and whether that is an estimate."""
    rows = {month.start + rules.SLOT * i: (float(month.price[i]), bool(month.estimated[i]))
            for i in range(len(month))}
    rows.update((job.stamp(i), (job.price[i], job.estimated[i]))
                for i in range(job.slots))
    return [[when.timestamp(), *rows[when]] for when in sorted(rows)]


def _start(job: rules.LongJob, month, published: dict, picked) -> None:
    """Start the training job on this computer, following its plan."""
    if not job.training:
        raise ValueError("this plan is not for a job on this computer")
    going = _run(job)
    if going and going["status"] in training_runs.ACTIVE:
        raise ValueError("This job has already started.")
    if several(job):
        if going:
            raise ValueError("This batch is over. Send what is left as a new one.")
        asked = {"pue": job.training["pue"], "keep_order": job.training["keep_order"],
                 "jobs": [{key: row[key] for key in ONE_OF_SEVERAL & set(row)}
                          for row in job.training["jobs"]]}
    else:
        asked = {key: job.training[key] for key in TRAINING & set(job.training)}
    kept, found, estimate = _trained(asked, picked)
    job.status, now = "planned", _now()
    if rules.due(job, now) > 0:  # part of the plan has gone by
        rules.report(job, 0.0, month, published, now)
    begins = _starts(job, month).astimezone(timezone.utc)
    job.early = begins.isoformat() if begins <= now else ""
    if several(job):
        # The plan keeps the hours it was made with, so the times add up.
        _arrange(job, [])
        job.run_id = batches.start(job.name, [
            {"device": device, "setup": setup, "data": data, "estimate": each,
             "what": row["what"], "pue": kept["pue"], "after": row.get("after"),
             "reads": row.get("reads")}
            for ((device, setup, data), each), row in zip(found, kept["jobs"])],
            job.training["order"], _shares(job), _prices(job, month), "GBP", "GB")
        return
    run = training_runs.start(job.name, *found, estimate, sections(job),
                              _prices(job, month), "GBP", kept["pue"], "GB", days=31)
    job.training, job.run_id = kept, run["id"]


def view(job: rules.LongJob, month) -> dict:
    """What the page shows for one job."""
    cost = rules.electricity(job.kw, job.price)
    now_cost = _batch_at_once(job) if several(job) else rules.at_once(job)
    waited = (job.finish - job.start) / timedelta(hours=1) - job.work_hours
    run, status = _run(job), job.status
    if status == "planned" and run and run["status"] not in training_runs.ACTIVE:
        status = _ended(run)  # the next check has yet to save this
    return {
        "miss": job.miss, "id": job.id, "name": job.name, "status": status, "risk": job.risk,
        "work_hours": job.work_hours, "power_kw": job.power_kw,
        "asked": {"days": job.slots / 48,
                  "hourly_cost": (job.hourly_cost if job.hourly_known or job.hourly_cost
                                  else None),
                  "restart_minutes": round(job.restart_hours * 60),
                  "power_levels": list(job.levels)},
        "begin": job.begin, "finish": job.finish.isoformat(),
        "deadline": job.deadline.isoformat(), "checked": job.checked,
        "cost": cost, "cost_low": rules.electricity(job.kw, job.low),
        "cost_high": rules.electricity(job.kw, job.high), "at_once": now_cost,
        "hardware_more": job.hourly_cost * waited, "waited_hours": waited,
        "work_done": rules.due(job, _now()), "short": job.short,
        "running_hours": float(sum(job.running)) / 2,
        "starts": _starts(job, month).isoformat(),
        "starts_now": _starts(job, month) <= _now(),
        "basis": _basis(job, month), "runs": _runs(job),
        "changes": job.changes[::-1], "unseen": job.unseen,
        "training": job.training, "run": run,
        "jobs": _jobs_view(job) if several(job) else None,
        "price": np.round(job.price, 2).tolist(), "low": np.round(job.low, 2).tolist(),
        "high": np.round(job.high, 2).tolist(), "kw": np.round(job.kw, 3).tolist(),
        "estimated_from": next((slot for slot in range(job.slots)
                                if job.estimated[slot] and job.stamp(slot) >= _now()),
                               job.slots),
    }


def render() -> str:
    return template.fill(_PAGE, {
        "__THEME_BOOTSTRAP__": THEME_BOOTSTRAP, "__THEME_CSS__": THEME_CSS,
        "__THEME_CONTROL__": THEME_CONTROL, "__PRODUCT_NAV__": product_nav("long")})


def listing() -> dict:
    with _LOCK, _open() as kept:
        jobs = _read(kept)
    if not jobs:
        return {"jobs": [], "note": ""}
    month, _, note = MONTH.get()
    return {"jobs": [view(job, month) for job in jobs], "note": note,
            "record": record()}


def unseen() -> dict:
    """The saved job whose plan changed last and has not been looked at."""
    with _LOCK, _open() as kept:
        jobs = [job for job in _read(kept) if job.unseen and job.changes]
    if not jobs:
        return {"unseen": 0}
    job = max(jobs, key=lambda job: job.changes[-1]["at"])
    return {"unseen": sum(job.unseen for job in jobs), "id": job.id, "name": job.name}


def post(path: str, given: object, picked=None) -> dict:
    """Answer one request. `picked` finds the saved device, model setup and
    dataset that a training job names."""
    action = path.rsplit("/", 1)[1]
    if action in ("plan", "save"):
        training = None
        if isinstance(given, dict) and given.get("training") is not None:
            training, _, estimate = _trained(given["training"], picked)
            # This Mac cannot run at a lower power, and reloads in seconds.
            given = {**given, "power_levels": [], "restart_minutes": RELOAD_MINUTES,
                     "work_hours": max(0.5, estimate["runtime_hours"]),
                     "power_kw": estimate["it_power_kw"] * training["pue"]}
        if isinstance(given, dict):
            given = {key: value for key, value in given.items() if key != "training"}
        job = replace(rules.read_request(given, _now()), training=training)
        if training:
            job.miss = estimate["runtime_high_hours"] / estimate["runtime_hours"] - 1
        month, _, note = MONTH.get()
        rules.make(job, month, _now())
        if several(job):
            _arrange(job, [])
        if action == "save":
            job.id = uuid.uuid4().hex[:12]
            with _LOCK, _open() as kept:
                _write(kept, job)
        return {"job": view(job, month), "note": note, "record": record()}
    if not isinstance(given, dict) or not isinstance(given.get("id"), str):
        raise ValueError("id must be the id of a saved job")
    if action == "report":
        done = given.get("done_hours")
        if isinstance(done, bool) or not isinstance(done, (int, float)):
            raise ValueError("done_hours must be a number")
    if action in ("report", "start"):
        month, published, _ = MONTH.get()
    with _LOCK, _open() as kept:
        found = _read(kept, given["id"])
        if not found:
            raise ValueError("no saved job has that id")
        job = found[0]
        if action == "remove":
            kept.execute("DELETE FROM job WHERE id = ?", (job.id,))
            kept.commit()
        else:
            job.unseen = 0
            if action == "stop":
                job.status = "stopped"
            elif action == "report":
                rules.report(job, float(done), month, published, _now())
            elif action == "start":
                _start(job, month, published, picked)
            elif action == "end":
                if not job.run_id:
                    raise ValueError("this job has not started")
                (batches if several(job) else training_runs).stop(job.run_id)
            _write(kept, job)
    return {"ok": True}


def notify(job: rules.LongJob, change: dict) -> None:
    """Say that a plan changed. The page and the menu show it as well."""
    text = (f"The plan was changed to save about £{change['saved']:,.2f} more. "
            if "reported" not in change else
            f"{change['reported']:g} hours are done, not {change['due']:g}, "
            "so the rest was planned again. ")
    text += (f"About {change['short']:g} hours will be left at the deadline."
             if change.get("short") else
             f"It finishes {job.finish:%a %d %b at %H:%M} UTC.")
    tell(job.name, text)


def tell(title: str, text: str) -> None:
    """A notification on a Mac."""
    if sys.platform != "darwin":
        return
    try:
        subprocess.run(["/usr/bin/osascript", "-e", "on run argv", "-e",
                        "display notification (item 1 of argv) with title (item 2 of argv)",
                        "-e", "end run", text, title],
                       timeout=10, capture_output=True, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def counted(now: datetime) -> dict[str, float]:
    """Work left in each plan a cluster is following, by the controller's count."""
    if not control.store_path().exists():
        return {}
    store = control.Store(control.store_path())
    try:
        return store.plans_followed(now - COUNT_LASTS)
    finally:
        store.close()


def _follow_run(job: rules.LongJob, left: dict[str, float]) -> bool:
    """Note how far this job's training run is. Returns whether to plan again."""
    run = _run(job)
    if run is None:
        return True
    if run["status"] in training_runs.ACTIVE:
        left[job.id] = job.work_hours * (1 - run["progress"])
        return True
    job.status = _ended(run)
    if run["status"] == "failed" and several(job):
        tell(job.name, run["message"])
    elif run["status"] == "failed":
        tell(job.name, f"The job stopped at {run['progress']:.0%}. "
             f"{run['message']} Open Long jobs to start it again.")
    return False


def check() -> int:
    """Bring every saved job up to date. Returns how many plans changed."""
    with _LOCK, _open() as kept:
        waiting = [job.id for job in _read(kept) if job.status == "planned"]
    if not waiting:
        return 0
    month, published, _ = MONTH.get()
    changed, left = [], counted(_now())
    for job_id in waiting:
        with _LOCK, _open() as kept:
            found = _read(kept, job_id)
            if not found or found[0].status != "planned":
                continue
            job, change = found[0], None
            if not _follow_run(job, left):
                _write(kept, job)
                continue
            if job.early and _now() < job.start:
                continue  # it is running before its plan begins
            started = _started(job) if several(job) else []
            if several(job):
                _level(job)
            if job_id in left:
                done = min(job.work_hours, max(0.0, job.work_hours - left[job_id]))
                if (abs(done - rules.due(job, _now())) > OFF_PLAN + job.restart_hours
                        and _now() < job.deadline):
                    change = rules.report(job, done, month, published, _now())
                    job.unseen += change is not None
            # A run that is a little late is left to finish.
            if change is None and not (job.run_id and _now() >= job.finish):
                change = rules.update(job, month, published, _now())
            if several(job):
                _arrange(job, started)
            if job.run_id:
                _follow(job, month)
            _write(kept, job)
        if change:
            changed.append((job, change))
    for job, change in changed:
        notify(job, change)
    return len(changed)


def keep_updated() -> None:
    def loop() -> None:
        while True:
            try:
                keep_forecast()
                check()
            except Exception as error:  # the next check may work
                print(f"  long jobs: {error}", flush=True)
            time.sleep(CHECK_EVERY)
    threading.Thread(target=loop, daemon=True, name="long-jobs").start()
