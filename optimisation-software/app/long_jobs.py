"""Long jobs page: plan up to 30 days ahead, and keep saved plans up to date."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from app import gb_month, template
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav
from core import long_jobs as rules
from core import price_forecast as pf

_PAGE = template.load("long.html")
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "long-jobs.sqlite"
ROUTES = {f"/api/v1/long-jobs/{name}" for name in ("plan", "save", "seen", "stop", "remove")}
#: Prices come out once a day and demand forecasts a few times.
MONTH_LASTS = 20 * 60
CHECK_EVERY = 20 * 60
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
            return self._held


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
    return [rules.LongJob(**json.loads(body)) for (body,) in rows]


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
        key = (-1, False) if day is None else (pf.score_group(day.ahead), day.uses_demand)
        row = groups.setdefault(key, {"hours": 0.0, "confidence": "published"}
                                if day is None else {
            "hours": 0.0, "confidence": day.confidence, "basis": day.basis,
            "days_ahead": day.score.get("days_ahead"), "miss": day.score["average_miss"],
            "found": day.score["share_of_possible"]})
        row["hours"] += hours
    for (group, _), row in groups.items():
        if group >= 0:
            first, stop = pf.SCORE_GROUPS[group]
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


def view(job: rules.LongJob, month) -> dict:
    """What the page shows for one job."""
    cost = rules.electricity(job.kw, job.price)
    now_cost = rules.at_once(job)
    waited = (job.finish - job.start) / timedelta(hours=1) - job.work_hours
    past = sum(job.stamp(slot) < _now() for slot in range(job.slots))
    return {
        "id": job.id, "name": job.name, "status": job.status, "risk": job.risk,
        "work_hours": job.work_hours, "power_kw": job.power_kw,
        "asked": {"days": job.slots / 48, "hourly_cost": job.hourly_cost,
                  "restart_minutes": round(job.restart_hours * 60),
                  "power_levels": list(job.levels)},
        "begin": job.begin, "finish": job.finish.isoformat(),
        "deadline": job.deadline.isoformat(), "checked": job.checked,
        "cost": cost, "cost_low": rules.electricity(job.kw, job.low),
        "cost_high": rules.electricity(job.kw, job.high), "at_once": now_cost,
        "hardware_more": job.hourly_cost * waited,
        "work_done": float(sum(job.work[:past])),
        "running_hours": float(sum(job.running)) / 2,
        "basis": _basis(job, month), "runs": _runs(job),
        "changes": job.changes[::-1], "unseen": job.unseen,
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
    return {"jobs": [view(job, month) for job in jobs], "note": note}


def unseen() -> dict:
    """The saved job whose plan changed last and has not been looked at."""
    with _LOCK, _open() as kept:
        jobs = [job for job in _read(kept) if job.unseen and job.changes]
    if not jobs:
        return {"unseen": 0}
    job = max(jobs, key=lambda job: job.changes[-1]["at"])
    return {"unseen": sum(job.unseen for job in jobs), "id": job.id, "name": job.name}


def post(path: str, given: object) -> dict:
    action = path.rsplit("/", 1)[1]
    if action in ("plan", "save"):
        job = rules.read_request(given, _now())
        month, _, note = MONTH.get()
        rules.make(job, month, _now())
        if action == "save":
            job.id = uuid.uuid4().hex[:12]
            with _LOCK, _open() as kept:
                _write(kept, job)
        return {"job": view(job, month), "note": note}
    if not isinstance(given, dict) or not isinstance(given.get("id"), str):
        raise ValueError("id must be the id of a saved job")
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
            _write(kept, job)
    return {"ok": True}


def notify(job: rules.LongJob, change: dict) -> None:
    """A notification on a Mac. The page and the menu show it everywhere."""
    if sys.platform != "darwin":
        return
    text = (f"The plan was changed to save about £{change['saved']:,.2f} more. "
            f"It finishes {job.finish:%a %d %b at %H:%M} UTC.")
    try:
        subprocess.run(["/usr/bin/osascript", "-e", "on run argv", "-e",
                        "display notification (item 1 of argv) with title (item 2 of argv)",
                        "-e", "end run", text, job.name],
                       timeout=10, capture_output=True, check=False)
    except (OSError, subprocess.SubprocessError):
        pass


def check() -> int:
    """Bring every saved job up to date. Returns how many plans changed."""
    with _LOCK, _open() as kept:
        waiting = [job.id for job in _read(kept) if job.status == "planned"]
    if not waiting:
        return 0
    month, published, _ = MONTH.get()
    changed = []
    for job_id in waiting:
        with _LOCK, _open() as kept:
            found = _read(kept, job_id)
            if not found or found[0].status != "planned":
                continue
            job = found[0]
            change = rules.update(job, month, published, _now())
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
                check()
            except Exception as error:  # the next check may work
                print(f"  long jobs: {error}", flush=True)
            time.sleep(CHECK_EVERY)
    threading.Thread(target=loop, daemon=True, name="long-jobs").start()
