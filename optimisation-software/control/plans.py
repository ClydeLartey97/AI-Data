"""Plans saved on the Long jobs page, read by the controller.

A cluster job names its plan with a hint, `plan=<id>`. The app keeps the plan up
to date as prices come out, and the controller reads it again on every pass, so
a changed plan is followed from the next pass on.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.dispatch import Stretch
from core.long_jobs import SLOT, LongJob

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "long-jobs.sqlite"
_PLAN_ID = re.compile(r"[0-9a-f]{12}")


@dataclass(frozen=True)
class Plan:
    stretches: tuple[Stretch, ...]
    deadline: datetime
    work_hours: float
    restart_hours: float


def stretches(job: LongJob) -> tuple[Stretch, ...]:
    """When the job runs, joined up where the power stays the same."""
    found: list[Stretch] = []
    for slot, (running, level) in enumerate(zip(job.running, job.level)):
        if running <= 0:
            continue
        start = job.stamp(slot)
        if found and found[-1][1] == start and found[-1][2] == level:
            found[-1] = (found[-1][0], start + SLOT, level)
        else:
            found.append((start, start + SLOT, level))
    return tuple(found)


class SavedPlans:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or os.environ.get("LONG_JOBS_STORE") or DEFAULT_PATH)

    def __call__(self, plan_id: str) -> Plan:
        """Raises ValueError, saying why, if there is no plan to follow."""
        if not _PLAN_ID.fullmatch(plan_id):
            raise ValueError(f"{plan_id!r} is not the id of a saved plan")
        try:
            # Read only: the app is the one that changes plans.
            kept = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro",
                                   uri=True, timeout=10)
            try:
                row = kept.execute("SELECT body FROM job WHERE id = ?",
                                   (plan_id,)).fetchone()
            finally:
                kept.close()
        except sqlite3.Error as exc:
            raise ValueError(f"saved plans could not be read: {exc}") from exc
        if row is None:
            raise ValueError(f"plan {plan_id} was not found")
        try:
            job = LongJob(**json.loads(row[0]))
        except TypeError as exc:  # saved by a different version of the app
            raise ValueError(f"plan {plan_id} could not be read: {exc}") from exc
        if job.status == "stopped":
            raise ValueError(f"plan {plan_id} was stopped on the Long jobs page")
        return Plan(stretches(job), job.deadline, job.work_hours,
                    job.restart_hours)
