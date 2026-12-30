"""What the controller shares with the Control page: its status, power limits
set by people or the grid, and a log of every action."""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

DEFAULT_PATH = (Path(__file__).resolve().parents[1]
                / "data" / "cache" / "control.sqlite")
#: An action still in one of these can change; the others are final.
OPEN = ("waiting", "approved")

_SCHEMA = """
create table if not exists status (id integer primary key check (id = 1),
    updated text not null, body text not null);
create table if not exists limits (id integer primary key autoincrement,
    starts text not null, ends text not null, limit_kw real not null,
    reason text not null, created text not null, cancelled integer not null
    default 0);
create table if not exists actions (id integer primary key autoincrement,
    at text not null, job_id text not null, kind text not null, cap real,
    reason text not null, status text not null, error text not null default '');
create table if not exists samples (at text primary key, power_kw real not null,
    limit_kw real, price real, running integer not null,
    waiting integer not null);
create table if not exists progress (job_id text primary key,
    plan_id text not null, at text not null, hours_left real not null);
create index if not exists actions_job on actions (job_id);
create index if not exists actions_open on actions (status);
"""


def _text(stamp: datetime) -> str:
    if stamp.tzinfo is None:
        raise ValueError("times must include a time zone")
    return stamp.astimezone(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str = DEFAULT_PATH) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.executescript(_SCHEMA)

    def close(self) -> None:
        self.db.close()

    def _write(self, sql: str, values: tuple = ()) -> int:
        with self.lock, self.db:
            cursor = self.db.execute(sql, values)
            return cursor.lastrowid if sql.startswith("insert") else cursor.rowcount

    def _read(self, sql: str, values: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(row) for row in self.db.execute(sql, values)]

    # Status -----------------------------------------------------------
    def save_status(self, body: dict, now: datetime) -> None:
        self._write("insert or replace into status values (1, ?, ?)",
                    (_text(now), json.dumps(body, allow_nan=False)))

    def status(self) -> dict | None:
        rows = self._read("select * from status")
        return ({"updated": rows[0]["updated"], **json.loads(rows[0]["body"])}
                if rows else None)

    def add_sample(self, now: datetime, power_kw: float, limit_kw: float | None,
                   price: float | None, running: int, waiting: int) -> None:
        self._write("insert or replace into samples values (?, ?, ?, ?, ?, ?)",
                    (_text(now), power_kw, limit_kw, price, running, waiting))
        self._write("delete from samples where at < ?",
                    (_text(now - timedelta(days=7)),))

    # Work left in jobs that follow a plan ------------------------------
    def progress(self, job_id: str) -> tuple[datetime, float] | None:
        rows = self._read("select * from progress where job_id = ?", (job_id,))
        return ((datetime.fromisoformat(rows[0]["at"]), rows[0]["hours_left"])
                if rows else None)

    def save_progress(self, job_id: str, plan_id: str, now: datetime,
                      hours_left: float) -> None:
        self._write("insert or replace into progress values (?, ?, ?, ?)",
                    (job_id, plan_id, _text(now), hours_left))

    def plans_followed(self, since: datetime) -> dict[str, float]:
        """Work left in each saved plan a job was following after `since`."""
        rows = self._read("select * from progress where at >= ? order by at",
                          (_text(since),))
        return {row["plan_id"]: row["hours_left"] for row in rows}

    def samples(self, since: datetime) -> list[dict]:
        return self._read("select * from samples where at >= ? order by at",
                          (_text(since),))

    # Power limits -----------------------------------------------------
    def add_limit(self, limit_kw: float, starts: datetime, hours: float,
                  reason: str, now: datetime) -> int:
        for name, value in (("limit_kw", limit_kw), ("hours", hours)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be a number of at least 0")
        if not 0 < hours <= 168:
            raise ValueError("hours must be more than 0 and at most 168")
        return self._write(
            "insert into limits (starts, ends, limit_kw, reason, created) "
            "values (?, ?, ?, ?, ?)",
            (_text(starts), _text(starts + timedelta(hours=hours)),
             float(limit_kw), str(reason)[:200], _text(now)))

    def cancel_limit(self, limit_id: int) -> bool:
        return bool(self._write(
            "update limits set cancelled = 1 where id = ? and cancelled = 0",
            (limit_id,)))

    def limits(self, now: datetime) -> list[dict]:
        """Limits in force now or still to come."""
        rows = self._read("select * from limits where cancelled = 0 and "
                          "ends > ? order by starts", (_text(now),))
        return [{**row, "active": row["starts"] <= _text(now)} for row in rows]

    # Actions ----------------------------------------------------------
    def add_action(self, now: datetime, job_id: str, kind: str,
                   cap: float | None, reason: str, status: str,
                   error: str = "") -> int:
        return self._write(
            "insert into actions (at, job_id, kind, cap, reason, status, error)"
            " values (?, ?, ?, ?, ?, ?, ?)",
            (_text(now), job_id, kind, cap, reason, status, error[:300]))

    def set_action(self, action_id: int, status: str, error: str = "") -> None:
        self._write("update actions set status = ?, error = ? where id = ?",
                    (status, error[:300], action_id))

    def open_actions(self) -> list[dict]:
        return self._read("select * from actions where status in (?, ?) "
                          "order by id", OPEN)

    def answer(self, ids: list[int], approve: bool) -> int:
        """Approve or refuse actions that are waiting. Returns how many."""
        return sum(self._write(
            "update actions set status = ? where id = ? and status = 'waiting'",
            ("approved" if approve else "refused", action_id))
            for action_id in ids)

    def last_actions(self) -> dict[str, dict]:
        """The latest action recorded for each job."""
        rows = self._read("select * from actions where id in "
                          "(select max(id) from actions group by job_id)")
        return {row["job_id"]: row for row in rows}

    def log(self, count: int = 100) -> list[dict]:
        return self._read("select * from actions where status not in (?, ?) "
                          "order by id desc limit ?", (*OPEN, count))
