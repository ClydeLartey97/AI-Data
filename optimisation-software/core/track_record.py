"""How the price forecast has really done.

The figures in `gb_price_model.json` come from past days. This keeps each day's
forecast as it was made, and compares it with the prices once they are out. Only
the first forecast for each day it starts from is kept, so none is improved
afterwards.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, time, timedelta, timezone

import numpy as np

from core import price_forecast as pf
from core.outlook import Outlook

#: The planner always estimates at least this many whole days.
LONGEST = 28
GROUPS = tuple((start, min(stop, LONGEST)) for start, stop in pf.SCORE_GROUPS)
_TABLE = """CREATE TABLE IF NOT EXISTS forecast (
    first TEXT, day TEXT, based_on TEXT, price TEXT, low TEXT, high TEXT, made TEXT,
    PRIMARY KEY (first, day))"""


def cheapest_quarter(guess: np.ndarray, real: np.ndarray) -> tuple[float, ...]:
    """Average price of all hours, of the quarter that looked cheapest, and of
    the quarter that was."""
    guess, real = guess.ravel(), real.ravel()
    count = len(real) // 4
    return (real.mean(), real[np.argsort(guess, kind="stable")[:count]].mean(),
            np.sort(real)[:count].mean())


def newest(kept: sqlite3.Connection) -> date | None:
    """The day the last forecast that was kept starts from."""
    kept.execute(_TABLE)
    found = kept.execute("SELECT max(first) FROM forecast").fetchone()[0]
    return date.fromisoformat(found) if found else None


def keep(kept: sqlite3.Connection, month: Outlook, made: datetime) -> bool:
    """Keep this forecast, unless there is one from the same day already."""
    kept.execute(_TABLE)
    first = month.days[0].day
    if kept.execute("SELECT 1 FROM forecast WHERE first = ? LIMIT 1",
                    (first.isoformat(),)).fetchone():
        return False
    begins = int((datetime.combine(first, time(), timezone.utc) - month.start)
                 / timedelta(minutes=30))
    rows = []
    for day in month.days:
        part = slice(begins + day.ahead * pf.SLOTS, begins + (day.ahead + 1) * pf.SLOTS)
        if part.stop <= len(month):
            rows.append((first.isoformat(), day.day.isoformat(),
                         pf.KINDS[day.uses_demand + day.uses_wind],
                         *(json.dumps(np.round(values[part], 2).tolist())
                           for values in (month.price, month.low, month.high)),
                         made.isoformat()))
    kept.executemany("INSERT INTO forecast VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    kept.commit()
    return True


def _real(prices: dict[datetime, float], day: date) -> np.ndarray | None:
    """A day's published prices by half-hour, or None if they are not all out.
    The hour from 23:00 comes out a day later than the rest."""
    begins = datetime.combine(day, time(), timezone.utc)
    hours = [prices.get(begins + timedelta(hours=hour)) for hour in range(24)]
    return None if None in hours else np.repeat(np.array(hours, dtype=float), 2)


def score(kept: sqlite3.Connection, prices: dict[datetime, float]) -> dict:
    """The kept forecasts against `prices`, by how far ahead they looked. A
    forecast counts once every day in a group has its prices."""
    kept.execute(_TABLE)
    real: dict[date, np.ndarray | None] = {}
    groups: dict[int, list[tuple]] = {}
    held: dict[date, dict[int, tuple]] = {}
    oldest = min(prices).date().isoformat() if prices else "9999"
    for first, day, *values in kept.execute(
            "SELECT first, day, price, low, high FROM forecast WHERE first >= ?", (oldest,)):
        first, day = date.fromisoformat(first), date.fromisoformat(day)
        if day not in real:
            real[day] = _real(prices, day)
        if real[day] is not None:
            held.setdefault(first, {})[(day - first).days] = (
                real[day], *(np.array(json.loads(value)) for value in values))
    for days in held.values():
        for group, (start, stop) in enumerate(GROUPS):
            rows = [days[ahead] for ahead in range(start, stop) if ahead in days]
            if len(rows) == stop - start:
                now, guess, low, high = (np.concatenate(part) for part in zip(*rows))
                groups.setdefault(group, []).append((
                    np.abs(now - guess).mean(), ((now >= low) & (now <= high)).mean(),
                    *cheapest_quarter(guess, now)))
    found = []
    for group, rows in sorted(groups.items()):
        miss, inside, every, picked, best = np.array(rows).mean(0)
        found.append({
            "days_ahead": [GROUPS[group][0] + 1, GROUPS[group][1]],
            "forecasts": len(rows), "average_miss": round(float(miss), 1),
            "inside_range": round(float(inside), 3),
            "share_of_possible": (round(float((every - picked) / (every - best)), 3)
                                  if every - best > 0.01 else None)})
    since, count = kept.execute("SELECT min(first), count(DISTINCT first) "
                                  "FROM forecast").fetchone()
    return {"since": since, "kept": count, "groups": found}
