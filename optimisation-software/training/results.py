"""What a run's electricity really cost, and what the same work would have cost
if it had run straight away at full power.

The energy is measured. The price of each hour is the published one the run was
given when it started. Hours it had no published price for use the stored market
price once there is one, then a forecast if the run had that. If an hour has no
price at all, no cost is given.
"""
from __future__ import annotations

import sqlite3
from bisect import bisect_right
from contextlib import closing
from datetime import datetime, timedelta, timezone

from core import store

#: A run that began within this many seconds of being started, and never stood
#: still for longer than this between its sections, did not wait.
STRAIGHT_AWAY = 60.0
#: How long the last price in a list lasts, in seconds. Prices are for half
#: hours or hours.
MOST_PERIOD = 3600.0


def _stored(market: str | None, begins: float, ends: float) -> list[tuple]:
    """Settled prices kept on this computer, or none."""
    if not market or not store.DB_PATH.exists():
        return []
    first, last = (datetime.fromtimestamp(when, timezone.utc)
                   for when in (begins, ends))
    names = (market, store.PRICE_HISTORY) if market == "GB" else (market,)
    try:
        with closing(sqlite3.connect(f"{store.DB_PATH.as_uri()}?mode=ro",
                                     uri=True)) as conn:
            for name in names:
                rows = [(row.timestamp.timestamp(), row.price) for row in
                        store.read(name, first - timedelta(hours=1), last, conn)
                        if row.price is not None]
                if rows:
                    return rows
    except sqlite3.Error:
        pass
    return []


class _Prices:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = sorted(rows)
        self.starts = [row[0] for row in self.rows]
        steps = [b - a for a, b in zip(self.starts, self.starts[1:]) if b > a]
        self.period = min([*steps, MOST_PERIOD])

    def at(self, when: float) -> float | None:
        place = bisect_right(self.starts, when) - 1
        if place < 0 or when >= self.starts[place] + self.period:
            return None
        return self.rows[place][1]


def _cost(segments: list, sources: list[tuple[str, _Prices]]
          ) -> tuple[float, set[str]] | None:
    """Price times joules, and which kinds of price were used."""
    total, used = 0.0, set()
    for begins, _, joules in segments:
        for kind, prices in sources:
            price = prices.at(begins)
            if price is not None:
                total += price * joules
                used.add(kind)
                break
        else:
            return None
    return total, used


def straight_away(run: dict, segments: list, restart_joules: float) -> list:
    """The same work with no waiting or pauses, from when it was started.
    Loading the model again after a pause would not have been needed."""
    whole = sum(row[2] for row in segments)
    kept = max(0.0, 1 - restart_joules / whole) if whole > 0 else 1.0
    found, at = [], run["created"]
    for begins, ends, joules in segments:
        found.append([at, at + ends - begins, joules * kept])
        at += ends - begins
    return found


def money(run: dict, segments: list, restart_joules: float = 0.0) -> dict | None:
    """The cost so far. `cost` is None when an hour it used has no price, and
    `cost_now` when an hour it would have used has none. `estimated` says that
    a forecast price was used."""
    if not segments or not sum(row[2] for row in segments):
        return None
    waited = segments[0][0] - run["created"] > STRAIGHT_AWAY or (
        len(run["sections"]) > 1 and any(
            after[0] - before[1] > STRAIGHT_AWAY
            for before, after in zip(segments, segments[1:])))
    now = straight_away(run, segments, restart_joules) if waited else segments
    published = [row for row in run["prices"] if not (len(row) > 2 and row[2])]
    forecast = [row for row in run["prices"] if len(row) > 2 and row[2]]
    # Runs from before the market was noted were all in Great Britain if they
    # were priced in pounds.
    market = run.get("market") or ("GB" if run["currency"] == "GBP" else None)
    sources = [("published", _Prices(published))]
    found, instead = _cost(segments, sources), _cost(now, sources)
    if found is None or instead is None:
        sources += [("stored", _Prices(_stored(
                        market, run["created"], segments[-1][1]))),
                    ("forecast", _Prices(forecast))]
        found, instead = _cost(segments, sources), _cost(now, sources)
    scale = run["pue"] / 3.6e9  # joules at the chip to MWh at the meter
    energy = sum(row[2] for row in segments) * scale
    cost, cost_now = (None if part is None else part[0] * scale
                      for part in (found, instead))
    kinds = set().union(*(part[1] for part in (found, instead) if part))
    return {
        "currency": run["currency"], "cost": cost, "cost_now": cost_now,
        "saved": None if cost is None or cost_now is None else cost_now - cost,
        "waited": waited, "average_price": None if cost is None else cost / energy,
        "estimated": "forecast" in kinds, "stored": "stored" in kinds,
    }


def totals(rows: list[dict]) -> list[dict]:
    """The sum over finished runs in each currency, and how many are left out."""
    found: dict[str, dict] = {}
    for row in rows:
        part = found.setdefault(row["currency"], {
            "currency": row["currency"], "runs": 0, "cost": 0.0, "cost_now": 0.0,
            "saved": 0.0, "waited": 0, "estimated": 0, "no_energy": 0,
            "no_price": 0})
        amount = row["money"]
        if amount is None:
            part["no_energy"] += 1
        elif amount["saved"] is None:
            part["no_price"] += 1
        else:
            part["runs"] += 1
            part["waited"] += amount["waited"]
            part["estimated"] += amount["estimated"]
            for key in ("cost", "cost_now", "saved"):
                part[key] += amount[key]
    return list(found.values())
