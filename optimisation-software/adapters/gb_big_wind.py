"""Forecasts of how much power the large GB wind farms will make, from Elexon.

NESO makes this forecast for the wind farms on the national grid, every hour, up
to the evening two days ahead. Its own data portal does not keep past issues.
Elexon does, so what was known on any past day can be asked for.

Public and keyless. `adapters.gb_wind` has the small farms on local networks,
which reach 14 days.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone

import numpy as np

from adapters.forecast_copy import ForecastCopy, Made
from adapters.gb_sources.elexon.client import ElexonApiError, ElexonClient

SOURCE = "Elexon Insights, wind generation forecast (WINDFOR)"
ATTRIBUTION = "Contains BMRS data © Elexon Limited copyright and database right."
PATH = "forecast/generation/wind/history"
SLOTS = 48
#: The furthest whole day a forecast says anything about.
AHEAD = 2
#: Past issues are the latest from before this hour, UTC.
ISSUE_HOUR = 9
#: A forecast stops in the evening of its last day. The hours after it are taken
#: to be like the last one, if it has at least this many.
FEWEST_HOURS = 18
#: Requests at the same time. Each past day is one.
AT_ONCE = 6
COPY = ForecastCopy("gb-big-wind.json", "GB_BIG_WIND_COPY", days=130)


class BigWindError(RuntimeError):
    """The forecast could not be fetched or read."""


def parse_records(records: list[dict]) -> dict[date, np.ndarray]:
    """Target day to half-hourly output in GW."""
    hours: dict[date, dict[int, float]] = {}
    for row in records:
        try:
            at = datetime.fromisoformat(str(row["startTime"]).replace("Z", "+00:00"))
            gigawatts = float(row["generation"]) / 1000
        except (KeyError, TypeError, ValueError):
            continue
        if gigawatts >= 0:
            hours.setdefault(at.date(), {})[at.hour] = gigawatts
    found = {}
    for day, known in sorted(hours.items()):
        if 0 in known and len(known) >= FEWEST_HOURS:
            row = [known[0]]
            for hour in range(1, 24):
                row.append(known.get(hour, row[-1]))
            found[day] = np.repeat(row, SLOTS // 24)
    return found


def fetch_at(moment: datetime, client: ElexonClient | None = None
             ) -> dict[date, np.ndarray]:
    """The forecast that was the latest one at this moment."""
    client = client or ElexonClient(timeout_seconds=10, max_attempts=2)
    stamp = moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    try:
        rows = client.get(PATH, {"publishTime": stamp, "format": "json"}).get("data")
    except (ElexonApiError, ValueError) as error:
        raise BigWindError(f"Elexon wind forecast unavailable: {error}") from error
    return parse_records(rows or [])


def fetch_past(made_on: list[date]) -> Made:
    """What the morning forecast of each of these days said about the day
    `AHEAD` days later. Days without one are left out."""
    def some(days: list[date]) -> Made:
        client = ElexonClient(timeout_seconds=10, max_attempts=2)
        found = {}
        for made in days:
            about = fetch_at(datetime.combine(made, time(ISSUE_HOUR), timezone.utc),
                             client)
            target = made + timedelta(days=AHEAD)
            if target in about:
                found[made] = {target: about[target]}
        return found

    if not made_on:
        return {}
    parts = [made_on[start::AT_ONCE] for start in range(min(AT_ONCE, len(made_on)))]
    with ThreadPoolExecutor(len(parts)) as pool:
        return {made: about for part in pool.map(some, parts)
                for made, about in part.items()}


def known_two_ahead(made_on: list[date]) -> Made:
    """`fetch_past`, asking only for what the copy does not have."""
    held = COPY.read()
    missing = [made for made in made_on if made not in held]
    if missing:
        held = COPY.add(fetch_past(missing))
    return {made: held[made] for made in made_on if made in held}
