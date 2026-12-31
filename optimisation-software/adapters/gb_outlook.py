"""GB demand forecasts from the National Energy System Operator (NESO).

NESO publishes a demand forecast for each of the days 2 to 14 days ahead,
several times a day, and keeps every one since September 2020. They are on its
data portal under the NESO Open Data Licence, keyless, through the same CKAN
datastore as the day-ahead prices.

A day is given as about eleven points: its peaks, troughs and the times between.
They are joined with straight lines to give half-hours. Times are UK time in the
source. They are used as they come, because the forecast compares each day with
recent days on the same clock.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import requests

from adapters.forecast_copy import ForecastCopy
from adapters.gb_dayahead import DATASTORE_URL

HISTORY_ID = "4dd712a2-ee2c-455d-a9c0-9d3564c80fa0"
SOURCE = "NESO 2 to 14 days ahead national demand forecast"
ATTRIBUTION = ("Contains demand forecasts published by the National Energy "
               "System Operator under the NESO Open Data Licence.")
SLOTS = 48
FIRST_AHEAD, LAST_AHEAD = 2, 14
#: Fewer points than this do not describe a day.
FEWEST_POINTS = 6
#: Rows for one day made: 13 days ahead, 11 points, up to a few issues.
ROWS_A_DAY = 700
COPY = ForecastCopy("gb-demand.json", "GB_DEMAND_COPY", days=130)


class OutlookError(RuntimeError):
    """The demand forecast could not be fetched or read."""


def parse_records(records: list[dict]) -> dict[date, dict[date, np.ndarray]]:
    """Day made to target day to half-hourly demand in GW. Where a day has
    several issues, the first is used, so a replay never sees a later one."""
    points: dict[tuple[date, date], dict[str, dict[float, float]]] = {}
    for row in records:
        try:
            stamp = str(row["FORECAST_TIMESTAMP"])
            made = date.fromisoformat(stamp[:10])
            target = date.fromisoformat(str(row["TARGETDATE"])[:10])
            at, megawatts = int(row["CP_ST_TIME"]), float(row["FORECASTDEMAND"])
        except (KeyError, TypeError, ValueError):
            continue
        if (megawatts <= 0 or not 0 <= at <= 2400
                or not FIRST_AHEAD <= (target - made).days <= LAST_AHEAD):
            continue
        points.setdefault((made, target), {}).setdefault(stamp, {})[
            at // 100 + at % 100 / 60] = megawatts / 1000
    ends = np.arange(1, SLOTS + 1) / 2
    found: dict[date, dict[date, np.ndarray]] = {}
    for (made, target), issues in sorted(points.items()):
        day = issues[min(issues)]
        if len(day) >= FEWEST_POINTS:
            hours = sorted(day)
            found.setdefault(made, {})[target] = np.interp(
                ends, hours, [day[hour] for hour in hours])
    return found


def fetch_demand(made_on: list[date], *, ahead: int | None = None,
                 session=None, timeout: float = 30.0
                 ) -> dict[date, dict[date, np.ndarray]]:
    """Forecasts made on the given days, or only those `ahead` days ahead."""
    if not made_on:
        return {}
    session = session or requests.Session()
    #: The portal filters on exact values, so forecasts are asked for by the
    #: day they are about, which has no time of day in it.
    aheads = [ahead] if ahead else list(range(FIRST_AHEAD, LAST_AHEAD + 1))
    targets = sorted({day + timedelta(days=lead) for day in made_on for lead in aheads})
    records: list[dict] = []
    try:
        for start in range(0, len(targets), 14):
            some = targets[start:start + 14]
            reply = session.get(DATASTORE_URL, params={
                "resource_id": HISTORY_ID,
                "filters": json.dumps({
                    "TARGETDATE": [day.isoformat() for day in some],
                    "DAYSAHEAD": aheads}),
                "limit": 32000,
            }, timeout=timeout, headers={"Accept": "application/json"})
            reply.raise_for_status()
            body = reply.json()
            if not body.get("success"):
                raise OutlookError("the NESO portal reported an error")
            records += body.get("result", {}).get("records", [])
    except (requests.RequestException, ValueError) as error:
        raise OutlookError(f"NESO demand forecasts unavailable: {error}") from error
    wanted = set(made_on)
    return {made: days for made, days in parse_records(records).items()
            if made in wanted}


def known_demand(made_on: list[date], *, ahead: int | None = None
                 ) -> dict[date, dict[date, np.ndarray]]:
    """`fetch_demand`, asking only for what the copy does not have. If the
    portal cannot be reached, what the copy has is returned, and OutlookError
    is raised only when that is nothing."""
    held = COPY.read()

    def has(made: date) -> bool:
        days = held.get(made, {})
        return (made + timedelta(days=ahead) in days if ahead
                else len(days) > (LAST_AHEAD - FIRST_AHEAD) // 2)

    missing = [made for made in made_on if not has(made)]
    if missing:
        try:
            found = fetch_demand(missing, ahead=ahead)
        except OutlookError:
            if not any(has(made) for made in made_on):
                raise
        else:
            held = COPY.add(found)
    return {made: held[made] for made in made_on if has(made)}
