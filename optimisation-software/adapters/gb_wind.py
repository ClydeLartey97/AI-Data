"""Forecasts of how hard the wind will blow on GB wind farms, from the National
Energy System Operator (NESO).

NESO forecasts the output of the small wind farms on local networks for up to
14 days, every hour, and keeps every forecast since 2019. The large farms have
their own forecast, but its past issues are not kept, so nothing could be
learned from them. The small farms are spread over the country, so the share of
their capacity in use says how windy it is for all of them.

Same data portal and licence as the day-ahead prices, keyless.
"""
from __future__ import annotations

import json
import re
from datetime import date, timedelta

import numpy as np
import requests

from adapters.forecast_copy import ForecastCopy, Made
from adapters.gb_dayahead import DATASTORE_URL

NOW_ID = "db6c038f-98af-4570-ab60-24d71ebd0ae5"
PACKAGE_URL = "https://api.neso.energy/api/3/action/package_show"
PACKAGE = "embedded-wind-and-solar-forecasts"
SOURCE = "NESO embedded wind forecast, up to 14 days ahead"
ATTRIBUTION = ("Contains wind forecasts published by the National Energy "
               "System Operator under the NESO Open Data Licence.")
#: A day is kept as six four-hour averages.
BLOCKS = 6
#: Past issues have to be from before this hour, so a replay does not see more
#: than was known when a day started.
LATEST_HOUR = 9
COPY = ForecastCopy("gb-wind.json", "GB_WIND_COPY")


class WindError(RuntimeError):
    """The wind forecast could not be fetched or read."""


def parse_records(records: list[dict]) -> Made:
    """Day made to target day to the share of capacity in use, in six blocks.
    Only the first issue of each day is used, and only whole days."""
    points: dict[str, dict[tuple[date, int], float]] = {}
    for row in records:
        try:
            stamp = str(row["Forecast_Datetime"])
            day = date.fromisoformat(str(row["DATE_GMT"])[:10])
            hour, minute = (int(part) for part in str(row["TIME_GMT"]).split(":")[:2])
            share = (float(row["EMBEDDED_WIND_FORECAST"])
                     / float(row["EMBEDDED_WIND_CAPACITY"]))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        slot = 2 * hour + minute // 30 - 1  # times are the end of the half-hour
        if slot < 0:
            day, slot = day - timedelta(days=1), 47
        if 0 <= share <= 1.5:
            points.setdefault(stamp, {})[day, slot] = share
    found: Made = {}
    for stamp in sorted(points):
        made = date.fromisoformat(stamp[:10])
        if made in found:
            continue
        days: dict[date, list[float]] = {}
        for (day, _), share in sorted(points[stamp].items()):
            days.setdefault(day, []).append(share)
        found[made] = {day: np.array(row).reshape(BLOCKS, -1).mean(1)
                       for day, row in days.items() if len(row) == 48}
    return found


class _Portal:
    def __init__(self, session=None, timeout: float = 30.0) -> None:
        self.session, self.timeout = session or requests.Session(), timeout

    def ask(self, url: str, **params) -> dict:
        try:
            reply = self.session.get(url, params=params, timeout=self.timeout,
                                     headers={"Accept": "application/json"})
            reply.raise_for_status()
            body = reply.json()
        except (requests.RequestException, ValueError) as error:
            raise WindError(f"NESO wind forecasts unavailable: {error}") from error
        if not body.get("success"):
            raise WindError("the NESO portal reported an error")
        return body.get("result", {})

    def rows(self, resource: str, filters: dict | None = None,
             fields: str | None = None) -> list[dict]:
        more = {"fields": fields} if fields else {}
        return self.ask(DATASTORE_URL, resource_id=resource, limit=32000,
                        filters=json.dumps(filters or {}), **more).get("records", [])

    def archives(self) -> dict[int, str]:
        """The archive for each year. A new one starts every January."""
        found = {}
        for part in self.ask(PACKAGE_URL, id=PACKAGE).get("resources", []):
            year = re.search(r"Archive (\d{4})$", str(part.get("name", "")).strip())
            if year:
                found[int(year[1])] = part["id"]
        return found


def fetch_latest(session=None, timeout: float = 30.0) -> Made:
    """The forecast out now, for every whole day it covers. It does not say when
    it was made, so that is taken to be the first day in it."""
    rows = _Portal(session, timeout).rows(NOW_ID)
    made = min((str(row.get("DATE_GMT")) for row in rows), default="")
    return parse_records([{**row, "Forecast_Datetime": made} for row in rows])


def fetch_past(made_on: list[date], ahead: int | None = 1, session=None,
               timeout: float = 30.0) -> Made:
    """What the first forecast of each of these past days said about the day
    `ahead` days later, or about every whole day it covers if that is None."""
    portal, found = _Portal(session, timeout), {}
    archives = portal.archives()
    for year in sorted({day.year for day in made_on}):
        days = sorted(day for day in made_on if day.year == year)
        if year not in archives:
            continue
        # Each forecast covers its next 13 days, so asking which forecasts cover
        # one midday lists the issues of the 13 days up to it.
        middays, at = [], days[0] + timedelta(days=12)
        while at < days[-1]:
            middays.append(at)
            at += timedelta(days=13)
        middays.append(days[-1])
        listed = portal.rows(archives[year], {
            "DATE_GMT": [f"{day}T00:00:00" for day in middays],
            "TIME_GMT": _midday(year)}, "_id,Forecast_Datetime")
        first: dict[str, str] = {}
        for stamp in sorted(str(row["Forecast_Datetime"]) for row in listed):
            if int(stamp[11:13]) < LATEST_HOUR:
                first.setdefault(stamp[:10], stamp)
        issues = [first[str(day)] for day in days if str(day) in first]
        if not issues:
            continue
        only = {"Forecast_Datetime": issues}
        if ahead is not None:  # midnight belongs to the day after
            only["DATE_GMT"] = [f"{day}T00:00:00" for day in sorted({
                date.fromisoformat(issue[:10]) + timedelta(days=more)
                for issue in issues for more in (ahead, ahead + 1)})]
        for made, about in parse_records(portal.rows(archives[year], only)).items():
            about = {day: row for day, row in about.items()
                     if ahead in (None, (day - made).days)}
            if about:
                found[made] = about
    return found


def _midday(year: int) -> list[str] | str:
    """Archives up to 2025 keep times in a column that takes one form only."""
    return ["12:00", "12:00:00"] if year >= 2026 else "12:00:00"


def known_next_day(made_on: list[date]) -> Made:
    """What each of these days said about the next one, asking only for the days
    the copy does not have. If the portal cannot be reached, what the copy has is returned."""
    held = COPY.read()

    def has(made: date) -> bool:
        return made + timedelta(days=1) in held.get(made, {})

    missing = [made for made in made_on if not has(made)]
    if missing:
        try:
            held = COPY.add(fetch_past(missing))
        except WindError:
            if not any(has(made) for made in made_on):
                raise
    return {made: held[made] for made in made_on if has(made)}
