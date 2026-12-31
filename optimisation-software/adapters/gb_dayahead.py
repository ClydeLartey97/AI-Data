"""GB day-ahead auction prices, for planning ahead.

The N2EX GB day-ahead auction (run by Nord Pool) clears each morning for
delivery the next day. NESO republishes the hourly results on its data
portal under the NESO Open Data Licence, keyless, through a CKAN datastore.
The day's results appear on the portal at about 11:30 UK time, so before
then the published prices run to the end of today and after it to the end
of tomorrow.

Rows are a `Date` and a `Delivery Period` such as "18:00 - 19:00", in £/MWh.
Every day has 24 rows, clock-change days included, so the times are on a
fixed clock. Matched against Elexon Market Index prices from the cache, the
best fit is with no offset in both summer and winter, so they are UTC.

This is the auction price, not the Elexon Market Index the dashboard shows.
The Market Index is built from short-term trades after the auction, so it is
only known once the period has passed.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

DATASTORE_URL = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCE_ID = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
SOURCE = "N2EX GB day-ahead auction (Nord Pool), from the NESO data portal"
ATTRIBUTION = ("Contains N2EX day-ahead prices published by the National Energy "
               "System Operator under the NESO Open Data Licence.")


#: Copy of published prices. They do not change, so when the portal cannot be
#: reached the copy is as good for the days it covers.
DEFAULT_COPY = (Path(__file__).resolve().parents[1]
                / "data" / "cache" / "gb-day-ahead.json")
COPY_DAYS = 130
#: Days asked for at once. The portal is slow with more.
CHUNK_DAYS = 14
RETRY_AFTER = 1.5
_LOCK = threading.Lock()


class DayAheadError(RuntimeError):
    """The day-ahead prices could not be fetched or read."""


def parse_records(records: list[dict]) -> dict[datetime, float]:
    """Hour start (UTC) to price in £/MWh. Rows that cannot be read are
    skipped rather than guessed."""
    prices: dict[datetime, float] = {}
    for row in records:
        try:
            day = date.fromisoformat(str(row["Date"])[:10])
            hour, minute = str(row["Delivery Period"]).split("-")[0].strip().split(":")
            price = row["Price"]
        except (KeyError, ValueError, AttributeError):
            continue
        if (price is None or isinstance(price, bool)
                or not isinstance(price, (int, float))):
            continue
        stamp = datetime(day.year, day.month, day.day, int(hour), int(minute),
                         tzinfo=timezone.utc)
        prices.setdefault(stamp, float(price))
    return prices


def fetch_day_ahead(start: date, end: date, *, session=None,
                    timeout: float = 20.0) -> dict[datetime, float]:
    """Published day-ahead prices for the dates `start` to `end` inclusive."""
    days = []
    day = start
    while day <= end:
        days.append(day.isoformat())
        day += timedelta(days=1)
    if not days:
        return {}
    session = session or requests.Session()
    try:
        response = session.get(DATASTORE_URL, params={
            "resource_id": RESOURCE_ID,
            "filters": json.dumps({"Date": days}),
            "limit": 25 * len(days),
        }, timeout=timeout, headers={"Accept": "application/json"})
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise DayAheadError(f"NESO day-ahead prices unavailable: {error}") from error
    if not payload.get("success"):
        raise DayAheadError("NESO day-ahead prices: the portal reported an error")
    return parse_records(payload.get("result", {}).get("records", []))


def _copy_path() -> Path:
    return Path(os.environ.get("GB_DAY_AHEAD_COPY") or DEFAULT_COPY)


def _read_copy() -> dict[datetime, float]:
    try:
        rows = json.loads(_copy_path().read_text(encoding="utf-8"))
        return {datetime.fromisoformat(stamp): float(price)
                for stamp, price in rows.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _add_to_copy(prices: dict[datetime, float]) -> None:
    with _LOCK:
        kept = {**_read_copy(), **prices}
        oldest = max(kept) - timedelta(days=COPY_DAYS)
        path = _copy_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            draft = path.with_suffix(".tmp")
            draft.write_text(json.dumps({
                stamp.isoformat(): kept[stamp] for stamp in sorted(kept)
                if stamp >= oldest}), encoding="utf-8")
            draft.replace(path)
        except OSError:
            pass  # the copy is only a help


def _missing(start: date, end: date, held: dict[datetime, float]
             ) -> list[tuple[date, date]]:
    """Runs of up to CHUNK_DAYS days with an hour that is not held yet."""
    hours: dict[date, int] = {}
    for stamp in held:
        hours[stamp.date()] = hours.get(stamp.date(), 0) + 1
    runs: list[tuple[date, date]] = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        if hours.get(day, 0) >= 24:
            continue
        if (runs and runs[-1][1] == day - timedelta(days=1)
                and (day - runs[-1][0]).days < CHUNK_DAYS):
            runs[-1] = (runs[-1][0], day)
        else:
            runs.append((day, day))
    return runs


def published_day_ahead(start: date, end: date) -> dict[datetime, float]:
    """Published prices, from the copy where it has them. Only days that are
    missing from it are asked for, twice if the first try fails.

    Raises DayAheadError if a day that has been published cannot be had."""
    failure = None
    for first, last in _missing(start, end, _read_copy()):
        for wait in (RETRY_AFTER, None):
            try:
                prices = fetch_day_ahead(first, last)
            except DayAheadError as error:
                failure = error
                if wait is not None:
                    time.sleep(wait)
                continue
            failure = None
            if prices:
                _add_to_copy(prices)
            break
        if failure:
            break
    held = {stamp: price for stamp, price in _read_copy().items()
            if start <= stamp.date() <= end}
    if failure and (not held or min(held).date() > start or any(
            first <= max(held).date() - timedelta(days=1)
            for first, _ in _missing(start, end, held))):
        raise failure
    return held
