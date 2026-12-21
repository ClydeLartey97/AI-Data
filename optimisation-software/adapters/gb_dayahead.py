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
from datetime import date, datetime, timedelta, timezone

import requests

DATASTORE_URL = "https://api.neso.energy/api/3/action/datastore_search"
RESOURCE_ID = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
SOURCE = "N2EX GB day-ahead auction (Nord Pool), from the NESO data portal"
ATTRIBUTION = ("Contains N2EX day-ahead prices published by the National Energy "
               "System Operator under the NESO Open Data Licence.")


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
