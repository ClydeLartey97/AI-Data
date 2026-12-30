"""Fetches what the month of GB prices needs, and builds it."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np

from adapters.gb_dayahead import published_day_ahead
from adapters.gb_outlook import OutlookError, known_demand
from core import outlook
from core import price_forecast as pf

MOST_DAYS = 30


def demand_for(first: date) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The demand forecasts used for prices from `first`: the one made two days
    before each of the last 28 days, and the latest for the days to come."""
    back = [first - timedelta(days=i) for i in range(pf.PATTERN_DAYS, 0, -1)]
    made = known_demand([day - timedelta(days=2) for day in back], ahead=2)
    nothing = np.full(pf.SLOTS, np.nan)
    recent = np.array([made.get(day - timedelta(days=2), {}).get(day, nothing)
                       for day in back])
    issues = [first - timedelta(days=lead) for lead in (2, 3, 4)]
    latest = known_demand(issues)
    for issue in issues:
        if latest.get(issue):
            coming = np.array([latest[issue].get(first + timedelta(days=i), nothing)
                               for i in range(pf.DEMAND_DAYS)])
            return recent, coming
    return recent, None


def load(now: datetime | None = None, days: int = MOST_DAYS
         ) -> tuple[outlook.Outlook, dict[datetime, float], str]:
    """The month from now, the published prices behind it, and a note if part
    of it could not be fetched."""
    now = now or datetime.now(timezone.utc)
    prices = published_day_ahead(now.date() - timedelta(days=pf.HISTORY_DAYS + 1),
                                 now.date() + timedelta(days=2))
    note = ""
    recent = coming = None
    try:
        recent, coming = demand_for(outlook.first_unpublished(prices, now.date()))
        if coming is None:
            note = "No recent demand forecast was published, so prices are estimated without one."
    except OutlookError:
        note = "The demand forecast could not be fetched, so prices are estimated without it."
    return outlook.build(prices, now, days, recent, coming), prices, note
