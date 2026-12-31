"""Fetches what the month of GB prices needs, and builds it."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import numpy as np

from adapters.gb_big_wind import BigWindError, fetch_at, known_two_ahead
from adapters.gb_dayahead import DayAheadError, published_day_ahead
from adapters.gb_outlook import OutlookError, known_demand
from adapters.gb_wind import BLOCKS, WindError, fetch_latest, known_next_day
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


def wind_for(first: date) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The wind forecasts used for prices from `first`: the one made the day
    before each of the last 28 days, and the one out now."""
    back = [first - timedelta(days=i) for i in range(pf.PATTERN_DAYS, 0, -1)]
    nothing = np.full(BLOCKS, np.nan)
    now = next(iter(fetch_latest().values()), {})
    if not now:
        return None, None
    # Days that have no archived forecast yet are in the one out now.
    today = min(now)
    made = known_next_day([day - timedelta(days=1) for day in back if day <= today])
    recent = np.array([made.get(day - timedelta(days=1), {}).get(day, now.get(day, nothing))
                       for day in back])
    return recent, np.array([now.get(first + timedelta(days=i), nothing)
                             for i in range(pf.WIND_DAYS)])


def near_for(first: date, now: datetime, coming: np.ndarray) -> np.ndarray | None:
    """The second estimate for the first day, or None if too much is missing.
    `coming` is the latest demand forecast for the days from `first`."""
    back = [first - timedelta(days=i) for i in range(pf.NEAR_DAYS, 0, -1)]
    made_on = [day - timedelta(days=2) for day in back]
    ahead = fetch_at(now).get(first)
    if ahead is None or not np.isfinite(coming[0]).all():
        return None
    wind, demand = known_two_ahead(made_on), known_demand(made_on, ahead=2)
    nothing = np.full(pf.SLOTS, np.nan)

    def rows(made, last: np.ndarray) -> np.ndarray:
        return np.array([*(made.get(on, {}).get(day, nothing)
                           for on, day in zip(made_on, back)), last])

    prices = published_day_ahead(back[0] - timedelta(days=7), first - timedelta(days=1))
    late = datetime.combine(first, time(), timezone.utc) - timedelta(hours=1)
    if late not in prices:  # the last hour comes out a day later
        prices = {**prices, late: outlook.last_hour(prices, late.date())}
    return pf.near_estimate(
        outlook.whole_days(prices, first - timedelta(days=1), pf.NEAR_DAYS + 7),
        first, rows(demand, coming[0]), rows(wind, ahead))


def load(now: datetime | None = None, days: int = MOST_DAYS
         ) -> tuple[outlook.Outlook, dict[datetime, float], str]:
    """The month from now, the published prices behind it, and a note if part
    of it could not be fetched."""
    now = now or datetime.now(timezone.utc)
    prices = published_day_ahead(now.date() - timedelta(days=pf.HISTORY_DAYS + 1),
                                 now.date() + timedelta(days=2))
    note = ""
    recent = coming = windy = wind = near = None
    first = outlook.first_unpublished(prices, now.date())
    try:
        recent, coming = demand_for(first)
        if coming is None:
            note = "No recent demand forecast was published, so prices are estimated without one."
    except OutlookError:
        note = "The demand forecast could not be fetched, so prices are estimated without it."
    if coming is not None:  # wind is only used together with demand
        try:
            windy, wind = wind_for(first)
        except WindError:
            note = "The wind forecast could not be fetched, so prices are estimated without it."
        try:
            near = near_for(first, now, coming)
        except BigWindError:
            note = note or ("The forecast for the large wind farms could not be fetched, "
                            "so the first estimated day is a little less certain.")
        except (OutlookError, DayAheadError, ValueError, KeyError):
            pass  # the first day is then estimated like the others
    return (outlook.build(prices, now, days, recent, coming, recent_wind=windy,
                          coming_wind=wind, near=near), prices, note)
