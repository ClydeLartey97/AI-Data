"""One month of GB prices for planning: published first, then estimated.

Published day-ahead prices cover 19 to 43 hours. After them come the estimates
from `core.price_forecast`. Every half-hour says which of the two it is, and
estimates carry a range and what they are based on.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

import numpy as np

from core import price_forecast as pf

#: How much an estimated price is raised before planning, as a share of how far
#: prices usually move. A published price is never raised, so a higher setting
#: does more of the work while the price is known. Measured on past jobs in
#: `scripts/replay_long_jobs.py`.
RISKS = {"safe": 0.6, "balanced": 0.15, "saving": 0.0}
DEFAULT_RISK = "balanced"


@dataclass(frozen=True)
class Outlook:
    start: datetime
    price: np.ndarray
    low: np.ndarray
    high: np.ndarray
    #: True where the price is an estimate.
    estimated: np.ndarray
    #: How far prices usually move, in pounds per MWh.
    spread: float
    #: What each estimated day is based on.
    days: tuple[pf.DayBasis, ...]

    def __len__(self) -> int:
        return len(self.price)

    def stamp(self, slot: int) -> datetime:
        return self.start + timedelta(minutes=30 * int(slot))

    def basis(self, slot: int) -> pf.DayBasis | None:
        if not self.estimated[slot]:
            return None
        return self.days[max(0, (self.stamp(slot).date() - self.days[0].day).days)]

    def for_planning(self, risk: str = DEFAULT_RISK) -> np.ndarray:
        """Prices to plan with. Estimates are raised by the risk setting, more
        the further ahead they are."""
        if risk not in RISKS:
            raise ValueError(f"risk must be one of {', '.join(RISKS)}")
        raised = self.price.copy()
        slots = np.flatnonzero(self.estimated)
        if len(slots):
            first = self.days[0].day
            ahead = np.array([max(0, (self.stamp(slot).date() - first).days)
                              for slot in slots])
            raised[slots] += (RISKS[risk] * self.spread
                              * np.minimum(1.0, 0.6 + 0.05 * ahead))
        return raised


def whole_days(prices: dict[datetime, float], last: date, count: int) -> np.ndarray:
    """`count` days of half-hours ending with `last`, from hourly prices. Up to
    three missing hours in a row are filled in a line."""
    first = datetime.combine(last - timedelta(days=count - 1), time(), timezone.utc)
    hourly = np.array([prices.get(first + timedelta(hours=i), np.nan)
                       for i in range(count * 24)])
    gaps = np.isnan(hourly)
    if gaps.any():
        run = longest = 0
        for missing in gaps:
            run = run + 1 if missing else 0
            longest = max(longest, run)
        if longest > 3:
            raise ValueError("the price history has gaps")
        hourly[gaps] = np.interp(np.flatnonzero(gaps), np.flatnonzero(~gaps),
                                 hourly[~gaps])
    return np.repeat(hourly, 2).reshape(count, pf.SLOTS)


def first_unpublished(prices: dict[datetime, float], today: date) -> date:
    """The first day from today whose prices are not out. The newest day is
    published without its last hour, and still counts."""
    day = today
    while all(datetime.combine(day, time(hour), timezone.utc) in prices
              for hour in range(23)):
        day += timedelta(days=1)
    return day


def last_hour(prices: dict[datetime, float], day: date) -> float:
    """An estimate for the hour from 23:00: the one before it, moved by how much
    the price usually changes between the two."""
    at = datetime.combine(day, time(22), timezone.utc)
    hour = timedelta(hours=1)
    moves = [prices[then + hour] - prices[then]
             for then in (at - timedelta(days=back) for back in range(1, 29))
             if then in prices and then + hour in prices]
    return prices[at] + (float(np.median(moves)) if moves else 0.0)


def build(prices: dict[datetime, float], now: datetime, days: int = 30,
          recent_demand: np.ndarray | None = None,
          coming_demand: np.ndarray | None = None,
          model: pf.Model | None = None, *,
          recent_wind: np.ndarray | None = None,
          coming_wind: np.ndarray | None = None,
          near: np.ndarray | None = None) -> Outlook:
    """Prices from the half-hour `now` is in, for `days` days."""
    now = now.astimezone(timezone.utc)
    start = now.replace(minute=30 if now.minute >= 30 else 0, second=0, microsecond=0)
    slots = days * pf.SLOTS
    first = first_unpublished(prices, start.date())
    if first == start.date():
        raise ValueError("today's prices have not been published")
    midnight = datetime.combine(first, time(), timezone.utc)
    late = midnight - timedelta(hours=1)
    guessed = late not in prices
    if guessed:
        prices = {**prices, late: last_hour(prices, late.date())}
    history = whole_days(prices, first - timedelta(days=1), pf.HISTORY_DAYS)
    known = min(slots, int((midnight - start) / timedelta(minutes=30)))
    published = history.ravel()[-int((midnight - start) / timedelta(minutes=30)):][:known]
    needed = slots - known
    if needed < 1:
        raise ValueError("the days asked for are already published")
    made = pf.forecast(history, first, -(-needed // pf.SLOTS), recent_demand,
                       coming_demand, model, recent_wind=recent_wind,
                       coming_wind=coming_wind, near=near)

    def join(rows: np.ndarray) -> np.ndarray:
        return np.concatenate([published, rows.ravel()[:needed]])

    price, low, high = join(made.price), join(made.low), join(made.high)
    estimated = np.arange(slots) >= known
    if guessed:
        # The last published day's missing hour gets the first day's range.
        hour = slice(max(0, known - 2), known)
        estimated[hour] = True
        low[hour] += (made.low - made.price)[0, -1]
        high[hour] += (made.high - made.price)[0, -1]
    return Outlook(start, price, low, high, estimated,
                   pf.usual_pattern(history, first, 1)[1], made.days)
