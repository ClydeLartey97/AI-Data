"""Estimates GB electricity prices for up to a month ahead.

Published prices stop at the end of today or tomorrow. After that this gives a
price for every half-hour, a range it is likely to fall in, and what it is based
on. Four things go into it:

* The usual pattern. How far each half-hour has been above or below the week's
  average over the last 28 days, weekdays and weekends apart, around a price
  level that moves from the last week's towards the last eight weeks'.
* The demand forecast. NESO publishes one for each of the next 14 days. Where it
  is higher or lower than recent days, the price is moved by as much as past
  prices moved. How much that is was learned from forecasts as they were
  published at the time, not from what demand turned out to be.
* The wind forecast. NESO publishes one for the next 13 days. Windy days are
  cheaper, and how much cheaper is learned the same way.
* Past misses. The range at each distance ahead is how far off this same method
  was on past days it had not seen.

`scripts/train_price_forecast.py` learns the figures and writes them to
`gb_price_model.json`, with how well the forecast did. Nothing here knows about
a power station failing or a sudden change in gas prices, so it misses spikes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

SLOTS = 48
MOST_DAYS = 31
#: Days of prices needed before the first forecast day.
HISTORY_DAYS = 56
PATTERN_DAYS = 28
LEVEL_DAYS = 7
#: Share of the recent level that is kept for each further day ahead.
LEVEL_KEPT = 0.95
#: Demand forecasts are made two days before the first day forecast, and reach
#: this many days from it.
DEMAND_DAYS = 13
#: Wind forecasts are used for this many days. Past a week they did not help.
WIND_DAYS = 7
#: Past days with a forecast that are needed, out of the last 28.
FEWEST_DEMAND_DAYS = 24
#: Hours of the day that are fitted together.
BLOCKS = np.arange(SLOTS) // 8
#: Days ahead that are fitted together, first and one past the last.
FIT_GROUPS = ((0, 2), (2, 5), (5, 13))
#: Days ahead that share a range and a score.
SCORE_GROUPS = ((0, 1), (1, 3), (3, 7), (7, 13), (13, 31))
#: Ends of the range. A little wider than the 80% they are for, because prices
#: move away from the days the ranges were learned on.
QUANTILES = (0.09, 0.91)
#: Prices are measured against how far they usually move, but never less than
#: this many pounds per MWh, so a very quiet month does not blow them up.
LEAST_SPREAD = 8.0
MODEL_PATH = Path(__file__).with_name("gb_price_model.json")


def weekend(day: date) -> bool:
    return day.weekday() >= 5


def usual_pattern(history: np.ndarray, first: date, days: int
                  ) -> tuple[np.ndarray, float]:
    """The pattern forecast from `first`, and how far prices usually move.
    `history` is the half-hourly prices of the days up to the one before."""
    past = history[-PATTERN_DAYS:]
    weeks = past.reshape(PATTERN_DAYS // 7, 7, SLOTS).mean((1, 2))
    away = past - np.repeat(weeks, 7)[:, None]
    off = np.array([weekend(first - timedelta(days=PATTERN_DAYS - i))
                    for i in range(PATTERN_DAYS)])
    shapes = {True: away[off].mean(0), False: away[~off].mean(0)}
    near = history[-LEVEL_DAYS:].mean()
    far = history[-HISTORY_DAYS:].mean()
    made = np.array([far + (near - far) * LEVEL_KEPT ** ahead
                     + shapes[weekend(first + timedelta(days=ahead))]
                     for ahead in range(days)])
    return made, max(LEAST_SPREAD, float(np.abs(away).mean()))


def demand_signal(recent: np.ndarray, coming: np.ndarray, first: date
                  ) -> np.ndarray | None:
    """How far the demand forecast is from what the pattern already allows for,
    in GW, for each day in `coming`. `recent` is the two-day-ahead forecast for
    each of the 28 days before `first`, with gaps as NaN."""
    known = np.isfinite(recent[:, 0])
    if known.sum() < FEWEST_DEMAND_DAYS or not known[-LEVEL_DAYS:].any():
        return None
    off = np.array([weekend(first - timedelta(days=PATTERN_DAYS - i))
                    for i in range(PATTERN_DAYS)])
    if not (known & off).any() or not (known & ~off).any():
        return None
    shapes = {kind: np.nanmean(recent[off == kind], axis=0) for kind in (True, False)}
    drift = np.nanmean(recent[-LEVEL_DAYS:]) - np.nanmean(recent)
    return np.array([row - shapes[weekend(first + timedelta(days=ahead))] - drift
                     for ahead, row in enumerate(coming)])


def wind_signal(recent: np.ndarray, coming: np.ndarray) -> np.ndarray | None:
    """How much windier each half-hour in `coming` is than the last week, in
    tenths of what the wind farms can produce. Both are averages for blocks of
    four hours. `recent` is the next-day forecast for each of the 28 days
    before, with gaps as NaN."""
    known = np.isfinite(recent).all(axis=1)
    if known.sum() < FEWEST_DEMAND_DAYS or not known[-LEVEL_DAYS:].any():
        return None
    week = recent[-LEVEL_DAYS:][known[-LEVEL_DAYS:]].mean()
    return np.repeat((coming - week) * 10, SLOTS // coming.shape[1], axis=1)


def terms(demand: np.ndarray, wind: np.ndarray | None = None) -> np.ndarray:
    """What the fit uses: each signal, each signal with its size counted twice,
    so big differences can matter more, and a constant."""
    rows = [demand, demand * np.abs(demand) / 5, np.ones_like(demand)]
    if wind is not None:
        rows += [wind, wind * np.abs(wind) / 5]
    return np.stack(rows, -1)


def moved(made: np.ndarray, spread: float, inputs: np.ndarray,
          weights: np.ndarray) -> np.ndarray:
    """The pattern forecast with other forecasts taken into account. `inputs`
    comes from `terms`, and `weights` is [group of days, block of hours, term]."""
    moved = made.copy()
    for group, (start, stop) in enumerate(FIT_GROUPS):
        stop = min(stop, len(inputs), len(made))
        for block in range(BLOCKS[-1] + 1):
            hours = BLOCKS == block
            rows = inputs[start:stop][:, hours]
            moved[start:stop, hours] += spread * (rows @ weights[group, block])
    return moved


@dataclass(frozen=True)
class Model:
    #: For the demand forecast alone, and for demand and wind together.
    weights: np.ndarray
    wind_weights: np.ndarray
    #: [pattern, with demand, or with wind too; score group, block, quantile],
    #: in spreads.
    ranges: np.ndarray
    #: One row for each score group; see `scripts/train_price_forecast.py`.
    scores: tuple[dict, ...]
    trained: dict


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH) -> Model:
    kept = json.loads(Path(path).read_text())
    return Model(np.array(kept["weights"]), np.array(kept["wind_weights"]),
                 np.array(kept["ranges"]),
                 tuple(kept["scores"]), kept["trained"])


#: The names of the scores, by what a day's price is based on.
KINDS = ("pattern", "with_demand", "with_wind")


def score_group(ahead: int) -> int:
    return next(number for number, (start, stop) in enumerate(SCORE_GROUPS)
                if start <= ahead < stop)


@dataclass(frozen=True)
class DayBasis:
    """What one forecast day rests on."""

    day: date
    ahead: int
    uses_demand: bool
    score: dict
    uses_wind: bool = False

    @property
    def confidence(self) -> str:
        return self.score["confidence"]

    @property
    def basis(self) -> str:
        if self.uses_wind:
            return ("The usual pattern of the last 28 days, moved by the national "
                    "demand and wind forecasts for that day")
        if self.uses_demand:
            return ("The usual pattern of the last 28 days, moved by the national "
                    "demand forecast for that day")
        return "Only the usual pattern of the last 28 days"


@dataclass(frozen=True)
class Forecast:
    first: date
    #: All [day, half-hour], in pounds per MWh.
    price: np.ndarray
    low: np.ndarray
    high: np.ndarray
    days: tuple[DayBasis, ...]

    def stamps(self) -> list[datetime]:
        start = datetime.combine(self.first, time(), timezone.utc)
        return [start + timedelta(minutes=30 * i) for i in range(self.price.size)]


def _whole_days(rows: np.ndarray | None, most: int) -> int:
    """How many days from the first have no gaps."""
    if rows is None or not len(rows):
        return 0
    whole = np.isfinite(rows[:most]).all(axis=1)
    return len(whole) if whole.all() else int(np.argmin(whole))


def forecast(history: np.ndarray, first: date, days: int,
             recent_demand: np.ndarray | None = None,
             coming_demand: np.ndarray | None = None,
             model: Model | None = None, *,
             recent_wind: np.ndarray | None = None,
             coming_wind: np.ndarray | None = None) -> Forecast:
    """Prices for `days` days from `first`, from what is known the day before."""
    if history.ndim != 2 or history.shape[1] != SLOTS or len(history) < HISTORY_DAYS:
        raise ValueError(f"needs {HISTORY_DAYS} whole days of prices")
    if not np.isfinite(history[-HISTORY_DAYS:]).all():
        raise ValueError("the price history has gaps")
    if not 1 <= days <= MOST_DAYS:
        raise ValueError(f"days must be 1 to {MOST_DAYS}")
    model = model or load_model()
    price, spread = usual_pattern(history, first, days)
    covered = windy = 0
    demand = wind = None
    if recent_demand is not None:
        covered = _whole_days(coming_demand, min(days, DEMAND_DAYS))
        if covered:
            demand = demand_signal(recent_demand, coming_demand[:covered], first)
    if demand is None:
        covered = 0
    else:
        usual = price
        price = moved(usual, spread, terms(demand), model.weights)
        if recent_wind is not None:
            windy = _whole_days(coming_wind, min(covered, WIND_DAYS))
            if windy:
                wind = wind_signal(recent_wind, coming_wind[:windy])
        if wind is None:
            windy = 0
        else:
            price[:windy] = moved(usual, spread, terms(demand[:windy], wind),
                                  model.wind_weights)[:windy]
    bands = np.empty((len(QUANTILES), days, SLOTS))
    basis = []
    for ahead in range(days):
        group = score_group(ahead)
        used = (ahead < covered) + (ahead < windy)
        bands[:, ahead] = price[ahead] + spread * model.ranges[used, group][BLOCKS].T
        basis.append(DayBasis(first + timedelta(days=ahead), ahead, used > 0,
                              model.scores[group][KINDS[used]], used > 1))
    return Forecast(first, price, bands[0], bands[1], tuple(basis))
