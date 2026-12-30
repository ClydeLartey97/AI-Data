"""Learns the GB price forecast from past days and measures how good it is.

    python scripts/train_price_forecast.py            # measure, and print
    python scripts/train_price_forecast.py --write    # and update the model

The prices are the N2EX day-ahead auction results the app plans with, which NESO
holds from September 2021. The demand forecasts NESO published start a year
earlier. Both are fetched once and kept in `data/cache/forecast_history.sqlite`.

Every past day is forecast with only what was known two days before it. The
demand weights used on a day come from earlier days only, and are learned again
every 60 days.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from adapters import gb_dayahead, gb_outlook  # noqa: E402
from core import price_forecast as pf  # noqa: E402
from core import store  # noqa: E402

HISTORY_DB = store.DB_PATH.with_name("forecast_history.sqlite")
FIRST_PRICE = date(2021, 9, 20)
FIRST_DEMAND = date(2020, 9, 22)
#: Days of examples the weights are learned from, and how often.
TRAIN_DAYS, REFIT_DAYS = 900, 60
#: Pulls the weights towards 0, so a few odd days cannot set them.
HOLD = np.diag([50.0, 50.0, 2000.0])
#: Misses this many spreads or more are counted as this many.
MOST_MISS = 5.0
#: Days before this only train the weights.
FIRST_SCORED = date(2022, 7, 1)
#: The ranges come from this many of the latest scored days.
RANGE_DAYS = 365


def load_prices(path: Path = HISTORY_DB) -> tuple[date, np.ndarray]:
    """First day, and prices by day and half-hour. Gaps are filled in a line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = sqlite3.connect(path)
    kept.execute("CREATE TABLE IF NOT EXISTS price (hour TEXT PRIMARY KEY, price REAL)")
    last = kept.execute("SELECT MAX(hour) FROM price").fetchone()[0]
    day = date.fromisoformat(last[:10]) if last else FIRST_PRICE
    today = datetime.now(timezone.utc).date()
    while day < today:
        end = min(day + timedelta(days=99), today - timedelta(days=1))
        kept.executemany("INSERT OR REPLACE INTO price VALUES (?, ?)", [
            (stamp.isoformat(), price)
            for stamp, price in gb_dayahead.fetch_day_ahead(day, end).items()])
        kept.commit()
        day = end + timedelta(days=1)
    rows = {datetime.fromisoformat(hour): price
            for hour, price in kept.execute("SELECT hour, price FROM price")}
    kept.close()
    first, final = min(rows).date(), max(rows).date()
    start = datetime(first.year, first.month, first.day, tzinfo=timezone.utc)
    hours = np.array([rows.get(start + timedelta(hours=i), np.nan)
                      for i in range(((final - first).days + 1) * 24)])
    gaps = np.isnan(hours)
    if gaps.any():
        print(f"  {gaps.sum()} of {len(hours)} hours had no price and were filled in")
    hours[gaps] = np.interp(np.flatnonzero(gaps), np.flatnonzero(~gaps), hours[~gaps])
    return first, np.repeat(hours, 2).reshape(-1, pf.SLOTS)


def load_demand(first: date, days: int, path: Path = HISTORY_DB) -> np.ndarray:
    """[day made, days ahead, half-hour] in GW, NaN where there is none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = sqlite3.connect(path)
    kept.execute("CREATE TABLE IF NOT EXISTS demand (made TEXT, ahead INTEGER, "
                 "gw TEXT, PRIMARY KEY (made, ahead))")
    have = {row[0] for row in kept.execute("SELECT DISTINCT made FROM demand")}
    last = first + timedelta(days=days - 1)
    wanted = [FIRST_DEMAND + timedelta(days=i)
              for i in range((last - FIRST_DEMAND).days + 1)]
    wanted = [day for day in wanted if day.isoformat() not in have]
    for start in range(0, len(wanted), 28):
        for made, targets in gb_outlook.fetch_demand(wanted[start:start + 28]).items():
            kept.executemany("INSERT OR REPLACE INTO demand VALUES (?, ?, ?)", [
                (made.isoformat(), (target - made).days,
                 json.dumps([round(float(value), 3) for value in row]))
                for target, row in targets.items()])
        kept.commit()
        if start % 280 == 0:
            print(f"  demand forecasts up to {wanted[min(start + 27, len(wanted) - 1)]}",
                  flush=True)
    found = np.full((days, gb_outlook.LAST_AHEAD + 1, pf.SLOTS), np.nan)
    for made, ahead, text in kept.execute("SELECT made, ahead, gw FROM demand"):
        index = (date.fromisoformat(made) - first).days
        if 0 <= index < days:
            found[index, ahead] = json.loads(text)
    kept.close()
    return found


def inputs_for(day: int, first: date, demand: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """The demand figures used to forecast from this day: the two-day-ahead
    forecast for each of the 28 days before, and the latest for the days after."""
    recent = np.array([demand[day - back - 2, 2]
                       for back in range(pf.PATTERN_DAYS, 0, -1)])
    return recent, demand[day - 2, 2:2 + pf.DEMAND_DAYS]


def fit(samples: dict[int, tuple], up_to: int) -> np.ndarray:
    """Weights from the days whose prices were all known by `up_to`."""
    days = [day for day in samples
            if up_to - TRAIN_DAYS < day and day + pf.DEMAND_DAYS <= up_to]
    weights = np.zeros((len(pf.FIT_GROUPS), pf.BLOCKS[-1] + 1, 3))
    for group, (start, stop) in enumerate(pf.FIT_GROUPS):
        for block in range(weights.shape[1]):
            hours = pf.BLOCKS == block
            x = np.concatenate([samples[day][0][start:stop][:, hours].reshape(-1, 3)
                                for day in days])
            y = np.concatenate([samples[day][1][start:stop][:, hours].ravel()
                                for day in days])
            weights[group, block] = np.linalg.solve(x.T @ x + HOLD, x.T @ y)
    return weights


def cheapest_quarter(guess: np.ndarray, real: np.ndarray) -> tuple[float, ...]:
    """Average price of all hours, of the quarter that looked cheapest, and of
    the quarter that was."""
    guess, real = guess.ravel(), real.ravel()
    count = len(real) // 4
    return (real.mean(), real[np.argsort(guess, kind="stable")[:count]].mean(),
            np.sort(real)[:count].mean())


def confidence(found: float) -> str:
    """A word for the share of the possible saving that was found."""
    return "good" if found >= 0.6 else "fair" if found >= 0.45 else "low"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the model file")
    args = parser.parse_args()
    first, prices = load_prices()
    demand = load_demand(first, len(prices))
    begin = max(pf.HISTORY_DAYS, (FIRST_DEMAND - first).days + pf.PATTERN_DAYS + 4)
    ahead = pf.SCORE_GROUPS[-1][1]
    samples, plain = {}, {}
    for day in range(begin, len(prices) - pf.DEMAND_DAYS + 1):
        when = first + timedelta(days=day)
        days = min(ahead, len(prices) - day)
        made, spread = pf.usual_pattern(prices[day - pf.HISTORY_DAYS:day], when, days)
        recent, coming = inputs_for(day, first, demand)
        plain[day] = made, spread
        if not np.isfinite(coming).all():
            continue
        signal = pf.demand_signal(recent, coming, when)
        if signal is not None:
            miss = (prices[day:day + pf.DEMAND_DAYS] - made[:pf.DEMAND_DAYS]) / spread
            samples[day] = (pf.terms(signal), np.clip(miss, -MOST_MISS, MOST_MISS), signal)
    scored = [day for day in samples if day >= (FIRST_SCORED - first).days
              and day + ahead <= len(prices)]
    misses = {0: [], 1: []}
    raw = {0: [], 1: []}
    shares = {0: [], 1: []}
    weights, learned = None, -10**9
    for day in scored:
        if day - learned >= REFIT_DAYS:
            weights, learned = fit(samples, day - 1), day
        made, spread = plain[day]
        real = prices[day:day + ahead]
        for used, guess in ((0, made), (1, pf.moved_by_demand(
                made, spread, samples[day][2], weights))):
            misses[used].append((real - guess) / spread)
            raw[used].append(np.abs(real - guess).mean(1))
            shares[used].append([cheapest_quarter(guess[a:b], real[a:b])
                                 for a, b in pf.SCORE_GROUPS])
    print(f"{len(scored)} past days scored, {first + timedelta(days=scored[0])} to "
          f"{first + timedelta(days=scored[-1])}")
    blocks = pf.BLOCKS[-1] + 1

    def ranges(rows: np.ndarray) -> np.ndarray:
        return np.array([[np.quantile(rows[:, a:b][:, :, pf.BLOCKS == block], pf.QUANTILES)
                          for block in range(blocks)] for a, b in pf.SCORE_GROUPS])

    kept, scores = [], [dict(days_ahead=[a + 1, b]) for a, b in pf.SCORE_GROUPS]
    for used, name in ((0, "pattern"), (1, "with_demand")):
        rows = np.array(misses[used])
        # Every 60 days, ranges from the days before are tried on the next 60.
        hits = [[] for _ in pf.SCORE_GROUPS]
        for at in range(RANGE_DAYS + ahead, len(rows), REFIT_DAYS):
            older = ranges(rows[at - ahead - RANGE_DAYS:at - ahead])
            for group, (a, b) in enumerate(pf.SCORE_GROUPS):
                later, band = rows[at:at + REFIT_DAYS, a:b], older[group][pf.BLOCKS]
                hits[group].append(((later >= band[:, 0]) & (later <= band[:, 1])).mean())
        kept.append(ranges(rows[-RANGE_DAYS:]))
        for group, (a, b) in enumerate(pf.SCORE_GROUPS):
            inside = np.mean(hits[group])
            every, picked, best = np.array(shares[used])[:, group].mean(0)
            found = (every - picked) / (every - best)
            scores[group][name] = {
                "average_miss": round(float(np.array(raw[used])[:, a:b].mean()), 1),
                "cheapest_quarter_below_average": round(float(1 - picked / every), 3),
                "most_possible": round(float(1 - best / every), 3),
                "share_of_possible": round(float(found), 3),
                "inside_range": round(float(inside), 3),
                "confidence": confidence(found),
            }
            print(f"  days {a + 1:2} to {b:2} {name:12} misses by £"
                  f"{scores[group][name]['average_miss']:5.1f}, finds {found:.0%} of the "
                  f"possible saving, {inside:.0%} of prices inside the 80% range")
    if args.write:
        final = fit(samples, len(prices))
        pf.MODEL_PATH.write_text(json.dumps({
            "trained": {"prices_from": first.isoformat(),
                        "prices_to": (first + timedelta(days=len(prices) - 1)).isoformat(),
                        "scored_days": len(scored),
                        "scored_from": (first + timedelta(days=scored[0])).isoformat(),
                        "scored_to": (first + timedelta(days=scored[-1])).isoformat()},
            "scores": scores,
            "weights": np.round(final, 5).tolist(),
            "ranges": np.round(np.array(kept), 4).tolist(),
        }, indent=1) + "\n")
        print(f"wrote {pf.MODEL_PATH.name}")


if __name__ == "__main__":
    main()
