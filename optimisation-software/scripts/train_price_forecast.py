"""Learns the GB price forecast from past days and measures how good it is.

    python scripts/train_price_forecast.py            # measure, and print
    python scripts/train_price_forecast.py --write    # and update the model

The prices are the N2EX day-ahead auction results the app plans with, which NESO
holds from September 2021. The demand forecasts NESO published start a year
earlier, and its wind forecasts are used from January 2022. The forecasts for the
large wind farms come from Elexon, from May 2022. All are fetched once and kept in `data/cache/forecast_history.sqlite`.

Every past day is forecast with only what was known two days before it. The
weights used on a day come from earlier days only, and are learned again every 60
days.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from adapters import gb_big_wind, gb_dayahead, gb_outlook, gb_wind  # noqa: E402
from core import price_forecast as pf  # noqa: E402
from core.track_record import cheapest_quarter  # noqa: E402
from core import store  # noqa: E402

HISTORY_DB = store.DB_PATH.with_name("forecast_history.sqlite")
FIRST_PRICE = date(2021, 9, 20)
FIRST_DEMAND = date(2020, 9, 22)
FIRST_WIND = date(2022, 1, 1)
FIRST_BIG_WIND = date(2022, 5, 1)
#: Days whose wind forecasts are asked for at once, and seconds between requests.
WIND_STEP, WIND_PAUSE = 26, 20
#: Days of examples the weights are learned from, and how often.
TRAIN_DAYS, REFIT_DAYS = 900, 60
#: Pulls the weights towards 0, so a few odd days cannot set them.
HOLD = np.diag([50.0, 50.0, 2000.0, 50.0, 50.0])
#: Misses this many spreads or more are counted as this many.
MOST_MISS = 5.0
#: Days before this only train the weights.
FIRST_SCORED = date(2022, 7, 1)
#: Days with a wind forecast needed before its weights are used.
FEWEST_WIND = 200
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


def load_wind(first: date, days: int, path: Path = HISTORY_DB) -> np.ndarray:
    """[day made, days ahead, block of hours] as a share of what the wind farms
    can produce, NaN where there is none."""
    kept = sqlite3.connect(path)
    kept.execute("CREATE TABLE IF NOT EXISTS wind (made TEXT, ahead INTEGER, "
                 "share TEXT, PRIMARY KEY (made, ahead))")
    have = {row[0] for row in kept.execute("SELECT DISTINCT made FROM wind")}
    last = first + timedelta(days=days - 1)
    wanted = [FIRST_WIND + timedelta(days=i) for i in range((last - FIRST_WIND).days + 1)]
    wanted = [day for day in wanted if day.isoformat() not in have]
    while wanted:
        ask = [day for day in wanted if (day - wanted[0]).days < WIND_STEP]
        for made, targets in gb_wind.fetch_past(ask, None, timeout=90).items():
            kept.executemany("INSERT OR REPLACE INTO wind VALUES (?, ?, ?)", [
                (made.isoformat(), (target - made).days,
                 json.dumps([round(float(value), 4) for value in row]))
                for target, row in targets.items()])
        # Days the archive does not have, so they are not asked for again.
        kept.executemany("INSERT OR IGNORE INTO wind SELECT ?, -1, '[]' WHERE NOT "
                         "EXISTS (SELECT 1 FROM wind WHERE made = ?)",
                         [(day.isoformat(),) * 2 for day in ask
                          if (last - day).days > 14])
        kept.commit()
        print(f"  wind forecasts up to {ask[-1]}", flush=True)
        wanted = wanted[len(ask):]
        if wanted:
            time.sleep(WIND_PAUSE)
    found = np.full((days, 15, gb_wind.BLOCKS), np.nan)
    for made, ahead, text in kept.execute("SELECT made, ahead, share FROM wind"):
        index = (date.fromisoformat(made) - first).days
        if 0 <= index < days and 0 <= ahead < 15:
            found[index, ahead] = json.loads(text)
    kept.close()
    return found


def load_big_wind(first: date, days: int, path: Path = HISTORY_DB) -> np.ndarray:
    """[day made, half-hour]: what each day said the large wind farms would make
    two days later, in GW. NaN where there is none."""
    kept = sqlite3.connect(path)
    kept.execute("CREATE TABLE IF NOT EXISTS big_wind (made TEXT PRIMARY KEY, gw TEXT)")
    have = {row[0] for row in kept.execute("SELECT made FROM big_wind")}
    last = first + timedelta(days=days - 1)
    wanted = [FIRST_BIG_WIND + timedelta(days=i)
              for i in range((last - FIRST_BIG_WIND).days + 1)]
    wanted = [day for day in wanted if day.isoformat() not in have]
    for start in range(0, len(wanted), 180):
        ask = wanted[start:start + 180]
        found = gb_big_wind.fetch_past(ask)
        kept.executemany("INSERT INTO big_wind VALUES (?, ?)", [
            (made.isoformat(), json.dumps([round(float(value), 3)
                                           for about in found.get(made, {}).values()
                                           for value in about]))
            for made in ask if made in found or (last - made).days > 14])
        kept.commit()
        print(f"  large wind farm forecasts up to {ask[-1]}", flush=True)
    rows = np.full((days, pf.SLOTS), np.nan)
    for made, text in kept.execute("SELECT made, gw FROM big_wind WHERE gw != '[]'"):
        index = (date.fromisoformat(made) - first).days
        if 0 <= index < days:
            rows[index] = json.loads(text)
    kept.close()
    return rows


def near_for(day: int, first: date, prices: np.ndarray, demand: np.ndarray,
             big_wind: np.ndarray) -> np.ndarray | None:
    """The second estimate for this day, from what was known two days before."""
    since = day - pf.NEAR_DAYS
    if since < 7:
        return None
    return pf.near_estimate(prices[since - 7:day], first + timedelta(days=day),
                            demand[since - 2:day - 1, 2], big_wind[since - 2:day - 1])


def wind_for(day: int, wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The wind figures used to forecast from this day: the next-day forecast for
    each of the 28 days before, and what was known two days before it."""
    recent = np.array([wind[day - back - 1, 1]
                       for back in range(pf.PATTERN_DAYS, 0, -1)])
    return recent, wind[day - 2, 2:2 + pf.WIND_DAYS]


def inputs_for(day: int, first: date, demand: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray]:
    """The demand figures used to forecast from this day: the two-day-ahead
    forecast for each of the 28 days before, and the latest for the days after."""
    recent = np.array([demand[day - back - 2, 2]
                       for back in range(pf.PATTERN_DAYS, 0, -1)])
    return recent, demand[day - 2, 2:2 + pf.DEMAND_DAYS]


def fit(samples: dict[int, tuple], up_to: int) -> np.ndarray:
    """Weights from the days whose prices were all known by `up_to`. A sample is
    what `pf.terms` gave for each day ahead, and the misses it should explain."""
    days = [day for day in samples
            if up_to - TRAIN_DAYS < day and day + pf.DEMAND_DAYS <= up_to]
    count = samples[days[0]][0].shape[-1]
    weights = np.zeros((len(pf.FIT_GROUPS), pf.BLOCKS[-1] + 1, count))
    for group, (start, stop) in enumerate(pf.FIT_GROUPS):
        for block in range(weights.shape[1]):
            hours = pf.BLOCKS == block
            x = np.concatenate([samples[day][0][start:stop][:, hours].reshape(-1, count)
                                for day in days])
            y = np.concatenate([samples[day][1][start:stop][:, hours].ravel()
                                for day in days])
            weights[group, block] = np.linalg.solve(
                x.T @ x + HOLD[:count, :count], x.T @ y)
    return weights


def confidence(found: float) -> str:
    """A word for the share of the possible saving that was found."""
    return "good" if found >= 0.7 else "fair" if found >= 0.5 else "low"


def examples(first: date, prices: np.ndarray, demand: np.ndarray, wind: np.ndarray
             ) -> tuple[dict, dict, dict]:
    """For each past day: the usual pattern, and the samples to learn from with
    the demand forecast and with demand and wind."""
    begin = max(pf.HISTORY_DAYS, (FIRST_DEMAND - first).days + pf.PATTERN_DAYS + 4)
    plain, samples, windy = {}, {}, {}
    for day in range(begin, len(prices) - pf.DEMAND_DAYS + 1):
        when = first + timedelta(days=day)
        days = min(pf.MOST_DAYS, len(prices) - day)
        made, spread = pf.usual_pattern(prices[day - pf.HISTORY_DAYS:day], when, days)
        plain[day] = made, spread
        recent, coming = inputs_for(day, first, demand)
        if not np.isfinite(coming).all():
            continue
        signal = pf.demand_signal(recent, coming, when)
        if signal is None:
            continue
        miss = (prices[day:day + pf.DEMAND_DAYS] - made[:pf.DEMAND_DAYS]) / spread
        miss = np.clip(miss, -MOST_MISS, MOST_MISS)
        samples[day] = pf.terms(signal), miss
        recent, coming = wind_for(day, wind)
        blowing = pf.wind_signal(recent, coming) if np.isfinite(coming).all() else None
        if blowing is not None:
            windy[day] = (pf.terms(signal[:pf.WIND_DAYS], blowing), miss[:pf.WIND_DAYS])
    return plain, samples, windy


def learned_at(samples: dict, day: int, fewest: int = 1) -> np.ndarray | None:
    """Weights as they could have been on this day, or None if too few days
    had been seen."""
    seen = sum(day - 1 - TRAIN_DAYS < at and at + pf.DEMAND_DAYS <= day - 1
               for at in samples)
    return fit(samples, day - 1) if seen >= fewest else None


def ranges(rows: np.ndarray) -> np.ndarray:
    """The range for each group of days and block of hours. Groups past the last
    day in `rows` get the last group's that is in it."""
    found = []
    for a, b in pf.SCORE_GROUPS:
        found.append([np.quantile(rows[:, a:b][:, :, pf.BLOCKS == block], pf.QUANTILES)
                      for block in range(pf.BLOCKS[-1] + 1)]
                     if a < rows.shape[1] else found[-1])
    return np.array(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the model file")
    args = parser.parse_args()
    first, prices = load_prices()
    demand = load_demand(first, len(prices))
    wind = load_wind(first, len(prices))
    big_wind = load_big_wind(first, len(prices))
    plain, samples, windy = examples(first, prices, demand, wind)
    ahead = pf.SCORE_GROUPS[-1][1]
    scored = [day for day in samples if day >= (FIRST_SCORED - first).days
              and day + ahead <= len(prices)]
    misses, raw, shares, used_on = ({kind: [] for kind in pf.KINDS} for _ in range(4))
    # The same days without the newest input, to say what it adds.
    beside = {"with_wind": [], "with_big_wind": []}
    weights = wind_weights = None
    learned = -10**9
    for day in scored:
        if day - learned >= REFIT_DAYS:
            weights, learned = fit(samples, day - 1), day
            wind_weights = learned_at(windy, day, FEWEST_WIND)
        made, spread = plain[day]
        guesses = {"pattern": made,
                   "with_demand": pf.moved(made, spread, samples[day][0], weights)}
        if wind_weights is not None and day in windy:
            guesses["with_wind"] = pf.moved(made, spread, windy[day][0],
                                            wind_weights)[:pf.WIND_DAYS]
            near = near_for(day, first, prices, demand, big_wind)
            if near is not None:
                guesses["with_big_wind"] = ((guesses["with_wind"][0] + near) / 2)[None]
        for kind, guess in guesses.items():
            real = prices[day:day + len(guess)]
            misses[kind].append((real - guess) / spread)
            raw[kind].append(np.abs(real - guess).mean(1))
            shares[kind].append([cheapest_quarter(guess[a:b], real[a:b])
                                 for a, b in pf.SCORE_GROUPS if a < len(guess)])
            used_on[kind].append(day)
        for kind, less in (("with_wind", "with_demand"), ("with_big_wind", "with_wind")):
            if kind in guesses:
                reach = len(guesses[kind])
                guess, real = guesses[less][:reach], prices[day:day + reach]
                beside[kind].append((np.abs(real - guess).mean(1),
                                     [cheapest_quarter(guess[a:b], real[a:b])
                                      for a, b in pf.SCORE_GROUPS if a < reach]))
    print(f"{len(scored)} past days scored, {first + timedelta(days=scored[0])} to "
          f"{first + timedelta(days=scored[-1])}")
    days = used_on["with_wind"]
    print(f"{len(days)} of them with wind, {first + timedelta(days=days[0])} to "
          f"{first + timedelta(days=days[-1])}, and {len(used_on['with_big_wind'])} "
          "with the large wind farms")

    kept, scores = [], [dict(days_ahead=[a + 1, b]) for a, b in pf.SCORE_GROUPS]
    for kind in pf.KINDS:
        rows = np.array(misses[kind])
        reach = rows.shape[1]
        # Every 60 days, ranges from the days before are tried on the next 60.
        hits = [[] for _ in pf.SCORE_GROUPS]
        for at in range(RANGE_DAYS + ahead, len(rows), REFIT_DAYS):
            older = ranges(rows[at - ahead - RANGE_DAYS:at - ahead])
            for group, (a, b) in enumerate(pf.SCORE_GROUPS):
                if a < reach:
                    later, band = rows[at:at + REFIT_DAYS, a:b], older[group][pf.BLOCKS]
                    hits[group].append(((later >= band[:, 0])
                                        & (later <= band[:, 1])).mean())
        kept.append(ranges(rows[-RANGE_DAYS:]))
        for group, (a, b) in enumerate(pf.SCORE_GROUPS):
            if a >= reach:
                continue
            inside = np.mean(hits[group])
            every, picked, best = np.array([row[group] for row in shares[kind]]).mean(0)
            found = (every - picked) / (every - best)
            miss = np.array(raw[kind])[:, a:b].mean()
            scores[group][kind] = {
                "average_miss": round(float(miss), 1),
                "cheapest_quarter_below_average": round(float(1 - picked / every), 3),
                "most_possible": round(float(1 - best / every), 3),
                "share_of_possible": round(float(found), 3),
                "inside_range": round(float(inside), 3),
                "confidence": confidence(found),
            }
            print(f"  days {a + 1:2} to {min(b, reach):2} {kind:13} misses by £{miss:5.1f}, "
                  f"finds {found:.0%} of the possible saving, {inside:.0%} of prices "
                  "inside the 80% range")
            if kind in beside:
                rest = beside[kind]
                every, picked, best = np.array([row[1][group] for row in rest]).mean(0)
                miss = np.array([row[0] for row in rest])[:, a:min(b, reach)].mean()
                scores[group][kind]["same_days_without_it"] = {
                    "average_miss": round(float(miss), 1),
                    "share_of_possible": round(float((every - picked)
                                                     / (every - best)), 3)}
                print(f"{'':13}without it on the same days £{miss:5.1f}, "
                      f"{(every - picked) / (every - best):.0%}")
    if args.write:
        pf.MODEL_PATH.write_text(json.dumps({
            "trained": {"prices_from": first.isoformat(),
                        "prices_to": (first + timedelta(days=len(prices) - 1)).isoformat(),
                        "scored_days": len(scored),
                        "scored_from": (first + timedelta(days=scored[0])).isoformat(),
                        "scored_to": (first + timedelta(days=scored[-1])).isoformat(),
                        "wind_scored_days": len(days),
                        "wind_scored_from":
                            (first + timedelta(days=days[0])).isoformat()},
            "scores": scores,
            "weights": np.round(fit(samples, len(prices)), 5).tolist(),
            "wind_weights": np.round(fit(windy, len(prices)), 5).tolist(),
            "ranges": np.round(np.array(kept), 4).tolist(),
        }, indent=1) + "\n")
        print(f"wrote {pf.MODEL_PATH.name}")


if __name__ == "__main__":
    main()
