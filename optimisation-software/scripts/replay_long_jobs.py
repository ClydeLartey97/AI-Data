"""What long jobs would have cost, planned with the forecast and replanned daily.

    python scripts/replay_long_jobs.py
    python scripts/replay_long_jobs.py --without-big-wind    # to see what it adds

Jobs start at midnight on past days. Each day the published prices for that day
are used, later days are estimated from what was known then, and the rest of the
job is planned again. The figures are electricity cost against starting at once
and running without a pause. "Known in advance" is the best any plan could do.

The weights used on a day are learned only from days before it. Wind forecasts
are used from the time there were enough of them to learn from.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import train_price_forecast as train  # noqa: E402
from core import long_jobs, long_plan  # noqa: E402
from core import price_forecast as pf  # noqa: E402
from core.outlook import RISKS  # noqa: E402

#: Hours of work, days allowed, and days between one start and the next.
JOBS = ((24, 7, 17), (100, 14, 17), (200, 30, 23), (500, 30, 23))
LEVELS, RESTART, KW = (0.85, 0.7, 0.6), 0.25, 100.0
RELEARN_DAYS = 90


def estimate(history: np.ndarray, first: date, days: int, inputs, model
             ) -> tuple[np.ndarray, float]:
    (recent, coming), (windy, wind), near = inputs
    made = pf.forecast(history, first, days, recent, coming, model,
                       recent_wind=None if model.wind_weights is None else windy,
                       coming_wind=wind, near=near)
    return made.price, pf.usual_pattern(history, first, 1)[1]


def replay(task) -> dict[str, float | None]:
    prices, begun, inputs, work, model = task
    # `prices` starts 56 days before the job does.
    days = len(prices) - pf.HISTORY_DAYS
    real = prices[pf.HISTORY_DAYS:]
    flat = real.ravel()
    found = {"at once": long_plan.run_now(flat, work, KW).cost(flat),
             "known in advance": long_plan.plan(flat, work, KW, levels=LEVELS,
                                                restart_hours=RESTART).cost(flat)}
    made = [estimate(prices[day + 1:day + 1 + pf.HISTORY_DAYS],
                     begun + timedelta(days=day + 1), days - day - 1, inputs[day], model)
            if day + 1 < days else (np.empty((0, pf.SLOTS)), 0.0) for day in range(days)]
    kept = {name: [] for name in RISKS}
    for risk, share in RISKS.items():
        job = long_jobs.LongJob("replay", work, KW, "", days * pf.SLOTS, risk,
                                LEVELS, RESTART)
        least = long_jobs.LEAST_SHARE * found["at once"]
        kw, done, on = np.zeros(0), np.zeros(0), np.zeros(0)
        for day in range(days):
            price, spread = made[day]
            raised = price + share * spread * np.minimum(
                1.0, 0.6 + 0.05 * np.arange(len(price)))[:, None]
            prices_now = np.concatenate([real[day], raised.ravel()])
            past = day * pf.SLOTS
            left = work - done[:past].sum()
            if left < 1e-6:
                break
            state = ("not started" if not on[:past].any()
                     else "running" if on[past - 1] > 0 else "paused")
            plan = long_jobs.cheapest(prices_now, left, job, state)
            # The plan stops short of the deadline, to keep some time free.
            new = plan and long_jobs.spread_out(plan, len(prices_now))
            if len(kw) and (new is None or long_jobs.electricity(
                    kw[past:] - new["kw"], prices_now) < least):
                continue
            kw, done, on = (np.concatenate([old[:past], new[name]]) for old, name in (
                (kw, "kw"), (done, "work"), (on, "running")))
            kept[risk].append(day)
        found[risk] = (long_jobs.electricity(kw, flat)
                       if abs(done.sum() - work) < 1e-6 else None)
        found[risk + " changes"] = len(kept[risk]) - 1
    return found


def main() -> None:
    first, prices = train.load_prices()
    demand = train.load_demand(first, len(prices))
    wind = train.load_wind(first, len(prices))
    big_wind = train.load_big_wind(first, len(prices))
    near = {day: train.near_for(day, first, prices, demand, big_wind)
            if "--without-big-wind" not in sys.argv else None
            for day in range((train.FIRST_SCORED - first).days, len(prices))}
    _, samples, windy = train.examples(first, prices, demand, wind)
    start = (train.FIRST_SCORED - first).days
    kept = pf.load_model()
    models = {day: replace(kept, weights=train.fit(samples, day - 1),
                           wind_weights=train.learned_at(windy, day, train.FEWEST_WIND))
              for day in range(start, len(prices), RELEARN_DAYS)}
    with ProcessPoolExecutor(6) as pool:
        for work, days, step in JOBS:
            tasks = []
            for day in range(start, len(prices) - days, step):
                known = max(at for at in models if at <= day)
                tasks.append((prices[day - pf.HISTORY_DAYS:day + days],
                              first + timedelta(days=day),
                              [(train.inputs_for(day + i + 1, first, demand),
                                train.wind_for(day + i + 1, wind), near[day + i + 1])
                               for i in range(days - 1)], work, models[known]))
            rows = list(pool.map(replay, tasks, chunksize=4))
            now = np.array([row["at once"] for row in rows])
            print(f"\n{work} h of work in {days} days, {len(rows)} past jobs at "
                  f"{KW:g} kW, £{now.mean():,.0f} each if started at once")
            for name in ("known in advance", *RISKS):
                missed = sum(row[name] is None for row in rows)
                cost = np.array([np.nan if row[name] is None else row[name]
                                 for row in rows])
                share = 1 - cost / now
                print(f"  {name:17} saves {1 - np.nansum(cost) / now.sum():6.1%}   "
                      f"worst tenth {np.nanquantile(share, 0.1):6.1%}   worst "
                      f"{np.nanmin(share):6.1%}   dearer than at once "
                      f"{np.mean(share < 0):4.1%}   missed {missed}"
                      + ("" if name not in RISKS else "   plan changed "
                         f"{np.mean([row[name + ' changes'] for row in rows]):.1f} times"))


if __name__ == "__main__":
    main()
