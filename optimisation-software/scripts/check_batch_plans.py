"""How close the plan for several jobs is to the best one possible.

    python scripts/check_batch_plans.py

The app picks the half-hours for all the jobs together, using their average
power, and then the cheapest order (`core.batch`). This compares that with the
true best, found by trying every way to place the jobs, on days with real past
prices. The jobs are made up: 2 to 5 of them, each half an hour to 3.5 hours.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import train_price_forecast as train  # noqa: E402
from core import batch, long_plan  # noqa: E402

RELOAD, SECONDS, WORKERS = 1 / 60, 15, 3


def best(prices, slots, kw) -> float:
    """The lowest cost, with every job free to run in any half-hours. Loading a
    job again after a pause costs electricity but, as in the app, not a slot."""
    count, wanted = len(slots), sum(slots)
    # (jobs done, job under way or -1, half-hours of it done, running) -> cost
    now = {(0, -1, 0, False): 0.0}
    for at, price in enumerate(np.asarray(prices) / 1000):
        after: dict = {}
        for (done, job, part, running), cost in now.items():
            left = wanted - part - sum(slots[i] for i in range(count) if done >> i & 1)
            if left > len(prices) - at:
                continue
            idle = (done, job, part, False)
            after[idle] = min(after.get(idle, np.inf), cost)
            for number in ([job] if job >= 0 else
                           [i for i in range(count) if not done >> i & 1]):
                again = RELOAD if part and not running else 0.0
                spent = cost + kw[number] * price * (0.5 + again)
                key = ((done | 1 << number, -1, 0, False) if part + 1 == slots[number]
                       else (done, number, part + 1, True))
                after[key] = min(after.get(key, np.inf), spent)
        now = after
    return now[((1 << count) - 1, -1, 0, False)]


def planned(prices, slots, kw) -> tuple[float, float]:
    """The cost of the app's plan, and of the same hours in the order given."""
    parts = [batch.Part(slot / 2, power) for slot, power in zip(slots, kw)]
    total = sum(slots) / 2
    plan = long_plan.plan(prices, total, sum(p.hours * p.kw for p in parts) / total)
    line = batch.Timeline(plan.work, prices)
    return tuple(batch.order_cost(parts, order, line, reload_hours=RELOAD) for order in (
        batch.cheapest_order(parts, line, reload_hours=RELOAD), range(len(parts))))


def cases(task) -> list[tuple]:
    seed, prices = task
    chance, found, end = np.random.default_rng(seed), [], time.monotonic() + SECONDS
    while time.monotonic() < end:
        begin = int(chance.integers(0, len(prices) - 48))
        day = prices[begin:begin + 48]
        count = int(chance.integers(2, 6))
        slots = [int(slot) for slot in chance.integers(1, 8, count)]
        kw = np.exp(chance.uniform(0, np.log(chance.choice([1.2, 3, 10])), count))
        at_once = float(np.repeat(kw, slots) @ day[:sum(slots)]) / 2000
        found.append((at_once, best(day, slots, kw), *planned(day, slots, kw)))
    return found


def main() -> None:
    prices = np.array(train.load_prices()[1], dtype=float).ravel()
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = np.array(sum(pool.map(cases, [(i, prices) for i in range(WORKERS)]), []))
    at_once, least, ours, given = rows.sum(axis=0)
    print(f"{len(rows):,} batches. Less than starting at once: best possible "
          f"{1 - least / at_once:.1%}, the app's plan {1 - ours / at_once:.1%}, "
          f"the same hours in the order given {1 - given / at_once:.1%}")


if __name__ == "__main__":
    main()
