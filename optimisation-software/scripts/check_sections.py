"""How close the plan for split jobs is to the best one possible.

    python scripts/check_sections.py

Jobs are cut into sections, and each section is placed in its own time
(`core.sections`). This compares the app's plan with the true best, on days with
real past prices. The true best is found by going through every way to order the
sections, at every 15-second start and every power level. The jobs are made up,
and small enough for that. Half the time there is one job. Otherwise there are two
or three, on a site that only has power for one at a time.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from math import prod
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import train_price_forecast as train  # noqa: E402
from adapters.base_adapter import GridDataPoint  # noqa: E402
from core import sections as planner  # noqa: E402
from core.planner import PlanningCandidate  # noqa: E402
from core.portfolio import PortfolioJob, PortfolioPolicy, SiteCapacity  # noqa: E402
from core.workload_types import WorkloadType  # noqa: E402

START = datetime(2026, 1, 5, tzinfo=timezone.utc)
KINDS = (WorkloadType.AI_INFERENCE, WorkloadType.DATA_PROCESSING,
         WorkloadType.RENDERING, WorkloadType.AI_TRAINING)
POWER_KW, SECONDS, WORKERS, MOST_WORK = 100.0, 30, 4, 3e8


def best(ticks, jobs, levels) -> float | None:
    """The lowest cost with one job running at a time. A state is how many of each
    group of alike sections are done. A job in a fixed order is a group whose
    next section is always known."""
    groups = []
    for parts, ordered in jobs:
        alike: dict = {}
        for part in parts:
            alike.setdefault(0 if ordered else (
                round(part.hours, 9), round(part.it_power_kw, 9),
                part.power_profile), []).append(part)
        groups += alike.values()
    counts = [len(group) for group in groups]
    if prod(n + 1 for n in counts) * len(groups) * len(levels) * ticks.size > MOST_WORK:
        return None
    size, rows = ticks.size, {}
    for state in np.ndindex(*(n + 1 for n in counts)):
        row = np.full(size + 1, np.inf) if any(state) else np.zeros(size + 1)
        for i, done in enumerate(state):
            if not done:
                continue
            before = rows[state[:i] + (done - 1,) + state[i + 1:]]
            for level in levels:
                part = planner._at_level(groups[i][done - 1], level)
                length, cost = ticks.price(part.it_power_kw, part.hours)
                if length <= size:
                    row[length:] = np.minimum(
                        row[length:], (before + cost)[:size + 1 - length])
        rows[state] = np.minimum.accumulate(row)
    return float(rows[tuple(counts)][-1])


def cases(task) -> list[tuple]:
    seed, prices = task
    chance, found, end = np.random.default_rng(seed), [], time.monotonic() + SECONDS
    while time.monotonic() < end:
        slots = int(chance.choice([24, 48]))
        begin = int(chance.integers(0, len(prices) - slots))
        day = prices[begin:begin + slots]
        series = [GridDataPoint(timestamp=START + timedelta(minutes=30 * i),
                                price=float(price), carbon_intensity=0.0)
                  for i, price in enumerate(day)]
        count = int(chance.choice([1, 1, 2, 3]))
        # Several jobs stay at steady full power, so that two can never fit at once.
        levels = ((1.0,) if count > 1 or chance.random() < 0.5
                  else (1.0, 0.85, 0.7, 0.6))
        kw = POWER_KW * (chance.uniform(0.6, 1, count) if count > 1 else np.ones(1))
        share = chance.uniform(0.2, 0.7) * chance.dirichlet([3] * count)
        items, hours = [], share * slots / 2
        for i in range(count):
            kind = KINDS[int(chance.integers(3 if count == 1 else 4))]
            candidate = PlanningCandidate(f"job {i}", "hardware", "GB", "national",
                                          series, hours[i], kw[i], pue=1.0)
            items.append(planner.SectionedJob(
                PortfolioJob(f"job {i}", (candidate,), START,
                             START + timedelta(minutes=30 * slots), 1, "tokens", 1.0),
                planner.settings_for(
                    kind, section_count=max(1, 9 // count),
                    phases=(planner.Phase("run", 1.0, 1.0),) if count > 1 else None)))
        capacity = SiteCapacity("GB", "national",
                                (1.01 if count > 1 else 2) * POWER_KW)
        grid = planner._grid(items[0].job.candidates[0], capacity, None, False)
        ticks = planner._TickGrid(grid, {}, START, START + timedelta(minutes=30 * slots),
                                  "cost")
        least = best(ticks, [(planner.split_sections(h, power, item.settings),
                              item.settings.mode is planner.SplitMode.CHAIN)
                             for h, power, item in zip(hours, kw, items)], levels)
        if least is None or not np.isfinite(least):
            continue
        began = time.monotonic()
        try:
            result = planner.plan_sections(items, PortfolioPolicy(capacities=(capacity,)),
                                           power_levels=levels[1:] or None)
        except ValueError:
            result = None
        took = time.monotonic() - began
        # One after the other from the start.
        spent = np.interp(np.concatenate(([0], np.cumsum(hours))) * 2,
                          np.arange(slots + 1), np.concatenate(([0], np.cumsum(day))))
        at_once = float(np.diff(spent) @ kw) / 2000
        planned = (result.total_cost if result and not result.unscheduled_job_ids
                   else np.nan)
        found.append((count, len(levels), at_once, least, planned, took))
    return found


def main() -> None:
    prices = np.array(train.load_prices()[1], dtype=float).ravel()
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = np.array(sum(pool.map(cases, [(i, prices) for i in range(WORKERS)]), []))
    print("Less than starting at once:")
    for count in sorted(set(rows[:, 0])):
        for levels in ((1, 4) if count == 1 else (1,)):
            some = rows[(rows[:, 0] == count) & (rows[:, 1] == levels)]
            done = some[np.isfinite(some[:, 4])]
            _, _, at_once, least, ours, took = done.sum(axis=0)
            print(f"  {count:.0f} job{'s' if count > 1 else ' '}, "
                  f"{'full power' if levels == 1 else 'power too '} {len(some):6,} tried"
                  f"   best possible {1 - least / at_once:.1%}   the app's plan "
                  f"{1 - ours / at_once:.1%}   no plan found {len(some) - len(done)}"
                  f"   {took / len(done) * 1000:.0f} ms each")


if __name__ == "__main__":
    main()
