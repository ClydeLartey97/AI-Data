"""What choosing power and time for each section would have saved.

    python scripts/replay_section_power.py            # every cached GB day
    python scripts/replay_section_power.py --every 7  # one day a week
    python scripts/replay_section_power.py --history  # every year stored, by year

An 8 hour, 100 kW job is sent at 09:00 UTC on each past day and may finish
any time in the next 24 hours. Each way of running it is compared with
starting at once at full power. Prices are the real half-hourly GB prices in
the local cache (`python -m core.backfill` fills it, and its `--prices-since`
loads earlier years for `--history`) and are known in
advance here, which flatters the saving. How power varies inside a job and
how much a power limit slows it are ESTIMATED.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.base_adapter import GridDataPoint  # noqa: E402
from core import store  # noqa: E402
from core.planner import PlanningCandidate  # noqa: E402
from core.portfolio import (PortfolioJob, PortfolioPolicy,  # noqa: E402
                            SiteCapacity)
from core.sections import (MOST_COUNTED, SectionedJob,  # noqa: E402
                           plan_sections, settings_for)
from core.workload_types import WorkloadType  # noqa: E402

RUN_HOURS, POWER_KW, LEVELS = 8, 100.0, (0.85, 0.7, 0.6)
KINDS = (WorkloadType.AI_TRAINING, WorkloadType.AI_INFERENCE,
         WorkloadType.DATA_PROCESSING)


def replay_day(task: tuple) -> tuple[float, ...]:
    kind, series, hours, count, hourly = task
    start = series[0].timestamp
    candidate = PlanningCandidate("job", "hardware", "GB", "national", series,
                                  RUN_HOURS, POWER_KW, pue=1.0,
                                  hardware_cost_per_hour=hourly)
    job = PortfolioJob("job", (candidate,), start,
                       start + timedelta(hours=hours), 1, "tokens", 1.0)
    policy = PortfolioPolicy(capacities=(SiteCapacity("GB", "national", 1000.0),))
    settings = settings_for(kind, restart_hours=0.25, section_count=count)
    result = plan_sections([SectionedJob(job, settings)], policy,
                           power_levels=LEVELS)
    steady = plan_sections([SectionedJob(job, replace(settings, keep_running=True))],
                           policy, power_levels=LEVELS)
    steady_busy = sum(part.section.hours for part in steady.plans[0].sections)
    now = sum(point.price for point in series[:RUN_HOURS * 2]) * POWER_KW / 2000
    busy = sum(part.section.hours for part in result.plans[0].sections)
    return (now + hourly * RUN_HOURS,
            result.whole_total_cost + result.whole_total_hardware_cost,
            result.timing_total_cost + result.timing_total_hardware_cost,
            result.total_cost + result.total_hardware_cost,
            result.total_energy_kwh, busy,
            steady.total_cost + steady.total_hardware_cost,
            steady.total_energy_kwh, steady_busy,
            # The same sections at full power, so only the power differs.
            steady.timing_total_cost + steady.timing_total_hardware_cost)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--every", type=int, default=1, help="use one day in N")
    parser.add_argument("--hours", type=int, default=24, help="time to finish")
    parser.add_argument("--sections", type=int, default=MOST_COUNTED,
                        help="sections per job; the most it supports by default")
    parser.add_argument("--history", action="store_true",
                        help="use the years of prices loaded for replays")
    parser.add_argument("--hourly", type=float, default=0.0,
                        help=f"cost of an hour of all the hardware, which draws "
                             f"{POWER_KW:g} kW. Counted until the job finishes")
    args = parser.parse_args()
    if not 0 <= args.hourly < float("inf"):
        parser.error("--hourly must be 0 or more")
    if args.every < 1 or args.hours < RUN_HOURS or args.sections < 1:
        parser.error(f"--every must be at least 1 and --hours at least "
                     f"{RUN_HOURS}, --sections at least 1")
    market = store.PRICE_HISTORY if args.history else "GB"
    if store.extent(market) is None:
        parser.error("no cached GB prices; run python -m core.backfill "
                     + ("--prices-since 2017-01-01" if args.history else "first"))
    utc = timezone.utc
    rows = store.read(market, datetime(2000, 1, 1, tzinfo=utc),
                      datetime(2100, 1, 1, tzinfo=utc))
    prices = {row.timestamp: row.price for row in rows if row.price is not None}
    days = sorted({stamp.date() for stamp in prices})[::args.every]
    windows = []
    for day in days:
        first = datetime.combine(day, time(9), utc)
        stamps = [first + timedelta(minutes=30 * i) for i in range(args.hours * 2)]
        if all(stamp in prices for stamp in stamps):
            windows.append([GridDataPoint(timestamp=stamp, price=prices[stamp],
                                          carbon_intensity=0.0) for stamp in stamps])
    print(f"{len(windows)} days, {windows[0][0].timestamp:%d %b %Y} to "
          f"{windows[-1][0].timestamp:%d %b %Y}, {args.hours} h to finish")
    print(f"{'saving against running now':28}{'move whole job':>16}"
          f"{'time sections':>16}{'power and time':>16}{'energy':>9}{'runs for':>10}")
    with ProcessPoolExecutor() as pool:
        for kind in KINDS:
            found = list(pool.map(replay_day, [(kind, w, args.hours, args.sections,
                                                args.hourly)
                                               for w in windows],
                                  chunksize=8))
            (now, whole, timing, both, energy, busy,
             steady, steady_energy, steady_busy, full) = map(sum, zip(*found))
            print(f"{kind.value:28}{1 - whole / now:>16.1%}{1 - timing / now:>16.1%}"
                  f"{1 - both / now:>16.1%}"
                  f"{energy / len(found) / RUN_HOURS / POWER_KW - 1:>9.1%}"
                  f"{busy / len(found) / RUN_HOURS:>9.2f}x")
            print(f"{'  never pausing':28}{'':>32}{1 - steady / now:>16.1%}"
                  f"{steady_energy / len(found) / RUN_HOURS / POWER_KW - 1:>9.1%}"
                  f"{steady_busy / len(found) / RUN_HOURS:>9.2f}x"
                  f"   ({1 - steady / full:.1%} against the same sections at full power)")
            years = sorted({window[0].timestamp.year for window in windows})
            if not args.history:
                continue
            for year in years:
                rows = [row for row, window in zip(found, windows)
                        if window[0].timestamp.year == year]
                total = [sum(column) for column in zip(*rows)]
                print(f"    {year}, {len(rows):3} days{'':8}{1 - total[1] / total[0]:>16.1%}"
                      f"{1 - total[2] / total[0]:>16.1%}{1 - total[3] / total[0]:>16.1%}"
                      f"   never pausing {1 - total[6] / total[0]:.1%}, "
                      f"{total[8] / len(rows) / RUN_HOURS:.2f}x")


if __name__ == "__main__":
    main()
