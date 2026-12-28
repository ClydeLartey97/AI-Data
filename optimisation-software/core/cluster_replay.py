"""Replay a real job queue on a power-limited site and compare schedulers.

The question is how much work a site gets done inside a fixed power limit.
Every scheduler sees the same jobs, limit, prices and time-limit guesses, and
all of them run through `core/dispatch.decide`, so differences come from the
policy and not from the simulator.

    full power       EASY backfill, every job at full power
    fixed limit      EASY backfill, every accelerator capped at one level. The
                     level is chosen with hindsight, whichever did most work
    price threshold  full power, but jobs wait while the price is high, for up
                     to 24 h (the approach carbon- and price-aware Kubernetes
                     schedulers take)
    this scheduler   caps set job by job, every five minutes

Jobs come from Microsoft's Philly trace (`core/trace_replay.py`). What the
trace does not say is assumed, and listed in `ASSUMPTIONS`.

    python -m core.cluster_replay            # power limit comparison
    python -m core.cluster_replay --idle     # does waiting for cheap power pay?
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from core.dispatch import (ClusterJob, ClusterState, Policy, decide, factors,
                           job_power)

TICK_HOURS = 1 / 12
WARM_UP_DAYS = 2

ASSUMPTIONS = (
    "Each accelerator draws 1.275 kW with its share of the server (an 8-GPU "
    "H100 server is rated at 10.2 kW), times a PUE of 1.2.",
    "An accelerator with no job still draws 0.25 kW with its share of the "
    "server, times PUE.",
    "Power-limit curves are estimates from published studies.",
    "Users ask for one to three times the hours their job needs.",
    "Jobs are sampled from the trace so that demand is a set multiple of what "
    "the site could run at full power. Jobs over a quarter of the site are "
    "left out.",
    "Servers and network placement are not modelled: any free accelerators "
    "can run any job.",
)

KW_PER_GPU = 1.275
IDLE_KW_PER_GPU = 0.25
PUE = 1.2


@dataclass(frozen=True)
class ReplayJob:
    job_id: str
    arrives_hours: float
    hours: float
    gpus: int
    #: What the user asked for, as a multiple of what the job needs.
    guess: float


@dataclass(frozen=True)
class Scenario:
    gpus: int = 256
    #: Site limit as a share of what it would draw with every accelerator busy
    #: at full power.
    limit_share: float = 0.7
    days: float = 16
    load: float = 1.2
    seed: int = 1
    cappable_share: float = 0.65
    #: Share of jobs that are memory-bound, like language-model serving. The
    #: rest are compute-bound, like training.
    memory_bound_share: float = 0.0
    #: (from hour, to hour, share of the limit still allowed)
    cut: tuple[float, float, float] | None = None
    #: Share of jobs that may wait up to 24 h for cheaper power.
    flexible_share: float = 0.0
    gpu_hour_value: float = 0.0

    @property
    def full_kw(self) -> float:
        return self.gpus * KW_PER_GPU * PUE

    @property
    def limit_kw(self) -> float:
        return self.full_kw * self.limit_share

    def limit_at(self, hour: float) -> float:
        if self.cut and self.cut[0] <= hour < self.cut[1]:
            return self.limit_kw * self.cut[2]
        return self.limit_kw


def sample_jobs(trace, scenario: Scenario) -> list[ReplayJob]:
    """Draw jobs from the trace, keeping their hour of the week, until they
    ask for `load` times what the site could run at full power."""
    rng = random.Random(scenario.seed)
    pool = [job for job in trace
            if job.gpus <= scenario.gpus // 4 and job.gpu_hours > 0]
    target = scenario.gpus * scenario.days * 24 * scenario.load
    span = scenario.days * 24
    jobs, held = [], 0.0
    while held < target:
        job = rng.choice(pool)
        stamp = job.submitted
        hour_of_week = (stamp.weekday() * 24 + stamp.hour + stamp.minute / 60)
        weeks = math.ceil(span / 168)
        arrives = hour_of_week + 168 * rng.randrange(weeks)
        if arrives >= span:
            continue
        # A job cannot use more than the window, so its demand is cut there.
        hours = min(job.gpu_hours / job.gpus, span)
        jobs.append(ReplayJob(f"j{len(jobs)}", arrives, hours, job.gpus,
                              1 + 2 * rng.random()))
        held += hours * job.gpus
    jobs.sort(key=lambda job: (job.arrives_hours, job.job_id))
    return jobs


POLICIES = {
    "full power": Policy(caps=(1.0,), use_price=False),
    "fixed limit 85%": Policy(caps=(0.85,), use_price=False),
    "fixed limit 70%": Policy(caps=(0.7,), use_price=False),
    "fixed limit 60%": Policy(caps=(0.6,), use_price=False),
    "price threshold": Policy(caps=(1.0,), use_price=False),
    "this scheduler": Policy(),
}


def run(jobs: list[ReplayJob], scenario: Scenario, name: str,
        prices: list[float]) -> dict:
    """Run one scheduler over the window and measure it."""
    policy = replace(POLICIES[name], gpu_hour_value=scenario.gpu_hour_value)
    origin = datetime(2026, 1, 5, tzinfo=timezone.utc)
    ticks = round(scenario.days * 24 / TICK_HOURS)
    pick = random.Random(scenario.seed + 1000)
    flexible = {job.job_id for job in jobs
                if pick.random() < scenario.flexible_share}
    memory_bound = {job.job_id for job in jobs
                    if pick.random() < scenario.memory_bound_share}
    ordered = sorted(prices)
    dear = ordered[int(len(ordered) * 0.6)]

    left = {job.job_id: job.hours for job in jobs}
    info = {job.job_id: job for job in jobs}
    active: dict[str, ClusterJob] = {}
    asked = {job.job_id: job.hours * job.guess for job in jobs}
    finished: dict[str, float] = {}
    first_start: dict[str, float] = {}
    arriving = 0
    work = energy = cost = over_hours = 0.0
    peak = worst_over = 0.0
    pauses = changes = 0

    for tick in range(ticks):
        hour = tick * TICK_HOURS
        now = origin + timedelta(hours=hour)
        slot = int(hour * 2 + 1e-9)
        while (arriving < len(jobs)
               and jobs[arriving].arrives_hours <= hour + 1e-9):
            job = jobs[arriving]
            arriving += 1
            flex = job.job_id in flexible
            active[job.job_id] = ClusterJob(
                job.job_id, job.gpus, job.gpus * KW_PER_GPU * PUE,
                asked[job.job_id], now,
                deadline=(now + timedelta(hours=asked[job.job_id] + 24)
                          if flex else None),
                flexible=flex,
                profile=("memory_bound" if job.job_id in memory_bound
                         else "compute_bound"),
                # Only longer jobs are assumed to save checkpoints.
                checkpointable=asked[job.job_id] >= 1,
                cappable_share=scenario.cappable_share)
        visible = active
        if name == "price threshold" and prices[slot] > dear:
            visible = {key: job for key, job in active.items()
                       if job.running or key not in flexible
                       or (now - job.submitted).total_seconds() / 3600 >= 24}
        limit = scenario.limit_at(hour)
        decision = decide(ClusterState(
            now, scenario.gpus, limit, tuple(visible.values()),
            idle_gpu_kw=IDLE_KW_PER_GPU * PUE,
            prices=(tuple(prices[slot:slot + 96])
                    if scenario.flexible_share else ()),
        ), policy)

        for job_id in decision.pause:
            job = active[job_id]
            pauses += 1
            left[job_id] += job.restart_hours
            active[job_id] = replace(
                job, running=False, started=None, cap=1.0,
                hours_left=job.hours_left + job.restart_hours)
        for job_id, cap in decision.run.items():
            job = active[job_id]
            if not job.running:
                first_start.setdefault(job_id, hour)
                active[job_id] = replace(job, running=True, started=now,
                                         cap=cap)
            elif job.cap != cap:
                changes += 1
                active[job_id] = replace(job, cap=cap)

        site_kw = decision.power_kw
        measured = hour >= WARM_UP_DAYS * 24
        for job_id in list(decision.run):
            job = active[job_id]
            speed = factors(job, job.cap)[0]
            done = min(left[job_id], TICK_HOURS * speed)
            left[job_id] -= done
            if measured:
                work += done * job.gpus
            if left[job_id] <= 1e-9:
                finished[job_id] = hour + done / speed
                del active[job_id]
            else:
                active[job_id] = replace(job, hours_left=max(
                    0.05, job.hours_left - TICK_HOURS * speed))
        if measured:
            energy += site_kw * TICK_HOURS
            cost += site_kw * TICK_HOURS * prices[slot] / 1000
            peak = max(peak, site_kw)
            if site_kw > limit + 1e-6:
                over_hours += TICK_HOURS
                worst_over = max(worst_over, site_kw - limit)

    span = scenario.days * 24
    waits = [first_start.get(job.job_id, span) - job.arrives_hours
             for job in jobs if job.arrives_hours >= WARM_UP_DAYS * 24]
    # Time from arrival to finish. A job still going at the end counts up to
    # the end, so a scheduler cannot look better by leaving jobs unfinished.
    turnaround = [finished.get(job.job_id, span) - job.arrives_hours
                  for job in jobs if job.arrives_hours >= WARM_UP_DAYS * 24]
    return {
        "policy": name, "seed": scenario.seed,
        "work_gpu_hours": work,
        "jobs_finished": sum(1 for hour in finished.values()
                             if hour >= WARM_UP_DAYS * 24),
        "energy_mwh": energy / 1000, "electricity_cost": cost,
        "gpu_hours_per_mwh": work / (energy / 1000),
        "peak_kw": peak, "limit_kw": scenario.limit_kw,
        "hours_over_limit": over_hours, "worst_over_kw": worst_over,
        "median_wait_hours": statistics.median(waits),
        "mean_wait_hours": statistics.fmean(waits),
        "mean_turnaround_hours": statistics.fmean(turnaround),
        "pauses": pauses, "cap_changes": changes,
        "jobs": len(jobs),
    }


def synthetic_prices(days: float, seed: int = 0) -> list[float]:
    """A plain daily price shape for tests and offline use."""
    rng = random.Random(seed)
    return [70 + 35 * math.sin((half / 48 - 0.4) * 2 * math.pi)
            + 15 * (34 <= half % 48 <= 39) + rng.uniform(-8, 8)
            for half in range(int(days * 48) + 96)]


_TRACE = None
_PRICES: list[float] = []


def _start_worker(trace, prices) -> None:
    global _TRACE, _PRICES
    _TRACE, _PRICES = trace, prices


def _one(task) -> dict:
    scenario, name = task
    result = run(sample_jobs(_TRACE, scenario), scenario, name, _PRICES)
    return {**result, "limit_share": scenario.limit_share,
            "cappable_share": scenario.cappable_share,
            "load": scenario.load,
            "memory_bound_share": scenario.memory_bound_share,
            "cut": bool(scenario.cut)}


#: What sets one group of runs apart from another. Seeds are averaged.
_GROUP = ("limit_share", "cappable_share", "load", "memory_bound_share", "cut")


def compare(trace, prices: list[float], scenarios: list[Scenario],
            names=tuple(POLICIES), workers: int = 6) -> list[dict]:
    tasks = [(scenario, name) for scenario in scenarios for name in names]
    with ProcessPoolExecutor(workers, initializer=_start_worker,
                             initargs=(trace, prices)) as pool:
        return list(pool.map(_one, tasks))


def summarise(rows: list[dict]) -> list[dict]:
    """Mean over seeds for each limit and policy, against full power and
    against the best fixed limit."""
    out = []
    for key in sorted({tuple(r[k] for k in _GROUP) for r in rows}):
        group = [r for r in rows if tuple(r[k] for k in _GROUP) == key]
        by_policy: dict[str, list[dict]] = {}
        for row in group:
            by_policy.setdefault(row["policy"], []).append(row)
        fixed = [name for name in by_policy if name.startswith("fixed")]
        best = max(fixed, key=lambda name: statistics.fmean(
            r["work_gpu_hours"] for r in by_policy[name])) if fixed else None

        def gain(name: str, against: str) -> list[float]:
            """Percent more work, seed by seed on the same jobs."""
            base = {r["seed"]: r["work_gpu_hours"] for r in by_policy[against]}
            return [100 * (r["work_gpu_hours"] / base[r["seed"]] - 1)
                    for r in by_policy[name]]

        for name, results in by_policy.items():
            entry = {**dict(zip(_GROUP, key)), "policy": name, "runs": len(results),
                     "best_fixed": name == best}
            for field in ("work_gpu_hours", "jobs_finished",
                          "gpu_hours_per_mwh", "mean_wait_hours",
                          "median_wait_hours", "mean_turnaround_hours",
                          "electricity_cost",
                          "hours_over_limit", "worst_over_kw", "pauses"):
                entry[field] = statistics.fmean(r[field] for r in results)
            if "full power" in by_policy:
                gains = gain(name, "full power")
                entry["more_work_than_full_power"] = statistics.fmean(gains)
                entry["gain_range"] = [min(gains), max(gains)]
            if best:
                gains = gain(name, best)
                entry["more_work_than_best_fixed"] = statistics.fmean(gains)
                entry["best_fixed_range"] = [min(gains), max(gains)]
            out.append(entry)
    return out


def idle_table(prices: list[float], *, hours: float = 4, window: float = 24,
               values=(0, 0.05, 0.1, 0.25, 0.5, 1, 2)) -> list[dict]:
    """For a job of one accelerator arriving at each half-hour, does waiting
    for the cheapest start pay once idle time has a price?"""
    kw, length = KW_PER_GPU * PUE, round(hours * 2)
    slots = round((window - hours) * 2)
    total = [0.0]
    for price in prices:
        total.append(total[-1] + price)
    windows = [(total[i + length] - total[i]) * kw * 0.5 / 1000
               for i in range(len(prices) - length + 1)]
    rows = []
    for value in values:
        saved = now_total = 0.0
        moved = arrivals = 0
        for start in range(len(windows) - slots):
            now = windows[start]
            net = max(now - windows[start + k] - value * k * 0.5
                      for k in range(slots + 1))
            arrivals += 1
            now_total += now
            saved += net
            moved += net > 1e-12
        rows.append({
            "accelerator_hour_value": value,
            "net_saving_percent": 100 * saved / now_total,
            "jobs_worth_moving_percent": 100 * moved / arrivals,
            "net_saving_per_job": saved / arrivals,
        })
    return rows


def _market_prices(days: float) -> list[float]:
    """The last `days` of cached GB prices, gaps filled with the last price."""
    from core import feed
    prices, last = [], None
    for point in feed.load_days(math.ceil(days) + 5, live_tail=False):
        last = point.price if point.price is not None else last
        if last is not None:
            prices.append(last)
    return prices


def main(argv: list[str] | None = None) -> int:
    from core.trace_replay import SOURCE, load_jobs
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--idle", action="store_true",
                        help="price idle accelerators instead")
    parser.add_argument("--limits", type=float, nargs="+",
                        default=[0.6, 0.7, 0.85])
    parser.add_argument("--shares", type=float, nargs="+", default=[0.65])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--gpus", type=int, default=256)
    parser.add_argument("--days", type=float, default=16)
    parser.add_argument("--loads", type=float, nargs="+", default=[1.2])
    parser.add_argument("--memory-bound", type=float, nargs="+", default=[0.0],
                        help="share of jobs that are memory-bound")
    parser.add_argument("--cut", type=float, nargs=3, default=None,
                        metavar=("FROM_HOUR", "TO_HOUR", "SHARE"),
                        help="drop the limit to SHARE between two hours")
    parser.add_argument("--flexible", type=float, default=0.0,
                        help="share of jobs that may wait a day for "
                             "cheaper power")
    parser.add_argument("--policies", nargs="+", choices=list(POLICIES),
                        default=list(POLICIES))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.idle:
        prices = _market_prices(395)
        print(json.dumps({"half_hours": len(prices),
                          "mean_price": statistics.fmean(prices),
                          "rows": idle_table(prices)}, indent=1))
        return 0
    prices = _market_prices(args.days + 5)
    rows = compare(load_jobs(), prices, [
        Scenario(gpus=args.gpus, limit_share=limit, seed=seed, days=args.days,
                 load=load, cappable_share=share, memory_bound_share=mixed,
                 cut=tuple(args.cut) if args.cut else None,
                 flexible_share=args.flexible)
        for load in args.loads for mixed in args.memory_bound
        for share in args.shares for limit in args.limits
        for seed in range(1, args.seeds + 1)],
        args.policies,
        args.workers)
    print(json.dumps({"summary": summarise(rows), "source": SOURCE,
                      "assumptions": ASSUMPTIONS}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
