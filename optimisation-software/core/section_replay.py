"""Does knowing a job's sections help a site that is short of power?

`core/cluster_replay.py` gives every job a constant power draw. Here the draw
changes from section to section, so power one job is not using can go to
another. Each scheduler sees the same jobs and the same limit:

    fixed limit         every accelerator capped at one level, and full power
                        set aside for every job
    same limit, metered one limit for every accelerator, moved every five
                        minutes so the site just fits. It reads what each job
                        draws, and knows nothing about what comes next
    this scheduler      `core/dispatch.decide`, told only each job's peak
    ... metered         the same, told what each job draws now
    ... sections        the same, also told each job's coming sections

"same limit, metered" is the one to beat.

Arrivals and lengths come from the Philly trace. Sections and power curves are
ESTIMATED, not measured. The site never goes over its limit here, because
each job is held to the watts it was given until the next pass.

    python -m core.section_replay
    python -m core.section_replay --timing asked     # poor section timing
    python -m core.section_replay --important 0.1    # some jobs matter more
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from core import power_modes
from core.cluster_replay import (IDLE_KW_PER_GPU, KW_PER_GPU, PUE, TICK_HOURS,
                                 WARM_UP_DAYS, ReplayJob, Scenario, sample_jobs)
from core.dispatch import DEFAULT_CAPS, ClusterJob, ClusterState, Policy, decide
from core.sections import DEFAULT_PROFILES, POWER_PROFILES
from core.workload_types import WorkloadType

BUSY_KW = KW_PER_GPU * PUE
IDLE_KW = IDLE_KW_PER_GPU * PUE
LOWEST = min(DEFAULT_CAPS)
RESTART_HOURS = 0.25
#: How far ahead sections are looked at, in five-minute steps.
STEPS_AHEAD = 24
#: Training is assumed to stop and evaluate about this often.
EVALUATE_EVERY_HOURS = 2

METERED = "same limit, metered"
SCHEDULERS = ("fixed limit 85%", "fixed limit 70%", "fixed limit 60%", METERED,
              "this scheduler", "this scheduler, metered",
              "this scheduler, sections")
TIMINGS = ("exact", "rough", "asked")
QUEUES = {
    "training": (WorkloadType.AI_TRAINING,),
    "mixed": (WorkloadType.AI_TRAINING, WorkloadType.AI_TRAINING,
              WorkloadType.AI_INFERENCE, WorkloadType.DATA_PROCESSING),
    #: No sections at all, as in `core/cluster_replay.py`.
    "steady": (WorkloadType.CUSTOM,),
}


@dataclass(frozen=True)
class Part:
    """A stretch of a job that draws the same power throughout."""

    end: float
    #: Power against the job's own peak.
    draw: float
    curve: str


def lay_out(kind: WorkloadType, hours: float) -> list[Part]:
    """The job's sections in order, from the app's estimated profiles."""
    curve = POWER_PROFILES.get(kind, "compute_bound" if kind is WorkloadType.CUSTOM
                               else "mixed")
    phases = list(DEFAULT_PROFILES[kind])
    peak = max(phase.coefficient for phase in phases)
    rows = [(phase.share * hours, phase) for phase in phases]
    if kind is WorkloadType.AI_TRAINING:
        rounds = max(1, round(hours / EVALUATE_EVERY_HOURS))
        rows = rows[:1] + [(length / rounds, phase) for _ in range(rounds)
                           for length, phase in rows[1:]]
    parts, at = [], 0.0
    for length, phase in rows:
        at += length
        parts.append(Part(at, phase.coefficient / peak, phase.power_profile or curve))
    parts[-1] = replace(parts[-1], end=hours)
    return parts


def _speeds(curve: str) -> list[float]:
    """Speed for each thousandth of power. Below the curve's lowest point it
    is taken to fall in proportion."""
    points = power_modes.CURVES[curve]
    low, speed = points[0]
    return [power_modes.throughput_at(i / 1000, points) if i / 1000 >= low
            else speed * i / 1000 / low for i in range(1001)]


_SPEED = {curve: _speeds(curve) for curve in power_modes.CURVES}


def _speed(cap: float, curve: str) -> float:
    return _SPEED[curve][max(20, min(1000, int(cap * 1000 + 0.5)))]


def run(jobs: list[ReplayJob], scenario: Scenario, name: str, *,
        queue: str = "training", timing: str = "exact",
        important: float = 0.0) -> dict:
    """Run one scheduler. `timing` is how well it knows when sections change:
    `exact`, `rough` (up to 25% out) or `asked` (laid over the hours the user
    asked for, which are one to three times too long)."""
    if name not in SCHEDULERS or timing not in TIMINGS:
        raise ValueError("unknown scheduler or timing")
    rng = random.Random(scenario.seed + 77)
    parts = {job.job_id: lay_out(rng.choice(QUEUES[queue]), job.hours) for job in jobs}
    ends = {key: [part.end for part in value] for key, value in parts.items()}
    chosen = {job.job_id for job in jobs if rng.random() < important}
    error = {job.job_id: rng.uniform(0.75, 1.25) for job in jobs}
    total = {job.job_id: job.hours for job in jobs}
    asked = {job.job_id: job.hours * job.guess for job in jobs}

    fixed = float(name.split()[-1].rstrip("%")) / 100 if name.startswith("fixed") else None
    told_peak = fixed is not None or name == "this scheduler"
    policy = Policy(caps=((fixed,) if fixed else (LOWEST,) if name == METERED
                          else DEFAULT_CAPS), use_price=False)
    share = scenario.cappable_share

    def power(cap: float) -> float:
        return 1 - share + share * cap

    def part_at(key: str, position: float) -> Part:
        return parts[key][min(bisect_right(ends[key], position + 1e-9),
                              len(ends[key]) - 1)]

    def coming(key: str, gpus: int, hours_left: float) -> tuple[float, ...]:
        """Extra site power at the lowest cap for each step ahead."""
        out = []
        # A job rarely runs at full speed, so it moves on a little slower.
        for step in range(1, STEPS_AHEAD + 1):
            if step * TICK_HOURS > hours_left:
                out.append(0.0)
                continue
            moved = step * TICK_HOURS * 0.8
            if timing == "asked":
                position = (done[key] + moved) * total[key] / asked[key]
            else:
                position = done[key] + moved * (error[key] if timing == "rough" else 1)
            draw = part_at(key, min(position, total[key])).draw
            if timing == "asked" and step <= 2:
                draw = max(draw, part_at(key, done[key]).draw)
            out.append(gpus * (BUSY_KW * draw * power(LOWEST) - IDLE_KW))
        return tuple(out)

    origin = datetime(2026, 1, 5, tzinfo=timezone.utc)
    done: dict[str, float] = {}
    active: dict[str, ClusterJob] = {}
    started: dict[str, float] = {}
    finished: dict[str, float] = {}
    arriving = pauses = 0
    work = energy = over_hours = 0.0

    for tick in range(round(scenario.days * 24 / TICK_HOURS)):
        hour = tick * TICK_HOURS
        now, limit = origin + timedelta(hours=hour), scenario.limit_at(hour)
        while arriving < len(jobs) and jobs[arriving].arrives_hours <= hour + 1e-9:
            job = jobs[arriving]
            arriving += 1
            done[job.job_id] = 0.0
            active[job.job_id] = ClusterJob(
                job.job_id, job.gpus, job.gpus * BUSY_KW, asked[job.job_id], now,
                priority=int(job.job_id in chosen), profile="compute_bound",
                checkpointable=asked[job.job_id] >= 1, cappable_share=share)

        view = []
        for key, job in active.items():
            if not told_peak and (job.running or name.endswith("sections")):
                part = part_at(key, done[key])
                job = replace(job, power_kw=job.power_kw * part.draw)
                if name != METERED:
                    job = replace(job, profile=part.curve)
                if name.endswith("sections"):
                    job = replace(job, ahead_kw=coming(key, job.gpus, job.hours_left))
            view.append(job)
        decision = decide(ClusterState(now, scenario.gpus, limit, tuple(view),
                                       idle_gpu_kw=IDLE_KW), policy)
        for key in decision.pause:
            pauses += 1
            done[key] = max(0.0, done[key] - RESTART_HOURS)
            active[key] = replace(active[key], running=False, started=None)
        for key in decision.run:
            if not active[key].running:
                started.setdefault(key, hour)
                active[key] = replace(active[key], running=True, started=now)

        present = {key: part_at(key, done[key]) for key in decision.run}
        idle = IDLE_KW * (scenario.gpus - sum(active[key].gpus for key in present))

        def site_kw(caps: dict[str, float]) -> float:
            return idle + sum(active[key].gpus * BUSY_KW * present[key].draw * power(cap)
                              for key, cap in caps.items())

        def on_chip(level: float) -> dict[str, float]:
            """A chip limit does nothing to a section that draws less."""
            return {key: min(1.0, level / part.draw) for key, part in present.items()}

        if name == METERED:
            low, high = 0.2, 1.0
            caps = on_chip(1.0)
            if site_kw(caps) > limit:
                for _ in range(20):
                    middle = (low + high) / 2
                    low, high = ((middle, high) if site_kw(on_chip(middle)) <= limit
                                 else (low, middle))
                caps = on_chip(low)
        elif told_peak:
            caps = {key: min(1.0, cap / present[key].draw)
                    for key, cap in decision.run.items()}
        else:
            caps = dict(decision.run)
        drawn = site_kw(caps)
        if drawn > limit + 1e-6:
            # Jobs that cannot stop still have to fit, so everything slows.
            still = site_kw({key: 0.0 for key in caps})
            scale = max(0.05, (limit - still) / (drawn - still))
            caps = {key: cap * scale for key, cap in caps.items()}
            drawn = site_kw(caps)

        measured = hour >= WARM_UP_DAYS * 24
        for key, cap in caps.items():
            job, left, progress = active[key], TICK_HOURS, 0.0
            allowed = present[key].draw * power(cap)
            while left > 1e-12 and done[key] < total[key] - 1e-9:
                part = part_at(key, done[key])
                now_cap = (min(1.0, (fixed or decision.run[key]) / part.draw) if told_peak
                           else min(1.0, (allowed / part.draw - 1 + share) / share))
                speed = _speed(now_cap, part.curve)
                step = max(1e-9, min(left, (min(part.end, total[key]) - done[key]) / speed))
                done[key] += step * speed
                progress += step * speed
                left -= step
            if measured:
                work += progress * job.gpus
            if done[key] >= total[key] - 1e-9:
                finished[key] = hour + TICK_HOURS - left
                del active[key]
            else:
                active[key] = replace(job, hours_left=max(0.05, asked[key] - done[key]))
        if measured:
            energy += drawn * TICK_HOURS
            over_hours += TICK_HOURS * (drawn > limit + 1e-6)

    span = scenario.days * 24
    counted = [job for job in jobs if job.arrives_hours >= WARM_UP_DAYS * 24]

    def stretch(wanted: bool) -> float | None:
        """Hours from first start to finish, against the hours needed."""
        values = [(finished[job.job_id] - started[job.job_id]) / job.hours
                  for job in counted if job.job_id in finished and job.hours >= 1
                  and (job.job_id in chosen) == wanted]
        return statistics.fmean(values) if values else None

    return {
        "policy": name, "seed": scenario.seed, "queue": queue, "timing": timing,
        "limit_share": scenario.limit_share, "load": scenario.load,
        "work_gpu_hours": work, "energy_mwh": energy / 1000,
        "mean_turnaround_hours": statistics.fmean(
            finished.get(job.job_id, span) - job.arrives_hours for job in counted),
        "important_run_time": stretch(True), "other_run_time": stretch(False),
        "pauses": pauses, "hours_over_limit": over_hours,
    }


def summarise(rows: list[dict]) -> list[dict]:
    """Each scheduler against "same limit, metered" on the same samples. The
    margins are two standard errors."""
    out = []
    for key in sorted({(r["queue"], r["limit_share"], r["load"]) for r in rows}):
        group = [r for r in rows if (r["queue"], r["limit_share"], r["load"]) == key]
        base = {r["seed"]: r for r in group if r["policy"] == METERED}
        for name in SCHEDULERS:
            mine = [r for r in group if r["policy"] == name]
            if not mine:
                continue
            entry = {"queue": key[0], "limit_share": key[1], "load": key[2],
                     "policy": name, "samples": len(mine)}
            for field in ("mean_turnaround_hours", "important_run_time",
                          "other_run_time", "pauses", "hours_over_limit"):
                values = [r[field] for r in mine if r[field] is not None]
                entry[field] = statistics.fmean(values) if values else None
            if base:
                for label, gains in (
                        ("more_work_percent", [100 * (r["work_gpu_hours"] / base[r["seed"]]["work_gpu_hours"] - 1) for r in mine]),
                        ("later_finish_hours", [r["mean_turnaround_hours"] - base[r["seed"]]["mean_turnaround_hours"] for r in mine])):
                    entry[label] = statistics.fmean(gains)
                    entry[label + "_margin"] = (2 * statistics.stdev(gains) / len(gains) ** 0.5
                                                if len(gains) > 1 else None)
            out.append(entry)
    return out


_TRACE = None


def _start_worker(trace) -> None:
    global _TRACE
    _TRACE = trace


def _one(task) -> dict:
    scenario, name, options = task
    return run(sample_jobs(_TRACE, scenario), scenario, name, **options)


def main(argv: list[str] | None = None) -> int:
    from core.trace_replay import SOURCE, load_jobs
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queues", nargs="+", choices=list(QUEUES),
                        default=["training", "mixed"])
    parser.add_argument("--limits", type=float, nargs="+", default=[0.6, 0.7])
    parser.add_argument("--load", type=float, default=0.8)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--timing", choices=TIMINGS, default="rough")
    parser.add_argument("--important", type=float, default=0.0,
                        help="share of jobs that matter more")
    parser.add_argument("--schedulers", nargs="+", choices=SCHEDULERS,
                        default=list(SCHEDULERS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    tasks = [(Scenario(limit_share=limit, load=args.load, seed=seed), name,
              {"queue": queue, "timing": args.timing, "important": args.important})
             for queue in args.queues for limit in args.limits
             for seed in range(1, args.seeds + 1) for name in args.schedulers]
    with ProcessPoolExecutor(args.workers, initializer=_start_worker,
                             initargs=(load_jobs(),)) as pool:
        summary = summarise(list(pool.map(_one, tasks)))
    if args.json:
        print(json.dumps({"summary": summary, "source": SOURCE}, indent=1))
        return 0
    last = None
    for row in summary:
        if last != (row["queue"], row["limit_share"]):
            last = (row["queue"], row["limit_share"])
            print(f"\n{row['queue']} queue, limit at {row['limit_share']:.0%} of full power, "
                  f"{row['samples']} samples, section timing {args.timing}")
            print(f"{'':28}{'work':>16}{'average finish':>18}{'pauses':>9}"
                  + (f"{'important':>11}{'others':>8}" if args.important else ""))
        margin = row.get("more_work_percent_margin")
        gain = (f"{row['more_work_percent']:+.1f}%" + (f" ±{margin:.1f}" if margin else "")
                if "more_work_percent" in row else "")
        print(f"{row['policy']:28}{gain:>16}{row['mean_turnaround_hours']:16.1f} h{row['pauses']:9.0f}"
              + (f"{row['important_run_time']:10.2f}x{row['other_run_time']:7.2f}x"
                 if args.important else ""))
    print(f'\nWork is against "{METERED}". Important and others: running time '
          "against full speed." if args.important else f'\nWork is against "{METERED}".')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
