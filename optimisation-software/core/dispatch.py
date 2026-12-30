"""Decide what a cluster should run right now, under a power limit.

`decide` looks at the queue, the running jobs, the site's power limit and the
price, and returns what to start, hold, pause and slow down. It keeps no
state and touches nothing, so the replay (`core/cluster_replay.py`), the
example day on the Control page and the real controller (`control/`) all call
the same function.

A site with a fixed power limit usually cannot run every accelerator flat
out. Throughput falls more slowly than power (`core/power_modes.py`), so
running more jobs, each slightly slower, does more work for the same
megawatts. The steps are:

1. Get under the limit. Slow jobs down first, then pause the least important
   jobs that can resume from a checkpoint. A job that cannot resume is never
   stopped; any excess left is reported as `shortfall_kw`.
2. Start waiting jobs, most important first. The first job that does not fit
   gets a reservation, and later jobs start early only if they do not delay it
   (EASY backfill, the usual Slurm behaviour).
3. Hand out the power left over, to the jobs that gain most work per kW.

A job may wait for cheaper power only if its owner said so and gave it a
deadline, and only when the electricity saved is worth more than the
accelerators standing idle.

A job can also bring its own plan: when to run, and at what power. It is held,
paused and slowed to match. The site's limit still comes first, and a job stops
following its plan while doing so would miss its deadline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from core import power_modes

PERIOD_HOURS = 0.5
FULL_POWER = (1.0,)
DEFAULT_CAPS = (1.0, 0.85, 0.7, 0.6)
_EPS = 1e-9
#: Part of a job's plan: when it starts, when it ends and its power cap.
Stretch = tuple[datetime, datetime, float]


@dataclass(frozen=True)
class ClusterJob:
    """One job as the scheduler sees it. `power_kw` is what it draws at the
    meter at full power, cooling included."""

    job_id: str
    gpus: int
    power_kw: float
    #: Expected hours left at full power. Usually the user's time limit.
    hours_left: float
    submitted: datetime
    priority: int = 0
    deadline: datetime | None = None
    profile: str = "compute_bound"
    #: Can be stopped and later resume from where it was.
    checkpointable: bool = False
    #: May wait for cheaper power. Needs a deadline.
    flexible: bool = False
    #: Power can be limited while it runs.
    cappable: bool = True
    #: False for jobs whose owner did not opt in. They count towards power but
    #: are never touched.
    managed: bool = True
    running: bool = False
    started: datetime | None = None
    cap: float = 1.0
    restart_hours: float = 0.25
    #: How much of the job's power follows the accelerator limit. The rest is
    #: host, network and fans.
    cappable_share: float = power_modes.DEFAULT_CAPPABLE_SHARE
    #: Extra site power this job will need at its lowest cap, at each step
    #: ahead, when its coming sections are known. A job starts only if every
    #: step fits. Empty means unknown, and only the present is checked.
    ahead_kw: tuple[float, ...] = ()
    #: The saved plan its owner asked for, and when that plan runs it.
    plan_id: str = ""
    plan: tuple[Stretch, ...] = ()

    def __post_init__(self) -> None:
        if not self.job_id:
            raise ValueError("job_id is required")
        if self.gpus < 0:
            raise ValueError("gpus cannot be negative")
        for name in ("power_kw", "hours_left", "restart_hours"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.profile not in power_modes.CURVES:
            raise ValueError(
                f"profile must be one of {sorted(power_modes.CURVES)}")


@dataclass(frozen=True)
class ClusterState:
    now: datetime
    gpus: int
    #: The most the site may draw now. None means no limit.
    limit_kw: float | None
    jobs: tuple[ClusterJob, ...]
    #: Drawn whatever runs: storage, network, other tenants.
    base_load_kw: float = 0.0
    #: Drawn by each accelerator that has no job.
    idle_gpu_kw: float = 0.0
    #: Price per MWh for each half-hour, starting with the current one.
    prices: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class Policy:
    caps: tuple[float, ...] = DEFAULT_CAPS
    backfill: bool = True
    #: Lets flexible jobs wait for cheaper power.
    use_price: bool = True
    #: Lets running flexible jobs pause for cheaper power.
    pause_for_price: bool = True
    #: What one idle accelerator hour costs, in the price's currency.
    gpu_hour_value: float = 0.0
    #: A job is not paused for price until it has run this long.
    min_run_hours: float = 1.0
    #: Ignore price savings smaller than this share of the job's cost.
    min_saving: float = 0.05
    #: How far down the queue to look for backfill (Slurm's
    #: bf_max_job_test does the same).
    queue_depth: int = 500

    def __post_init__(self) -> None:
        if not self.caps or max(self.caps) > 1:
            raise ValueError("caps must be between 0 and 1")
        if self.gpu_hour_value < 0 or not math.isfinite(self.gpu_hour_value):
            raise ValueError("gpu_hour_value must be finite and non-negative")


@dataclass
class Decision:
    #: Every job that should be running after this, and its power cap.
    run: dict[str, float] = field(default_factory=dict)
    start: list[str] = field(default_factory=list)
    pause: list[str] = field(default_factory=list)
    hold: list[str] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)
    power_kw: float = 0.0
    #: Power still over the limit that no allowed action can remove.
    shortfall_kw: float = 0.0


_FACTORS: dict[tuple[str, float, float], tuple[float, float]] = {}


def factors(job: ClusterJob, cap: float) -> tuple[float, float]:
    """(throughput, power) relative to full power, cached for the replay."""
    key = (job.profile, job.cappable_share, cap)
    if key not in _FACTORS:
        mode = power_modes.power_mode(cap, job.profile,
                                      cappable_share=job.cappable_share)
        _FACTORS[key] = (mode.throughput, mode.power_factor)
    return _FACTORS[key]


def job_power(job: ClusterJob, cap: float) -> float:
    return job.power_kw * factors(job, cap)[1]


def wait_saving(job: ClusterJob, now: datetime,
                prices: tuple[float | None, ...], policy: Policy
                ) -> tuple[float, float]:
    """(hours to wait, money saved) for the best later start.

    Zero saved means start now. The cost of idle accelerators, and of the
    restart when the job is already running, is already taken off."""
    if (not job.flexible or job.deadline is None or job.hours_left <= 0
            or not prices):
        return 0.0, 0.0
    overhead = job.restart_hours if job.running else 0.0

    def cost(start: int, hours: float) -> float | None:
        total, index = 0.0, start
        while hours > _EPS:
            if index >= len(prices) or prices[index] is None:
                return None
            step = min(PERIOD_HOURS, hours)
            total += job.power_kw * step * prices[index] / 1000
            hours -= step
            index += 1
        return total

    now_cost = cost(0, job.hours_left)
    if now_cost is None:
        return 0.0, 0.0
    slack = ((job.deadline - now).total_seconds() / 3600
             - job.hours_left - overhead)
    best = (0.0, 0.0)
    for start in range(1, int(slack / PERIOD_HOURS + _EPS) + 1):
        later = cost(start, job.hours_left + overhead)
        if later is None:
            break
        wait = start * PERIOD_HOURS
        saved = now_cost - later - (
            policy.gpu_hour_value * job.gpus * (wait + overhead))
        if saved > best[1] + _EPS and saved > policy.min_saving * abs(now_cost):
            best = (wait, saved)
    return best


def _hours(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / 3600


def plan_finish(job: ClusterJob, now: datetime) -> datetime:
    """When the job would finish if it kept to its plan from now on. Work left
    over when the plan ends is done straight after it, at full power."""
    left, clock, running = job.hours_left, now, job.running
    for start, end, cap in job.plan:
        if end <= clock:
            continue
        begin = max(start, clock)
        if running and begin > clock:
            left += job.restart_hours
        speed = factors(job, cap if job.cappable else 1.0)[0]
        if left <= _hours(begin, end) * speed:
            return begin + timedelta(hours=left / speed)
        left -= _hours(begin, end) * speed
        clock, running = end, True
    return clock + timedelta(hours=left)


def planned(job: ClusterJob, now: datetime) -> tuple[float, datetime | None]:
    """The most power the plan gives the job now, or 0 and when it next runs.

    It is full power when there is nothing to follow: no plan, a plan that is
    over, or one that would now miss the deadline."""
    if (not job.plan or now >= job.plan[-1][1]
            or (job.deadline is not None
                and plan_finish(job, now) > job.deadline)):
        return 1.0, None
    for start, end, cap in job.plan:
        if start <= now < end:
            return (cap if job.cappable else 1.0), None
        if start > now:
            if job.running and (not job.checkpointable
                                or _hours(now, start) <= job.restart_hours):
                return 1.0, None  # stopping would gain nothing
            return 0.0, start
    return 1.0, None


def _lowest_cap(job: ClusterJob, policy: Policy) -> float:
    if not job.managed:
        return job.cap
    return min(policy.caps) if job.cappable else 1.0


def _is_urgent(job: ClusterJob, now: datetime, cap: float) -> bool:
    """Whether running at `cap` would miss the job's deadline."""
    if job.deadline is None:
        return False
    hours = job.hours_left / factors(job, cap)[0]
    return now + timedelta(hours=hours) > job.deadline


def _clock(when: datetime) -> str:
    when = when.astimezone(timezone.utc)
    return f"{when:%H:%M} on {when.day} {when:%b} UTC"


def _queue_key(job: ClusterJob) -> tuple:
    return (-job.priority, job.submitted, job.job_id)


def decide(state: ClusterState, policy: Policy = Policy()) -> Decision:
    decision = Decision()
    limit = math.inf if state.limit_kw is None else state.limit_kw
    by_id = {job.job_id: job for job in state.jobs}
    if len(by_id) != len(state.jobs):
        raise ValueError("job IDs must be unique")
    low = {job.job_id: _lowest_cap(job, policy) for job in state.jobs}
    #: Jobs with a plan: the most power it allows now, and when it next runs.
    plans = {job.job_id: planned(job, state.now) for job in state.jobs
             if job.plan and job.managed}
    for job_id, (cap, _) in plans.items():
        if cap:
            low[job_id] = min(low[job_id], cap)

    running = [job for job in state.jobs if job.running]
    free = state.gpus - sum(job.gpus for job in running)

    def added(job: ClusterJob) -> float:
        """Extra site power if this job runs as slowly as allowed."""
        return job_power(job, low[job.job_id]) - job.gpus * state.idle_gpu_kw

    # The least the site can draw with everything that is running now.
    power = (state.base_load_kw + state.gpus * state.idle_gpu_kw
             + sum(added(job) for job in running))

    # 1a. Pause running jobs that are better off later.
    waiting = [job for job in state.jobs if not job.running and job.managed]
    for job in list(running):
        until = plans.get(job.job_id, (1.0, None))[1]
        if until is not None:
            running.remove(job)
            power -= added(job)
            free += job.gpus
            decision.pause.append(job.job_id)
            decision.reasons[job.job_id] = f"planned pause until {_clock(until)}"
    if policy.use_price and policy.pause_for_price:
        for job in list(running):
            if (not (job.managed and job.checkpointable and job.flexible)
                    or job.job_id in plans):
                continue
            if (job.started is not None and
                    (state.now - job.started).total_seconds() / 3600
                    < policy.min_run_hours):
                continue
            wait, saved = wait_saving(job, state.now, state.prices, policy)
            if saved > 0:
                running.remove(job)
                power -= added(job)
                free += job.gpus
                decision.pause.append(job.job_id)
                decision.reasons[job.job_id] = (
                    f"cheaper power in {wait:g} h saves {saved:.2f}")

    # 1b. Pause for the limit, least important and newest first.
    if power > limit + _EPS:
        stoppable = sorted(
            (job for job in running if job.managed and job.checkpointable),
            key=lambda job: (job.priority,
                             _is_urgent(job, state.now, 1.0),
                             -(job.started or job.submitted).timestamp()))
        stopped = []
        for job in stoppable:
            if power <= limit + _EPS:
                break
            stopped.append(job)
            power -= added(job)
        # A large job stopped last can leave room for smaller ones stopped
        # before it, so those carry on.
        for job in reversed(list(stopped)):
            if power + added(job) <= limit + _EPS:
                stopped.remove(job)
                power += added(job)
        for job in stopped:
            running.remove(job)
            free += job.gpus
            decision.pause.append(job.job_id)
            decision.reasons[job.job_id] = "site power limit"
        decision.shortfall_kw = max(0.0, power - limit)

    # 2. Start waiting jobs, with a reservation for the first that is stuck.
    keep = {job.job_id: job for job in running}
    steps = max((len(job.ahead_kw) for job in state.jobs), default=0)
    ahead = [state.base_load_kw + state.gpus * state.idle_gpu_kw
             + sum(job.ahead_kw[step] for job in running
                   if step < len(job.ahead_kw)) for step in range(steps)]
    reservation: tuple[float, float, float] | None = None
    waiting.sort(key=_queue_key)
    for depth, job in enumerate(waiting):
        need = added(job)
        until = plans.get(job.job_id, (1.0, None))[1]
        if until is not None:
            decision.hold.append(job.job_id)
            decision.reasons[job.job_id] = f"planned to run from {_clock(until)}"
            continue
        if policy.use_price and job.job_id not in plans:
            wait, saved = wait_saving(job, state.now, state.prices, policy)
            if saved > 0:
                decision.hold.append(job.job_id)
                decision.reasons[job.job_id] = (
                    f"cheaper power in {wait:g} h saves {saved:.2f}")
                continue
        fits = (job.gpus <= free and power + need <= limit + _EPS
                and all(there + kw <= limit + _EPS
                        for there, kw in zip(ahead, job.ahead_kw)))
        hours = job.hours_left / factors(job, low[job.job_id])[0]
        if fits and reservation is not None:
            shadow, spare_gpus, spare_kw = reservation
            if hours > shadow + _EPS:
                fits = job.gpus <= spare_gpus and need <= spare_kw + _EPS
                if fits:
                    reservation = (shadow, spare_gpus - job.gpus,
                                   spare_kw - need)
        if fits:
            keep[job.job_id] = job
            for step, kw in enumerate(job.ahead_kw):
                ahead[step] += kw
            free -= job.gpus
            power += need
            decision.start.append(job.job_id)
            continue
        decision.hold.append(job.job_id)
        decision.reasons[job.job_id] = (
            "waiting for accelerators" if job.gpus > free
            else "site power limit" if power + need > limit + _EPS
            else "would delay a job ahead of it")
        if job.gpus > state.gpus:
            decision.reasons[job.job_id] = "needs more accelerators than the site has"
            continue
        if reservation is None:
            if not policy.backfill:
                for later in waiting[depth + 1:]:
                    decision.hold.append(later.job_id)
                    decision.reasons[later.job_id] = "queued behind another job"
                break
            reservation = _reserve(job, need, keep.values(), free,
                                   limit - power, low, added)
        if depth >= policy.queue_depth:
            for later in waiting[depth + 1:]:
                decision.hold.append(later.job_id)
                decision.reasons[later.job_id] = "waiting for accelerators"
            break

    # 3. Hand out what is left, most work per kW first.
    caps = {job_id: low[job_id] for job_id in keep}
    power = _raise_caps(keep, caps, power, limit, state, policy, plans)
    for job_id in plans.keys() & caps.keys():
        job = by_id[job_id]
        if state.now >= job.plan[-1][1]:
            decision.reasons[job_id] = "its plan has ended and there is work left"
        elif (job.deadline is not None
              and plan_finish(job, state.now) > job.deadline):
            decision.reasons[job_id] = (
                "not following its plan, which would miss the deadline")
        else:
            decision.reasons[job_id] = "following its plan"
    decision.run = caps
    decision.power_kw = power
    return decision


def _reserve(job, need, running, free, headroom, low, added
             ) -> tuple[float, float, float]:
    """When the stuck job could start, and what is spare at that moment."""
    ends = sorted(
        ((other.hours_left / factors(other, low[other.job_id])[0]
          if other.managed else other.hours_left),
         other.gpus, added(other)) for other in running)
    at = 0.0
    for hours, gpus, kw in ends:
        if free >= job.gpus and headroom + _EPS >= need:
            break
        at, free, headroom = hours, free + gpus, headroom + kw
    if free < job.gpus or headroom + _EPS < need:
        # It cannot run under the present limit at all, so it must not block
        # the queue while the limit lasts.
        return math.inf, 0, 0.0
    return at, free - job.gpus, headroom - need


def _raise_caps(keep: dict[str, ClusterJob], caps: dict[str, float],
                power: float, limit: float, state: ClusterState,
                policy: Policy, plans: dict[str, tuple]) -> float:
    usual = sorted(set(policy.caps))
    price = state.prices[0] if state.prices else None
    steps = []
    for job_id, job in keep.items():
        if not job.managed or not job.cappable:
            continue
        # Priority first, then jobs that would otherwise miss a deadline.
        rank = (-job.priority, not _is_urgent(job, state.now, caps[job_id]))
        levels = usual
        if job_id in plans:
            top = plans[job_id][0]
            levels = sorted({cap for cap in usual if cap < top} | {top})
        for index, (lower, upper) in enumerate(zip(levels, levels[1:])):
            t0, p0 = factors(job, lower)
            t1, p1 = factors(job, upper)
            kw = job.power_kw * (p1 - p0)
            work = job.gpus * (t1 - t0)
            if (policy.gpu_hour_value > 0 and price is not None
                    and rank[1] and job_id not in plans
                    and work * policy.gpu_hour_value < kw * price / 1000):
                break  # the extra work is worth less than the power
            steps.append((*rank, -(work / kw if kw > 0 else math.inf),
                          index, job.submitted, job_id, lower, upper, kw))
    steps.sort(key=lambda step: step[:6])
    for *_, job_id, lower, upper, kw in steps:
        if caps[job_id] == lower and power + kw <= limit + _EPS:
            caps[job_id] = upper
            power += kw
    return power
