"""Keeps the plan of a long job up to date as real prices come out.

A saved plan covers every half-hour from its start to its deadline. The past is
fixed. The rest is planned again when prices change, and the new plan is used
only if it saves enough to be worth the change. The deadline never moves.

The job is taken to have followed its plan, until someone says how much of it
is really done. Then the rest is planned again. Nothing here starts or stops it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from core import long_plan
from core.outlook import DEFAULT_RISK, RISKS, Outlook

SLOT = timedelta(minutes=30)
MOST_DAYS = 30
#: A new plan has to save at least this much, and this share of what the job
#: would cost if started at once. Smaller changes are not worth a notice.
LEAST_SAVING = 0.01
LEAST_SHARE = 0.005
#: Time kept free before the deadline, because jobs often run a little longer
#: than expected: this share of the work, but at most this share of the time
#: there is to play with.
SPARE_WORK = 0.05
SPARE_SLACK = 0.25


@dataclass
class LongJob:
    name: str
    work_hours: float
    power_kw: float
    begin: str
    slots: int
    risk: str = DEFAULT_RISK
    levels: tuple[float, ...] = ()
    restart_hours: float = 0.25
    #: What an hour of the hardware costs until the job finishes.
    hourly_cost: float = 0.0
    #: False if nobody said what an hour costs, so it is not counted.
    hourly_known: bool = False
    #: How much longer than `work_hours` the job could well take, as a share.
    miss: float = 0.0
    id: str = ""
    created: str = ""
    checked: str = ""
    status: str = "planned"
    kw: list[float] = field(default_factory=list)
    level: list[float] = field(default_factory=list)
    work: list[float] = field(default_factory=list)
    running: list[float] = field(default_factory=list)
    price: list[float] = field(default_factory=list)
    low: list[float] = field(default_factory=list)
    high: list[float] = field(default_factory=list)
    estimated: list[bool] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    unseen: int = 0
    #: Hours of work that will not be done by the deadline, if it is too late.
    short: float = 0.0
    #: The saved device, model setup and dataset, if this trains one here.
    training: dict | None = None
    #: The training run that follows this plan.
    run_id: str = ""
    #: When the run started, if that was before the plan's first half-hour.
    early: str = ""

    @property
    def start(self) -> datetime:
        return datetime.fromisoformat(self.begin)

    @property
    def deadline(self) -> datetime:
        return self.start + SLOT * self.slots

    def stamp(self, slot: int) -> datetime:
        return self.start + SLOT * int(slot)

    @property
    def finish(self) -> datetime:
        last = int(np.flatnonzero(np.array(self.running) > 0)[-1])
        return self.stamp(last) + SLOT * self.running[last]

    def as_dict(self) -> dict:
        return asdict(self)


def next_slot(now: datetime) -> datetime:
    now = now.astimezone(timezone.utc)
    return now.replace(minute=30 if now.minute >= 30 else 0, second=0,
                       microsecond=0) + SLOT


def _number(given: dict, key: str, least: float, most: float,
            default: float | None = None) -> float:
    value = given.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    if not least <= value <= most:  # also refuses NaN
        raise ValueError(f"{key} must be from {least:g} to {most:g}")
    return float(value)


def read_request(given: object, now: datetime) -> LongJob:
    """A job from a request, not planned yet."""
    if not isinstance(given, dict):
        raise ValueError("the request must be a JSON object")
    known = {"name", "work_hours", "power_kw", "days", "risk", "power_levels",
             "restart_minutes", "hourly_cost"}
    if set(given) - known:
        raise ValueError(f"unknown fields: {', '.join(sorted(set(given) - known))}")
    name = given.get("name", "Long job")
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError("name must be 1 to 80 characters")
    risk = given.get("risk", DEFAULT_RISK)
    if risk not in RISKS:
        raise ValueError(f"risk must be one of {', '.join(RISKS)}")
    levels = given.get("power_levels", [])
    if (not isinstance(levels, list) or len(levels) > 5
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not 0.5 <= x <= 1 for x in levels)):
        raise ValueError("power_levels must be up to 5 numbers from 0.5 to 1")
    days = _number(given, "days", 0.25, MOST_DAYS)
    return LongJob(
        name=name.strip(), work_hours=_number(given, "work_hours", 0.5, MOST_DAYS * 24),
        power_kw=_number(given, "power_kw", 0.001, 1_000_000),
        begin=next_slot(now).isoformat(), slots=max(1, int(days * 48)), risk=risk,
        levels=tuple(float(x) for x in levels),
        restart_hours=_number(given, "restart_minutes", 0, 29, 15) / 60,
        hourly_cost=(_number(given, "hourly_cost", 0, 1_000_000)
                     if given.get("hourly_cost") is not None else 0.0),
        hourly_known=given.get("hourly_cost") is not None)


def spare_slots(work: float, slots: int, miss: float = 0.0) -> int:
    """Half-hours to keep free before a deadline `slots` away, for a job that could
    well take `miss` longer than `work`."""
    slack = slots * 0.5 - work
    return max(0, int(2 * min(max(0.5, max(SPARE_WORK, miss) * work), SPARE_SLACK * slack)))


def cheapest(prices: np.ndarray, work: float, job: LongJob, state: str
             ) -> long_plan.LongPlan | None:
    """The cheapest plan for the rest of a job, electricity and hardware time
    together. Running straight away is always one of the options, and is picked
    unless waiting saves a little."""
    prices = prices[:len(prices) - spare_slots(work, len(prices), job.miss)]
    options = [len(prices)]
    if job.hourly_cost:
        first = int(np.ceil(work / 0.5))
        options += [first + extra for extra in (0, 1, 2, 4, 8, 16, 32)]
        options += list(range(first, len(prices), 48))
    found, now = [], None
    for end in sorted({end for end in options if end <= len(prices)}):
        plan = long_plan.plan(prices[:end], work, job.power_kw, levels=job.levels,
                              restart_hours=job.restart_hours, state=state)
        if plan is not None:
            found.append(plan)
    if state != "paused" and work <= len(prices) * 0.5 + 1e-9:
        now = long_plan.run_now(prices, work, job.power_kw)
        found.append(now)
    if not found:
        return None

    def total(plan: long_plan.LongPlan) -> float:
        return (plan.cost(prices)
                + job.hourly_cost * 0.5 * (plan.finish_slot + 1))

    best = min(found, key=total)
    if now is not None and total(now) - total(best) < little(total(now)):
        return now
    return best


def little(cost: float) -> float:
    """A saving too small to wait for, on a job that costs this much."""
    return min(LEAST_SAVING / 2, LEAST_SHARE * abs(cost))


def spread_out(plan: long_plan.LongPlan, slots: int) -> dict[str, np.ndarray]:
    return {name: np.concatenate([getattr(plan, name),
                                  np.zeros(slots - len(plan.kw))])
            for name in ("kw", "level", "work", "running")}


def electricity(kw, prices) -> float:
    return float((np.asarray(kw) * np.asarray(prices)).sum()) * 0.5 / 1000


def at_once(job: LongJob) -> float:
    """Electricity cost of the same work started at once at full power."""
    plan = long_plan.run_now(np.array(job.price), job.work_hours, job.power_kw)
    return electricity(plan.kw, job.price)


def _use_prices(job: LongJob, month: Outlook, published: dict[datetime, float]
                ) -> tuple[np.ndarray, int]:
    """Put the latest prices on the job. Returns the prices to plan with, and
    the job's first slot that `month` covers."""
    offset = int((job.start - month.start) / SLOT)
    first = max(0, -offset)
    if offset + job.slots > len(month):
        raise ValueError("the prices do not reach the deadline")
    if not job.price:
        job.price, job.low, job.high = ([0.0] * job.slots for _ in range(3))
        job.estimated = [True] * job.slots
    planning = np.array(job.price, dtype=float)
    raised = month.for_planning(job.risk)
    for slot in range(job.slots):
        if slot >= first:
            at = slot + offset
            job.price[slot], job.low[slot], job.high[slot], job.estimated[slot] = (
                float(month.price[at]), float(month.low[at]), float(month.high[at]),
                bool(month.estimated[at]))
            planning[slot] = raised[at]
        elif job.estimated[slot]:
            real = published.get(job.stamp(slot).replace(minute=0))
            if real is not None:
                job.price[slot] = job.low[slot] = job.high[slot] = float(real)
                job.estimated[slot] = False
                planning[slot] = real
    return planning, first


def due(job: LongJob, now: datetime) -> float:
    """Hours of work the plan has done by now."""
    at = min(job.slots, max(0.0, (now - job.start) / SLOT))
    whole = int(at)
    return (sum(job.work[:whole])
            + (job.work[whole] * (at - whole) if whole < job.slots else 0.0))


def make(job: LongJob, month: Outlook, now: datetime) -> LongJob:
    """Plan a new job."""
    planning, _ = _use_prices(job, month, {})
    plan = cheapest(planning, job.work_hours, job, "not started")
    if plan is None:
        raise ValueError(f"{job.work_hours:g} hours of work does not fit in "
                         f"{job.slots / 2:g} hours")
    for name, values in spread_out(plan, job.slots).items():
        setattr(job, name, values.tolist())
    job.created = job.checked = now.astimezone(timezone.utc).isoformat()
    return job


def update(job: LongJob, month: Outlook, published: dict[datetime, float],
           now: datetime) -> dict | None:
    """Bring a job up to date. Returns the change if its plan was changed."""
    before, was_estimate = np.array(job.price), np.array(job.estimated)
    planning, _ = _use_prices(job, month, published)
    job.checked = now.astimezone(timezone.utc).isoformat()
    fixed = min(job.slots, max(0, int((next_slot(now) - job.start) / SLOT)))
    if now.astimezone(timezone.utc) >= job.finish:
        job.status = "finished"
        return None
    left = job.work_hours - sum(job.work[:fixed])
    if left < 1e-6 or fixed >= job.slots:
        return None
    state = ("not started" if not any(job.running[:fixed])
             else "running" if job.running[fixed - 1] > 0 else "paused")
    plan = cheapest(planning[fixed:], left, job, state)
    if plan is None:
        return None
    old = {name: np.array(getattr(job, name)[fixed:])
           for name in ("kw", "level", "work", "running")}
    new = spread_out(plan, job.slots - fixed)
    last = int(np.flatnonzero(old["running"] > 0)[-1])
    saved = (electricity(old["kw"] - new["kw"], planning[fixed:])
             + job.hourly_cost * 0.5 * (last - plan.finish_slot))
    if saved < max(LEAST_SAVING, LEAST_SHARE * abs(at_once(job))):
        return None
    came_out = was_estimate & ~np.array(job.estimated)
    finish = job.finish
    for name, values in new.items():
        setattr(job, name, getattr(job, name)[:fixed] + values.tolist())
    change = {
        "at": job.checked, "saved": round(saved, 4),
        "moved_hours": round(float(np.maximum(0, new["work"] - old["work"]).sum()), 2),
        "finish_before": finish.isoformat(), "finish": job.finish.isoformat(),
        "published_slots": int(came_out.sum()),
        "price_gap": (round(float((np.array(job.price) - before)[came_out].mean()), 2)
                      if came_out.any() else None),
    }
    job.changes.append(change)
    job.unseen += 1
    return change


def _set_past(job: LongJob, fixed: int, total: float) -> None:
    """Make the half-hours that are over add up to the work really done."""
    planned = sum(job.work[:fixed])
    if total <= 0:
        for name in ("kw", "level", "work", "running"):
            getattr(job, name)[:fixed] = [0.0] * fixed
    elif planned > 0:
        job.work[:fixed] = [hours * total / planned for hours in job.work[:fixed]]
    else:  # it ran when the plan did not, so take it to have just done so
        count = min(fixed, int(np.ceil(total / 0.5)))
        for name, value in (("kw", job.power_kw), ("level", 1.0),
                            ("work", total / count), ("running", 1.0)):
            getattr(job, name)[fixed - count:fixed] = [value] * count


def report(job: LongJob, done: float, month: Outlook,
           published: dict[datetime, float], now: datetime) -> dict | None:
    """Plan the rest again from the hours of work really done so far. Returns
    the change, or None if there was nothing to correct.

    If the rest no longer fits before the deadline, it runs without pauses at
    full power, and `short` says how much will be left."""
    now = now.astimezone(timezone.utc)
    if job.status == "stopped":
        raise ValueError("this plan is no longer kept up to date")
    if now >= job.deadline:
        raise ValueError("the deadline has passed")
    if not 0 <= done <= job.work_hours:  # also refuses NaN
        raise ValueError(f"hours done must be from 0 to {job.work_hours:g}")
    fixed = min(job.slots, max(0, int((next_slot(now) - job.start) / SLOT)))
    expected = due(job, now)
    if abs(done - expected) < 0.01:
        return None
    if not fixed:
        raise ValueError("the plan has not started yet")
    planning, _ = _use_prices(job, month, published)
    finish, old = job.finish, np.array(job.work[fixed:])
    # The half-hour now under way is taken to carry on, if the job has begun.
    rest = sum(job.work[:fixed]) - expected if done else 0.0
    total = min(job.work_hours, done + rest)
    _set_past(job, fixed, total)
    left, slots = job.work_hours - total, job.slots - fixed
    job.short, job.status = 0.0, "planned"
    if left < 1e-6:
        new = {name: np.zeros(slots) for name in ("kw", "level", "work", "running")}
        job.status = "finished"
    else:
        state = ("not started" if not total
                 else "running" if job.running[fixed - 1] > 0 else "paused")
        plan = cheapest(planning[fixed:], left, job, state) if slots else None
        if plan is not None:
            new = spread_out(plan, slots)
        else:
            if state == "paused":
                left += job.restart_hours
            job.short = left - slots / 2
            new = {"kw": np.full(slots, job.power_kw), "level": np.ones(slots),
                   "work": np.full(slots, 0.5), "running": np.ones(slots)}
    for name, values in new.items():
        setattr(job, name, getattr(job, name)[:fixed] + values.tolist())
    job.checked = now.isoformat()
    change = {
        "at": job.checked, "saved": 0.0, "reported": round(done, 2),
        "due": round(expected, 2), "short": round(job.short, 2),
        "moved_hours": round(float(np.maximum(0, new["work"] - old).sum()), 2),
        "finish_before": finish.isoformat(), "finish": job.finish.isoformat(),
        "published_slots": 0, "price_gap": None,
    }
    job.changes.append(change)
    return change
