"""Capacity-aware scheduling for a portfolio of workloads.

Schedules several jobs without going over the facility's power capacity. It
maximises operator utility, then minimises carbon, cost and delay in that
order. Cost and carbon budgets are hard limits, not weights.

The answer is exact and repeatable. The search leaves out a group of schedules
only when the least it could cost, or emit, is already more than the best plan
found. If it has to try more than the configured limit it refuses rather than
falling back to a heuristic.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime

from core.energy import (EnergyDispatchResult, SiteDispatcher,
                         SiteEnergyProfile, SiteScore, dispatch_energy)
from core.evidence import WORK_UNITS
from core.planner import (PERIOD_HOURS, PlanOption, PlanningCandidate,
                          PlanningRequest, enumerate_options)

ENERGY_PRIORITIES = frozenset({"renewable", "carbon_free", "carbon", "cost"})


@dataclass(frozen=True)
class PortfolioJob:
    job_id: str
    candidates: tuple[PlanningCandidate, ...]
    earliest_start: datetime
    deadline: datetime
    work_amount: float
    work_unit: str
    utility: float
    mandatory: bool = True
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.job_id.strip():
            raise ValueError("job_id is required")
        if not self.candidates:
            raise ValueError("a portfolio job needs at least one candidate")
        if self.earliest_start.tzinfo is None or self.deadline.tzinfo is None:
            raise ValueError("job times must be timezone-aware")
        if self.deadline <= self.earliest_start:
            raise ValueError("deadline must be after earliest_start")
        if (isinstance(self.work_amount, bool)
                or not isinstance(self.work_amount, (int, float))
                or not math.isfinite(self.work_amount) or self.work_amount <= 0):
            raise ValueError("work_amount must be finite and positive")
        if self.work_unit not in WORK_UNITS:
            raise ValueError(f"work_unit must be one of {sorted(WORK_UNITS)}")
        if (isinstance(self.utility, bool)
                or not isinstance(self.utility, (int, float))
                or not math.isfinite(self.utility) or self.utility <= 0):
            raise ValueError("utility must be finite and positive")
        if any(not isinstance(job_id, str) or not job_id.strip()
               for job_id in self.depends_on):
            raise ValueError("depends_on must contain non-empty job IDs")
        if len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError("depends_on cannot contain duplicate job IDs")
        if self.job_id in self.depends_on:
            raise ValueError("a job cannot depend on itself")


@dataclass(frozen=True)
class SiteCapacity:
    """How much power the site can draw, and when.

    `max_facility_power_kw` is the site's fixed electrical limit
    (interconnection or switchgear).

    `power_profile_kw` is the limit in each half hour. With on-site
    generation the site can draw more while it is producing, e.g. at noon
    under 500 kW of solar compared with 03:00. Intervals with no entry use
    the fixed limit, and no entry may exceed it.
    """

    market: str
    location: str
    max_facility_power_kw: float
    power_profile_kw: tuple[tuple[datetime, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.market.strip() or not self.location.strip():
            raise ValueError("capacity market and location are required")
        if (isinstance(self.max_facility_power_kw, bool)
                or not isinstance(self.max_facility_power_kw, (int, float))
                or not math.isfinite(self.max_facility_power_kw)
                or self.max_facility_power_kw <= 0):
            raise ValueError("site capacity must be finite and positive")
        stamps = [stamp for stamp, _ in self.power_profile_kw]
        if len(stamps) != len(set(stamps)):
            raise ValueError("site power profile timestamps must be unique")
        for stamp, value in self.power_profile_kw:
            if stamp.tzinfo is None:
                raise ValueError("site power profile needs aware timestamps")
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("site power profile values must be >= 0")
            if value > self.max_facility_power_kw + 1e-9:
                raise ValueError(
                    "a site power profile cannot exceed the facility's "
                    "absolute electrical limit")
        # The search consults this once per job per interval, so it is a dict
        # rather than a scan over the declared pairs.
        object.__setattr__(self, "_limits", dict(self.power_profile_kw))

    @property
    def key(self) -> tuple[str, str]:
        return self.market, self.location

    @property
    def peak_available_kw(self) -> float:
        """The most this site can draw at any point in the horizon. Used to
        reject work that cannot run at any hour."""
        if not self.power_profile_kw:
            return self.max_facility_power_kw
        return max(value for _, value in self.power_profile_kw)

    def limit_at(self, timestamp: datetime) -> float:
        return getattr(self, "_limits", {}).get(
            timestamp, self.max_facility_power_kw)


@dataclass(frozen=True)
class PortfolioPolicy:
    capacities: tuple[SiteCapacity, ...]
    max_total_cost: float | None = None
    max_total_carbon_kg: float | None = None
    #: The most schedules to try. Up to this many possible schedules, every tie
    #: is compared. With more, the first of any that cost the same is kept, and
    #: the search refuses if it has to try more than this.
    max_search_combinations: int = 1_000_000
    energy_profiles: tuple[SiteEnergyProfile, ...] = ()
    energy_priority: str = "renewable"
    #: Rank on price alone because the grid has no carbon figure. Grid
    #: carbon then counts as nothing in the ranking and is not reported.
    price_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.price_only, bool):
            raise ValueError("price_only must be true or false")
        if self.price_only and self.max_total_carbon_kg is not None:
            raise ValueError(
                "a carbon limit cannot be checked because the carbon "
                "forecast is not available")
        if not self.capacities:
            raise ValueError("at least one site capacity is required")
        keys = [capacity.key for capacity in self.capacities]
        if len(keys) != len(set(keys)):
            raise ValueError("site capacities must have unique market/location keys")
        profile_keys = [profile.key for profile in self.energy_profiles]
        if len(profile_keys) != len(set(profile_keys)):
            raise ValueError("site energy profiles must have unique market/location keys")
        if self.energy_profiles and set(profile_keys) != set(keys):
            raise ValueError(
                "energy profiles must cover every configured facility site"
            )
        if self.energy_priority not in ENERGY_PRIORITIES:
            raise ValueError(
                f"energy_priority must be one of {sorted(ENERGY_PRIORITIES)}"
            )
        for name, value in (
            ("max_total_cost", self.max_total_cost),
            ("max_total_carbon_kg", self.max_total_carbon_kg),
        ):
            if value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if (isinstance(self.max_search_combinations, bool)
                or not isinstance(self.max_search_combinations, int)
                or self.max_search_combinations <= 0):
            raise ValueError("max_search_combinations must be a positive integer")


@dataclass(frozen=True)
class PortfolioAssignment:
    job: PortfolioJob
    option: PlanOption


@dataclass
class PortfolioResult:
    assignments: list[PortfolioAssignment]
    unscheduled_job_ids: list[str]
    completed_utility: float
    completed_work: dict[str, float]
    total_energy_kwh: float
    total_cost: float
    total_carbon_kg: float
    total_delay_hours: float
    combinations_considered: int
    search_space_upper_bound: int
    exact: bool = True
    rejected: dict[str, str] = field(default_factory=dict)
    energy_dispatches: tuple[EnergyDispatchResult, ...] = ()
    #: False when the plan ranked on price alone. total_carbon_kg is then 0
    #: and means nothing.
    carbon_available: bool = True

    @property
    def total_hardware_cost(self) -> float:
        """Worth of the hardware's time. Not part of `total_cost`, which is
        electricity."""
        return sum(hardware_costs(
            (item.job, item.option.candidate, item.option.finish_time)
            for item in self.assignments).values())

    @property
    def carbon_productivity(self) -> float:
        if self.total_carbon_kg == 0:
            return math.inf
        return self.completed_utility / self.total_carbon_kg


def hardware_costs(placed) -> dict[str, float]:
    """What the hardware's time is worth for each job, from (job, candidate,
    finish time) rows. Time counts from when the job could first run until it
    finishes, waiting included, because hardware held for a job earns nothing
    while it waits."""
    rows = list(placed)
    finish = {job.job_id: end for job, _, end in rows}
    return {
        job.job_id: candidate.hardware_cost_per_hour * (end - max(
            [job.earliest_start] + [finish[name] for name in job.depends_on
                                    if name in finish])).total_seconds() / 3600
        for job, candidate, end in rows
    }


def _carbon(option: PlanOption, price_only: bool) -> float:
    return 0.0 if price_only else option.carbon_kg


def _job_options(job: PortfolioJob, price_only: bool = False
                 ) -> tuple[list[PlanOption], dict[str, str]]:
    origins = [candidate.series[0].timestamp for candidate in job.candidates
               if candidate.series]
    if not origins:
        return [], {job.job_id: "no grid signal"}
    origin = min(origins)
    deadline_hours = (job.deadline - origin).total_seconds() / 3600
    if deadline_hours <= 0:
        return [], {job.job_id: "deadline is before the grid horizon"}
    options, rejected = enumerate_options(
        list(job.candidates),
        PlanningRequest(
            deadline_hours=deadline_hours,
            cost_weight=1,
            carbon_weight=0 if price_only else 1,
            delay_weight=0,
            price_only=price_only,
        ),
    )
    options = [
        option for option in options
        if option.start_time >= job.earliest_start
        and option.finish_time <= job.deadline
        and option.cost is not None
        and (price_only or option.carbon_kg is not None)
    ]
    options.sort(key=lambda option: (
        _carbon(option, price_only),
        option.cost,
        option.delay_hours,
        option.start_time,
        option.candidate.key,
    ))
    return options, rejected


def _occupied_slots(
    option: PlanOption,
    energy_profile: SiteEnergyProfile | None = None,
) -> list[tuple[str, str, datetime, float, float]]:
    candidate = option.candidate
    remaining = candidate.runtime_hours
    slots: list[tuple[str, str, datetime, float, float]] = []
    for point in candidate.series[
        option.start_index:option.start_index + candidate.duration_periods
    ]:
        if remaining <= 1e-9:
            break
        pue = candidate.pue
        if energy_profile is not None:
            interval = energy_profile.facility_at(point.timestamp)
            if interval.pue is not None:
                pue = interval.pue
        hours = min(PERIOD_HOURS, remaining)
        slots.append((
            candidate.market,
            candidate.location,
            point.timestamp,
            candidate.it_power_kw * pue,
            hours,
        ))
        remaining -= hours
    return slots


def _dependency_order(jobs: list[PortfolioJob]) -> list[PortfolioJob]:
    """Return a deterministic topological order or reject an invalid DAG."""
    by_id = {job.job_id: job for job in jobs}
    for job in jobs:
        missing = sorted(set(job.depends_on) - set(by_id))
        if missing:
            raise ValueError(
                f"job {job.job_id!r} has unknown dependencies: {', '.join(missing)}"
            )
    indegree = {job.job_id: len(job.depends_on) for job in jobs}
    children: dict[str, list[str]] = {job.job_id: [] for job in jobs}
    for job in jobs:
        for dependency in job.depends_on:
            children[dependency].append(job.job_id)

    def order_key(job_id: str) -> tuple:
        job = by_id[job_id]
        return (not job.mandatory, -job.utility, job.deadline, job.job_id)

    ready = sorted(
        (job_id for job_id, degree in indegree.items() if degree == 0),
        key=order_key,
    )
    ordered: list[PortfolioJob] = []
    while ready:
        job_id = ready.pop(0)
        ordered.append(by_id[job_id])
        for child in sorted(children[job_id]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
                ready.sort(key=order_key)
    if len(ordered) != len(jobs):
        raise ValueError("portfolio job dependencies contain a cycle")
    return ordered


def _site_loads(assignments: list[PortfolioAssignment],
                profiles: dict[tuple[str, str], SiteEnergyProfile]):
    """Each site's energy profile with the average power each job draws from
    it, by job and half hour."""
    loads: dict[tuple[str, str], dict[str, dict[datetime, float]]] = {
        key: {} for key in profiles}
    for assignment in assignments:
        candidate = assignment.option.candidate
        key = candidate.market, candidate.location
        job = loads[key].setdefault(assignment.job.job_id, {})
        for _, _, timestamp, power, hours in _occupied_slots(
                assignment.option, profiles[key]):
            job[timestamp] = job.get(timestamp, 0.0) + power * hours / PERIOD_HOURS
    return [(profile, loads[key]) for key, profile in sorted(profiles.items())]


#: How far a bound may be from the true figure through rounding. A schedule is
#: only left out when it is worse by more than this, relative to the best.
ROUNDING = 1e-9


#: With a battery every later half hour depends on the ones before, so each
#: schedule takes this many times longer to work out and counts as this many.
TRIES_PER_BATTERY_SCHEDULE = 20


class _Placement:
    """One start time for one job, with what the search needs to know."""

    __slots__ = ("option", "site", "slots", "loads", "span", "alone",
                 "start", "finish", "rate", "own", "least")

    def __init__(self, option: PlanOption, site: tuple[str, str]) -> None:
        self.option, self.site = option, site
        #: (usage key, base load, power, site limit)
        self.slots: list[tuple[tuple, float, float, float]] = []
        #: Average power by interval number, for the energy dispatch.
        self.loads: dict[int, float] = {}
        #: First and last interval.
        self.span = (0, -1)
        #: Figures with no other job running, once worked out.
        self.alone: SiteScore | None = None
        #: In hours, for the bounds.
        self.start = option.start_time.timestamp() / 3600
        self.finish = option.finish_time.timestamp() / 3600
        self.rate = option.candidate.hardware_cost_per_hour
        #: The least this can come to while it runs, and that together with
        #: the wait before it and the jobs that follow it.
        self.own = self.least = 0.0


class _Search:
    """Looks for the best schedule, jobs in dependency order.

    `measure` is the first thing the policy ranks on after utility, if it can
    be bounded: "cost", "carbon" or None. With it, placements are tried
    cheapest first and a branch stops when nothing left in it can win. Without
    it, every schedule is tried.
    """

    def __init__(self, options_by_job, policy: PortfolioPolicy,
                 capacity: dict[tuple[str, str], SiteCapacity],
                 profiles: dict[tuple[str, str], SiteEnergyProfile],
                 search_bound: int) -> None:
        self.policy, self.profiles = policy, profiles
        self.sites = {key: SiteDispatcher(profile)
                      for key, profile in sorted(profiles.items())}
        self.jobs = [job for job, _ in options_by_job]
        #: Whether trying every schedule would go over the limit.
        self.limited = search_bound > policy.max_search_combinations
        self.most_tries = policy.max_search_combinations // (
            TRIES_PER_BATTERY_SCHEDULE if any(
                profile.battery is not None for profile in profiles.values()) else 1)
        self.time_counts = any(candidate.hardware_cost_per_hour
                               for job in self.jobs
                               for candidate in job.candidates)
        self.hardware = False
        self.considered = self.tried = 0
        self.best_assignments: list[PortfolioAssignment] | None = None
        self.best_head: tuple | None = None
        self.best_tail: tuple | None = None
        self.best_measure = math.inf

        self.placements = [
            [self._placement(option, capacity) for option in options]
            for _, options in options_by_job]
        number = {job.job_id: index for index, job in enumerate(self.jobs)}
        self.depends = [tuple(number[name] for name in job.depends_on)
                        for job in self.jobs]
        # Jobs with nowhere to go can never add to the utility.
        self.can_run: list[bool] = []
        for index, needed in enumerate(self.depends):
            self.can_run.append(bool(self.placements[index])
                                and all(self.can_run[other] for other in needed))

        self.measure = self._measure()
        #: Jobs whose bound is counted with the last job they depend on.
        self.followers: list[list[int]] = [[] for _ in self.jobs]
        self.roots: list[int] = []
        for index, needed in enumerate(self.depends):
            (self.followers[max(needed)] if needed else self.roots).append(index)
        self.starts: list[list[float]] = [[] for _ in self.jobs]
        self.least_from: list[list[float]] = [[] for _ in self.jobs]
        self.wait_rate = [0.0] * len(self.jobs)
        self.earliest = [job.earliest_start.timestamp() / 3600 for job in self.jobs]
        if self.measure:
            self._bound()
        self.usage: dict[tuple, float] = {}
        self.chosen: list[_Placement | None] = [None] * len(self.jobs)

    # ---- What can be known before searching -------------------------------

    def _placement(self, option: PlanOption, capacity) -> _Placement:
        site = option.candidate.market, option.candidate.location
        profile = self.profiles.get(site)
        found = _Placement(option, site)
        limit = capacity[site]
        numbers = self.sites[site].index if profile is not None else {}
        slots = _occupied_slots(option, profile)
        for market, location, timestamp, power, hours in slots:
            base = (profile.facility_at(timestamp).base_load_kw
                    if profile is not None else 0.0)
            found.slots.append(((market, location, timestamp), base, power,
                                limit.limit_at(timestamp) + 1e-9))
            if profile is not None:
                interval = numbers[timestamp]
                found.loads[interval] = (found.loads.get(interval, 0.0)
                                         + power * hours / PERIOD_HOURS)
        if found.loads:
            found.span = min(found.loads), max(found.loads)
        return found

    def _measure(self) -> str | None:
        policy = self.policy
        if self.profiles:
            if policy.energy_priority == "cost":
                return "cost"
            if ((policy.energy_priority != "carbon" or policy.price_only)
                    and any(profile.battery is not None or any(
                        source.physical and (source.renewable or source.carbon_free)
                        for source in profile.sources)
                        for profile in self.profiles.values())):
                return None  # ranks on the share of clean energy
        # With no clean supply that share is 0 for every schedule, and carbon
        # is 0 for every schedule when it is not known.
        return "cost" if policy.price_only else "carbon"

    def _site_bound(self, site: tuple[str, str]):
        """For each interval, supply and its unit cost, cheapest first.

        Filling a job's demand from this alone never comes to more than its
        share when jobs run together: the cheapest supply is counted for every
        job, and it does not matter in which order the site really uses it.
        """
        dispatcher, cost = self.sites[site], self.measure == "cost"
        battery = dispatcher.battery

        def unit(supply) -> float:
            return supply.cost_per_mwh / 1000 if cost else supply.carbon_g_per_kwh / 1000

        stored = None
        if battery is not None:
            # What is in the battery costs at least the cheapest thing that
            # could have been put there.
            initial = (battery.initial_cost_per_mwh if cost
                       else battery.initial_carbon_g_per_kwh) / 1000
            stored = min([initial] + [
                unit(supply) / dispatcher.efficiency
                for slot in dispatcher.slots for supply in slot.charging
            ]) / dispatcher.efficiency
        bounds = []
        for slot in dispatcher.slots:
            left = {}
            if battery is None:
                need = slot.base_need
                for supply in (*slot.must_take, *slot.dispatchable):
                    used = min(need, supply.energy_kwh)
                    need -= used
                    left[supply.source_id] = supply.energy_kwh - used
            steps = [(unit(supply), left.get(supply.source_id, supply.energy_kwh))
                     for supply in (*slot.must_take, *slot.dispatchable)]
            if stored is not None:
                steps.append((stored, battery.max_discharge_kw
                              * dispatcher.period_hours))
            bounds.append(sorted(step for step in steps if step[1] > 0))
        return bounds

    def _bound(self) -> None:
        """Work out the least each placement, and what follows it, can cost."""
        site_bounds = {site: self._site_bound(site) for site in self.sites}

        def alone(placement: _Placement) -> float:
            option = placement.option
            if not self.profiles:
                return (option.cost if self.measure == "cost"
                        else _carbon(option, self.policy.price_only))
            total = 0.0
            bounds = site_bounds[placement.site]
            for interval, power in placement.loads.items():
                need = power * PERIOD_HOURS
                for price, supply in bounds[interval]:
                    if need <= supply:
                        total += need * price
                        break
                    total += supply * price
                    need -= supply
            return total

        self.hardware = self.time_counts and self.measure == "cost"
        for index in range(len(self.jobs) - 1, -1, -1):
            placements = self.placements[index]
            # A job that waits for one other knows how long it waited. With
            # more, the last to finish is not known here, so waiting is free.
            if self.hardware and len(self.depends[index]) <= 1:
                self.wait_rate[index] = min(
                    (item.rate for item in placements), default=0.0)
            for item in placements:
                item.own = alone(item) + (
                    item.rate * (item.finish - item.start) if self.hardware else 0.0)
                item.least = (item.own + self.wait_rate[index] * item.start
                              + sum(self._least(child, item.finish)
                                    for child in self.followers[index]))
            # Rounded so that ties go to the earliest.
            placements.sort(key=lambda item: (
                round(item.least, 10), item.option.delay_hours, item.start,
                item.option.candidate.key))
            by_start = sorted(placements, key=lambda item: item.start)
            self.starts[index] = [item.start for item in by_start]
            least, found = math.inf, []
            for item in reversed(by_start):
                least = min(least, item.least)
                found.append(least)
            self.least_from[index] = found[::-1]

    def _least(self, index: int, ready: float) -> float:
        """The least a job and its followers can come to from `ready` on."""
        if not self.can_run[index]:
            return 0.0
        place = bisect_left(self.starts[index], ready - ROUNDING)
        if place == len(self.starts[index]):
            return math.inf
        return (self.least_from[index][place]
                - self.wait_rate[index] * max(self.earliest[index], ready))

    # ---- The search -------------------------------------------------------

    def run(self) -> None:
        self._place(0, 0.0, 0.0, 0.0, 0.0, 0.0, {
            index: self._least(index, -math.inf) for index in self.roots
        } if self.measure else {})

    def _too_dear(self, least: float) -> bool:
        """Whether `least` is worse than the best plan found. In a search too
        big to try every tie, being no better is enough."""
        margin = ROUNDING * max(1.0, abs(self.best_measure))
        return least > self.best_measure + (-margin if self.limited else margin)

    def _over(self, cost: float, carbon: float) -> bool:
        policy = self.policy
        return ((policy.max_total_cost is not None
                 and cost > policy.max_total_cost + 1e-12)
                or (policy.max_total_carbon_kg is not None
                    and carbon > policy.max_total_carbon_kg + 1e-12))

    def _place(self, index: int, utility: float, cost: float, carbon: float,
               delay: float, spent: float, waiting: dict[int, float]) -> None:
        """Try every place for one job, and for those after it.

        `spent` is the least the jobs placed so far come to. `waiting` is the
        least still to come, by job.
        """
        self.tried += 1
        if self.limited and self.tried > self.most_tries:
            raise ValueError("finding the best schedule takes more than "
                             "max_search_combinations tries")
        reach = utility
        for later in range(index, len(self.jobs)):
            if self.can_run[later]:
                reach += self.jobs[later].utility
        if self.best_head is not None:
            if reach < -self.best_head[0] - 1e-12:
                return
            if self._decided(reach) and self._too_dear(
                    spent + sum(waiting.values())):
                return
        if index == len(self.jobs):
            self._consider(utility, cost, carbon, delay)
            return

        job = self.jobs[index]
        rest = {other: least for other, least in waiting.items() if other != index}
        needed = [self.chosen[other] for other in self.depends[index]]
        if all(item is not None for item in needed):
            ready = max((item.option.finish_time for item in needed), default=None)
            anchor = max([self.earliest[index]] + [item.finish for item in needed])
            elsewhere = (spent + sum(rest.values())
                         - self.wait_rate[index] * anchor)
            usage = self.usage
            for item in self.placements[index]:
                if self._decided(reach) and self._too_dear(elsewhere + item.least):
                    break  # they are in order, so the rest are no better
                option = item.option
                if ready is not None and option.start_time < ready:
                    continue
                next_cost, next_carbon = cost, carbon
                if not self.profiles:
                    next_cost += option.cost
                    next_carbon += _carbon(option, self.policy.price_only)
                    if self._over(next_cost, next_carbon):
                        continue
                if any(base + usage.get(key, 0.0) + power > limit
                       for key, base, power, limit in item.slots):
                    continue
                next_spent, next_waiting = spent, rest
                if self.measure:
                    next_spent += item.own + (
                        item.rate * (item.start - anchor) if self.hardware else 0.0)
                    # Infinite if one no longer fits. That can only end in a
                    # schedule that does less work.
                    next_waiting = {**rest, **{
                        child: self._least(child, item.finish)
                        for child in self.followers[index]}}
                before = [usage.get(key, 0.0) for key, _, _, _ in item.slots]
                for key, _, power, _ in item.slots:
                    usage[key] = usage.get(key, 0.0) + power
                self.chosen[index] = item
                self._place(index + 1, utility + job.utility, next_cost,
                            next_carbon, delay + option.delay_hours,
                            next_spent, next_waiting)
                self.chosen[index] = None
                for (key, _, _, _), value in zip(item.slots, before):
                    usage[key] = value
        if not job.mandatory:
            self._place(index + 1, utility, cost, carbon, delay, spent, rest)

    def _decided(self, reach: float) -> bool:
        """Whether nothing left can do more work than the best plan found, so
        that only the measure can beat it."""
        return (self.measure is not None and self.best_head is not None
                and reach <= -self.best_head[0])

    def _scores(self) -> list[list[SiteScore]]:
        """Each site's figures for the jobs placed. Jobs that never run at the
        same time do not affect each other without a battery."""
        found = []
        for site, dispatcher in self.sites.items():
            here = [(job.job_id, item) for job, item in zip(self.jobs, self.chosen)
                    if item is not None and item.site == site]
            spans = sorted(item.span for _, item in here)
            if here and dispatcher.battery is None and all(
                    one[1] < two[0] for one, two in zip(spans, spans[1:])):
                for job_id, item in here:
                    if item.alone is None:
                        item.alone = dispatcher.score({job_id: item.loads})
                found.append([item.alone for _, item in here])
            else:
                found.append([dispatcher.score(
                    {job_id: item.loads for job_id, item in here})])
        return found

    def _consider(self, utility: float, cost: float, carbon: float,
                  delay: float) -> None:
        """Compare one whole schedule with the best so far."""
        self.considered += 1
        renewable = carbon_free = energy = 0.0
        scores: list[list[SiteScore]] = []
        if self.profiles:
            scores = self._scores()
            if not all(score.feasible for site in scores for score in site):
                return
            energy, renewable, carbon_free, cost, carbon = (
                sum([sum([job[figure] for score in site for job in score.jobs])
                     for site in scores]) for figure in range(5))
            if self.policy.price_only:
                carbon = 0.0
            if self._over(cost, carbon):
                return
        placed = [(job, item.option) for job, item in zip(self.jobs, self.chosen)
                  if item is not None]
        # Plans rank on electricity plus hardware time. Limits on spending
        # stay on electricity.
        ranked_cost = cost + (sum(hardware_costs(
            (job, option.candidate, option.finish_time)
            for job, option in placed).values()) if self.time_counts else 0.0)
        if self.profiles:
            clean = renewable / energy if energy > 1e-12 else 0.0
            free = carbon_free / energy if energy > 1e-12 else 0.0
            head = (-utility, *{
                "renewable": (-clean, -free, carbon, ranked_cost),
                "carbon_free": (-free, -clean, carbon, ranked_cost),
                "carbon": (carbon, -clean, -free, ranked_cost),
                "cost": (ranked_cost, carbon, -clean, -free),
            }[self.policy.energy_priority], energy)
        else:
            head = (-utility, carbon, ranked_cost)
        if self.best_head is not None and head > self.best_head:
            return
        tail = (
            sum([self.sites[site].score({
                job.job_id: item.loads for job, item in zip(self.jobs, self.chosen)
                if item is not None and item.site == site}).curtailed_kwh
                for site in self.sites]),
            delay,
            tuple(sorted((job.job_id, option.start_time.isoformat(),
                          option.candidate.key) for job, option in placed)),
        )
        if self.best_head is None or (head, tail) < (self.best_head, self.best_tail):
            self.best_head, self.best_tail = head, tail
            self.best_measure = carbon if self.measure == "carbon" else ranked_cost
            self.best_assignments = [PortfolioAssignment(job, option)
                                     for job, option in placed]


def optimise_portfolio(jobs: list[PortfolioJob],
                       policy: PortfolioPolicy) -> PortfolioResult:
    """Return the exact capacity-feasible portfolio schedule."""
    if not jobs:
        raise ValueError("portfolio needs at least one job")
    job_ids = [job.job_id for job in jobs]
    if len(job_ids) != len(set(job_ids)):
        raise ValueError("portfolio job IDs must be unique")
    ordered_jobs = _dependency_order(jobs)
    currencies = {
        candidate.currency for job in jobs for candidate in job.candidates
    }
    if len(currencies) > 1:
        raise ValueError("portfolio cannot rank mixed currencies")

    capacity = {item.key: item for item in policy.capacities}
    energy_profiles = {profile.key: profile for profile in policy.energy_profiles}
    options_by_job: list[tuple[PortfolioJob, list[PlanOption]]] = []
    rejected: dict[str, str] = {}
    for job in ordered_jobs:
        options, option_rejections = _job_options(job, policy.price_only)
        unknown_sites = {
            (option.candidate.market, option.candidate.location)
            for option in options
            if (option.candidate.market, option.candidate.location) not in capacity
        }
        if unknown_sites:
            sites = ", ".join(f"{market}/{location}"
                              for market, location in sorted(unknown_sites))
            raise ValueError(f"no facility capacity supplied for {sites}")
        # Filter against the site's best interval, so a job that only fits
        # while generation is running is kept.
        windowed = options
        options = [option for option in options if (
            (option.candidate.market, option.candidate.location) in energy_profiles
            or option.candidate.facility_power_kw
            <= capacity[(option.candidate.market,
                         option.candidate.location)].peak_available_kw + 1e-9
        )]
        if not options:
            if windowed:
                # Windows existed but all drew more than the site can supply
                # at its best interval. This is not a data gap.
                headroom = max(
                    capacity[(option.candidate.market,
                              option.candidate.location)].peak_available_kw
                    for option in windowed)
                drawn = min(option.candidate.facility_power_kw
                            for option in windowed)
                reason = (
                    f"needs {drawn:g} kW but the site supplies at most "
                    f"{headroom:g} kW in any interval")
            else:
                reason = next(iter(option_rejections.values()),
                              "no complete price/carbon window inside the job window")
            rejected[job.job_id] = reason
            if job.mandatory:
                raise ValueError(f"mandatory job {job.job_id!r} is infeasible: {reason}")
        options_by_job.append((job, options))

    search_bound = 1
    for job, options in options_by_job:
        search_bound *= len(options) + (0 if job.mandatory else 1)

    search = _Search(options_by_job, policy, capacity, energy_profiles,
                     search_bound)
    search.run()
    best_assignments = search.best_assignments
    considered = search.considered
    best_dispatches: tuple[EnergyDispatchResult, ...] = ()
    if best_assignments is not None and energy_profiles:
        best_dispatches = tuple(
            dispatch_energy(profile, loads) for profile, loads in
            _site_loads(best_assignments, energy_profiles))

    if best_assignments is None:
        raise ValueError("no capacity- and policy-feasible portfolio schedule")

    assigned_ids = {assignment.job.job_id for assignment in best_assignments}
    completed_work: dict[str, float] = {}
    for assignment in best_assignments:
        job = assignment.job
        completed_work[job.work_unit] = (
            completed_work.get(job.work_unit, 0.0) + job.work_amount
        )
    best_assignments.sort(key=lambda assignment: (
        assignment.option.start_time,
        assignment.job.job_id,
    ))
    if best_dispatches:
        total_energy = sum(
            dispatch.ai_energy_kwh for dispatch in best_dispatches
        )
        total_cost = sum(dispatch.ai_cost for dispatch in best_dispatches)
        total_carbon = sum(
            dispatch.ai_carbon_kg for dispatch in best_dispatches
        )
    else:
        total_energy = sum(
            item.option.facility_energy_kwh for item in best_assignments
        )
        total_cost = sum(item.option.cost for item in best_assignments)
        total_carbon = sum(_carbon(item.option, policy.price_only)
                           for item in best_assignments)
    return PortfolioResult(
        assignments=best_assignments,
        unscheduled_job_ids=sorted(set(job_ids) - assigned_ids),
        completed_utility=sum(item.job.utility for item in best_assignments),
        completed_work=completed_work,
        total_energy_kwh=total_energy,
        total_cost=total_cost,
        total_carbon_kg=total_carbon,
        total_delay_hours=sum(item.option.delay_hours for item in best_assignments),
        combinations_considered=considered,
        search_space_upper_bound=search_bound,
        rejected=rejected,
        energy_dispatches=best_dispatches,
        carbon_available=not policy.price_only,
    )


def schedule_earliest(jobs: list[PortfolioJob],
                      policy: PortfolioPolicy) -> PortfolioResult:
    """Earliest-feasible baseline schedule.

    Respects quality variants, dependencies, deadlines, fixed facility demand
    and power capacity, but does not optimise cost or carbon or apply caps.
    It shows what would happen if the same work started as soon as allowed.
    """
    if not jobs:
        raise ValueError("portfolio needs at least one job")
    job_ids = [job.job_id for job in jobs]
    if len(job_ids) != len(set(job_ids)):
        raise ValueError("portfolio job IDs must be unique")
    ordered_jobs = _dependency_order(jobs)
    capacity = {item.key: item for item in policy.capacities}
    energy_profiles = {profile.key: profile for profile in policy.energy_profiles}
    usage: dict[tuple[str, str, datetime], float] = {}
    assignments: list[PortfolioAssignment] = []
    by_job: dict[str, PortfolioAssignment] = {}
    rejected: dict[str, str] = {}

    for job in ordered_jobs:
        options, option_rejections = _job_options(job, policy.price_only)
        missing_dependencies = [
            dependency for dependency in job.depends_on
            if dependency not in by_job
        ]
        if missing_dependencies:
            reason = (
                "dependency was not scheduled: "
                + ", ".join(missing_dependencies)
            )
            rejected[job.job_id] = reason
            if job.mandatory:
                raise ValueError(
                    f"mandatory job {job.job_id!r} is infeasible in earliest baseline: "
                    f"{reason}"
                )
            continue
        dependency_finish = (
            max(by_job[dependency].option.finish_time
                for dependency in job.depends_on)
            if job.depends_on else None
        )
        options = sorted(options, key=lambda option: (
            option.start_time, option.finish_time,
            option.candidate.key, _carbon(option, policy.price_only), option.cost,
        ))
        selected_option = None
        for option in options:
            if (dependency_finish is not None
                    and option.start_time < dependency_finish):
                continue
            site_key = option.candidate.market, option.candidate.location
            if site_key not in capacity:
                raise ValueError(
                    f"no facility capacity supplied for {site_key[0]}/{site_key[1]}"
                )
            profile = energy_profiles.get(site_key)
            slots = _occupied_slots(option, profile)
            if any(
                (profile.facility_at(timestamp).base_load_kw if profile else 0.0)
                + usage.get((market, location, timestamp), 0.0) + power
                > capacity[(market, location)].limit_at(timestamp) + 1e-9
                for market, location, timestamp, power, _ in slots
            ):
                continue
            selected_option = option
            for market, location, timestamp, power, _ in slots:
                key = market, location, timestamp
                usage[key] = usage.get(key, 0.0) + power
            break
        if selected_option is None:
            reason = next(iter(option_rejections.values()),
                          "no earliest capacity-feasible placement")
            rejected[job.job_id] = reason
            if job.mandatory:
                raise ValueError(
                    f"mandatory job {job.job_id!r} is infeasible in earliest baseline"
                )
            continue
        assignment = PortfolioAssignment(job, selected_option)
        assignments.append(assignment)
        by_job[job.job_id] = assignment

    dispatches: tuple[EnergyDispatchResult, ...] = ()
    if energy_profiles:
        dispatches = tuple(
            dispatch_energy(profile, loads) for profile, loads in
            _site_loads(assignments, energy_profiles))
        if not all(dispatch.feasible for dispatch in dispatches):
            raise ValueError("earliest baseline has unmet physical energy demand")

    assigned_ids = {assignment.job.job_id for assignment in assignments}
    completed_work: dict[str, float] = {}
    for assignment in assignments:
        completed_work[assignment.job.work_unit] = (
            completed_work.get(assignment.job.work_unit, 0.0)
            + assignment.job.work_amount
        )
    if dispatches:
        total_energy = sum(item.ai_energy_kwh for item in dispatches)
        total_cost = sum(item.ai_cost for item in dispatches)
        total_carbon = sum(item.ai_carbon_kg for item in dispatches)
    else:
        total_energy = sum(item.option.facility_energy_kwh for item in assignments)
        total_cost = sum(item.option.cost for item in assignments)
        total_carbon = sum(_carbon(item.option, policy.price_only)
                           for item in assignments)
    assignments.sort(key=lambda assignment: (
        assignment.option.start_time, assignment.job.job_id,
    ))
    return PortfolioResult(
        assignments=assignments,
        unscheduled_job_ids=sorted(set(job_ids) - assigned_ids),
        completed_utility=sum(item.job.utility for item in assignments),
        completed_work=completed_work,
        total_energy_kwh=total_energy,
        total_cost=total_cost,
        total_carbon_kg=total_carbon,
        total_delay_hours=sum(item.option.delay_hours for item in assignments),
        combinations_considered=1,
        search_space_upper_bound=1,
        exact=False,
        rejected=rejected,
        energy_dispatches=dispatches,
        carbon_available=not policy.price_only,
    )
