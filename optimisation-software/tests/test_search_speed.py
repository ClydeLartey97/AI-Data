"""The quick search finds the same schedule as trying every one."""
import itertools
import math
import random
from dataclasses import replace
from datetime import timedelta

import pytest

from core.energy import (BatterySpec, EnergySource, FacilityPoint,
                         SiteDispatcher, SiteEnergyProfile, SupplyPoint,
                         dispatch_energy)
from core.portfolio import (PortfolioAssignment, PortfolioJob, PortfolioPolicy,
                            SiteCapacity, _job_options, _site_loads,
                            hardware_costs, optimise_portfolio)
from tests.test_portfolio import _candidate


def _case(seed: int):
    """Jobs and a policy: between them, linked and optional jobs, batteries,
    on-site supply, spending limits, hardware time and prices below zero."""
    pick = random.Random(seed)
    periods = pick.choice([6, 8, 10])
    levels = [pick.uniform(-20, 200) for _ in range(pick.choice([1, 2, 4, periods]))]
    prices = [pick.choice(levels) for _ in range(periods)]
    carbon = [pick.choice([100.0, pick.uniform(5, 400)]) for _ in range(periods)]
    price_only = pick.random() < 0.4
    priority = pick.choice(["cost", "cost", "carbon", "renewable", "carbon_free"])
    rate = pick.choice([0, 0, 0.02, 2.0])
    jobs = []
    names = [f"job-{number}" for number in range(pick.choice([1, 2, 3]))]
    for number, name in enumerate(names):
        candidates = tuple(replace(
            _candidate(f"{name}-{kind}", prices, carbon, power=pick.uniform(1, 40)),
            runtime_hours=pick.choice([0.3, 0.5, 1, 1.25]),
            hardware_cost_per_hour=rate * pick.choice([1, 1.5]),
        ) for kind in range(pick.choice([1, 2])))
        start = candidates[0].series[0].timestamp
        jobs.append(PortfolioJob(
            name, candidates, start + timedelta(minutes=30 * pick.choice([0, 0, 1])),
            start + timedelta(minutes=30 * periods), 100, "tokens",
            pick.choice([1.0, 1.0, 2.0]), pick.random() < 0.6,
            tuple(other for other in names[:number] if pick.random() < 0.5)))
    stamps = [point.timestamp for point in jobs[0].candidates[0].series]
    sources = [EnergySource("grid", "Grid", "grid", tuple(
        SupplyPoint(stamp, 1000, price, 0 if price_only else grams)
        for stamp, price, grams in zip(stamps, prices, carbon)),
        delivery_type="grid", dispatchable=True)]
    for kind in ("solar", "gas"):
        if pick.random() < 0.5:
            cost = pick.choice([0, 60, 300])
            sources.append(EnergySource(kind, kind, kind, tuple(
                SupplyPoint(stamp, max(0, pick.uniform(-20, 60)), cost,
                            400 if kind == "gas" else 0) for stamp in stamps),
                carbon_free=kind == "solar", dispatchable=kind == "gas",
                delivery_loss_fraction=pick.choice([0, 0.07])))
    battery = BatterySpec(20, 10, 10, pick.choice([0, 5]), 0.85,
                          pick.choice([0, 80])) if pick.random() < 0.35 else None
    profile = SiteEnergyProfile("GB", "London", tuple(
        FacilityPoint(stamp, pick.choice([0, 10]), pick.choice([None, 1.2]))
        for stamp in stamps), tuple(sources), battery, priority)
    return jobs, PortfolioPolicy(
        capacities=(SiteCapacity("GB", "London", pick.choice([500, 60, 45])),),
        max_total_cost=pick.choice([None, None, None, pick.uniform(0.1, 4)]),
        energy_profiles=(profile,) if pick.random() < 0.8 else (),
        energy_priority=priority, price_only=price_only)


def _try_everything(jobs, policy):
    """The best key and schedule, from every combination in turn."""
    profiles = {profile.key: profile for profile in policy.energy_profiles}
    choices = []
    for job in jobs:
        options, _ = _job_options(job, policy.price_only)
        choices.append(options + ([] if job.mandatory else [None]))
    found = None
    for combination in itertools.product(*choices):
        placed = {job.job_id: PortfolioAssignment(job, option)
                  for job, option in zip(jobs, combination) if option is not None}
        if any(name not in placed or placed[name].option.finish_time
               > item.option.start_time
               for item in placed.values() for name in item.job.depends_on):
            continue
        rows = list(placed.values())
        drawn = {}
        for item in rows:
            candidate, first = item.option.candidate, item.option.start_index
            for point in candidate.series[first:first + candidate.duration_periods]:
                stamp = point.timestamp
                pue = candidate.pue
                for profile in profiles.values():
                    facility = profile.facility_at(stamp)
                    pue = facility.pue or pue
                    drawn.setdefault(stamp, facility.base_load_kw)
                drawn[stamp] = drawn.get(stamp, 0) + candidate.it_power_kw * pue
        if any(power > policy.capacities[0].max_facility_power_kw + 1e-9
               for power in drawn.values()):
            continue
        energy = clean = free = curtailed = 0.0
        if profiles:
            (site, loads), = _site_loads(rows, profiles)
            result = dispatch_energy(site, loads)
            if not result.feasible:
                continue
            cost, carbon = result.ai_cost, result.ai_carbon_kg
            energy, curtailed = result.ai_energy_kwh, result.curtailed_kwh
            if energy > 1e-12:
                clean = result.ai_renewable_kwh / energy
                free = result.ai_carbon_free_kwh / energy
        else:
            cost = sum(item.option.cost for item in rows)
            carbon = sum(item.option.carbon_kg or 0 for item in rows)
        carbon = 0.0 if policy.price_only else carbon
        if policy.max_total_cost is not None and cost > policy.max_total_cost + 1e-12:
            continue
        ranked = cost + sum(hardware_costs(
            (item.job, item.option.candidate, item.option.finish_time)
            for item in rows).values())
        order = {
            "cost": (ranked, carbon, -clean, -free),
            "carbon": (carbon, -clean, -free, ranked),
            "renewable": (-clean, -free, carbon, ranked),
            "carbon_free": (-free, -clean, carbon, ranked),
        }[policy.energy_priority] if profiles else (carbon, ranked)
        key = (-sum(item.job.utility for item in rows), *order, energy, curtailed,
               sum(item.option.delay_hours for item in rows))
        if found is None or key < found[0]:
            found = key, cost, ranked
    return found


@pytest.mark.parametrize("part", range(8))
def test_the_quick_search_matches_trying_every_schedule(part):
    compared = 0
    for seed in range(part * 40, part * 40 + 40):
        jobs, policy = _case(seed)
        best = _try_everything(jobs, policy)
        if best is None:
            with pytest.raises(ValueError):
                optimise_portfolio(jobs, policy)
            continue
        found = optimise_portfolio(jobs, policy)
        assert -found.completed_utility == pytest.approx(best[0][0]), seed
        assert found.total_cost == pytest.approx(best[1], abs=1e-8), seed
        assert found.total_cost + found.total_hardware_cost == pytest.approx(
            best[2], abs=1e-8), seed
        assert found.total_delay_hours == pytest.approx(best[0][-1]), seed
        compared += 1
    assert compared >= 15


def test_scoring_gives_the_same_figures_as_the_full_dispatch():
    for seed in range(120):
        jobs, policy = _case(seed)
        if not policy.energy_profiles:
            continue
        site = SiteDispatcher(policy.energy_profiles[0])
        pick = random.Random(seed)
        loads = {job.job_id: {number: pick.uniform(0, 30) for number in range(
            pick.randrange(3), pick.randrange(3, len(site.slots)))} for job in jobs}
        whole = dispatch_energy(policy.energy_profiles[0], {
            name: {site.slots[number].timestamp: power
                   for number, power in rows.items()} for name, rows in loads.items()})
        quick = site.score(loads)
        assert quick.feasible == whole.feasible
        assert quick.curtailed_kwh == whole.curtailed_kwh
        assert quick.jobs == [
            [job.energy_kwh, job.renewable_kwh, job.carbon_free_kwh, job.cost,
             job.carbon_kg] for job in whole.jobs.values()]


def _month(prices, hours=(24, 100, 12), battery=None):
    jobs = []
    for number, runtime in enumerate(hours):
        candidate = replace(_candidate(f"c{number}", prices, [100.0] * len(prices),
                                       power=20), runtime_hours=runtime)
        stamps = [point.timestamp for point in candidate.series]
        jobs.append(PortfolioJob(
            f"job-{number}", (candidate,), stamps[0],
            stamps[0] + timedelta(minutes=30 * len(prices)), 100, "tokens", 1,
            depends_on=(f"job-{number - 1}",) if number else ()))
    grid = EnergySource("grid", "Grid", "grid", tuple(
        SupplyPoint(stamp, 1000, price, 100) for stamp, price in zip(stamps, prices)),
        delivery_type="grid", dispatchable=True)
    profile = SiteEnergyProfile(
        "GB", "London", tuple(FacilityPoint(stamp, 10) for stamp in stamps),
        (grid,), battery, "cost")
    return jobs, PortfolioPolicy((SiteCapacity("GB", "London", 500),),
                                 energy_profiles=(profile,), energy_priority="cost")


def test_a_month_with_three_linked_jobs_needs_few_tries():
    daily = [60 + 40 * math.sin(slot / 48 * 2 * math.pi) for slot in range(48)]
    jobs, policy = _month(daily * 30)
    plan = optimise_portfolio(jobs, policy)
    assert plan.search_space_upper_bound > 10 ** 9
    assert plan.combinations_considered < 1000
    starts = [item.option.start_time for item in plan.assignments]
    finishes = [item.option.finish_time for item in plan.assignments]
    assert starts[1] >= finishes[0] and starts[2] >= finishes[1]
    alone = [optimise_portfolio([replace(job, depends_on=())], policy).total_cost
             for job in jobs]
    assert plan.total_cost == pytest.approx(sum(alone))


def test_a_search_that_cannot_be_narrowed_is_refused():
    prices = [50.0 + slot % 7 for slot in range(96)]
    jobs, policy = _month(prices, (2, 2, 2), BatterySpec(500, 200, 200, 0, 0.9))
    with pytest.raises(ValueError, match="max_search_combinations"):
        optimise_portfolio(jobs, replace(policy, max_search_combinations=2000))


def test_jobs_after_an_optional_job_that_is_left_out():
    first = PortfolioJob(
        "first", (_candidate("a", [10] * 4, [50] * 4, power=5),),
        _candidate("a", [10], [50]).series[0].timestamp,
        _candidate("a", [10], [50]).series[0].timestamp + timedelta(hours=2),
        100, "tokens", 1, mandatory=False)
    after = replace(first, job_id="after", depends_on=("first",))
    plan = optimise_portfolio([first, after], PortfolioPolicy(
        (SiteCapacity("GB", "London", 1),)))
    assert plan.unscheduled_job_ids == ["after", "first"]
