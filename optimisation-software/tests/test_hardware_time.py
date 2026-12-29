"""Waiting and slowing down must be worth more than the hardware time they cost."""
from __future__ import annotations

import random
from dataclasses import replace
from datetime import timedelta

import pytest

from core import sections as s
from core.portfolio import hardware_costs, optimise_portfolio, schedule_earliest
from core.workload_types import WorkloadType
from hardware import saved
from tests.test_section_power import LEVELS
from tests.test_split_schedule import _job, _policy

KINDS = (WorkloadType.AI_TRAINING, WorkloadType.AI_INFERENCE,
         WorkloadType.DATA_PROCESSING)
#: Two dear hours, then cheap ones.
PRICES = [200.0] * 4 + [20.0] * 20


def _with_rate(job, rate):
    return replace(job, candidates=tuple(
        replace(c, hardware_cost_per_hour=rate) for c in job.candidates))


def _plan(jobs, kind=WorkloadType.AI_TRAINING, **settings):
    earliest = schedule_earliest(jobs, _policy())
    return s.plan_sections(
        [s.SectionedJob(job, s.settings_for(kind, **settings)) for job in jobs],
        _policy(), power_levels=LEVELS, earliest_schedule=[
            (row.job.job_id, row.option.candidate.key, row.option.start_time)
            for row in earliest.assignments]), earliest


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("count", [None, 12])
def test_dear_hardware_runs_now_at_full_power(kind, count):
    job = _with_rate(_job("j", PRICES, runtime=2.0), 1000.0)
    result, earliest = _plan([job], kind, section_count=count)
    plan, = result.plans
    assert plan.start_time == job.earliest_start
    assert plan.finish_time == job.earliest_start + timedelta(hours=2)
    assert all(part.section.power_level == 1 for part in plan.sections)
    assert result.total_cost + result.total_hardware_cost <= (
        earliest.total_cost + earliest.total_hardware_cost + 1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_hardware_that_costs_nothing_plans_as_before(kind):
    job = _job("j", PRICES, runtime=2.0)
    free, _ = _plan([_with_rate(job, 0.0)], kind, section_count=12)
    before = s.plan_sections([s.SectionedJob(job, s.settings_for(
        kind, section_count=12))], _policy(), power_levels=LEVELS)
    assert free.total_cost == pytest.approx(before.total_cost)
    assert free.total_hardware_cost == 0
    assert free.plans[0].start_time > job.earliest_start


def test_it_waits_only_while_the_wait_pays():
    """The best schedule changes over at the rate where the two costs cross."""
    job = _job("j", PRICES, runtime=2.0)
    now = _plan([_with_rate(job, 1e6)])[0]
    later = _plan([_with_rate(job, 0.0)])[0]
    extra = (later.plans[0].finish_time - now.plans[0].finish_time) / timedelta(hours=1)
    crossing = (now.total_cost - later.total_cost) / extra
    assert crossing > 0
    # Far below it waits. Far above it does not.
    assert _plan([_with_rate(job, crossing / 20)])[0].plans[0].start_time > job.earliest_start
    assert _plan([_with_rate(job, crossing * 20)])[0].plans[0].start_time == job.earliest_start


def test_no_plan_ever_costs_more_than_running_now():
    draw = random.Random(4)
    for trial in range(40):
        prices = [draw.choice([draw.uniform(-20, 60), draw.uniform(40, 300)])
                  for _ in range(24)]
        rate = 10 ** draw.uniform(-2, 3)
        jobs = [_with_rate(_job(f"j{n}", prices, runtime=draw.choice([1.0, 1.7, 3.0])),
                           rate) for n in range(draw.choice([1, 2]))]
        result, earliest = _plan(jobs, draw.choice(KINDS),
                                 section_count=draw.choice([None, 9]),
                                 restart_hours=draw.choice([0.0, 0.25]))
        assert result.total_cost + result.total_hardware_cost <= (
            earliest.total_cost + earliest.total_hardware_cost + 1e-6), trial


def test_the_whole_job_planner_counts_it_too():
    job = _job("j", PRICES, runtime=2.0)
    waits = optimise_portfolio([job], _policy()).assignments[0].option
    runs = optimise_portfolio([_with_rate(job, 1000.0)], _policy()).assignments[0].option
    assert waits.start_time > runs.start_time == job.earliest_start


def test_a_job_is_not_charged_for_waiting_on_another():
    first = _with_rate(_job("a", PRICES, runtime=2.0), 10.0)
    second = replace(_with_rate(_job("b", PRICES, runtime=2.0), 10.0),
                     depends_on=("a",))
    start = first.earliest_start
    costs = hardware_costs([
        (first, first.candidates[0], start + timedelta(hours=2)),
        (second, second.candidates[0], start + timedelta(hours=5))])
    assert costs == {"a": 20.0, "b": 30.0}


def test_a_saved_device_gives_its_cost_to_the_estimate():
    raw = {"name": "Rack", "accelerator": "h100-sxm", "count": 8, "hourly_cost": 2}
    device = saved.parse(raw, "one")
    assert saved.parse(device.stored(), "one") == device
    setup, data = saved.EXAMPLE_SETUPS[0], saved.EXAMPLE_DATASETS[0]
    assert saved.estimate(device, setup, data)["hardware_cost_per_hour"] == 16
    unset = saved.parse({**raw, "hourly_cost": None}, "one")
    assert saved.estimate(unset, setup, data)["hourly_cost"] is None
    for bad in (-1, "2", True, float("nan")):
        with pytest.raises(saved.DeviceError):
            saved.parse({**raw, "hourly_cost": bad}, "one")
