"""Jobs that never pause: only their power changes with the price."""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import replace
from datetime import timedelta

import pytest

from core import sections as s
from core.portfolio import schedule_earliest
from core.workload_types import WorkloadType
from tests.test_hardware_time import _with_rate
from tests.test_section_power import LEVELS, _respond
from tests.test_split_schedule import NODE, _job, _page_calls, _policy

TRAINING, INFERENCE = WorkloadType.AI_TRAINING, WorkloadType.AI_INFERENCE
STEADY = [s.Phase("run", 1, 1, "compute_bound")]


def _plan(jobs, kind=TRAINING, levels=LEVELS, policy=None, **settings):
    policy = policy or _policy()
    earliest = schedule_earliest(jobs, _policy())
    result = s.plan_sections(
        [s.SectionedJob(job, s.settings_for(kind, keep_running=True, **settings))
         for job in jobs], policy, power_levels=levels,
        whole_schedule=[(job.job_id, "a", job.earliest_start + timedelta(hours=3))
                        for job in jobs],
        earliest_schedule=[(row.job.job_id, "a", row.option.start_time)
                           for row in earliest.assignments])
    return result, earliest


def _unbroken(plan):
    # A slowed section can end part way through a 15-second step.
    return all(timedelta(0) <= b.start_time - a.finish_time < timedelta(seconds=15)
               for a, b in itertools.pairwise(plan.sections))


@pytest.mark.parametrize("kind", [TRAINING, INFERENCE, WorkloadType.HPC,
                                  WorkloadType.CUSTOM])
def test_it_starts_at_once_and_never_pauses(kind):
    # Far cheaper later, which would tempt any other plan to wait.
    job = _job("j", [300.0] * 6 + [5.0] * 18, runtime=2.0)
    result, _ = _plan([job], kind)
    plan, = result.plans
    assert plan.start_time == job.earliest_start
    assert _unbroken(plan) and plan.restarts == 0


def test_full_power_in_cheap_hours_and_less_in_dear_ones():
    # One cheap hour, then a dear stretch.
    job = _job("j", [10.0] * 2 + [300.0] * 14, runtime=3.0)
    result, _ = _plan([job], phases=STEADY)
    parts = result.plans[0].sections
    hour = job.earliest_start + timedelta(hours=1)
    cheap = [p.section.power_level for p in parts if p.finish_time <= hour]
    dear = [p.section.power_level for p in parts if p.start_time >= hour]
    assert cheap and set(cheap) == {1.0}
    assert dear and max(dear) < 1


@pytest.mark.parametrize("seed", range(4))
def test_it_never_costs_more_than_running_now(seed):
    draw = random.Random(seed)
    for _ in range(8):
        prices = [draw.choice([draw.uniform(-20, 60), draw.uniform(40, 300)])
                  for _ in range(20)]
        jobs = [_with_rate(_job(f"j{n}", prices, runtime=draw.choice([1.0, 1.7, 3.0])),
                           draw.choice([0.0, 0.1, 1.0, 50.0]))
                for n in range(draw.choice([1, 2]))]
        result, earliest = _plan(jobs, draw.choice([TRAINING, INFERENCE]))
        assert result.total_cost + result.total_hardware_cost <= (
            earliest.total_cost + earliest.total_hardware_cost + 1e-6)
        assert all(_unbroken(plan) for plan in result.plans)


def test_it_matches_trying_every_combination():
    draw = random.Random(11)
    for _ in range(4):
        job = _job("j", [draw.uniform(0, 200) for _ in range(12)], runtime=2.0)
        candidate = job.candidates[0]
        grid = s._grid(candidate, _policy().capacities[0], None)
        ticks = s._TickGrid(grid, {}, job.earliest_start, job.deadline, "cost")
        settings = s.settings_for(TRAINING, section_count=4, phases=STEADY)
        parts = s.split_sections(2.0, candidate.it_power_kw, settings)
        found = s._place_chain_at_levels(ticks, parts, (1.0, *LEVELS), 0.0,
                                         candidate.it_power_kw, begin=0)
        best = float("inf")
        for levels in itertools.product((1.0, *LEVELS), repeat=len(parts)):
            at, cost = 0, 0.0
            for part, level in zip(parts, levels):
                option = s._at_level(part, level)
                cost += ticks.price(option.it_power_kw, option.hours)[1][at]
                at += s._ticks(option.hours)
            best = min(best, cost)
        assert sum(window.cost for _, window, _ in found) == pytest.approx(best, abs=1e-5)


def test_it_still_meets_the_deadline():
    job = _job("j", [200.0] * 5, runtime=2.4)
    plan, = _plan([job])[0].plans
    assert plan.finish_time <= job.deadline


def test_costly_hardware_is_not_slowed_down():
    job = _with_rate(_job("j", [10.0] * 2 + [300.0] * 14, runtime=3.0), 1000.0)
    plan, = _plan([job])[0].plans
    assert all(part.section.power_level == 1 for part in plan.sections)


def test_hardware_without_a_power_limit_stays_at_full_power():
    job = _job("j", [10.0] * 2 + [300.0] * 14, runtime=3.0)
    plan, = _plan([job], power_adjustable=False)[0].plans
    assert all(part.section.power_level == 1 for part in plan.sections)
    assert plan.start_time == job.earliest_start


def test_it_waits_only_when_the_site_has_no_room():
    first = _job("a", [50.0] * 16, runtime=2.0)
    second = replace(first, job_id="b")
    result, _ = _plan([first, second], policy=_policy(12.0), levels=())
    a, b = sorted(result.plans, key=lambda plan: plan.start_time)
    assert a.start_time == first.earliest_start
    assert b.start_time >= a.finish_time - timedelta(minutes=30)
    assert _unbroken(a) and _unbroken(b)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_page_compares_it_with_running_now():
    part = {"power_level": 0.7, "start": "2026-01-01T00:00:00Z",
            "finish": "2026-01-01T09:00:00Z"}
    result = {
        "market": {"currency": "GBP"}, "total_cost": 5, "total_hardware_cost": 0,
        "unscheduled_job_ids": [], "energy_dispatch": None,
        "earliest_run_counterfactual": {
            "total_cost": 10, "total_hardware_cost": 0,
            "assignments": [{"job_id": "a", "finish": "2026-01-01T08:00:00Z"}]},
        "sections": {"error": None, "total_cost": 9, "total_hardware_cost": 0,
                     "timing_total_cost": 10, "unscheduled_job_ids": [],
                     "energy_dispatch": None, "power_levels": [1, 0.7],
                     "jobs": [{"job_id": "a", "plan_mode": "keep_running",
                               "finish": part["finish"], "sections": [part, part]}]}}
    found = _page_calls(f"splitVerdict({json.dumps(result)})")
    # The whole-job schedule is cheaper because it waits. That is not on offer.
    assert found["better"]
    assert "10.0%" in found["text"] and "never pauses" in found["text"]
    assert "1.0 hours later" in found["text"]


def _reply(**job):
    from tests.test_section_power import _request

    payload = _request(section_power_levels=list(LEVELS), compare_plan_modes=True)
    payload["jobs"] = [{**row, **job} for row in payload["jobs"]]
    return _respond(payload)["sections"]["jobs"]


def test_the_server_recommends_power_only_where_order_is_fixed():
    training = {"workload_type": "ai_training"}
    for row in _reply(plan_mode="auto", **training):
        assert row["plan_mode"] == row["recommended_mode"] == "keep_running"
    for row in _reply(plan_mode="auto", workload_type="ai_inference"):
        assert row["plan_mode"] == row["recommended_mode"] == "move"
    # Power cannot change here, so moving is all that is left.
    for row in _reply(plan_mode="auto", power_limit_supported=False, **training):
        assert row["plan_mode"] == "move" and not row["power_adjustable"]
    # Callers that do not ask get what they had before.
    for row in _reply(**training):
        assert row["plan_mode"] == "move"
    with pytest.raises(ValueError, match="plan_mode"):
        _reply(plan_mode="fast")


def test_both_ways_come_with_their_saving_and_time():
    job = _job("j", [200.0] * 6 + [20.0] * 18, runtime=2.0)
    item = s.SectionedJob(job, s.settings_for(TRAINING, phases=STEADY))
    keep, move = s.compare_modes(item, _policy(), power_levels=LEVELS)
    assert keep.keep_running and not move.keep_running
    # Slowing down takes longer. Waiting saves more here, and finishes later.
    assert keep.time_factor > 1 and move.time_factor >= 1
    assert 0 < keep.cost_saved < move.cost_saved < move.cost_now
    assert keep.finishes_later_hours < move.finishes_later_hours
    # With no pause, running longer is the only thing that delays the finish.
    assert keep.finishes_later_hours == pytest.approx(
        2.0 * (keep.time_factor - 1), abs=0.1)


def test_the_comparison_matches_the_plan_that_is_shown():
    job = _job("j", [200.0, 30.0] * 10, runtime=2.0)
    for keep_running, row in zip((True, False), s.compare_modes(
            s.SectionedJob(job, s.settings_for(TRAINING)), _policy(),
            power_levels=LEVELS)):
        plan = s.plan_sections([s.SectionedJob(job, s.settings_for(
            TRAINING, keep_running=keep_running))], _policy(), power_levels=LEVELS)
        assert row.cost_now - row.cost_saved == pytest.approx(plan.total_cost)


def test_the_api_gives_both_ways_only_when_asked():
    rows = _reply(plan_mode="auto")
    assert [o["plan_mode"] for o in rows[0]["mode_options"]] == ["keep_running", "move"]
    from tests.test_section_power import _request
    assert _respond(_request())["sections"]["jobs"][0]["mode_options"] == []


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_page_shows_the_saving_next_to_the_time():
    option = {"cost_saved": 2, "hardware_cost_added": 0, "cost_now": 10,
              "hardware_cost_now": 0, "time_factor": 1.17, "finishes_later_hours": 1.4}
    def trade(**changes):
        row = json.dumps({**option, **changes})
        return _page_calls("(globalThis.smallMoney=money,modeTrade(%s,'GBP'))" % row)
    assert trade() == ["Saves GBP2.00 (20.0%)",
                       "Runs for 1.17x the time, finishes 1.4 h later"]
    assert trade(cost_saved=0, time_factor=1, finishes_later_hours=0) == [
        "Saves nothing", "Runs for the same time"]
    # Hardware time that costs more than the electricity saved is a loss.
    assert trade(hardware_cost_added=3)[0] == "Costs GBP1.00 (10.0%) more"
