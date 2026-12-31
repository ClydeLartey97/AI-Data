from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import permutations

import pytest

from adapters.base_adapter import GridDataPoint
from core import sections as s
from core.planner import PlanningCandidate
from core.portfolio import (PortfolioJob, PortfolioPolicy, SiteCapacity,
                            optimise_portfolio)
from core.workload_types import Flexibility, WorkloadType, build

START = datetime(2026, 8, 10, tzinfo=timezone.utc)
PRICES = [50, 80, 20, 90, 10, 70, 30, 60, 40, 100, 15, 85]


def _series(prices, carbons=None):
    carbons = carbons or [100.0] * len(prices)
    return [GridDataPoint(START + timedelta(minutes=30 * i),
                          carbon_intensity=c, price=p)
            for i, (p, c) in enumerate(zip(prices, carbons))]


def _candidate(key="a", *, runtime=2.0, power=10.0, prices=PRICES,
               carbons=None):
    return PlanningCandidate(key, "hw", "GB", "London",
                             _series(prices, carbons), runtime, power, pue=1.0)


def _job(job_id="j", candidate=None, *, hours=6.0, depends_on=(),
         mandatory=True):
    return PortfolioJob(job_id, (candidate or _candidate(),), START,
                        START + timedelta(hours=hours), 1, "tokens", 1.0,
                        mandatory=mandatory, depends_on=depends_on)


def _policy(limit=100.0):
    return PortfolioPolicy(capacities=(SiteCapacity("GB", "London", limit),))


def _plan(workload_type, *, job=None, policy=None, **kwargs):
    settings = s.settings_for(workload_type, **kwargs)
    return s.plan_sections([s.SectionedJob(job or _job(), settings)],
                           policy or _policy())


# -- splitting --------------------------------------------------------------

def test_split_follows_the_flags():
    assert s.split_mode(Flexibility(checkpointable=True)) is s.SplitMode.CHAIN
    assert s.split_mode(Flexibility(interruptible=True)) is s.SplitMode.FREE
    assert s.split_mode(Flexibility(movable=True)) is s.SplitMode.WHOLE
    hpc = Flexibility(checkpointable=True, movable=True)
    assert s.split_mode(hpc, {"mpi_coupled": True}) is s.SplitMode.WHOLE
    assert s.split_mode(hpc, {"checkpoint_interval_hours": 0}) is s.SplitMode.WHOLE
    assert s.split_mode(hpc, {"mpi_coupled": False,
                              "checkpoint_interval_hours": 2}) is s.SplitMode.CHAIN


@pytest.mark.parametrize("workload_type", list(WorkloadType))
def test_sections_add_up_to_the_job_energy(workload_type):
    settings = s.settings_for(workload_type, section_hours=0.5)
    sections = s.split_sections(7.3, 12.0, settings)
    assert sum(x.hours for x in sections) == pytest.approx(7.3)
    assert sum(x.it_energy_kwh for x in sections) == pytest.approx(7.3 * 12.0)
    assert sorted(x.rank for x in sections) == list(range(1, len(sections) + 1))


def test_every_type_has_an_estimated_default_profile():
    for workload_type in WorkloadType:
        settings = s.settings_for(workload_type)
        assert settings.phases == s.DEFAULT_PROFILES[workload_type]
        assert settings.profile_source == "type default"
        assert settings.profile_provenance == "ESTIMATED"


def test_training_profile_ranks_training_above_prep_and_eval():
    settings = s.settings_for(WorkloadType.AI_TRAINING, section_hours=0.5)
    sections = s.split_sections(10.0, 10.0, settings)
    first, middle, last = sections[0], sections[len(sections) // 2], sections[-1]
    assert middle.label == "training" and last.label == "evaluation"
    assert middle.coefficient > last.coefficient > first.coefficient
    assert middle.rank < last.rank < first.rank


def test_supplied_profile_overrides_the_default():
    phases = [s.Phase("light", 1, 1), s.Phase("heavy", 1, 3)]
    settings = s.settings_for(WorkloadType.AI_TRAINING, section_hours=1,
                              phases=phases)
    assert settings.profile_source == "supplied"
    sections = s.split_sections(2.0, 10.0, settings)
    assert [x.label for x in sections] == ["light", "heavy"]
    assert sections[1].coefficient == pytest.approx(3 * sections[0].coefficient)
    assert sections[1].rank == 1


def test_long_jobs_are_capped_at_max_sections():
    settings = s.settings_for(WorkloadType.AI_INFERENCE)
    sections = s.split_sections(100.0, 1.0, settings)
    assert len(sections) <= s.MAX_SECTIONS
    assert sum(x.hours for x in sections) == pytest.approx(100.0)


def test_chain_uses_the_checkpoint_interval():
    spec = build("t", "train", "ai_training", START,
                 deadline=START + timedelta(hours=6), duration_hours=3,
                 power_kw=10, attributes={"checkpoint_interval_hours": 1.5})
    job = s.sectioned_job(spec, (_candidate(runtime=3),))
    assert job.settings.mode is s.SplitMode.CHAIN
    assert [x.hours for x in s.split_sections(3, 10, job.settings)] == [1.5, 1.5]


# -- placement --------------------------------------------------------------

def test_chain_keeps_order_and_only_pauses_between_sections():
    result = _plan(WorkloadType.AI_TRAINING, section_hours=0.5)
    plan = result.plans[0]
    assert plan.mode_used is s.SplitMode.CHAIN
    placed = plan.sections
    assert [x.section.index for x in placed] == list(range(len(placed)))
    for before, after in zip(placed, placed[1:]):
        assert after.start_time >= before.finish_time
        assert after.resumed == (after.start_time > before.finish_time)


def test_chain_split_beats_whole_and_lands_on_cheap_slots():
    result = _plan(WorkloadType.AI_TRAINING, section_hours=0.5)
    assert result.split_used
    assert result.total_cost < result.whole_total_cost
    assert result.exact
    prices = sorted(x.average_price for x in result.plans[0].sections)
    assert prices == [10, 15, 20, 30]


def test_restart_cost_is_paid_on_each_resume():
    free = _plan(WorkloadType.AI_TRAINING, section_hours=0.5).plans[0]
    costly = _plan(WorkloadType.AI_TRAINING, section_hours=0.5,
                   restart_hours=0.25).plans[0]
    assert costly.restarts >= 1
    extra = sum(x.restart_hours for x in costly.sections)
    assert extra == pytest.approx(0.25 * costly.restarts)
    assert costly.facility_energy_kwh == pytest.approx(20 + 10 * extra)
    # Restarting costs something, so fewer pauses are taken.
    assert costly.restarts < free.restarts


def test_large_restart_cost_keeps_the_chain_in_one_block():
    result = _plan(WorkloadType.AI_TRAINING, section_hours=0.5,
                   restart_hours=5)
    plan = result.plans[0]
    assert plan.restarts == 0
    assert result.total_cost == pytest.approx(result.whole_total_cost)


def test_free_job_puts_the_heaviest_section_in_the_cheapest_slot():
    phases = [s.Phase("a", 1, 1), s.Phase("b", 1, 4), s.Phase("c", 1, 2),
              s.Phase("d", 1, 3)]
    result = _plan(WorkloadType.AI_INFERENCE, section_hours=0.5, phases=phases)
    plan = result.plans[0]
    assert plan.mode_used is s.SplitMode.FREE
    by_rank = sorted(plan.sections, key=lambda x: x.section.rank)
    assert [x.average_price for x in by_rank] == [10, 15, 20, 30]
    assert [x.section.label for x in by_rank] == ["b", "d", "c", "a"]


def test_job_sections_never_overlap():
    plan = _plan(WorkloadType.RENDERING).plans[0]
    ordered = sorted(plan.sections, key=lambda x: x.start_time)
    for before, after in zip(ordered, ordered[1:]):
        assert after.start_time >= before.finish_time


def test_staged_free_job_keeps_stage_order():
    settings = s.SplitSettings(WorkloadType.DATA_PROCESSING, s.SplitMode.FREE,
                               0.5, s.DEFAULT_PROFILES[WorkloadType.DATA_PROCESSING],
                               stage_count=2)
    result = s.plan_sections([s.SectionedJob(_job(), settings)], _policy())
    placed = result.plans[0].sections
    first = [x for x in placed if x.section.stage == 0]
    second = [x for x in placed if x.section.stage == 1]
    assert max(x.finish_time for x in first) <= min(x.start_time for x in second)


def test_whole_job_matches_the_existing_portfolio_choice():
    carbons = [300, 200, 50, 400, 20, 60, 500, 90, 80, 70, 10, 30]
    job = _job(candidate=_candidate(carbons=carbons))
    old = optimise_portfolio([job], _policy())
    new = s.plan_sections(
        [s.SectionedJob(job, s.settings_for(WorkloadType.BATCH))],
        _policy(), objective="carbon")
    assert new.plans[0].mode_used is s.SplitMode.WHOLE
    assert new.plans[0].start_time == old.assignments[0].option.start_time
    assert new.total_cost == pytest.approx(old.total_cost)
    assert new.total_carbon_kg == pytest.approx(old.total_carbon_kg)


def test_split_never_costs_more_than_whole_across_jobs():
    jobs = [
        s.SectionedJob(_job("a"), s.settings_for(WorkloadType.AI_TRAINING,
                                                 section_hours=0.5)),
        s.SectionedJob(_job("b"), s.settings_for(WorkloadType.AI_INFERENCE)),
        s.SectionedJob(_job("c", depends_on=("a",)),
                       s.settings_for(WorkloadType.BATCH)),
    ]
    result = s.plan_sections(jobs, _policy(limit=25.0))
    assert result.total_cost <= result.whole_total_cost + 1e-9
    assert not result.unscheduled_job_ids
    by_id = {plan.job.job_id: plan for plan in result.plans}
    assert by_id["c"].start_time >= by_id["a"].finish_time


def test_site_power_limit_is_respected():
    jobs = [s.SectionedJob(_job(name), s.settings_for(WorkloadType.AI_INFERENCE))
            for name in ("a", "b", "c")]
    result = s.plan_sections(jobs, _policy(limit=25.0))
    load: dict = {}
    for plan in result.plans:
        for placed in plan.sections:
            load[placed.start_time] = (load.get(placed.start_time, 0.0)
                                       + placed.section.it_power_kw)
    assert max(load.values()) <= 25.0 + 1e-9


def test_infeasible_mandatory_job_is_refused():
    with pytest.raises(ValueError, match="mandatory job"):
        _plan(WorkloadType.AI_TRAINING, job=_job(hours=1.0))


def test_optional_job_that_does_not_fit_is_left_out():
    jobs = [s.SectionedJob(_job("ok"), s.settings_for(WorkloadType.BATCH)),
            s.SectionedJob(_job("late", hours=1.0, mandatory=False),
                           s.settings_for(WorkloadType.BATCH))]
    result = s.plan_sections(jobs, _policy())
    assert result.unscheduled_job_ids == ["late"]


def test_bad_objective_is_refused():
    with pytest.raises(ValueError, match="objective"):
        s.plan_sections([s.SectionedJob(_job(), s.settings_for("batch"))],
                        _policy(), objective="speed")


# --- free sections against every possible order -----------------------------

def _ticks_for(prices, hours):
    """The 15-second grid for one job on these half-hourly prices."""
    candidate = _candidate(runtime=hours, power=100.0, prices=prices)
    grid = s._grid(candidate, SiteCapacity("GB", "London", 1000.0), None, False)
    return s._TickGrid(grid, {}, START, START + timedelta(minutes=30 * len(prices)),
                       "cost")


@pytest.mark.parametrize("levels", [(1.0,), (1.0, 0.7)])
@pytest.mark.parametrize("stages", [1, 2])
def test_a_free_job_costs_no_more_than_any_order_of_its_sections(levels, stages):
    prices = [90, 20, 70, 15, 60, 95, 10, 40, 55, 30]
    settings = s.settings_for(WorkloadType.DATA_PROCESSING, section_count=5,
                              attributes={"stage_count": stages})
    parts = s.split_sections(2.9, 100.0, settings)
    ticks = _ticks_for(prices, 2.9)
    placed, proven = s._place_free_at_levels(ticks, parts, levels)
    assert proven
    ours = sum(window.cost for _, window, _ in placed)
    orders = [order for order in permutations(parts)
              if [p.stage for p in order] == sorted(p.stage for p in order)]
    by_order = [s._place_chain_at_levels(ticks, order, levels, 0.0, 0.0)
                for order in orders]
    assert ours == pytest.approx(
        min(sum(window.cost for _, window, _ in found) for found in by_order), abs=1e-5)


def test_improving_a_few_at_a_time_comes_close_and_keeps_the_rules(monkeypatch):
    prices = [90, 20, 70, 15, 60, 95, 10, 40, 55, 30, 80, 25, 45, 65, 35, 50]
    settings = s.settings_for(WorkloadType.DATA_PROCESSING, section_count=9,
                              attributes={"stage_count": 2})
    parts = s.split_sections(4.4, 100.0, settings)
    ticks = _ticks_for(prices, 4.4)
    best, proven = s._place_free_at_levels(ticks, parts, (1.0,))
    monkeypatch.setattr(s, "EXACT_WORK", 0)
    near, guessed = s._place_free_at_levels(ticks, parts, (1.0,))
    assert proven and not guessed
    cost = [sum(window.cost for _, window, _ in rows) for rows in (best, near)]
    assert cost[0] <= cost[1] + 1e-6 and cost[1] <= cost[0] * 1.03
    for rows in (best, near):
        assert sorted(option.index for option, _, _ in rows) == list(range(len(parts)))
        assert [option.stage for option, _, _ in rows] == sorted(
            option.stage for option, _, _ in rows)
        assert all(before.finish_time <= after.start_time for (_, before, _), (_, after, _)
                   in zip(rows, rows[1:]))


def test_a_free_job_that_nearly_fills_its_time_still_gets_a_plan():
    """Placing the heaviest first used to leave gaps too short for the rest."""
    settings = s.settings_for(WorkloadType.AI_INFERENCE, section_count=4)
    parts = s.split_sections(3.8, 100.0, settings)
    placed, _ = s._place_free_at_levels(
        _ticks_for([80, 30, 60, 10, 70, 20, 90, 40], 3.8), parts, (1.0,))
    assert placed is not None and len(placed) == len(parts)
