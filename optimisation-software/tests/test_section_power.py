"""Power level and time slot chosen together for each section."""
from __future__ import annotations

import itertools
import random
from datetime import timedelta

import pytest

from core import power_modes
from core import sections as s
from core.planner import PlanningCandidate
from core.portfolio import PortfolioJob
from core.workload_types import WorkloadType
from tests.test_sections import START, _series
from tests.test_split_schedule import _job, _policy, _profile

LEVELS = (0.85, 0.7, 0.6)


def _plan(job, kind=WorkloadType.AI_TRAINING, levels=LEVELS, policy=None, **settings):
    return s.plan_sections([s.SectionedJob(job, s.settings_for(kind, **settings))],
                           policy or _policy(), power_levels=levels)


def _parts(result):
    return [part for plan in result.plans for part in plan.sections]


def test_power_goes_down_when_there_is_time_to_spare():
    result = _plan(_job("j", [50.0] * 16, runtime=2.0))
    assert all(part.section.power_level < 1 for part in _parts(result))
    assert result.total_energy_kwh < result.timing_total_energy_kwh
    assert result.total_cost < result.timing_total_cost


def test_full_power_is_kept_when_there_is_no_time_to_spare():
    result = _plan(_job("j", [50.0] * 4, runtime=2.0))
    assert all(part.section.power_level == 1 for part in _parts(result))
    assert result.total_cost == pytest.approx(result.timing_total_cost)


def test_light_section_takes_the_dear_hour_and_heavy_one_the_cheap_hour():
    # Two hours of dear power, then a cheap spell just long enough for the
    # heavy section at full power. The order is fixed.
    prices = [200, 200, 200, 200, 10, 10]
    result = _plan(_job("j", prices, runtime=2.0), phases=[
        s.Phase("light", 0.5, 0.2), s.Phase("heavy", 0.5, 1.0)])
    light, heavy = _parts(result)
    assert (light.section.label, heavy.section.label) == ("light", "heavy")
    assert light.section.power_level < 1 and heavy.section.power_level == 1
    assert light.finish_time <= heavy.start_time == START + timedelta(hours=2)


def test_full_power_when_electricity_is_paid_to_be_used():
    result = _plan(_job("j", [-20.0] * 16, runtime=2.0))
    assert all(part.section.power_level == 1 for part in _parts(result))


def test_section_power_time_and_energy_agree_with_the_curve():
    result = _plan(_job("j", [50.0] * 16, runtime=2.0, power=10))
    for part in _parts(result):
        mode = power_modes.power_mode(part.section.power_level,
                                      part.section.power_profile)
        assert part.section.hours == pytest.approx(mode.runtime_factor)
        assert part.section.it_power_kw == pytest.approx(
            10 * part.section.coefficient * mode.power_factor)
        assert part.facility_energy_kwh == pytest.approx(part.section.it_energy_kwh)
        assert part.finish_time - part.start_time == timedelta(
            hours=part.section.hours)


def test_lower_power_can_fit_a_site_that_full_power_cannot():
    job = _job("j", [50.0] * 16, runtime=2.0, power=10)
    with pytest.raises(ValueError):
        _plan(job, levels=(), policy=_policy(8.6))
    result = _plan(job, policy=_policy(8.6), phases=[s.Phase("run", 1, 1)])
    assert result.timing_total_cost is None
    assert all(part.section.it_power_kw <= 8.6 for part in _parts(result))


def _chain(job, settings, levels=(1.0, *LEVELS)):
    """The chain placement alone, without the whole-job fallback."""
    candidate = job.candidates[0]
    grid = s._grid(candidate, _policy().capacities[0], None)
    ticks = s._TickGrid(grid, {}, job.earliest_start, job.deadline, "cost")
    parts = s.split_sections(candidate.runtime_hours, candidate.it_power_kw, settings)
    return s._place_chain_at_levels(ticks, parts, levels, settings.restart_hours,
                                    candidate.it_power_kw)


@pytest.mark.parametrize("seed", range(10))
def test_chain_is_as_cheap_as_trying_everything(seed, monkeypatch):
    # Whole minutes, so that every option can be tried.
    monkeypatch.setattr(s, "TICKS_PER_SLOT", 30)
    monkeypatch.setattr(s, "TICK_HOURS", 1 / 60)
    rng = random.Random(seed)
    prices = [float(rng.choice([5, 20, 60, 150, 300])) for _ in range(4)]
    phases = [s.Phase("a", 0.5, rng.uniform(0.2, 1)), s.Phase("b", 0.5, 1.0)]
    settings = s.settings_for(WorkloadType.AI_TRAINING, phases=phases,
                              section_hours=0.5, restart_hours=0.25)
    job = _job("j", prices, runtime=1.0)
    sections = s.split_sections(1.0, 10.0, settings)

    def costs(hours, kw):
        """Exact cost of a steady load from each minute, by overlap with
        each half-hour. Infinite when it would end after the deadline."""
        return [float("inf") if m / 60 + hours > 2 + 1e-9 else sum(
            max(0.0, min(m / 60 + hours, (i + 1) / 2) - max(m / 60, i / 2))
            * kw * price / 1000 for i, price in enumerate(prices))
            for m in range(120)]

    wait = costs(0.25, 10.0)
    best = float("inf")
    for powers in itertools.product((1.0, *LEVELS), repeat=2):
        first, second = (s._at_level(x, p) for x, p in zip(sections, powers))
        one, two = (costs(x.hours, x.it_power_kw) for x in (first, second))
        length = s._ticks(first.hours)
        for start in range(120 - length):
            best = min(best, one[start] + two[start + length])
            for later in range(start + length + 1, 105):
                best = min(best, one[start] + wait[later] + two[later + 15])
    placed = _chain(job, settings)
    assert sum(window.cost for _, window, _ in placed) == pytest.approx(best, abs=1e-5)


@pytest.mark.parametrize("seed", range(12))
def test_power_and_timing_never_cost_more_than_timing_alone(seed):
    rng = random.Random(seed)
    prices = [rng.uniform(-10, 150) for _ in range(20)]
    profile = (_profile(prices, [rng.choice([0, 0, 25]) for _ in prices], base=3)
               if seed % 2 and min(prices) >= 0 else None)
    jobs = [_job("prepare", prices, 0.5, 5),
            _job("train", prices, 2.0, 50, depends_on=("prepare",)),
            _job("evaluate", prices, 1.5, 10, depends_on=("train",))]
    kinds = (WorkloadType.DATA_PROCESSING, WorkloadType.AI_TRAINING,
             WorkloadType.AI_INFERENCE)
    limit = 60.0
    result = s.plan_sections(
        [s.SectionedJob(job, s.settings_for(kind, restart_hours=0.25))
         for job, kind in zip(jobs, kinds)], _policy(limit, profile),
        power_levels=LEVELS)
    assert result.total_cost <= result.timing_total_cost + 1e-9
    assert result.timing_total_cost <= result.whole_total_cost + 1e-9
    plans = {plan.job.job_id: plan for plan in result.plans}
    assert plans["prepare"].finish_time <= plans["train"].start_time
    assert plans["train"].finish_time <= plans["evaluate"].start_time
    parts = _parts(result)
    for plan in result.plans:
        assert plan.finish_time <= plan.job.deadline
        ordered = sorted(plan.sections, key=lambda part: part.start_time)
        for before, after in zip(ordered, ordered[1:]):
            assert before.finish_time <= after.start_time
    for minute in range(0, 600, 5):
        now = START + timedelta(minutes=minute)
        assert sum(part.section.it_power_kw for part in parts
                   if part.start_time <= now < part.finish_time) <= limit + 1e-6


def test_no_levels_changes_nothing():
    prices = [90, 20, 70, 10, 50, 30, 80, 40]
    job = _job("j", prices, runtime=2.0)
    plain, listed = _plan(job, levels=None), _plan(job, levels=[1.0])
    assert plain.total_cost == listed.total_cost == plain.timing_total_cost
    assert plain.power_levels == listed.power_levels == ()


def test_phase_rejects_an_unknown_power_profile():
    with pytest.raises(ValueError, match="power profile"):
        s.Phase("a", 1, 1, "turbo")


def test_a_day_with_a_long_queue_is_planned_quickly():
    import time
    rng = random.Random(1)
    prices = [rng.uniform(10, 150) for _ in range(96)]
    jobs = [s.SectionedJob(_job(f"j{i}", prices, 8.0, 10), s.settings_for(
        WorkloadType.AI_TRAINING if i % 2 else WorkloadType.AI_INFERENCE))
        for i in range(6)]
    began = time.perf_counter()
    s.plan_sections(jobs, _policy(45.0), power_levels=LEVELS)
    assert time.perf_counter() - began < 60


TRAINING, INFERENCE = WorkloadType.AI_TRAINING, WorkloadType.AI_INFERENCE


def _split(hours, kind=TRAINING, **settings):
    return s.split_sections(hours, 50.0, s.settings_for(kind, **settings))


def test_limit_comes_from_the_job():
    def limit(hours, phases=None, kind=TRAINING):
        return s.section_limit(hours, s.settings_for(kind, phases=phases))

    # 30 min of data preparation, 8.5 h of training, 1 h of evaluation.
    assert limit(10) == 3 + 51 + 6
    assert limit(2) < limit(4) < limit(10) < limit(40) <= s.MOST_COUNTED
    assert limit(400) <= s.MOST_COUNTED
    assert limit(0.15, [s.Phase("run", 1, 1)]) == 1
    # Every small change of power adds a section, down to one minute.
    steps = [s.Phase(f"p{i}", 1, 1 + 0.02 * (i % 2)) for i in range(20)]
    assert limit(1, [s.Phase("run", 1, 1)]) == 6
    assert limit(1, steps) == 20
    # A job that cannot be split has one.
    assert limit(10, kind=WorkloadType.CUSTOM) == 1


@pytest.mark.parametrize("hours", (0.7, 3.3, 10.0, 75.0))
@pytest.mark.parametrize("kind", (TRAINING, INFERENCE, WorkloadType.DATA_PROCESSING))
def test_any_count_adds_up_to_the_same_job(hours, kind):
    limit = s.section_limit(hours, s.settings_for(kind))
    for count in {1, 2, 3, limit // 2 or 1, limit, limit + 50}:
        parts = _split(hours, kind, section_count=count)
        assert len(parts) == min(count, limit)
        assert sum(part.hours for part in parts) == pytest.approx(hours)
        assert sum(part.it_energy_kwh for part in parts) == pytest.approx(50 * hours)
        assert min(part.hours for part in parts) > 0
        assert sorted(part.rank for part in parts) == list(range(1, len(parts) + 1))


def test_sections_follow_the_changes_in_power():
    parts = _split(10, section_count=3)
    assert [round(part.hours, 6) for part in parts] == [0.5, 8.5, 1.0]
    assert [part.label for part in parts] == ["data preparation", "training", "evaluation"]
    # With two, the short light start joins the training, or the evaluation
    # does, whichever loses less detail.
    assert len(_split(10, section_count=2)) == 2


def test_ordered_job_only_pauses_at_checkpoints_and_phase_changes():
    parts = _split(10, section_count=60)
    at, allowed = 0.0, []
    for part in parts:
        if part.can_pause:
            allowed.append(round(at, 3))
        at += part.hours
    assert allowed == [0, 0.5, *range(1, 10)]
    prices = [300, 10] * 24
    job = _job("j", prices, runtime=10.0)
    placed = _chain(job, s.settings_for(TRAINING, section_count=60))
    assert any(resumed for _, _, resumed in placed)
    assert all(section.can_pause for section, _, resumed in placed if resumed)


@pytest.mark.parametrize("kind", (TRAINING, INFERENCE))
def test_more_sections_do_not_cost_more(kind):
    rng = random.Random(3)
    prices = [rng.uniform(10, 200) for _ in range(48)]
    job = _job("j", prices, runtime=8.0)
    cost = {count: _plan(job, kind, section_count=count).total_cost
            for count in (3, 12, 48)}
    assert cost[48] <= cost[12] * 1.002 <= cost[3] * 1.004


def test_short_sections_share_a_half_hour_of_on_site_power():
    prices = [50.0] * 8
    profile = _profile(prices, [10] * 8)
    job = _job("j", prices, runtime=2.0, power=20)
    result = _plan(job, INFERENCE, levels=(), policy=_policy(profile=profile),
                   section_count=12)
    plan = result.plans[0]
    assert plan.cost == pytest.approx(result.total_cost, rel=0.02)


def test_section_count_must_be_a_positive_whole_number():
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="section_count"):
            s.settings_for(TRAINING, section_count=bad)


def _request(**extra):
    from tests.test_api import _portfolio_payload
    return {**_portfolio_payload(), "split": True, **extra}


def _respond(payload):
    from app.api import portfolio_response
    from tests.test_power_modes import _long_context
    return portfolio_response(payload, _long_context())


def test_api_returns_the_power_of_each_section():
    plan = _respond(_request(section_power_levels=[0.7]))["sections"]
    assert plan["power_levels"] == [1.0, 0.7]
    assert plan["power_provenance"] == "ESTIMATED"
    assert plan["total_cost"] <= plan["timing_total_cost"] + 1e-9
    levels = {part["power_level"] for job in plan["jobs"] for part in job["sections"]}
    assert levels <= {1.0, 0.7}


def test_api_without_levels_stays_at_full_power():
    plan = _respond(_request())["sections"]
    assert plan["power_levels"] == [] and plan["power_provenance"] is None
    assert all(part["power_level"] == 1 for job in plan["jobs"]
               for part in job["sections"])


@pytest.mark.parametrize("extra, message", [
    ({"split": False, "section_power_levels": [0.7]}, "needs split"),
    ({"section_power_levels": [0.7], "power_caps": [0.7]}, "not both"),
    ({"section_power_levels": [0.1]}, "between"),
    ({"section_power_levels": "low"}, "list"),
])
def test_api_refuses_bad_power_levels(extra, message):
    with pytest.raises(ValueError, match=message):
        _respond(_request(**extra))


def test_api_cuts_a_job_into_the_sections_asked_for():
    def plan(count):
        payload = _request(section_power_levels=[0.7])
        for job in payload["jobs"]:
            job["section_count"] = count
        return _respond(payload)["sections"]["jobs"]

    for job in plan("max"):
        assert len(job["sections"]) in {1, job["section_limit"]}
        assert job["power_steps"] <= job["section_limit"]
    assert all(len(job["sections"]) <= 2 for job in plan(2))
    for bad in (0, 1.5, True, "lots"):
        with pytest.raises(ValueError, match="section_count"):
            plan(bad)
