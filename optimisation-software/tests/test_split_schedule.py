"""The split schedule on Overview: it counts on-site power, never costs more
than the whole-job schedule it starts from, and the page describes it fairly."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
from datetime import timedelta

import pytest

from app import template
from core import sections as s
from core.energy import (EnergySource, FacilityPoint, SiteEnergyProfile,
                         SupplyPoint)
from core.planner import PlanningCandidate
from core.portfolio import (PortfolioJob, PortfolioPolicy, SiteCapacity,
                            optimise_portfolio)
from core.workload_types import WorkloadType
from tests.test_sections import START, _series

NODE = shutil.which("node")


def _profile(prices, solar, *, base=0.0, solar_cost=0.0):
    stamps = [START + timedelta(minutes=30 * i) for i in range(len(prices))]
    return SiteEnergyProfile(
        "GB", "London", tuple(FacilityPoint(t, base) for t in stamps),
        (EnergySource("solar", "Solar", "solar", tuple(
            SupplyPoint(t, kw, solar_cost, 0.0) for t, kw in zip(stamps, solar))),
         EnergySource("grid", "Grid", "other", tuple(
             SupplyPoint(t, 1000.0, price, 100.0)
             for t, price in zip(stamps, prices)),
             renewable=False, delivery_type="grid", dispatchable=True)),
        dispatch_priority="cost")


def _job(job_id, prices, runtime=1.0, power=10.0, hours=None, depends_on=()):
    candidate = PlanningCandidate("a", "hw", "GB", "London", _series(prices),
                                  runtime, power, pue=1.0)
    return PortfolioJob(job_id, (candidate,), START,
                        START + timedelta(hours=hours or len(prices) / 2), 1,
                        "tokens", 1.0, depends_on=depends_on)


def _policy(limit=100.0, profile=None):
    return PortfolioPolicy(
        capacities=(SiteCapacity("GB", "London", limit),),
        energy_profiles=(profile,) if profile else (), energy_priority="cost")


def test_sections_go_where_on_site_power_is_left_over():
    prices = [10, 90, 90, 90, 90, 90]
    solar = [0, 0, 15, 0, 15, 0]
    job = s.SectionedJob(_job("j", prices), s.settings_for(
        WorkloadType.AI_INFERENCE, phases=[s.Phase("run", 1, 1)]))
    # 5 kW of base load comes first, which leaves 10 kW of the solar.
    result = s.plan_sections([job], _policy(profile=_profile(prices, solar, base=5)))
    starts = [item.start_time for item in result.plans[0].sections]
    assert starts == [START + timedelta(hours=1), START + timedelta(hours=2)]
    assert result.total_cost == pytest.approx(0)
    assert result.total_cost == pytest.approx(result.energy_dispatches[0].ai_cost)


def test_on_site_power_is_not_counted_twice():
    prices = [50, 40, 60]
    jobs = [s.SectionedJob(_job(name, prices, runtime=0.5),
                           s.settings_for(WorkloadType.AI_INFERENCE))
            for name in ("a", "b")]
    result = s.plan_sections(jobs, _policy(profile=_profile(prices, [10, 0, 0])))
    # One job takes the solar, the other the cheapest grid half-hour.
    assert sorted(plan.start_time for plan in result.plans) == [
        START, START + timedelta(minutes=30)]
    assert result.total_cost == pytest.approx(5 * 40 / 1000)


@pytest.mark.parametrize("seed", range(12))
def test_splitting_never_costs_more_than_the_whole_job_schedule(seed):
    rng = random.Random(seed)
    prices = [rng.uniform(10, 150) for _ in range(16)]
    profile = (_profile(prices, [rng.choice([0, 0, 25]) for _ in prices], base=3)
               if seed % 2 else None)
    jobs = [_job("prepare", prices, 0.5, 5),
            _job("train", prices, 2.0, 50, depends_on=("prepare",)),
            _job("evaluate", prices, 1.0, 10, depends_on=("train",))]
    types = (WorkloadType.AI_TRAINING, WorkloadType.AI_TRAINING,
             WorkloadType.AI_INFERENCE)
    policy = _policy(60.0, profile)
    whole = optimise_portfolio(jobs, policy)
    result = s.plan_sections(
        [s.SectionedJob(job, s.settings_for(kind, restart_hours=0.25))
         for job, kind in zip(jobs, types)], policy,
        whole_schedule=[(item.job.job_id, item.option.candidate.key,
                         item.option.start_time) for item in whole.assignments])
    assert result.total_cost <= whole.total_cost + 1e-9
    plans = {plan.job.job_id: plan for plan in result.plans}
    assert plans["prepare"].finish_time <= plans["train"].start_time
    assert plans["train"].finish_time <= plans["evaluate"].start_time
    for plan in result.plans:
        assert plan.finish_time <= plan.job.deadline


def _page_calls(expression):
    page = template.load("workloads.html")
    source = page[page.index("function finishOf("):page.index("function renderSections(")]
    line = lambda name: next(row for row in page.splitlines()
                             if row.startswith(f"function {name}("))
    source = ("var CURRENCY='GBP',document={addEventListener:function(){}};"
              "function money(v,c){return c+Number(v).toFixed(2)}"
              "function percent(v){return Number(v).toFixed(1)+'%'}"
              + page[page.index("function share("):page.index("\n", page.index("function share("))]
              + "\n".join(["", line("length"), line("lasting"), line("short"), ""])
              + source
              + f"\nconsole.log(JSON.stringify({expression}))")
    done = subprocess.run([NODE, "-"], input=source, capture_output=True,
                          text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _result(split_cost, *, sections=2, unscheduled=()):
    row = {"job_id": "a", "start": "2026-01-01T00:00:00+00:00",
           "finish": "2026-01-01T02:00:00+00:00"}
    base = {"total_cost": 12, "total_energy_kwh": 10, "total_carbon_kg": None,
            "assignments": [row]}
    return {"market": {"currency": "GBP"}, "total_cost": 10,
            "assignments": [{**row, "model_id": "m"}], "unscheduled_job_ids": [],
            "earliest_run_counterfactual": base, "energy_dispatch": None,
            "sections": {"total_cost": split_cost, "total_energy_kwh": 11,
                         "total_carbon_kg": None, "energy_dispatch": None,
                         "unscheduled_job_ids": list(unscheduled),
                         "jobs": [{**row, "finish": "2026-01-01T05:00:00+00:00",
                                   "sections": [{}] * sections}]}}


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_page_says_whether_splitting_helps():
    def verdict(result):
        return _page_calls(f"splitVerdict({json.dumps(result)})")

    better = verdict(_result(9))
    assert better["ok"] and better["better"]
    assert "GBP1.00 (10.0%) less" in better["text"]
    worse = verdict(_result(11))
    assert worse["ok"] and not worse["better"] and "more than" in worse["text"]
    assert "No job here" in verdict(_result(9, sections=1))["text"]
    assert not verdict(_result(9, unscheduled=("b",)))["ok"]
    assert not verdict({**_result(9), "sections": None})["ok"]
    assert not verdict({**_result(9), "sections": {"error": "no room"}})["ok"]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_split_view_is_compared_with_running_now():
    view = _page_calls(f"splitResult({json.dumps(_result(9))})")
    delta = view["earliest_run_counterfactual"]["optimisation_delta"]
    assert view["total_cost"] == 9 and view["assignments"][0]["model_id"] == "m"
    assert delta["cost_saved"] == 3 and delta["energy_saved_kwh"] == -1
    assert delta["workflow_completion_delay_hours"] == 3
    assert delta["carbon_avoided_kg"] is None


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_page_says_what_timing_and_lower_power_each_save():
    result = _result(7)
    result["sections"].update(timing_total_cost=9)
    result["sections"]["jobs"][0]["sections"] = [{"power_level": 0.7}]
    found = _page_calls(f"splitVerdict({json.dumps(result)})")
    assert found["ok"] and found["better"]
    assert "GBP5.00 (41.7%) less than running everything now" in found["text"]
    assert "timing saves GBP3.00 and turning power down saves GBP2.00" in found["text"]


def test_overview_plans_by_itself():
    page = template.load("workloads.html")
    assert "Promise.all([loadSavedSite(),loadPairs()]).then(function(){buildPlan(true)})" in page
    assert "payload.section_power_levels=[.85,.7,.6]" in page
    assert page.index('id="scheduleSection"') < page.index("<h2>Jobs</h2>")
