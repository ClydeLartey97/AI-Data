"""Planning on price alone when the carbon forecast is missing."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from adapters.base_adapter import GridDataPoint
from app.api import portfolio_response
from app.markets import MarketContext, market_locations
from core import sections
from core.planner import (PlanningCandidate, PlanningRequest, carbon_complete,
                          optimise)
from core.portfolio import (PortfolioJob, PortfolioPolicy, SiteCapacity,
                            optimise_portfolio, schedule_earliest)
from core.workload_types import WorkloadType

START = datetime(2026, 12, 21, tzinfo=timezone.utc)
PRICES = [90, 80, 20, 70, 60, 50]


def _series(carbon=None):
    return [GridDataPoint(START + timedelta(minutes=30 * i),
                          carbon_intensity=carbon, price=price)
            for i, price in enumerate(PRICES)]


def _candidate(series):
    return PlanningCandidate("a", "hw", "GB", "London", series, 0.5, 2.0, pue=1.0)


def _job(series):
    return PortfolioJob("j", (_candidate(series),), START,
                        START + timedelta(hours=3), 1, "tokens", 1.0)


def test_carbon_complete_needs_every_half_hour():
    assert carbon_complete(_series(100.0))
    assert not carbon_complete(_series(None))
    mixed = _series(100.0)
    mixed[3] = GridDataPoint(mixed[3].timestamp, None, mixed[3].price)
    assert not carbon_complete(mixed)
    assert not carbon_complete([])


def test_planner_ranks_on_price_when_carbon_is_missing():
    request = PlanningRequest(deadline_hours=3, cost_weight=0.5,
                              carbon_weight=0.5, price_only=True)
    result = optimise([_candidate(_series(None))], request)
    assert result.selected.start_time == START + timedelta(hours=1)
    assert not any(option.pareto for option in result.alternatives)


def test_carbon_only_request_falls_back_to_price():
    request = PlanningRequest(deadline_hours=3, cost_weight=0,
                              carbon_weight=1, price_only=True)
    assert request.weights() == (1.0, 0.0, 0.0)
    result = optimise([_candidate(_series(None))], request)
    assert result.selected.start_time == START + timedelta(hours=1)


def test_without_price_only_missing_carbon_still_refuses():
    request = PlanningRequest(deadline_hours=3, cost_weight=0.5, carbon_weight=0.5)
    with pytest.raises(ValueError, match="no feasible plan"):
        optimise([_candidate(_series(None))], request)


def test_carbon_limits_are_refused_without_carbon():
    with pytest.raises(ValueError, match="carbon limit cannot be checked"):
        PlanningRequest(deadline_hours=3, max_carbon_kg=1, price_only=True)
    with pytest.raises(ValueError, match="carbon limit cannot be checked"):
        PortfolioPolicy(capacities=(SiteCapacity("GB", "London", 10),),
                        max_total_carbon_kg=1, price_only=True)


def test_portfolio_schedules_on_price_without_carbon():
    policy = PortfolioPolicy(capacities=(SiteCapacity("GB", "London", 10),),
                             price_only=True)
    result = optimise_portfolio([_job(_series(None))], policy)
    assert result.assignments[0].option.start_time == START + timedelta(hours=1)
    assert result.carbon_available is False
    baseline = schedule_earliest([_job(_series(None))], policy)
    assert baseline.assignments[0].option.start_time == START


def test_portfolio_unchanged_when_carbon_is_present():
    policy = PortfolioPolicy(capacities=(SiteCapacity("GB", "London", 10),))
    result = optimise_portfolio([_job(_series(100.0))], policy)
    assert result.carbon_available is True
    assert result.total_carbon_kg == pytest.approx(0.1)


def test_section_planner_works_without_carbon():
    policy = PortfolioPolicy(capacities=(SiteCapacity("GB", "London", 10),),
                             price_only=True)
    job = sections.SectionedJob(_job(_series(None)),
                                sections.settings_for(WorkloadType.BATCH))
    result = sections.plan_sections([job], policy, objective="carbon")
    assert result.objective == "cost"
    assert result.carbon_available is False
    assert result.plans[0].start_time == START + timedelta(hours=1)


def _context(carbon):
    return MarketContext(
        "GB", "Great Britain", "national", "GB national", _series(carbon),
        "GBP", "£", "N2EX day-ahead auction price", "National carbon forecast",
        "test provenance", "Day-ahead prices", market_locations("GB"),
    )


def _payload():
    return {
        "facility": {"max_power_kw": 10},
        "split": True,
        "jobs": [{
            "job_id": "job-a", "deadline_hours": 3, "work_amount": 10,
            "work_unit": "tokens", "workload_class": "language_generation",
            "run_mode": "inference", "utility": 1, "minimum_quality": 0,
            "require_measured_quality": False,
            "variants": [{
                "candidate_key": "v", "hardware": "hw", "runtime_hours": 0.5,
                "it_power_kw": 2, "pue": 1, "model_id": "m",
                "model_version": "1", "precision": "int4",
                "compute_unit": "gpu", "memory_required_gb": 1,
                "memory_available_gb": 8, "quality_score": 0.9,
                "quality_provenance": "ESTIMATED", "evaluation_suite": "s",
                "evaluation_version": "1", "hardware_provenance": "ESTIMATED",
            }],
        }],
    }


def test_portfolio_api_hides_carbon_when_missing():
    response = portfolio_response(_payload(), _context(None))
    assert response["carbon_available"] is False
    assert "price alone" in response["carbon_note"]
    assert response["total_carbon_kg"] is None
    assert response["assignments"][0]["carbon_kg"] is None
    assert response["assignments"][0]["carbon_g_per_work_unit"] is None
    assert response["sections"]["total_carbon_kg"] is None
    assert response["assignments"][0]["start"] == "2026-12-21T01:00:00+00:00"
    assert response["total_cost"] == pytest.approx(0.02)


def test_portfolio_api_keeps_carbon_when_present():
    response = portfolio_response(_payload(), _context(100.0))
    assert response["carbon_available"] is True
    assert response["total_carbon_kg"] == pytest.approx(0.1)


def test_portfolio_api_refuses_a_carbon_cap_without_carbon():
    payload = _payload()
    payload["facility"]["max_total_carbon_kg"] = 5
    with pytest.raises(ValueError, match="carbon limit cannot be checked"):
        portfolio_response(payload, _context(None))


def test_plan_work_page_knows_carbon_is_missing():
    from app.planner import render
    assert "var CARBON_OK=false;" in render(_context(None))
    assert "var CARBON_OK=true;" in render(_context(100.0))


def test_hardware_page_keeps_cost_when_carbon_is_missing():
    from dataclasses import replace
    from app.markets import summarise_market
    from tests.test_pages import _market_context
    context = _market_context()
    series = [replace(point, carbon_intensity=None) for point in context.series]
    grid = summarise_market(replace(context, series=series))
    assert grid["ok"] is True
    assert grid["price_cheap"] is not None
    assert grid["carbon_clean"] is None
