"""Power-limited run modes: the curves, the plan and portfolio APIs and the
Plan work page."""
from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest

from app.api import plan_response, portfolio_response, score_response
from core import power_modes
from core.power_modes import (CURVES, apply_mode, normalise_caps, power_mode,
                              profile_for_task, with_power_modes)
from tests.test_api import _context, _payload, _portfolio_payload


def _long_context(prices=(50,) * 24):
    from datetime import timedelta
    context = _context()
    first = context.series[0]
    return replace(context, series=[
        replace(first, timestamp=first.timestamp + timedelta(minutes=30 * i),
                price=price) for i, price in enumerate(prices)])


def test_every_default_mode_uses_less_energy_and_takes_longer():
    for profile in CURVES:
        for cap in (0.6, 0.7, 0.85):
            mode = power_mode(cap, profile)
            assert mode.runtime_factor > 1
            assert mode.power_factor == pytest.approx(0.25 + 0.75 * cap)
            assert mode.energy_factor < 1


def test_known_values_and_interpolation():
    mode = power_mode(0.85, "compute_bound")
    assert mode.throughput == pytest.approx(0.95)
    assert mode.energy_factor == pytest.approx(0.8875 / 0.95)
    assert power_mode(0.775, "compute_bound").throughput == pytest.approx(0.905)


def test_profiles_follow_the_task():
    assert profile_for_task("training") == "compute_bound"
    assert profile_for_task("inference") == "memory_bound"
    assert profile_for_task("evaluation") == "mixed"


@pytest.mark.parametrize("bad", [
    "0.85", 0.85, [0.4], [0.55], [1.1], [True], ["0.7"], [float("nan")],
    [None], [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9], [0.85, 0.851],
])
def test_bad_caps_are_refused(bad):
    with pytest.raises(ValueError):
        normalise_caps(bad)


def test_full_power_is_always_tried():
    assert normalise_caps(None) == normalise_caps([]) == normalise_caps([1]) == ()
    assert normalise_caps([0.7, 0.85, 0.7]) == (1.0, 0.85, 0.7)


def test_a_limit_on_measured_hardware_is_no_longer_measured():
    from core.planner import PlanningCandidate
    context = _context()
    base = PlanningCandidate(
        key="a", hardware="Device", market="GB", location="London",
        series=context.series, runtime_hours=1, it_power_kw=10, pue=1.2,
        memory_ok=True, currency="GBP", hardware_provenance="MEASURED",
        grid_provenance="test", notes=())
    assert apply_mode(base, power_mode(1.0)) is base
    full, limited = with_power_modes([base], [1.0, 0.85], "compute_bound")
    assert full is base
    assert limited.key == "a@cap85"
    assert limited.hardware == "Device at 85% power"
    assert limited.hardware_provenance == "ESTIMATED"
    assert limited.runtime_hours == pytest.approx(1 / 0.95)
    assert limited.it_power_kw == pytest.approx(8.875)


def test_plan_without_caps_is_unchanged():
    plain = plan_response(_payload(), _context())
    for caps in (None, [], [1.0]):
        assert plan_response({**_payload(), "power_caps": caps}, _context()) == plain
    assert plain["power_caps"] == []
    assert plain["selected"]["power_limit"] is None


def test_plan_picks_the_limit_that_costs_least():
    payload = _payload()
    payload["planning"]["deadline_hours"] = 10
    payload["power_caps"] = [0.85, 0.7]
    context = _long_context()
    plain = plan_response({**payload, "power_caps": None}, context)
    response = plan_response(payload, context)
    chosen = response["selected"]
    mode = power_mode(0.7, "compute_bound")
    assert response["power_caps"] == [1.0, 0.85, 0.7]
    assert chosen["candidate_key"].endswith("@cap70")
    assert chosen["hardware_provenance"] == "ESTIMATED"
    assert chosen["power_limit"] == power_modes.describe(mode)
    assert chosen["runtime_hours"] == pytest.approx(
        plain["selected"]["runtime_hours"] * mode.runtime_factor)
    assert chosen["cost"] == pytest.approx(
        plain["selected"]["cost"] * mode.energy_factor)
    assert response["feasible_count"] > plain["feasible_count"]


def test_a_limit_that_misses_the_deadline_is_dropped():
    payload = _payload()
    context = _long_context()
    hours = plan_response(payload, context)["selected"]["runtime_hours"]
    payload["planning"]["deadline_hours"] = hours * 1.02
    payload["power_caps"] = [0.85, 0.7]
    response = plan_response(payload, context)
    assert response["selected"]["power_limit"] is None
    assert response["feasible_count"] == 1


def test_a_saved_limited_plan_can_be_scored():
    context = _long_context()
    payload = {**_payload(), "power_caps": [0.7]}
    payload["planning"]["deadline_hours"] = 10
    response = plan_response(payload, context)
    points = [{"ts": p.timestamp.isoformat(), "price": p.price,
               "carbon": p.carbon_intensity} for p in context.series]
    score = score_response({
        "id": "d1", "market": "GB", "location": "London", "signals": points,
        "request": payload, "response": response,
        "created_at": context.series[0].timestamp.isoformat(),
    }, {"realised_points": [
        {"timestamp": row["ts"], "price": row["price"],
         "carbon_intensity_g_per_kwh": row["carbon"]} for row in points]})
    assert score["realised_selected"]["candidate_key"].endswith("@cap70")


def test_portfolio_without_caps_is_unchanged():
    plain = portfolio_response(_portfolio_payload(), _context())
    assert portfolio_response(
        {**_portfolio_payload(), "power_caps": []}, _context()) == plain
    assert all(row["power_limit"] is None for row in plain["assignments"])
    assert plain["earliest_run_counterfactual"]["full_power"] is True


def test_portfolio_compares_limited_work_with_full_power_now():
    payload = {**_portfolio_payload(), "power_caps": [0.7]}
    payload["facility"]["max_power_kw"] = 5
    for job in payload["jobs"]:
        job["deadline_hours"] = 8
    context = _long_context()
    plain = portfolio_response({**payload, "power_caps": None}, context)
    response = portfolio_response(payload, context)
    mode = power_mode(0.7, "memory_bound")
    for row in response["assignments"]:
        assert row["candidate_key"].endswith("@cap70")
        assert row["power_limit"]["cap"] == 0.7
        assert row["hardware_provenance"] == "ESTIMATED"
        assert row["model_id"] == "reference-language-model"
    assert response["total_energy_kwh"] == pytest.approx(
        plain["total_energy_kwh"] * mode.energy_factor)
    # The comparison is the same work at full power, not limited work.
    assert (response["earliest_run_counterfactual"]["total_energy_kwh"]
            == plain["earliest_run_counterfactual"]["total_energy_kwh"])
    # Variants the caller sent, not the copies made here.
    assert response["eligible_variant_counts"] == {"job-a": 1, "job-b": 1}


def test_one_job_can_opt_out():
    payload = {**_portfolio_payload(), "power_caps": [0.7]}
    payload["facility"]["max_power_kw"] = 5
    payload["jobs"][1]["power_caps"] = []
    for job in payload["jobs"]:
        job["deadline_hours"] = 8
    rows = {row["job_id"]: row for row in portfolio_response(
        payload, _long_context())["assignments"]}
    assert rows["job-a"]["power_limit"]["cap"] == 0.7
    assert rows["job-b"]["power_limit"] is None


def test_a_limit_lets_work_fit_a_small_connection():
    payload = _portfolio_payload()
    payload["facility"]["max_power_kw"] = 0.8
    for job in payload["jobs"]:
        job["deadline_hours"] = 8
    context = _long_context()
    with pytest.raises(ValueError):
        portfolio_response(payload, context)
    response = portfolio_response({**payload, "power_caps": [0.7]}, context)
    assert len(response["assignments"]) == 2
    assert response["earliest_run_counterfactual"]["full_power"] is False


def test_sections_can_use_a_limit():
    payload = {**_portfolio_payload(), "power_caps": [0.7], "split": True}
    payload["facility"]["max_power_kw"] = 5
    for job in payload["jobs"]:
        job["deadline_hours"] = 8
    sections = portfolio_response(payload, _long_context())["sections"]
    assert "error" not in sections
    assert all(job["candidate_key"].endswith("@cap70") for job in sections["jobs"])


def test_clashing_variant_keys_are_refused():
    payload = {**_portfolio_payload(), "power_caps": [0.7]}
    twin = dict(payload["jobs"][0]["variants"][0])
    twin["candidate_key"] += "@cap70"
    payload["jobs"][0]["variants"].append(twin)
    with pytest.raises(ValueError, match="clash"):
        portfolio_response(payload, _context())


def test_plan_work_uses_the_same_factors_as_the_server():
    from app.planner import render
    page = render(_context())
    modes = json.loads(re.search(r"var POWER_MODES=(\{.*?\});", page).group(1))
    for task, rows in modes.items():
        assert [row["cap"] for row in rows] == list(power_modes.DEFAULT_CAPS)
        for row in rows:
            mode = power_mode(row["cap"], profile_for_task(task))
            assert row["runtime"] == mode.runtime_factor
            assert row["power"] == mode.power_factor
    assert page.count('id="powerlimit"') == 1
    assert "power_caps:powerModes()" in page
