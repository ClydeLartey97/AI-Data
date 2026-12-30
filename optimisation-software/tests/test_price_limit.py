"""Jobs with their own price limit: they run at or below it and are idle above."""
from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from app.api import portfolio_response
from core import sections as s
from core.workload_types import WorkloadType
from tests.test_power_modes import _long_context
from tests.test_section_power import _request

#: Half-hour prices: cheap, dear, cheap, in between, then cheap.
PRICES = [20.0] * 4 + [200.0] * 6 + [20.0] * 4 + [90.0] * 4 + [20.0] * 30


def _reply(prices=PRICES, power_kw=5, **job):
    payload = _request(section_power_levels=[.85, .7, .6], compare_plan_modes=True)
    row = {**payload["jobs"][0], "plan_mode": "price_limit", "price_limit": 50,
           "workload_type": "ai_training", "deadline_hours": 20,
           "restart_hours": 0.1, "section_count": "max", **job}
    row["variants"] = [{**row["variants"][0], "runtime_hours": 4,
                        "it_power_kw": power_kw}]
    payload["jobs"] = [{key: value for key, value in row.items() if value is not None}]
    payload["facility"] = {**payload["facility"], "max_power_kw": 10.0}
    return portfolio_response(payload, _long_context(tuple(prices)))["sections"]


def _job(**job):
    reply = _reply(**job)
    assert not reply.get("error"), reply
    return reply["jobs"][0]


def _most_paid(row):
    return max(part["average_price"] for part in row["sections"])


def test_it_never_runs_above_the_limit():
    row = _job()
    assert row["plan_mode"] == "price_limit"
    assert row["price_limit"] == row["price_limit_used"] == 50
    assert _most_paid(row) <= 50


def test_a_higher_limit_runs_in_more_hours_and_finishes_no_later():
    finish = [_job(price_limit=limit)["finish"] for limit in (50, 100, 300)]
    assert finish == sorted(finish, reverse=True) and finish[0] > finish[-1]


def test_a_limit_above_every_price_runs_at_once():
    row = _job(price_limit=300)
    used, = [o for o in row["mode_options"] if o["plan_mode"] == "price_limit"]
    assert used["pauses"] == 0
    # A slowed section can end part way through a 15-second step.
    ends = [(datetime.fromisoformat(a["finish"]), datetime.fromisoformat(b["start"]))
            for a, b in itertools.pairwise(row["sections"])]
    assert all(start - finish < timedelta(seconds=15) for finish, start in ends)


def test_the_limit_is_raised_only_as_far_as_the_deadline_needs():
    # Four hours of work, and two cheap hours at each end of a dear stretch.
    row = _job(deadline_hours=6)
    assert row["price_limit"] == 50 and row["price_limit_used"] == 200
    # With the 90s in reach, those are enough.
    assert _job(prices=[20.0] * 4 + [200.0] * 4 + [90.0] * 40,
                deadline_hours=8)["price_limit_used"] == 90


@pytest.mark.parametrize("changes", [{"power_limit_supported": False},
                                     {"workload_type": "ai_inference"}])
def test_other_kinds_of_job_keep_to_the_limit_too(changes):
    assert _most_paid(_job(**changes)) <= 50


def test_the_comparison_has_three_ways_with_their_run_time():
    row = _job()
    options = {o["plan_mode"]: o for o in row["mode_options"]}
    assert set(options) == {"move", "keep_running", "price_limit"}
    limit = options["price_limit"]
    assert limit["pauses"] >= 1 and limit["price_limit_used"] == 50
    for option in options.values():
        assert option["running_hours"] == pytest.approx(option["time_factor"] * 4)
    assert options["keep_running"]["pauses"] == 0


def test_a_limit_is_only_compared_when_another_way_is_chosen():
    with_limit, without = _job(plan_mode="auto"), _job(plan_mode="auto", price_limit=None)
    assert with_limit["plan_mode"] == without["plan_mode"] != "price_limit"
    assert with_limit["recommended_mode"] == without["recommended_mode"]
    assert with_limit["sections"] == without["sections"]
    assert len(with_limit["mode_options"]) == len(without["mode_options"]) + 1


def test_the_way_needs_a_limit_and_the_limit_needs_a_number():
    with pytest.raises(ValueError, match="price_limit"):
        _reply(price_limit=None)
    for bad in ("cheap", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="price_limit"):
            _reply(price_limit=bad)


def test_it_cannot_be_combined_with_never_pausing():
    settings = s.settings_for(WorkloadType.AI_TRAINING, keep_running=True)
    with pytest.raises(ValueError, match="cannot both"):
        replace(settings, price_limit=50.0)
