"""Finding the cheapest combination of device, batch size and way of running."""
from __future__ import annotations

import pytest

from app import combinations
from hardware import saved

DATA = saved.Dataset(id="saved-2", name="Data", examples=5000, tokens_each=200,
                     test_share=0.0)
SETUP = saved.ModelSetup(id="saved-1", name="Setup", model="smollm2-360m", method="lora",
                         precision="fp16", batch_size=8, sequence_length=512, passes=1)
MINE = saved.SavedDevice("saved-3", "Mine", "m5", 1, hourly_cost=0.0)
OTHER = saved.SavedDevice("saved-4", "Other", "m2", 1, hourly_cost=0.0)
EXAMPLE = saved.SavedDevice("example", "Example", "h100_sxm", 8, source="example")
REQUEST = {"jobs": [{"job_id": "a", "plan_mode": "price_limit", "variants": [{"pue": 1.2}]}]}


@pytest.fixture(autouse=True)
def estimates(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAINING_RUNS", str(tmp_path))


def _planner(costs, seen=None):
    """A planner whose price for a job depends only on the hours it is given."""
    def plan(request):
        variant = request["jobs"][0]["variants"][0]
        if seen is not None:
            seen.append(request)
        now = costs(variant)
        return {"sections": {"jobs": [{"mode_options": [
            {"plan_mode": mode, "cost_now": now, "cost_saved": now * share,
             "hardware_cost_now": 0.0, "hardware_cost_added": 0.0,
             "running_hours": variant["runtime_hours"], "finishes_later_hours": later,
             "pauses": 0}
            for mode, share, later in (("keep_running", 0.0, 0.0), ("move", 0.4, 6.0))]}]}}
    return plan


def test_the_cheapest_way_wins_and_running_now_is_still_there():
    found = combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE], _planner(lambda v: 10.0))
    assert found["best"]["plan_mode"] == "move" and found["best"]["total"] == 6.0
    assert found["now"]["plan_mode"] == "now" and found["now"]["total"] == 10.0


def test_another_device_has_to_be_worth_the_move():
    def best(share):
        mine = saved.estimate(MINE, SETUP, DATA)["hardware"]
        cost = _planner(lambda v: 10.0 * (1 if v["hardware"] == mine else share))
        return combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE, OTHER],
                                 cost)["best"]["device_id"]
    assert best(0.995) == MINE.id
    assert best(0.8) == OTHER.id


def test_the_example_device_is_never_suggested():
    found = combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE, EXAMPLE],
                              _planner(lambda v: 1.0))
    assert {row["device_id"] for row in found["combinations"]} == {MINE.id}


def test_a_batch_size_is_offered_but_never_the_first_suggestion():
    calls = []

    def cost(variant):
        calls.append(variant)
        return 10.0 if len(calls) == 1 else 5.0  # every other batch size is cheaper
    found = combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE], _planner(cost))
    assert found["best"]["batch_size"] == 8 and not found["best"]["changes_batch"]
    assert found["batch"]["changes_batch"] and found["batch"]["total"] < found["best"]["total"]


def test_the_way_picked_on_the_page_does_not_limit_the_search():
    seen = []
    combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE], _planner(lambda v: 1.0, seen))
    assert all(request["jobs"][0]["plan_mode"] == "auto" for request in seen)
    assert REQUEST["jobs"][0]["plan_mode"] == "price_limit"  # and the page's own is kept
    assert seen[0]["jobs"][0]["variants"][0]["pue"] == 1.2


def test_a_device_that_would_be_late_is_left_out_with_the_reason():
    found = combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE], lambda request: {})
    assert found["best"] is None
    assert found["left_out"] == [{"device": "Mine",
                                  "why": "It would not finish by the deadline."}]


def test_one_job_at_a_time():
    with pytest.raises(ValueError, match="one job"):
        combinations.rank({"jobs": [{}, {}]}, (MINE, SETUP, DATA), [MINE], lambda r: {})


def test_waiting_has_to_save_at_least_a_penny():
    # Waiting saves 40%, which here is less than half a penny.
    found = combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE], _planner(lambda v: 0.01))
    assert found["best"]["plan_mode"] == "keep_running"
    assert found["combinations"][0]["plan_mode"] == "move"


def test_a_batch_size_that_saves_next_to_nothing_is_not_mentioned():
    found = combinations.rank(REQUEST, (MINE, SETUP, DATA), [MINE],
                              _planner(lambda v: 10.0 - 1e-5 * v["memory_required_gb"]))
    assert found["batch"] is None
