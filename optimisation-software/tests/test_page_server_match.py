"""Plan work ranks plans in the browser and the server ranks them again when a
plan is saved. These tests run the page's own JavaScript and compare the two."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import replace
from datetime import timedelta

import pytest

from app.api import plan_response
from app.planner import render
from core.estimator import WorkloadSpec, estimate_device
from core.planner import PlanningCandidate, PlanningRequest, optimise
from hardware import catalogue
from hardware.resolve import decode_bandwidth
from tests.test_api import _context

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")

PRESETS = {"balanced": (50, 50, 0), "cost": (100, 0, 0),
           "carbon": (0, 100, 0), "speed": (0, 0, 100)}
TOKENS = {"training": 1e9, "inference": 1e7}


def _grid(carbon=True, periods=96):
    """Two days of prices and carbon that move out of step."""
    context = _context()
    first = context.series[0]
    return replace(context, series=[
        replace(first, timestamp=first.timestamp + timedelta(minutes=30 * i),
                price=60 + 40 * ((i * 7) % 31) / 31 - i / 9,
                carbon_intensity=(90 + 80 * ((i * 11) % 37) / 37
                                  if carbon else None))
        for i in range(periods)])


def _run_page(context, states):
    """The page's estimate for every device, and its chosen plan, per state."""
    page = render(context)
    # Everything before `tile` is data and arithmetic, with no page elements.
    source = page[page.index("var D="):page.index("function tile(")]
    source += """
var base=Object.assign({},S);
console.log(JSON.stringify(%s.map(function(state){Object.assign(S,base,state);
var estimates={};Object.keys(D).forEach(function(k){estimates[k]=estimate(k)});
var out=enumerate().options,x=out[0];
return {estimates:estimates,count:out.length,selected:x&&{key:x.e.key,start:x.start,
hours:x.e.hours,finish:x.delay+x.e.hours,cost:x.cost,total:x.total,
first:Math.min.apply(null,out.map(o=>o.delay+o.e.hours))}}})));
""" % json.dumps(states)
    done = subprocess.run([NODE, "-"], input=source, capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _state(task, preset="balanced", **extra):
    cost, carbon, delay = PRESETS[preset]
    return {"task": task, "tokens": TOKENS[task], "costW": cost,
            "carbonW": carbon, "delayW": delay, **extra}


def _workload(task):
    return {"model_key": "llama31-8b", "task": task, "precision": "bf16",
            "tokens": TOKENS[task], "accelerator_count": 8}


@needs_node
@pytest.mark.parametrize("task", ["training", "inference"])
def test_every_device_has_the_same_estimate_on_both_paths(task):
    page = _run_page(_grid(), [_state(task)])[0]["estimates"]
    assert page.keys() == catalogue.CATALOGUE.keys()
    spec = WorkloadSpec(**_workload(task))
    for key, device in catalogue.CATALOGUE.items():
        server = estimate_device(spec, device)
        assert page[key]["hours"] == pytest.approx(
            server.runtime_hours, rel=1e-12), key
        assert page[key]["itkw"] == pytest.approx(
            server.it_power_kw, rel=1e-12), key
        assert page[key]["fit"] == server.memory_ok, key


@needs_node
@pytest.mark.parametrize("carbon", [True, False])
@pytest.mark.parametrize("task", ["training", "inference"])
def test_every_button_gives_the_server_plan(task, carbon):
    context = _grid(carbon)
    cases = [(preset, limit) for preset in PRESETS for limit in ("off", "try")
             if carbon or preset != "carbon"]
    pages = _run_page(context, [
        _state(task, preset, powerlimit=limit) for preset, limit in cases])
    for (preset, limit), page in zip(cases, pages):
        cost, carbon_weight, delay = PRESETS[preset]
        server = plan_response({
            "workload": _workload(task),
            "planning": {"deadline_hours": 24, "cost_weight": cost,
                         "carbon_weight": carbon_weight, "delay_weight": delay},
            "power_caps": [1, 0.85, 0.7] if limit == "try" else [],
        }, context)
        chosen, case = page["selected"], (preset, limit)
        # Server keys carry the grid: h100-sxm:GB:London@cap85.
        assert re.sub(r":[^@]*", "", server["selected"]["candidate_key"]) \
            == chosen["key"], case
        assert server["selected"]["delay_hours"] == chosen["start"] / 2, case
        assert server["selected"]["cost"] == pytest.approx(chosen["cost"]), case
        assert server["feasible_count"] == page["count"], case
        if preset == "speed":
            assert chosen["finish"] == chosen["first"], case


@needs_node
@pytest.mark.parametrize("rate", [0.02, 0.5, 3])
@pytest.mark.parametrize("task", ["training", "inference"])
def test_a_priced_accelerator_hour_gives_the_server_plan(task, rate):
    context, presets = _grid(), ["balanced", "cost"]
    pages = _run_page(context, [
        _state(task, preset, gpuhour=rate) for preset in presets])
    for preset, page in zip(presets, pages):
        cost, carbon, delay = PRESETS[preset]
        server = plan_response({
            "workload": _workload(task),
            "planning": {"deadline_hours": 24, "cost_weight": cost,
                         "carbon_weight": carbon, "delay_weight": delay},
            "accelerator_hour_cost": rate,
        }, context)["selected"]
        chosen = page["selected"]
        assert re.sub(r":[^@]*", "", server["candidate_key"]) == chosen["key"]
        assert server["delay_hours"] == chosen["start"] / 2
        assert server["total_cost"] == pytest.approx(chosen["total"])
        assert server["total_cost"] == pytest.approx(
            server["cost"] + server["hardware_time_cost"])


def test_a_dear_accelerator_hour_stops_the_plan_waiting():
    def delay(rate):
        return plan_response({
            "workload": _workload("training"),
            "planning": {"deadline_hours": 24, "cost_weight": 100,
                         "carbon_weight": 0, "delay_weight": 0},
            "accelerator_hour_cost": rate}, _grid())["selected"]["delay_hours"]
    assert delay(0) > 0
    assert delay(3) == 0


def _candidate(key, runtime, power, prices=(50,) * 8):
    context = _context()
    first = context.series[0]
    return PlanningCandidate(
        key, key, "GB", "London",
        [replace(first, timestamp=first.timestamp + timedelta(minutes=30 * i),
                 price=price) for i, price in enumerate(prices)],
        runtime, power, pue=1.0)


def test_delay_alone_picks_the_first_to_finish_not_the_cheapest():
    slow, fast = _candidate("slow", 3, 1), _candidate("fast", 1, 50)
    chosen = optimise([slow, fast], PlanningRequest(
        4, cost_weight=0, carbon_weight=0, delay_weight=1)).selected
    assert (chosen.candidate.key, chosen.start_index) == ("fast", 0)


def test_a_fast_device_wins_even_when_it_must_start_later():
    # No price until 01:00 for the fast device, so it cannot start before then.
    slow = _candidate("slow", 3, 1)
    fast = _candidate("fast", 1, 50, prices=(None, None) + (50,) * 6)
    chosen = optimise([slow, fast], PlanningRequest(
        4, cost_weight=0.001, carbon_weight=0, delay_weight=1)).selected
    assert (chosen.candidate.key, chosen.start_index) == ("fast", 2)
    # The start delay is still reported from the start.
    assert chosen.delay_hours == 1
    assert chosen.finish_delay_hours == 2


def test_equal_finishes_go_to_the_cheaper_device():
    dear, cheap = _candidate("dear", 1, 9), _candidate("cheap", 1, 2)
    chosen = optimise([dear, cheap], PlanningRequest(
        4, cost_weight=0, carbon_weight=0, delay_weight=1)).selected
    assert chosen.candidate.key == "cheap"


def test_inference_names_the_bandwidth_it_used_and_where_it_came_from():
    expected = {"m2": (75.7, "MEASURED"), "m2-max": (302.8, "DERIVED"),
                "m2-ultra": (605.6, "DERIVED"),
                # Its bandwidth reading is not trusted, so the bus is used and
                # must not be called measured.
                "m1-ultra": (800, "ESTIMATED"), "h100-sxm": (3350, "SPEC")}
    spec = WorkloadSpec(**_workload("inference"))
    for key, (value, provenance) in expected.items():
        device = catalogue.CATALOGUE[key]
        figure = decode_bandwidth(device)
        assert figure.value == pytest.approx(value), key
        assert figure.provenance == provenance, key
        estimate = estimate_device(spec, device)
        assert estimate.provenance == "ESTIMATED"
        assert any("Memory bandwidth" in note and provenance in note
                   for note in estimate.assumptions), key
    training = estimate_device(WorkloadSpec(**_workload("training")),
                               catalogue.CATALOGUE["m2-max"])
    assert not any("bandwidth" in note for note in training.assumptions)
