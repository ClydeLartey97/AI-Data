"""Overview moves the start of a plan to the current time, because plans begin
on the half-hour. This runs the page's own JavaScript."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from app import template

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def _from_now(sections, options, now="2026-01-05T12:28:00Z", jobs=1):
    page = template.load("workloads.html")
    source = re.search(r"function fromNow\(.*?\n(?=function finishOf)", page, re.S)[0]
    first = {"start": "2026-01-05T12:00:00Z", "finish": "2026-01-05T12:20:00Z"}
    parts = [{"start": f"2026-01-05T{a}:00Z", "finish": f"2026-01-05T{b}:00Z"}
             for a, b in sections]
    job = {"start": parts[0]["start"], "finish": parts[-1]["finish"],
           "plan_mode": "move", "sections": parts, "mode_options": [
               {"plan_mode": name, "finishes_later_hours": later}
               for name, later in options]}
    result = {"assignments": [dict(first) for _ in range(jobs)],
              "earliest_run_counterfactual": {"assignments": [dict(first)]},
              "sections": {"jobs": [job]}}
    source += (f"console.log(JSON.stringify(fromNow({json.dumps(result)},"
               f"Date.parse({json.dumps(now)}))))")
    done = subprocess.run([NODE, "-"], input=source, capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _times(result):
    return [(part["start"][11:16], part["finish"][11:16])
            for part in result["sections"]["jobs"][0]["sections"]]


def _later(result):
    return [round(option["finishes_later_hours"] * 60)
            for option in result["sections"]["jobs"][0]["mode_options"]]


def test_a_job_that_starts_now_finishes_after_now():
    result = _from_now([("12:00", "12:10"), ("12:10", "12:20")],
                       [("keep_running", 0), ("move", 0)])
    assert _times(result) == [("12:28", "12:38"), ("12:38", "12:48")]
    assert result["assignments"][0]["finish"][11:16] == "12:48"
    now = result["earliest_run_counterfactual"]["assignments"][0]
    assert now["finish"][11:16] == "12:48"
    assert _later(result) == [0, 0]


def test_a_pause_makes_up_the_time():
    result = _from_now([("12:00", "12:10"), ("14:00", "14:10")],
                       [("keep_running", 0), ("move", 110 / 60)])
    assert _times(result) == [("12:28", "12:38"), ("14:00", "14:10")]
    # Starting now would end at 12:48, so 14:10 is 82 minutes later.
    assert _later(result) == [0, 82]


def test_a_plan_that_starts_later_is_left_alone():
    result = _from_now([("15:00", "15:20")], [("move", 3)])
    assert _times(result) == [("15:00", "15:20")]
    assert _later(result) == [152]


def test_several_jobs_are_left_alone():
    result = _from_now([("12:00", "12:20")], [("move", 0)], jobs=2)
    assert _times(result) == [("12:00", "12:20")]


def test_a_plan_on_old_prices_is_left_alone():
    result = _from_now([("12:00", "12:20")], [("move", 0)],
                       now="2026-01-07T12:28:00Z")
    assert _times(result) == [("12:00", "12:20")]
