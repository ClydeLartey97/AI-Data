"""The list used by every select: search, and typed amounts and times."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from app import template

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def _run(calls):
    script = ("var window={},document={addEventListener:function(){}};\n"
              + template.load("picker.js")
              + f"\nconsole.log(JSON.stringify([{','.join(calls)}]))")
    done = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True,
                          timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _amounts(kind, typed):
    return _run([f"window.Picker.amounts('{kind}',{json.dumps(text)})" for text in typed])


def test_token_counts_are_read_as_they_are_typed():
    typed = {"1.5b": 1.5e9, "2 billoin": 2e9, "2 bilion": 2e9, "500 mil": 5e8,
             "1,500,000": 1.5e6, "2.000.000": 2e6, "1,5b": 1.5e9, "750k": 750e3,
             "3e9": 3e9, "1.5 trilion tokens": 1.5e12, "half a billion": 5e8,
             "one and a half billion": 1.5e9, "ten million": 1e7, "1234567": 1234567}
    assert dict(zip(typed, _amounts("count", typed))) == {
        text: [value] for text, value in typed.items()}


def test_times_are_read_as_they_are_typed():
    typed = {"100 minutes": 100, "100 mintues": 100, "100m": 100, "1h40": 100,
             "1:40": 100, "1 h 40 min": 100, "half an hour": 30, "1.5 hours": 90,
             "2 huors": 120, "an hour and 20 mins": 80, "2 days": 2880,
             "1 day 6 hours": 1800, "one and a half hours": 90}
    found = _amounts("time", typed)
    assert {text: [round(hours * 60, 3) for hours in row]
            for text, row in zip(typed, found)} == {
        text: [minutes] for text, minutes in typed.items()}


def test_a_number_with_no_unit_offers_the_likely_ones():
    count, time = _amounts("count", ["500"])[0], _amounts("time", ["90"])[0]
    assert 5e8 in count and 5e11 in count
    assert [round(hours * 60) for hours in time][:2] == [90, 5400]


def test_words_that_are_not_an_amount_give_nothing():
    assert _amounts("count", ["abc", "5 bananas"]) == [[], []]
    assert _amounts("time", ["zz"]) == [[]]


def test_an_amount_is_shown_in_words():
    assert _run(["window.Picker.words('count',1.5e9)", "window.Picker.words('time',100/60)",
                 "window.Picker.words('time',24)"]) == [
        "1.5 billion", "100 minutes", "24 hours"]


@pytest.mark.parametrize("text, typed, found", [
    ("Llama Llama 3.1 8B", "lama 8b", True), ("Llama Llama 3.1 8B", "llama3.1", True),
    ("Qwen Qwen3 0.6B", "qwne", True), ("Apple M5 Max (32-core GPU)", "m5max", True),
    ("DeepSeek DeepSeek V3", "deep seek", True), ("Gemma Gemma 3 27B", "llama", False),
    ("Llama Llama 3.1 70B", "8b", False)])
def test_search_allows_a_typing_mistake(text, typed, found):
    score, = _run([f"window.Picker.matches({json.dumps(text)},{json.dumps(typed)})"])
    assert bool(score) is found


def test_every_page_loads_the_list_and_the_amounts_can_be_typed():
    from app import theme
    assert "window.Picker=" in theme.THEME_CONTROL
    for page, field, kind in [("planner.html", "tokens", "count"),
                              ("planner.html", "deadline", "time"),
                              ("simulator.html", "tokens", "count"),
                              ("workloads.html", "timeframe", "time")]:
        tag = re.search(rf'<select id="{field}"[^>]*>', template.load(page)).group()
        assert f'data-typed="{kind}"' in tag, (page, field)
