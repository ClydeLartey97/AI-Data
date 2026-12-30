"""Overview's comparison table, and the list of every tool in the top bar."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from app import template
from app.theme import _NAVIGATION

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")
OVERVIEW = template.load("workloads.html")
SHARED = template.load("theme_control.html")

PAGES = {"/": ("workloads.html",), "/long": ("long.html",),
         "/planner": ("planner.html",),
         "/decisions": ("decisions.html",), "/components": ("components.html",),
         "/simulator": ("simulator.html",), "/grid": ("dashboard.html",),
         "/control": ("control.html",), "/site": ("site.html", "fleet.html")}


def _tools():
    """The finder's list, read out of the page script."""
    block = re.search(r"var TOOLS=(\[.*?\]\]\]\]);", SHARED, re.S)
    assert block
    return [tool for _, tools in json.loads(block.group(1)) for tool in tools]


@needs_node
def test_colouring_a_figure_keeps_the_class_that_hides_its_column():
    """Losing it left two extra cells in the row, so every figure after the
    first sat under the wrong heading."""
    line = next(row for row in OVERVIEW.splitlines() if row.startswith("function against("))
    script = """
var classes=new Set(["hw","good"]),node={classList:{add:function(){for(var c of arguments)classes.add(c)},
remove:function(){for(var c of arguments)classes.delete(c)}},set className(v){classes=new Set(v.split(" "))}};
var document={getElementById:function(){return node}};
""" + line + "\nagainst('cHardware',-1,1,'x');console.log(JSON.stringify([...classes].sort()))"
    done = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, timeout=30)
    assert json.loads(done.stdout) == ["bad", "hw"], done.stderr


def test_every_row_of_the_comparison_has_the_same_cells():
    table = re.search(r'<table class="totals">.*?</table>', OVERVIEW, re.S).group(0)
    rows = [[" ".join(re.findall(r'class="([^"]*)"', tag)) for tag in re.findall(r"<t[hd][^>]*>", row)]
            for row in re.findall(r"<tr>.*?</tr>", table, re.S)]
    assert len(rows) == 4
    assert all(row == rows[0] for row in rows)


def test_overview_goes_from_the_plan_to_the_jobs_to_the_workings():
    order = ['id="aLead"', 'id="timelineSvg"', "<h2>Jobs</h2>", 'id="detailSection"', "__RUN_HTML__"]
    places = [OVERVIEW.index(token) for token in order]
    assert places == sorted(places)


def test_a_live_run_is_moved_above_the_plan():
    script = template.load("run_panel.js")
    assert "if(schedule&&active&&" in script and "insertBefore(section,schedule)" in script
    assert 'id="scheduleSection"' in OVERVIEW


def test_finished_runs_are_on_history():
    history = template.load("decisions.html")
    assert 'id="runHistory"' in history + template.load("run_panel.html")
    assert "__RUN_HTML__" in history and 'data-tab="tabRuns"' in history


def test_the_tool_list_covers_every_page():
    assert {tool[0] for tool in _tools()} == set(PAGES) == {href for _, _, href in _NAVIGATION}


@pytest.mark.parametrize("tool", _tools(), ids=lambda tool: tool[2])
def test_each_tool_opens_a_part_of_the_page_that_exists(tool):
    path, target, name, what = tool[:4]
    page = "".join(template.load(part) for part in PAGES[path])
    if target.startswith("#"):
        assert f'id="{target[1:]}"' in page
    elif target:
        assert f'data-view="{target.split("=")[1]}"' in page
    assert name and what and not what.endswith(".")


@needs_node
def test_small_amounts_are_not_rounded_to_nothing():
    lines = OVERVIEW.splitlines()
    source = "\n".join(next(row for row in lines if row.startswith(f"function {name}("))
                       for name in ("money", "short", "amount", "kwh", "tiny", "cost")
                       if any(row.startswith(f"function {name}(") for row in lines))
    script = source + """
console.log(JSON.stringify([kwh(0),kwh(0.0033),kwh(439),kg(0.00012),kg(16),
cost(0.00007,'GBP'),cost(-0.001,'GBP'),cost(0,'GBP'),cost(24.32,'GBP')]))"""
    done = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, timeout=30)
    found = json.loads(done.stdout)
    assert found[1].endswith(" Wh") and found[1].startswith("3.3")
    assert found[2] == "439 kWh" and found[4].endswith(" kg")
    assert found[3].endswith(" g") and float(found[3].split()[0]) == pytest.approx(0.12)
    assert found[5:] == ["<£0.01", "> -£0.01", "£0.00", "£24.32"]


def test_browser_controls_follow_the_theme_chosen_on_the_page():
    """An unselected radio button looked selected when a light page was opened on
    a computer set to dark."""
    from app.theme import THEME_CSS

    for theme in ("light", "dark"):
        assert f':root[data-theme="{theme}"]{{color-scheme:{theme}}}' in THEME_CSS
