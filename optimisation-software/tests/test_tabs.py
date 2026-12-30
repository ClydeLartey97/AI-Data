"""Folded rows must say what they hold, and folded controls must stay on the page."""
from __future__ import annotations

import re

import pytest

from app import template

PAGES = ("workloads.html", "dashboard.html", "planner.html", "simulator.html", "site.html",
         "control.html")


def test_history_has_one_panel_for_each_tab():
    page = template.load("decisions.html")
    tabs = re.findall(r'data-tab="([^"]+)"', page)
    panels = re.findall(r'class="tab-panel" id="([^"]+)"', page)
    assert tabs and sorted(tabs) == sorted(panels)


@pytest.mark.parametrize("name", PAGES)
def test_every_folded_row_says_what_is_inside(name):
    """The workings are folded away, so each row shows a name and its current
    value. The value is either written here or filled in by the page's script."""
    page = template.load(name)
    if name == "site.html":
        page += template.load("fleet.html")
    rows = re.findall(r'<details class="fold"[^>]*>\s*<summary>(.*?)</summary>', page, re.S)
    assert rows
    for row in rows:
        value = re.search(r"</b>\s*<span([^>]*)>(.*?)</span>", row, re.S)
        assert re.search(r"<b[^>]*>[^<]+</b>", row) and value, row
        ident = re.search(r'id="([^"]+)"', value.group(1))
        assert value.group(2).strip() or (ident and page.count(ident.group(1)) > 1), row


def test_no_control_is_duplicated_or_lost():
    expected = {
        "planner.html": ("market", "location", "precision", "maxCost", "maxCarbon",
                         "maxDelay", "copyLink", "exportPlan", "exportCsv"),
        "simulator.html": ("prec", "shard", "statebytes", "headroom", "context",
                           "batch", "kvprec", "pue", "system"),
        "site.html": ("siteId", "siteMeter", "siteTz", "declaredBy", "nightPue",
                      "electricalLimit", "facilityEvidence", "priority"),
        "workloads.html": ("workflowTemplate", "loadTemplate", "maxCost",
                           "maxCarbon", "sourceCount", "schedule"),
    }
    for name, ids in expected.items():
        page = template.load(name)
        for ident in ids:
            assert page.count(f'id="{ident}"') == 1, (name, ident)
