"""Every tab button must have a panel, and folded controls must stay on the page."""
from __future__ import annotations

import re

import pytest

from app import template

PAGES = ("workloads.html", "dashboard.html", "simulator.html", "site.html")


@pytest.mark.parametrize("name", PAGES)
def test_each_tab_has_one_panel(name):
    page = template.load(name)
    if name == "site.html":
        page += template.load("fleet.html")
    tabs = re.findall(r'data-tab="([^"]+)"', page)
    panels = re.findall(r'class="tab-panel" id="([^"]+)"', page)
    assert tabs and sorted(tabs) == sorted(panels)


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
