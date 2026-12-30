"""
Page-generation tests.

Generated JavaScript is checked with ``node --check`` rather than grepped,
since a raw newline inside a JS string once broke every chart while the text
looked fine. If node is not installed the syntax tests are skipped.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from adapters.base_adapter import GridDataPoint
from app.chart import CHART_CSS, Band, ChartSeries, chart
from core.grid import Job

NODE = shutil.which("node")
SCRIPT_RE = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.S | re.I)


def _fake_series(n: int = 400):
    start = datetime(2026, 8, 1, tzinfo=timezone.utc)
    return [
        GridDataPoint(timestamp=start + timedelta(minutes=30 * i),
                      carbon_intensity=100 + (i % 60),
                      price=50 + (i % 90))
        for i in range(n)
    ]


def _market_context(market: str = "GB"):
    from app.markets import MarketContext, market_locations
    is_us = market in ("CAISO", "NYISO")
    is_ny = market == "NYISO"
    return MarketContext(
        market_key=market,
        market_name=("New York ISO" if is_ny else
                     "California ISO" if is_us else "Great Britain"),
        location_key="nyc" if is_ny else "sp15" if is_us else "national",
        location_name="New York City zone" if is_ny else "SP15 trading hub" if is_us else "GB national",
        series=_fake_series(96),
        currency="USD" if is_us else "GBP",
        symbol="$" if is_us else "£",
        price_label="Day-ahead zonal LBMP" if is_ny else "Day-ahead LMP" if is_us else "National day-ahead price",
        carbon_label="NYISO balancing-area estimate" if is_ny else "CAISO balancing-area estimate" if is_us else "National carbon",
        provenance="test provenance",
        signal_mode="Historical replay",
        locations=market_locations(market),
        allows_custom_node=is_us,
    )


def _chart_html() -> str:
    pts = _fake_series()
    series = ChartSeries(
        "carbon", "Carbon intensity", "gCO₂/kWh",
        [(p.timestamp, p.carbon_intensity) for p in pts], "--carbon", 0,
        bands=[Band(pts[10].timestamp, pts[18].timestamp, "window")],
        now=pts[200].timestamp,
    )
    return chart(series, height=300, default_range="1W")


def _check_js(source: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(source)
        path = fh.name
    try:
        proc = subprocess.run([NODE, "--check", path],
                              capture_output=True, text=True, timeout=30)
        return proc.returncode == 0, (proc.stderr or "").strip()
    finally:
        Path(path).unlink(missing_ok=True)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_chart_javascript_parses():
    """The regression that shipped: a syntax error blanked every chart."""
    html = _chart_html()
    blocks = SCRIPT_RE.findall(html)
    assert blocks, "chart emitted no script block"
    for i, block in enumerate(blocks):
        ok, err = _check_js(block)
        assert ok, f"script block {i} is not valid JavaScript:\n{err}"


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_dashboard_javascript_parses():
    from app.dashboard import render
    html = render(_fake_series(), Job("t", 6.5, 8, 48), "GB", "GBP")
    for i, block in enumerate(SCRIPT_RE.findall(html)):
        ok, err = _check_js(block)
        assert ok, f"dashboard script block {i} invalid:\n{err}"


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_simulator_javascript_parses():
    from app.simulator import device_specs, model_specs, render
    html = render(device_specs(), model_specs(), {"ok": False}, {})
    for i, block in enumerate(SCRIPT_RE.findall(html)):
        ok, err = _check_js(block)
        assert ok, f"simulator script block {i} invalid:\n{err}"


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_planner_javascript_parses():
    from app.planner import render
    html = render(_market_context())
    for i, block in enumerate(SCRIPT_RE.findall(html)):
        ok, err = _check_js(block)
        assert ok, f"planner script block {i} invalid:\n{err}"
    for token in ("Save to History", "Copy review link", "Plan JSON",
                  "Alternatives CSV", "placement-plan-v1", "placement-plan.json",
                  'fetch("/api/v1/plan?market="', "Cost cap",
                  "Carbon cap", "Latest start"):
        assert token in html


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_decision_journal_javascript_parses():
    from app.decisions import render
    html = render()
    for i, block in enumerate(SCRIPT_RE.findall(html)):
        ok, err = _check_js(block)
        assert ok, f"decision journal script block {i} invalid:\n{err}"
    for token in ("<h2>History</h2>", "/api/v1/decisions?limit=200",
                  "Awaiting outturn", "Download JSON"):
        assert token in html


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_workload_queue_javascript_parses():
    from app.workloads import render
    html = render(_market_context())
    for i, block in enumerate(SCRIPT_RE.findall(html)):
        ok, err = _check_js(block)
        assert ok, f"workload queue script block {i} invalid:\n{err}"
    for token in (
        "<title>Overview", "<h2>Jobs</h2>",
        "Plan again", "/api/v1/portfolio?market=",
        "Total facility capacity", "Value", "Minimum quality",
        "Estimated scenario", "Plan JSON", "Schedule CSV", "Plan work",
        "Generation-aware AI training", "Available power",
        "Solar", "Wind", "Hydro", "Nuclear", "Geothermal", "Biomass",
        "Gas", "Coal", "Oil", "Battery capacity", "Renewable match",
        "data-inspector", "Open it for totals", "Exact physical facility",
        "Origin latitude", "Origin longitude", "Delivery loss", "Connection ID",
        "Measured profile", "Compare every matching profile",
        "/api/v1/evidence/profiles", "Cost cap", "See hardware",
    ):
        assert token in html
    assert "__MARKET" not in html


def test_overview_takes_its_market_from_the_site_not_its_own_picker():
    """Market, location and hardware each have one home: Site setup.

    The Overview used to carry its own market picker, CAISO node field and
    hardware sections, so the same choice could be made in two places.
    """
    from app.workloads import render
    html = render(_market_context("CAISO"))
    for gone in ('id="market"', 'id="location"', 'id="customNode"',
                 'id="inventoryCard"', 'id="evidenceRegistry"'):
        assert gone not in html
    for token in ("/site#hardware", "Change site", "Cost cap", 'id="siteStripName"'):
        assert token in html


# --- structural checks that need no browser ------------------------------

def test_chart_ships_native_series_not_prebucketed():
    """Bucketing moved to the client so interval and range are independent.

    Server-side bucketing per range forced them to be the same thing, which is
    why candles came out flat at the native range: the bucket was already one
    reading, so open, high, low and close were identical.
    """
    html = _chart_html()
    assert '"t0":' in html and '"step":1800000' in html and '"v":[' in html, \
        "native points missing"
    assert '"o":' not in html, "server should not pre-bucket into OHLC"
    for key in ("1D", "1W", "1M"):
        assert f'data-r="{key}"' in html
    for iv in ("1800", "3600", "86400"):
        assert f'data-iv="{iv}"' in html, f"interval {iv} control missing"


def test_chart_ships_interaction_controls():
    html = _chart_html()
    for token in ('data-act="reset"', 'data-act="csv"', 'data-act="zone"',
                  "ch-sel", "pointerdown", "wheel", "dblclick", "keydown",
                  'data-type="candle"', 'data-ov="ma"', 'data-ov="spread"',
                  'data-act="expand"', "ch-full-close", "ch-full",
                  'data-act="grid"', 'data-act="cross"', 'data-act="y-in"',
                  'data-act="y-out"', "ch-latest-line", "ch-ybadge",
                  "ch-xbadge", "Shift-wheel zooms Y", "ch-nav", "data-from",
                  'data-act="measure"', 'data-ov="prev"', 'data-days="weekdays"', "data-keystats"):
        assert token in html, f"missing {token}"
    assert ".ch svg[hidden]" in CHART_CSS


def test_chart_handles_an_empty_series():
    empty = ChartSeries("x", "X", "u", [], "--price", 0)
    assert "No data" in chart(empty)


def test_dashboard_renders_without_regional_data():
    """The page must survive the regional API being unreachable."""
    from app.dashboard import render
    html = render(_fake_series(), Job("t", 6.5, 8, 48), "GB", "GBP")
    assert "<title>Energy" in html


def test_pages_are_linked_and_compact_panels_are_expandable():
    from app.dashboard import render as render_dashboard
    from app.decisions import render as render_decisions
    from app.planner import render as render_planner
    from app.simulator import device_specs, model_specs, render as render_simulator
    from app.workloads import render as render_workloads

    pages = [
        render_dashboard(_fake_series(), Job("t", 6.5, 8, 48), "GB", "GBP"),
        render_simulator(device_specs(), model_specs(), {"ok": False}, {}),
        render_planner(_market_context()),
        render_workloads(_market_context()),
        render_decisions(),
    ]
    for page in pages:
        assert ">Overview</a>" in page
        assert ">Plan work</a>" in page
        assert ">Hardware</a>" in page
        assert ">Components</a>" in page
        assert ">Energy</a>" in page
        assert 'href="/simulator"' in page or 'href="/simulator?' in page
        assert 'href="/planner"' in page or 'href="/planner?' in page
        assert 'href="/grid"' in page or 'href="/grid?' in page
        assert 'href="/decisions"' in page

    for page in (pages[0], pages[1], pages[2]):
        for token in ("pnl-close", "aria-expanded", 'event.key === "Tab"',
                      'event.key === "Escape"', "aria-haspopup", "pnl-open",
                      'document.body.appendChild(panel)',
                      'placeholder.parentNode.insertBefore(closing,placeholder)'):
            assert token in page


def test_opened_charts_give_values_not_just_a_larger_picture():
    from app.dashboard import render
    page = render(_fake_series(), Job("t", 6.5, 8, 48), "GB", "GBP")
    assert page.count('data-inspector="') == 7
    for token in ("pnl-workbench", "pnl-summary", '"Lowest", "Average", "Highest"',
                  "Selected range: ", "Show every value", "Download the values",
                  "setPointerCapture", "ResizeObserver", "pnl-tooltip",
                  ".pnl:not(.pnl-open) > .pnl-workbench",
                  ".pnl-open svg[data-inspector]"):
        assert token in page, f"opened chart missing {token}"
    # The old zoom-only controls and the picture viewer are gone.
    for token in ("Zoom X in", "Toggle crosshair", "pnl-diagram"):
        assert token not in page


def test_planner_simulator_and_overview_charts_send_their_values():
    from app.planner import render as render_planner
    from app.simulator import device_specs, model_specs, render as render_simulator
    from app.workloads import render as render_workloads
    planner = render_planner(_market_context())
    simulator = render_simulator(device_specs(), model_specs(), {"ok": False}, {})
    overview = render_workloads(_market_context())
    for token in ('svg.dataset.inspector=JSON.stringify', 'pointLabel:"Placement"',
                  'name:"Not beaten"'):
        assert token in planner
    # The allocation diagram has no values to open, so it is not a panel.
    assert '"kind":"diagram"' not in simulator
    assert simulator.count('<section class="card pnl">') == 1
    for token in ('name:"Renewable generation"', 'id="legTable"', "Mixed hardware"):
        assert token in simulator
    for token in ('kind:"bar"', "xTime:start", "stepHours:.5"):
        assert token in overview


def test_every_page_has_the_shared_persistent_theme_switch():
    from app.dashboard import render as render_dashboard
    from app.decisions import render as render_decisions
    from app.planner import render as render_planner
    from app.simulator import device_specs, model_specs, render as render_simulator
    from app.workloads import render as render_workloads
    pages = [
        render_dashboard(_fake_series(), Job("t", 6.5, 8, 48), "GB", "GBP"),
        render_simulator(device_specs(), model_specs(), {"ok": False}, {}),
        render_planner(_market_context()),
        render_workloads(_market_context()),
        render_decisions(),
    ]
    for page in pages:
        assert 'id="themeToggle"' in page
        assert 'role="switch"' in page
        assert "optimisation-theme" in page
        assert 'dataset.theme' in page


def test_us_dashboard_uses_us_currency_and_truthful_carbon_scope():
    from app.dashboard import render
    context = _market_context("CAISO")
    page = render(context.series, Job("t", 6.5, 8, 48), context.market_name,
                  context.currency, context=context)
    assert "$50.00" in page
    assert "CAISO balancing-area estimate" in page
    assert "Custom PNode" in page


def test_simulator_exposes_facility_and_memory_controls():
    from app.simulator import device_specs, model_specs, render
    page = render(device_specs(), model_specs(), {"ok": False}, {})
    for token in ("Facility PUE", "System efficiency", "Context length",
                  "Concurrent sequences", "FSDP / ZeRO-3", "function kvGB",
                  "Bytes per parameter", "KV cache precision",
                  'fetch("/api/v1/sites")', "Loading site forecasts"):
        assert token in page


def test_simulator_accepts_us_market_context():
    from app.markets import summarise_market
    from app.simulator import device_specs, model_specs, render
    grid = summarise_market(_market_context("CAISO"))
    page = render(device_specs(), model_specs(), grid, {})
    for token in ("California ISO", "SP15 trading hub", "Custom CAISO PNode",
                  'var SYMBOL = GRID.symbol || "£"'):
        assert token in page


def test_new_york_is_a_distinct_us_market_with_zonal_controls():
    from app.dashboard import render as render_dashboard
    from app.markets import summarise_market
    from app.planner import render as render_planner
    from app.simulator import device_specs, model_specs, render as render_simulator
    context = _market_context("NYISO")
    pages = [
        render_dashboard(context.series, Job("t", 6.5, 8, 48),
                         context.market_name, context.currency, context=context),
        render_simulator(device_specs(), model_specs(), summarise_market(context), {}),
        render_planner(context),
    ]
    for page in pages:
        assert "New York ISO" in page
        assert 'value="NYISO" selected' in page
        assert "New York City" in page


def test_market_summary_requires_contiguous_windows():
    from app.markets import summarise_market
    context = _market_context()
    context.series[2].timestamp += timedelta(hours=5)
    context.series = context.series[:8]
    summary = summarise_market(context, window_hours=4)
    assert summary["ok"] is False


def test_simulator_keeps_detected_memory_separate_from_estimated_performance():
    from app.simulator import device_specs, model_specs, render
    detected = {"devices": [{
        "name": "Apple M2", "catalog_key": "m2", "memory_gb": 8,
        "memory_provenance": "MEASURED",
        "performance_provenance": "ESTIMATED",
    }]}
    page = render(device_specs(), model_specs(), {"ok": False}, {}, detected)
    assert "Detected locally" in page
    assert "8 GB memory measured" in page
    assert 'device:"m2"' in page
    assert '"mem": 8' in page


def test_no_unsubstituted_placeholders():
    """A missed __TOKEN__ is a valid JS identifier, so node --check accepts
    it and the chart only fails in the browser ("__HSUB__ is not defined")."""
    html = _chart_html()
    assert not re.findall(r"__[A-Z_]+__", html), "placeholder left in output"


def test_candles_are_not_flat_at_native_resolution():
    """Interval must be independent of range.

    When the two were conflated, selecting a short range made each bucket one
    reading, so open == high == low == close and every candle rendered as a
    flat dash. The fix is client-side bucketing, so the page must ship native
    points plus interval controls rather than pre-bucketed OHLC.
    """
    html = _chart_html()
    assert '"o":' not in html and '"h":' not in html
    assert 'data-iv="21600"' in html


def test_every_page_offers_every_market_the_loader_supports():
    """Five adapters sit behind `load_market`; a market only a URL can reach
    is not integrated. ERCOT was loadable but missing from every picker."""
    from app import site
    from app.dashboard import render as render_dashboard
    from app.planner import render as render_planner
    from app.simulator import device_specs, model_specs, render as render_simulator
    pages = {
        "energy": render_dashboard(_fake_series(), Job("t", 6.5, 8, 48), "GB", "GBP",
                                   context=_market_context()),
        "plan": render_planner(_market_context()),
        "hardware": render_simulator(device_specs(), model_specs(), {
            "ok": False, "market_key": "GB", "location_key": "national",
            "locations": [{"key": "national", "name": "GB", "detail": "national"}],
        }, {}),
        "site": site.render(),
    }
    for name, page in pages.items():
        for market in ("GB", "CAISO", "NYISO", "MISO", "ERCOT"):
            assert f'<option value="{market}"' in page, (name, market)
    for name in ("energy", "plan", "hardware"):
        assert 'ERCOT:"houston"' in pages[name].replace(" ", ""), name


def test_site_declaration_page_renders_with_no_leftover_tokens():
    from app import site
    page = site.render()
    assert "__THEME" not in page
    assert "facility-energy-v1" in page
    assert 'id="plants"' in page
    for token in ('id="hardware"', "Connected hardware", "Measured speeds",
                  "/api/v1/scan", "/api/v1/evidence/probe", "Runs recorded",
                  "Runner ready", "Test this Mac"):
        assert token in page
    assert "__FLEET" not in page


def test_the_top_bar_reserves_space_for_the_appearance_control():
    """The appearance button sits over the right end of the bar, so the bar
    keeps that end clear."""
    from app.theme import THEME_CSS
    assert "padding:0 calc(var(--edge) + 38px) 0 var(--edge)" in THEME_CSS
    assert ".theme-control{position:fixed;right:calc(var(--edge) - 9px)" in THEME_CSS


def test_lists_opened_from_a_sentence_are_normal_size():
    from app.theme import THEME_CSS
    assert ".ask .gap select :is(option,optgroup){font-size:14.5px" in THEME_CSS


def test_every_page_has_the_grouped_menu():
    from app.theme import product_nav
    nav = product_nav("plan")
    assert re.findall(r"<span>([^<]+)</span>", nav) == ["Run", "Compare", "Set up"]
    assert nav.count("<a ") == 8 and nav.count('aria-current="page"') == 1


def test_the_page_for_missing_market_data_looks_like_the_rest():
    from app.serve import _error_page
    page = _error_page("<b>timed out</b>")
    assert page.count('<header class="top-bar">') == 1
    assert "&lt;b&gt;timed out" in page and "Try again" in page


def test_every_page_template_uses_the_shared_top_bar():
    from app import template
    for name in ("dashboard", "planner", "simulator", "workloads", "site", "decisions",
                 "control", "components", "error"):
        page = template.load(f"{name}.html")
        assert page.count('<header class="top-bar">') == 1, name
        assert "product-name" not in page, name


def test_components_page_holds_the_three_parts_and_hardware_does_not():
    from app import components
    from app.simulator import device_specs, model_specs, render as render_simulator
    page = components.render("CAISO", "sp15")
    assert 'href="/?market=CAISO&amp;location=sp15"' in page
    hardware = render_simulator(device_specs(), model_specs(), {"ok": False}, {})
    for form in ("dataForm", "setupForm", "deviceForm"):
        assert page.count(f'id="{form}"') == 1
        assert form not in hardware
    for block in re.findall(r"<script>(.*?)</script>", page, re.S):
        ok, error = _check_js(block)
        assert ok, error
