"""
Grid signal dashboard: renders a self-contained HTML page from live market data.

Plain HTML, CSS and SVG with no framework, CDN or build step. The output is
one file that opens in any browser.

Every figure on the page shows its provenance: ``MEASURED`` means it came from
a live API, ``SIMULATED`` from a config file.

Usage:
    ~/venvs/national-grid/bin/python -m app.dashboard [--days 3] [--open]
"""
from __future__ import annotations

import argparse
import html
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlencode

from adapters.base_adapter import GridDataPoint
from adapters.gb_regional import GBRegionalAdapter
from core import analytics, feed
from app import template
from app.template import money
from app.panels import (EXPAND_JS, PANEL_CSS, duration_panel, profile_panel,
                        savings_panel, scatter_panel)
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav
from app.chart import CHART_CSS, Band, ChartSeries, chart
from core.grid import Job, cleanest_window, compare

if TYPE_CHECKING:
    from app.markets import MarketContext

OUT = Path(__file__).resolve().parent / "build" / "grid_dashboard.html"


def _tile(label: str, value: str, sub: str) -> str:
    return (f'<div class="tile"><label>{html.escape(label)}</label>'
            f"<strong>{value}</strong><small>{sub}</small></div>")


def _latest_complete_horizon(series: list[GridDataPoint], periods: int
                             ) -> list[GridDataPoint]:
    """Most recent contiguous, fully priced/carbon-scored decision horizon."""
    width = min(periods, len(series))
    for end in range(len(series), width - 1, -1):
        block = series[end - width:end]
        complete = all(p.price is not None and p.carbon_intensity is not None for p in block)
        contiguous = all(
            b.timestamp - a.timestamp == timedelta(minutes=30)
            for a, b in zip(block, block[1:])
        )
        if complete and contiguous:
            return block
    raise ValueError("no complete contiguous decision horizon")


_MARKETS = (("GB", "Great Britain"), ("CAISO", "California ISO"), ("NYISO", "New York ISO"),
            ("MISO", "Midcontinent ISO"), ("ERCOT", "ERCOT (Texas)"))


def _sentence(context: "MarketContext | None", market: str) -> str:
    """The market and place the page is about, as controls in its heading."""
    if context is None:
        return f"Power prices in {html.escape(market)}"

    def option(value: str, name: str, chosen: str) -> str:
        selected = " selected" if value == chosen else ""
        return f'<option value="{html.escape(value)}"{selected}>{html.escape(name)}</option>'

    markets = "".join(option(key, name, context.market_key) for key, name in _MARKETS)
    places = [(choice.key, choice.name) for choice in context.locations]
    if context.location_key not in dict(places):
        places.insert(0, (context.location_key, f"Custom PNode, {context.location_name}"))
    locations = "".join(option(key, name, context.location_key) for key, name in places)
    return (f'Power prices in <span class="gap"><select name="market" id="marketSelect" '
            f'aria-label="Power market">{markets}</select>,</span> '
            f'<span class="gap"><select name="location" id="locationSelect" '
            f'aria-label="Grid location">{locations}</select></span>')


def _custom_node(context: "MarketContext | None") -> str:
    if context is None or not context.allows_custom_node:
        return ""
    return """<div class="ctl"><label for="customNode">Custom PNode</label><div class="node">
<input id="customNode" name="custom_node" form="marketForm" placeholder="Exact CAISO node ID">
<button type="submit" form="marketForm">Load</button></div></div>"""


def regions_card() -> tuple[str, str]:
    """All 18 GB grid regions, right now: a one-line summary and a table.

    When written, North Scotland was at 0 gCO2/kWh on 96% wind while the East
    Midlands was at 131. Moving a job can cut more carbon than delaying it.

    Carbon only. GB has one national wholesale price, so location changes
    emissions but not cost (see adapters/gb_regional).
    """
    try:
        # One short try: the rest of the page does not wait for this card.
        regions = GBRegionalAdapter(timeout_seconds=6, max_attempts=1).regions()
    except Exception as exc:
        return ("Not available just now",
                f'<p class="note">The regional data could not be loaded. {html.escape(str(exc)[:80])}</p>')
    live = sorted((r for r in regions if r.carbon_forecast is not None),
                  key=lambda r: r.carbon_forecast)
    if not live:
        return "Not available just now", '<p class="note">No region has a carbon figure just now.</p>'
    lo, hi = live[0], live[-1]
    worst = hi.carbon_forecast or 1
    rows = []
    for r in live:
        mix = ", ".join(f"{f} {p:.0f}%" for f, p in r.top_sources if p > 0.5) or "Not known"
        width = max(2.0, r.carbon_forecast / worst * 100)
        rows.append(
            f"<tr><td>{html.escape(r.name)}</td><td>{r.carbon_forecast:,.0f}</td>"
            f'<td class="barcell"><span class="rbar" style="width:{width:.0f}%"></span></td>'
            f"<td>{html.escape(mix)}</td></tr>")
    return (
        f"{html.escape(lo.name)} is the cleanest at {lo.carbon_forecast:,.0f} gCO₂/kWh, "
        f"{html.escape(hi.name)} the highest at {hi.carbon_forecast:,.0f}",
        f"""<p class="note">Carbon at the same half-hour in each region. Great Britain has one
national price, so moving a job between regions changes its carbon and not its cost.
{html.escape(lo.name)} gets {lo.renewable_pct:,.0f}% of its power from wind, solar and hydro.</p>
<div class="table-wrap"><table class="regions">
<thead><tr><th>Region</th><th>gCO₂/kWh</th><th></th><th>Main sources</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>""")


def _analytics_grid(series: list[GridDataPoint], symbol: str, price_prof, sav_cost) -> str:
    """Analytics panels over the whole cached history: value of flexibility,
    best times to run, share of expensive hours, and price against carbon.
    The price profile and cost savings are also in the page's answer, so the
    caller works them out."""
    carbon_prof = analytics.hour_profile(series, "carbon_intensity")
    sav_carb = analytics.savings_vs_deadline(series, "carbon_intensity", 4.0)
    dur_p = analytics.duration_curve(series, "price")
    dur_c = analytics.duration_curve(series, "carbon_intensity")
    corr = analytics.correlation(series)

    def head(i):
        return sav_cost.median[i] if i < len(sav_cost.median) else 0.0
    day = sav_cost.deadlines.index(24) if 24 in sav_cost.deadlines else 0
    week = sav_cost.deadlines.index(168) if 168 in sav_cost.deadlines else -1
    carb_day = (sav_carb.median[sav_carb.deadlines.index(24)]
                if 24 in sav_carb.deadlines else 0.0)

    return f"""
<div class="grid4">
  <div class="pnl">
    <h3>Cost saved by waiting, %</h3>
    {savings_panel(sav_cost, unit="% cost saved", color="--s1")}
    <p class="pnl-note">A 4-hour job with 24 hours to finish typically saves <b>{head(day):.1f}%</b>{f", and with a week <b>{sav_cost.median[week]:.0f}%</b>" if week >= 0 else ""}.
      The dashed line is the best case over {len(series)//48:,} days.</p>
  </div>
  <div class="pnl">
    <h3>Carbon saved by waiting, %</h3>
    {savings_panel(sav_carb, unit="% carbon saved", color="--s1")}
    <p class="pnl-note">A 4-hour job with 24 hours to finish typically saves <b>{carb_day:.1f}%</b>. The dashed line is the best case.</p>
  </div>
  <div class="pnl">
    <h3>Price by time of day, {symbol}/MWh</h3>
    {profile_panel(price_prof, color="--s1", label="Mean price", unit=f" {symbol}/MWh")}
    <p class="pnl-note">Average for each hour, UTC. The band holds 80% of days.</p>
  </div>
  <div class="pnl">
    <h3>Carbon by time of day, gCO₂/kWh</h3>
    {profile_panel(carbon_prof, color="--s1", label="Mean carbon", unit=" gCO₂/kWh")}
    <p class="pnl-note">Average for each hour, UTC. The band holds 80% of days.</p>
  </div>
  <div class="pnl">
    <h3>Price, highest to lowest, {symbol}/MWh</h3>
    {duration_panel(dur_p, color="--s1", label="Price", unit=f" {symbol}/MWh")}
    <p class="pnl-note">The share of all half-hours at or above each level.</p>
  </div>
  <div class="pnl">
    <h3>Carbon, highest to lowest, gCO₂/kWh</h3>
    {duration_panel(dur_c, color="--s1", label="Carbon", unit=" gCO₂/kWh")}
    <p class="pnl-note">The share of all half-hours at or above each level.</p>
  </div>
  <div class="pnl span2">
    <h3>Price against carbon</h3>
    {scatter_panel(corr, x_suffix=f" {symbol}/MWh")}
    <p class="pnl-note">Price in {symbol}/MWh along the bottom, carbon in gCO₂/kWh up the side. Correlation <b>r&nbsp;=&nbsp;{corr.get('r', 0):.2f}</b>.
      Cheapest 10% of half-hours that are also in the cleanest 10%:
      <b>{corr.get('cheap_and_clean_pct', 0):.0f}%</b>.</p>
  </div>
</div>"""


_PAGE = template.load("dashboard.html")


def render(series: list[GridDataPoint], job: Job, market: str, currency: str,
           *, context: "MarketContext | None" = None,
           regions: tuple[str, str] | None = None) -> str:
    """`regions` is the result of `regions_card`, if the caller fetched it
    already. The server fetches it while the market data loads."""
    if not series:
        raise ValueError("dashboard needs at least one grid point")
    carbon = [p.carbon_intensity for p in series]
    price = [p.price for p in series]
    live_c = [v for v in carbon if v is not None]
    live_p = [v for v in price if v is not None]
    if not live_c or not live_p:
        raise ValueError("dashboard needs both price and carbon signals")
    symbol = context.symbol if context else ("£" if currency == "GBP" else "$" if currency == "USD" else "")
    price_label = context.price_label if context else "Day-ahead price"
    carbon_label = context.carbon_label if context else "Carbon intensity forecast"
    location_name = context.location_name if context else market
    signal_mode = context.signal_mode if context else "Live API data"
    provenance = context.provenance if context else (
        f"Carbon: National Grid ESO Carbon Intensity API. Price: Elexon Insights "
        f"Market Index Data, {PRICE_PROVIDER_NOTE}."
    )
    planner_href, simulator_href, operations_href, grid_view_href = (
        "/planner", "/simulator", "/", "/grid"
    )
    if context:
        shared_query = urlencode({
            "market": context.market_key,
            "location": context.location_key,
        })
        planner_href += "?" + shared_query
        simulator_href += "?" + shared_query
        operations_href += "?" + shared_query
        grid_view_href += "?" + shared_query
    navigation = product_nav("energy", {
        "overview": operations_href,
        "plan": planner_href,
        "hardware": simulator_href,
        "components": simulator_href.replace("/simulator", "/components"),
        "energy": grid_view_href,
    })

    # Decide over the most recent deadline's worth of data, not the whole
    # history shown in the charts; otherwise the "run now" baseline is weeks
    # old and the chosen window is off the charts.
    horizon = _latest_complete_horizon(series, job.deadline_periods)
    cost_cmp = compare(horizon, job, objective="cost")
    clean = cleanest_window(horizon, job)
    baseline = cost_cmp.baseline
    scheduled = cost_cmp.scheduled

    run = timedelta(minutes=30) * job.duration_periods
    scheduled_end = scheduled.start_time + run
    clean_end = clean.start_time + run

    range_start = series[0].timestamp
    current = horizon[-1]
    complete_count = sum(
        p.price is not None and p.carbon_intensity is not None for p in series
    )
    generated = datetime.now(timezone.utc)

    # The answer: today's price against the last month, when it is usually
    # low, and what a day's delay is usually worth.
    price_prof = analytics.hour_profile(series, "price")
    sav_cost = analytics.savings_vs_deadline(series, "price", 4.0)
    month = [p.price for p in series if p.price is not None
             and p.timestamp > current.timestamp - timedelta(days=30)]
    days = max(1, min(30, round((current.timestamp - series[0].timestamp) / timedelta(days=1))))
    lower = sum(v < current.price for v in month) / len(month) * 100
    higher = sum(v > current.price for v in month) / len(month) * 100
    span = f"the last {days} days" if days > 1 else "the last day"
    if max(lower, higher) < 1:
        level = f"The same as the rest of {span}."
    elif higher >= lower:
        level = f"Lower than {higher:.0f}% of {span}."
    else:
        level = f"Higher than {lower:.0f}% of {span}."
    best = min(range(len(price_prof.hours)), key=lambda i: price_prof.mean[i])
    facts = [
        _tile("Carbon", f"{current.carbon_intensity:,.0f} g/kWh", html.escape(carbon_label)),
        _tile("Usually cheapest", f"{price_prof.hours[best]:02d}:00 UTC",
              f"{money(symbol, price_prof.mean[best])} on average"),
    ]
    if 24 in sav_cost.deadlines:
        saved = sav_cost.median[sav_cost.deadlines.index(24)]
        facts.append(_tile("Waiting up to a day", f"saves {saved:.0f}%", "typically, on a 4-hour job"))
    if context is None or context.market_key == "GB":
        sum_regions, region_table = regions or regions_card()
    else:
        sum_regions = "Only available for Great Britain"
        region_table = '<p class="note">This market does not publish carbon for each region.</p>'

    carbon_chart = chart(ChartSeries("carbon", "Carbon intensity", "gCO₂/kWh",
                                     [(p.timestamp, p.carbon_intensity) for p in series],
                                     "--s1", 0,
                                     bands=[Band(clean.start_time, clean_end, "Example job")]),
                         height=300, default_range="1W")
    price_chart = chart(ChartSeries("price", "Price", f"{symbol}/MWh",
                                    [(p.timestamp, p.price) for p in series],
                                    "--s1", 2, prefix=symbol, priced=True,
                                    bands=[Band(scheduled.start_time, scheduled_end, "Example job")]),
                        height=300, default_range="1W")
    return template.fill(_PAGE, {
        "__MARKET_NAME__": html.escape(market),
        "__THEME_BOOTSTRAP__": THEME_BOOTSTRAP,
        "__CHART_CSS__": CHART_CSS,
        "__PANEL_CSS__": PANEL_CSS,
        "__THEME_CSS__": THEME_CSS,
        "__THEME_CONTROL__": THEME_CONTROL,
        "__LOCATION_NAME__": html.escape(location_name),
        "__RANGE_START__": html.escape(range_start.strftime('%d %b %Y')),
        "__RANGE_END__": html.escape(series[-1].timestamp.strftime('%d %b %Y')),
        "__NAVIGATION__": navigation,
        "__SIGNAL_MODE__": html.escape(signal_mode),
        "__COMPLETE_COUNT__": f"{complete_count:,}",
        "__SERIES_COUNT__": f"{len(series):,}",
        "__SENTENCE__": _sentence(context, market),
        "__CUSTOM_NODE__": _custom_node(context),
        "__PRICE_NOW__": money(symbol, current.price),
        "__PRICE_NOW_SUB__": (f"per MWh at {current.timestamp.strftime('%H:%M')} UTC on "
                              f"{current.timestamp.strftime('%a')} {current.timestamp.day} "
                              f"{current.timestamp.strftime('%b')}. {level}"),
        "__PRICE_RANGE__": (f"From {money(symbol, min(live_p))} to {money(symbol, max(live_p))} "
                            f"over {max(1, len(series) // 48):,} days. Drag the chart to move, or "
                            "drag the strip under it to pick dates."),
        "__FACTS__": "".join(facts),
        "__PLAN_HREF__": html.escape(planner_href),
        "__PRICE_LABEL__": html.escape(price_label),
        "__CARBON_LABEL__": html.escape(carbon_label),
        "__SUM_CARBON__": (f"{current.carbon_intensity:,.0f} gCO₂/kWh at the same time, between "
                           f"{min(live_c):,.0f} and {max(live_c):,.0f} over the whole period"),
        "__SUM_PATTERNS__": ("Time of day, waiting, and price against carbon, over "
                             f"{max(1, len(series) // 48):,} days"),
        "__SUM_REGIONS__": sum_regions,
        "__SUM_EXAMPLE__": (f"Waiting {cost_cmp.delay_hours:g} hours would have saved "
                            f"{money(symbol, cost_cmp.cost_saved)} of {money(symbol, baseline.cost)}"
                            if cost_cmp.delay_hours else "Running straight away was the cheapest"),
        "__CLEAN_START__": html.escape(clean.start_time.strftime('%a %d %b, %H:%M')),
        "__CLEAN_COST__": money(symbol, clean.cost),
        "__CLEAN_CARBON_KG__": f'{clean.carbon_kg:,.2f}',
        "__ANALYTICS__": _analytics_grid(series, symbol, price_prof, sav_cost),
        "__REGIONS__": region_table,
        "__JOB_POWER_KW__": f'{job.power_kw:g}',
        "__JOB_HOURS__": f'{job.duration_periods * 0.5:g}',
        "__JOB_ENERGY_KWH__": f'{job.energy_kwh:,.1f}',
        "__DEADLINE_HOURS__": f'{job.deadline_periods * 0.5:g}',
        "__HORIZON_START__": html.escape(horizon[0].timestamp.strftime('%a %d %b %H:%M')),
        "__BASELINE_START__": html.escape(baseline.start_time.strftime('%a %d %b, %H:%M')),
        "__SYMBOL__": symbol,
        "__BASELINE_COST__": money(symbol, baseline.cost),
        "__BASELINE_CARBON_KG__": f'{baseline.carbon_kg:,.2f}',
        "__SCHEDULED_START__": html.escape(scheduled.start_time.strftime('%a %d %b, %H:%M')),
        "__SCHEDULED_COST__": money(symbol, scheduled.cost),
        "__SCHEDULED_CARBON_KG__": f'{scheduled.carbon_kg:,.2f}',
        "__COST_SAVED__": money(symbol, cost_cmp.cost_saved),
        # Next to a bill near zero, or below it, a percentage says nothing.
        "__COST_SAVED_PCT__": (f' ({cost_cmp.cost_saved_pct:.1f}%)'
                               if 0 < baseline.cost >= cost_cmp.cost_saved else ""),
        "__CARBON_CHANGE__": (f"{'saves' if cost_cmp.carbon_saved_g >= 0 else 'emits'} "
                              f"{abs(cost_cmp.carbon_saved_g) / 1000:,.2f} kg"
                              f"{' of' if cost_cmp.carbon_saved_g >= 0 else ' more'} carbon"),
        "__DELAY_HOURS__": f'{cost_cmp.delay_hours:g}',
        "__CARBON_CHART__": carbon_chart,
        "__PRICE_CHART__": price_chart,
        "__PROVENANCE__": html.escape(provenance),
        "__GENERATED__": html.escape(generated.strftime('%Y-%m-%d %H:%M UTC')),
        "__EXPAND_JS__": EXPAND_JS,
    })


PRICE_PROVIDER_NOTE = "APXMIDP only - providers are not averaged, because N2EXMIDP reports structural zeros"


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the grid signal dashboard.")
    ap.add_argument("--days", type=int, default=400, help="days of history (default 400)")
    ap.add_argument("--end", type=str, default=None, help="end date YYYY-MM-DD (default: latest available)")
    ap.add_argument("--power", type=float, default=6.5, help="job power draw in kW")
    ap.add_argument("--hours", type=float, default=4.0, help="job duration in hours")
    ap.add_argument("--deadline", type=float, default=24.0, help="deadline in hours")
    ap.add_argument("--open", action="store_true", help="open in the browser when done")
    args = ap.parse_args()

    end = (datetime.fromisoformat(args.end) if args.end
           else datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=1))
    start = end - timedelta(days=args.days)

    print(f"Loading GB {start.date()} → {end.date()} …")
    series = feed.load(start, end)
    if not series:
        raise SystemExit("No data returned - check network access to the market APIs.")

    job = Job(
        name="fine-tune run",
        power_kw=args.power,
        duration_periods=max(int(args.hours * 2), 1),
        deadline_periods=max(int(args.deadline * 2), 1),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(series, job, "GB", "GBP"), encoding="utf-8")
    print(f"{len(series)} settlement periods → {OUT}")

    if args.open:
        webbrowser.open(OUT.as_uri())


if __name__ == "__main__":
    main()
