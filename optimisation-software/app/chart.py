"""
Time-series chart for grid data.

Area, line, candle, bar and baseline views on a real time axis, so gaps in
the data show as gaps. Time filtering: range buttons (1D to Max, including
YTD), a navigator strip over the whole history, date pickers, previous and
next period, and day-of-week and hour-of-day filters. Wheel zoom, drag to
pan, shift-drag box zoom, a measure tool; moving averages, Bollinger bands,
percentiles, previous-period comparison, log scale, percent change; a
crosshair with OHLC readout and change since the start of the range; key
statistics and period changes under the chart; timezone switching; keyboard
control; CSV export.

Grid-specific parts:

- Candles use each bucket's open, high, low and close.
- A spread pane (high minus low per bucket) replaces volume. It shows how
  much can be saved by moving a job within that bucket.
- p10/p90 percentile bands instead of RSI.
- A histogram of the series and an hour-of-day by day-of-week heatmap.
- Zooming does not interpolate. Finer detail needs a shorter range.

The markup and JavaScript are in ``app/templates/`` with ``__TOKEN__``
placeholders rather than in an f-string, which avoids brace-escaping bugs.
"""
from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime

from app import template


@dataclass
class Band:
    """A highlighted span - e.g. the window a job was scheduled into."""

    start: datetime
    end: datetime
    label: str = ""


@dataclass
class ChartSeries:
    key: str
    label: str
    unit: str
    points: list[tuple]
    color_var: str = "--s1"
    precision: int = 0
    prefix: str = ""
    bands: list = field(default_factory=list)
    now: datetime | None = None
    #: Colour the line by price: cheap in the lowest third, expensive in the highest.
    priced: bool = False


_HALF_HOUR_MS = 1_800_000


def _native(series: ChartSeries) -> dict | None:
    """The raw half-hourly series, sent compactly. Bucketing happens in the
    page, so interval and range can be set separately.

    Readings on the half-hour grid are sent as a start time and a list of
    values, with null for a missing half-hour: 400 days is about 120 KB
    this way against 700 KB as one object per point. Readings off the grid
    are sent as separate time and value lists. The page turns both back into
    points."""
    points = sorted((int(ts.timestamp() * 1000), round(v, 4))
                    for ts, v in series.points if v is not None)
    if not points:
        return None
    start = points[0][0]
    slots = (points[-1][0] - start) // _HALF_HOUR_MS + 1
    on_grid = all((t - start) % _HALF_HOUR_MS == 0 for t, _ in points)
    # A long hole is cheaper as explicit times than as a run of nulls.
    if on_grid and slots <= 4 * len(points):
        values: list[float | None] = [None] * slots
        for t, v in points:
            values[(t - start) // _HALF_HOUR_MS] = v
        return {"t0": start, "step": _HALF_HOUR_MS, "v": values}
    return {"t": [t for t, _ in points], "v": [v for _, v in points]}


def chart(series: ChartSeries, *, height: int = 340, default_range: str = "1W") -> str:
    points = _native(series)
    if points is None:
        return '<p class="empty">No data.</p>'

    cid = f"ch-{series.key}"
    pills = "".join(
        f'<button type="button" data-r="{key}"'
        f'{" class=on" if key == default_range else ""}>{html.escape(label)}</button>'
        for key, label, _ in RANGES)
    intervals = "".join(
        f'<button type="button" data-iv="{sec}"'
        f'{" class=on" if sec == 0 else ""}>{html.escape(lbl)}</button>'
        for sec, lbl in INTERVALS)

    cfg = {
        "id": cid, "height": height, "precision": series.precision,
        "prefix": series.prefix, "unit": series.unit, "key": series.key,
        "label": series.label, "start": default_range, "priced": series.priced,
        "ranges": {key: span for key, _, span in RANGES},
        "bands": [{"a": int(b.start.timestamp() * 1000),
                   "b": int(b.end.timestamp() * 1000), "label": b.label}
                  for b in series.bands],
        "now": int(series.now.timestamp() * 1000) if series.now else None,
    }

    body = template.fill(_MARKUP, {
        "__ID__": cid,
        "__LABEL__": html.escape(series.label),
        "__UNIT__": html.escape(series.unit),
        "__PILLS__": pills,
        "__INTERVALS__": intervals,
        "__COLOR__": series.color_var,
        "__H__": height,
        "__HSUB__": _SUB_H,
        "__HNAV__": _NAV_H,
    })
    script = template.fill(_JS, {
        "__POINTS__": json.dumps(points, separators=(",", ":")),
        "__CFG__": json.dumps(cfg),
        "__HSUB__": _SUB_H,
        "__HNAV__": _NAV_H,
    })
    return body + "\n<script>\n" + script + "\n</script>"


_DAY_MS = 86_400_000

#: Range buttons: key, label and span in milliseconds. "ytd" runs from
#: 1 January of the latest reading's year; None is the whole history.
RANGES = [("1D", "1D", _DAY_MS), ("5D", "5D", 5 * _DAY_MS), ("1W", "1W", 7 * _DAY_MS),
          ("1M", "1M", 30 * _DAY_MS), ("3M", "3M", 91 * _DAY_MS),
          ("6M", "6M", 182 * _DAY_MS), ("YTD", "YTD", "ytd"),
          ("1Y", "1Y", 365 * _DAY_MS), ("MAX", "Max", None)]


#: Candle intervals, in seconds. 0 = automatic, chosen so the visible window
#: lands near a readable number of candles.
INTERVALS = [(0, "Auto"), (1800, "30m"), (3600, "1h"), (7200, "2h"),
             (21600, "6h"), (86400, "1D"), (604800, "1W")]


#: Height of the spread sub-pane, in viewBox units.
_SUB_H = 64

#: Height of the navigator strip under the chart, in viewBox units.
_NAV_H = 56


_MARKUP = template.load("chart.html")
_JS = template.load("chart.js")


CHART_CSS = template.load("chart.css")
