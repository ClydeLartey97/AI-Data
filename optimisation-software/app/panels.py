"""
Analytics panels as compact SVG.

Each panel can be opened full screen with mouse, keyboard or touch. The SVG
uses a viewBox, so it stays sharp at either size.

- Savings by deadline length (savings curve)
- Best time of day for flexible work (profile)
- How much of the year is expensive or high-carbon (duration curve)
- Price against carbon (price-carbon)
"""
from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass

from core.analytics import Profile, SavingsCurve
from app import template


def _inspector(payload: dict) -> str:
    """Embed chart data as an inert, HTML-safe inspector contract."""
    return html.escape(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                       quote=True)


def _nice_step(span: float, count: int) -> float:
    """A round tick step (1, 2 or 5 times a power of ten) giving about
    `count` intervals over `span`."""
    raw = (span or 1) / max(count, 1)
    power = 10 ** math.floor(math.log10(raw))
    for nice in (1, 2, 5, 10):
        if raw <= nice * power:
            return nice * power
    return 10 * power


def _axis_num(v: float, step: float = 1.0) -> str:
    if abs(v) >= 1000:
        return f"{v/1000:,.1f}k"
    decimals = 0 if step >= 1 else min(3, -math.floor(math.log10(step)))
    return f"{v:,.{decimals}f}"


@dataclass
class _Frame:
    """The plot area of a compact chart, in viewBox units, and the value
    range it shows. Sent to the page so the hover readout can map the
    pointer back to data."""

    grid: str
    left: float
    right: float
    top: float
    bottom: float
    lo: float
    hi: float

    def Y(self, v: float) -> float:
        return self.top + (self.bottom - self.top) * (1 - (v - self.lo) / ((self.hi - self.lo) or 1))

    def plot(self, xmin: float, xmax: float, *, by_index: bool = False) -> dict:
        return {"left": self.left, "right": self.right, "top": self.top,
                "bottom": self.bottom, "xmin": xmin, "xmax": xmax,
                "ymin": self.lo, "ymax": self.hi, "byIndex": by_index}


def _frame(w: int, h: int, pad_l: int, pad_b: int, lo: float, hi: float,
           ticks: int = 4) -> _Frame:
    """Grid lines and labels on round values. The range is widened to the
    nearest ticks outside the data, so the line never touches the edge."""
    step = _nice_step(hi - lo, ticks)
    lo = math.floor(lo / step + 1e-9) * step
    hi = math.ceil(hi / step - 1e-9) * step
    if hi <= lo:
        hi = lo + step
    frame = _Frame("", pad_l, w - 6, 6, h - pad_b, lo, hi)
    lines, value = [], lo
    while value <= hi + step * 1e-6:
        y = frame.Y(value)
        lines.append(f'<line class="p-gl" x1="{pad_l}" y1="{y:.1f}" x2="{w}" y2="{y:.1f}"/>'
                     f'<text class="p-yt" x="{pad_l-5}" y="{y+3:.1f}" '
                     f'text-anchor="end">{_axis_num(value, step)}</text>')
        value += step
    frame.grid = "".join(lines)
    return frame


def savings_panel(curve: SavingsCurve, *, unit: str = "cost", color: str = "--blue") -> str:
    """What a longer deadline is worth - the product's central claim."""
    if not curve.deadlines:
        return '<p class="empty">Not enough history.</p>'
    w, h, pad_l, pad_b = 340, 150, 32, 18
    hi = max(max(curve.best), 1)
    frame = _frame(w, h, pad_l, pad_b, 0, hi)
    grid, Y = frame.grid, frame.Y
    n = len(curve.deadlines)
    def X(i): return pad_l + (w - pad_l - 6) * (i / max(n - 1, 1))

    def path(vals):
        return " ".join(f"{'M' if i==0 else 'L'}{X(i):.1f},{Y(v):.1f}"
                        for i, v in enumerate(vals))
    band = (path(curve.best) + " " +
            " ".join(f"L{X(i):.1f},{Y(v):.1f}" for i, v in reversed(list(enumerate(curve.median)))) + " Z")
    labels = "".join(
        f'<text class="p-xt" x="{X(i):.1f}" y="{h-4}" text-anchor="middle">'
        f'{d:.0f}h</text>'
        for i, d in enumerate(curve.deadlines) if i % max(1, n // 5) == 0 or i == n - 1)
    pts = "".join(f'<circle class="p-dot" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2.5"/>'
                  for i, v in enumerate(curve.median))
    payload = {
        "kind": "line", "xLabel": "Deadline", "xSuffix": " h", "xPrecision": 0,
        "yLabel": unit.lstrip("% ").capitalize(), "ySuffix": "%", "precision": 2,
        "plot": frame.plot(0, n - 1, by_index=True),
        "series": [
            {"name": "Median", "color": color,
             "points": [[x, y] for x, y in zip(curve.deadlines, curve.median)]},
            {"name": "Best case", "color": "--orange", "dash": True,
             "points": [[x, y] for x, y in zip(curve.deadlines, curve.best)]},
        ],
        "band": {
            "name": "Median to best case", "color": color,
            "low": [[x, y] for x, y in zip(curve.deadlines, curve.median)],
            "high": [[x, y] for x, y in zip(curve.deadlines, curve.best)],
        },
    }
    return f"""<svg class="panel" viewBox="0 0 {w} {h}" style="--series:var({color})"
      data-inspector="{_inspector(payload)}"
      role="img" aria-label="Savings against deadline length">{grid}
      <path class="p-band" d="{band}"/>
      <path class="p-line p-dim" d="{path(curve.best)}"/>
      <path class="p-line" d="{path(curve.median)}"/>{pts}{labels}
      <text class="p-key" x="{pad_l+2}" y="14">median · best case ({html.escape(unit)})</text>
    </svg>"""


def profile_panel(profile: Profile, *, color: str = "--price",
                  label: str = "Signal", unit: str = "") -> str:
    """Mean by hour with a p10-p90 band - when flexible work should run."""
    if not profile.hours:
        return '<p class="empty">No data.</p>'
    w, h, pad_l, pad_b = 340, 150, 34, 18
    lo, hi = min(profile.p10), max(profile.p90)
    frame = _frame(w, h, pad_l, pad_b, lo, hi)
    grid, Y = frame.grid, frame.Y
    n = len(profile.hours)
    def X(i): return pad_l + (w - pad_l - 6) * (i / max(n - 1, 1))
    band = (" ".join(f"{'M' if i==0 else 'L'}{X(i):.1f},{Y(v):.1f}"
                     for i, v in enumerate(profile.p90)) + " " +
            " ".join(f"L{X(i):.1f},{Y(v):.1f}"
                     for i, v in reversed(list(enumerate(profile.p10)))) + " Z")
    line = " ".join(f"{'M' if i==0 else 'L'}{X(i):.1f},{Y(v):.1f}"
                    for i, v in enumerate(profile.mean))
    best = min(range(n), key=lambda i: profile.mean[i])
    ticks = "".join(
        f'<text class="p-xt" x="{X(i):.1f}" y="{h-4}" text-anchor="middle">'
        f'{profile.hours[i]:02d}</text>'
        for i in range(0, n, max(1, n // 6)))
    payload = {
        "kind": "line", "xLabel": "Hour of day", "xSuffix": ":00", "xPrecision": 0,
        "yLabel": label, "ySuffix": unit, "precision": 2,
        "plot": frame.plot(0, n - 1, by_index=True),
        "series": [{"name": "Mean", "color": color,
                    "points": [[x, y] for x, y in zip(profile.hours, profile.mean)]}],
        "band": {
            "name": "p10 to p90", "color": color,
            "low": [[x, y] for x, y in zip(profile.hours, profile.p10)],
            "high": [[x, y] for x, y in zip(profile.hours, profile.p90)],
        },
        "guides": [{"axis": "x", "value": profile.hours[best],
                    "label": f"Best {profile.hours[best]:02d}:00"}],
    }
    return f"""<svg class="panel" viewBox="0 0 {w} {h}" style="--series:var({color})"
      data-inspector="{_inspector(payload)}"
      role="img" aria-label="Average by hour of day">{grid}
      <path class="p-band" d="{band}"/><path class="p-line" d="{line}"/>
      <line class="p-mark" x1="{X(best):.1f}" y1="6" x2="{X(best):.1f}" y2="{h-pad_b}"/>
      <text class="p-key" x="{X(best)+4:.1f}" y="14">best {profile.hours[best]:02d}:00</text>
      {ticks}</svg>"""


def duration_panel(curve: list[tuple[float, float]], *, color: str = "--price",
                   label: str = "Signal", unit: str = "") -> str:
    """Every half-hour of the year sorted worst to best."""
    if not curve:
        return '<p class="empty">No data.</p>'
    w, h, pad_l, pad_b = 340, 150, 34, 18
    vals = [v for _, v in curve]
    frame = _frame(w, h, pad_l, pad_b, min(vals), max(vals))
    grid, Y = frame.grid, frame.Y
    def X(p): return pad_l + (w - pad_l - 6) * (p / 100.0)
    line = " ".join(f"{'M' if i==0 else 'L'}{X(p):.1f},{Y(v):.1f}"
                    for i, (p, v) in enumerate(curve))
    area = f"M{X(0):.1f},{Y(frame.lo):.1f} " + line[1:] + f" L{X(100):.1f},{Y(frame.lo):.1f} Z"
    ticks = "".join(f'<text class="p-xt" x="{X(p):.1f}" y="{h-4}" '
                    f'text-anchor="{"start" if p == 0 else "end" if p == 100 else "middle"}">{p:.0f}%</text>'
                    for p in (0, 25, 50, 75, 100))
    payload = {
        "kind": "line", "xLabel": "Time at or above", "xSuffix": "%", "xPrecision": 0,
        "yLabel": label, "ySuffix": unit, "precision": 2, "area": True,
        "plot": frame.plot(0, 100),
        "series": [{"name": label, "color": color,
                    "points": [[x, y] for x, y in curve]}],
    }
    return f"""<svg class="panel" viewBox="0 0 {w} {h}" style="--series:var({color})"
      data-inspector="{_inspector(payload)}"
      role="img" aria-label="Duration curve">{grid}
      <path class="p-fill" d="{area}"/><path class="p-line" d="{line}"/>{ticks}
      <text class="p-key" x="{pad_l+2}" y="14">% of the year at or above</text></svg>"""


def scatter_panel(corr: dict, *, w: int = 700, h: int = 190, x_suffix: str = "") -> str:
    """Price against carbon. Drawn wide because it spans two columns, so
    its text matches the other panels."""
    if not corr.get("n"):
        return '<p class="empty">No data.</p>'
    pad_l, pad_b = 34, 18
    pts = corr["scatter"]
    xs = [a for a, _ in pts]; ys = [b for _, b in pts]
    xlo, xhi = min(xs), max(xs); ylo, yhi = min(ys), max(ys)
    frame = _frame(w, h, pad_l, pad_b, ylo, yhi)
    grid, Y = frame.grid, frame.Y
    def X(v): return pad_l + (w - pad_l - 6) * ((v - xlo) / ((xhi - xlo) or 1))
    dots = "".join(f'<circle class="p-pt" cx="{X(a):.1f}" cy="{Y(b):.1f}" r="1.4"/>'
                   for a, b in pts)
    qx, qy = X(corr["price_p10"]), Y(corr["carbon_p10"])
    step = _nice_step(xhi - xlo, 6)
    xticks, value = "", math.ceil(xlo / step - 1e-9) * step
    while value <= xhi + step * 1e-6:
        if X(value) < w - 60:
            xticks += (f'<text class="p-xt" x="{X(value):.1f}" y="{h-4}" '
                       f'text-anchor="middle">{_axis_num(value, step)}</text>')
        value += step
    payload = {
        "kind": "scatter", "xLabel": "Price", "xSuffix": x_suffix, "yLabel": "Carbon intensity",
        "ySuffix": " gCO₂/kWh", "precision": 2,
        "plot": frame.plot(xlo, xhi),
        "series": [{"name": "Observed interval", "color": "--price",
                    "points": [[x, y] for x, y in pts]}],
        "guides": [
            {"axis": "x", "value": corr["price_p10"], "label": "Price p10"},
            {"axis": "y", "value": corr["carbon_p10"], "label": "Carbon p10"},
        ],
    }
    return f"""<svg class="panel" viewBox="0 0 {w} {h}" style="--series:var(--price)"
      data-inspector="{_inspector(payload)}"
      role="img" aria-label="Price against carbon intensity">{grid}{dots}
      <line class="p-mark" x1="{qx:.1f}" y1="6" x2="{qx:.1f}" y2="{h-pad_b}"/>
      <line class="p-mark" x1="{pad_l}" y1="{qy:.1f}" x2="{w}" y2="{qy:.1f}"/>
{xticks}
      <text class="p-key" x="{pad_l+2}" y="14">r = {corr['r']:.2f}</text>
      <text class="p-xt" x="{w-4}" y="{h-4}" text-anchor="end">price →</text></svg>"""


EXPAND_JS = template.load("panels.js")
PANEL_CSS = template.load("panels.css")
