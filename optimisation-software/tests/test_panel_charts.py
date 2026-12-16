from __future__ import annotations

import html
import json
import re

from app import panels
from core.analytics import Profile


def _payload(svg: str) -> dict:
    raw = re.search(r'data-inspector="([^"]*)"', svg).group(1)
    return json.loads(html.unescape(raw))


def test_compact_axes_use_round_values_and_cover_the_data():
    frame = panels._frame(340, 150, 34, 18, 23.7, 187.2)
    labels = re.findall(r'class="p-yt"[^>]*>([^<]+)<', frame.grid)
    assert labels == ["0", "50", "100", "150", "200"]
    assert frame.lo <= 23.7 and frame.hi >= 187.2


def test_small_steps_keep_their_decimals():
    frame = panels._frame(340, 150, 34, 18, 0.12, 0.93)
    labels = re.findall(r'class="p-yt"[^>]*>([^<]+)<', frame.grid)
    assert labels == ["0.0", "0.5", "1.0"]


def test_panels_send_the_plot_area_for_the_hover_readout():
    profile = Profile(hours=list(range(24)), mean=[float(h) for h in range(24)],
                      p10=[h - 2.0 for h in range(24)], p90=[h + 2.0 for h in range(24)])
    payload = _payload(panels.profile_panel(profile, label="Price", unit=" £/MWh"))
    plot = payload["plot"]
    assert plot["byIndex"] is True
    assert plot["left"] < plot["right"] and plot["top"] < plot["bottom"]
    assert plot["ymin"] <= -2 and plot["ymax"] >= 25

    curve = [(p, 100.0 - p) for p in range(0, 101, 5)]
    duration = _payload(panels.duration_panel(curve))["plot"]
    assert (duration["xmin"], duration["xmax"], duration["byIndex"]) == (0, 100, False)
