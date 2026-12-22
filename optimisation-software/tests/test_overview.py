"""Overview: its font comes from the app and missing carbon is not a zero."""
from __future__ import annotations

import urllib.request
from dataclasses import replace

from app.workloads import render
from tests.test_pages import _market_context
from tests.test_server import local_server  # noqa: F401


def test_the_font_is_served_by_the_app(local_server):  # noqa: F811
    with urllib.request.urlopen(
            f"{local_server}/assets/ibm-plex-sans.woff2", timeout=10) as response:
        body = response.read()
    assert response.headers["Content-Type"] == "font/woff2"
    assert "max-age" in response.headers["Cache-Control"]
    assert body[:4] == b"wOF2"
    assert '/assets/ibm-plex-sans.woff2' in render(_market_context())


def test_carbon_cap_is_off_without_a_carbon_forecast():
    context = _market_context()
    page = render(context)
    assert "Lowest carbon ahead" in page
    assert 'value="0" disabled' not in page

    series = [replace(point, carbon_intensity=None) for point in context.series]
    page = render(replace(context, series=series))
    assert "<dt>Carbon</dt><dd>No forecast</dd>" in page
    assert 'value="0" disabled' in page
    assert "no carbon forecast" in page
