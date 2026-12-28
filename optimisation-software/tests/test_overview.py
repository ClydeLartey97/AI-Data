"""Overview: missing carbon is not a zero."""
from __future__ import annotations

from dataclasses import replace

from app.workloads import render
from tests.test_pages import _market_context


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
