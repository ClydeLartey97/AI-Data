"""US markets plan on published day-ahead prices, on price alone."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
import requests

from app import markets
from core.planner import carbon_complete

NOW = datetime(2026, 12, 21, 5, tzinfo=timezone.utc)


def test_forward_series_splits_hours_and_stops_at_a_gap():
    prices = {NOW + timedelta(hours=h): 30.0 + h for h in (0, 1, 3)}
    series = markets.forward_series(prices, NOW)
    assert [p.price for p in series] == [30, 30, 31, 31]
    assert all(p.carbon_intensity is None for p in series)


@pytest.mark.parametrize("market", sorted(markets._US_MARKETS))
def test_us_planner_uses_day_ahead_prices(monkeypatch, market):
    spec = markets._US_MARKETS[market]
    prices = {NOW + timedelta(hours=h): 40.0 for h in range(20)}
    monkeypatch.setattr(spec.adapter, "day_ahead_prices",
                        lambda self, start, end: prices)

    def no_replay(self, start, end):
        raise AssertionError("the replay should not be fetched")
    monkeypatch.setattr(spec.adapter, "get_data", no_replay)
    context = markets.load_market(market, "", planner=True, now=NOW)
    assert context.market_key == market
    assert len(context.series) == 40
    assert context.series[0].timestamp == NOW
    assert not carbon_complete(context.series)
    assert context.signal_mode.startswith(
        "Day-ahead prices, published up to 22 Dec 01:00 UTC")
    assert context.signal_mode.endswith("plans rank on price alone and "
                                        "carbon is not shown.")
    assert "no forecast available" in context.carbon_label
    assert context.allows_custom_node == (market == "CAISO")


def test_us_planner_falls_back_to_the_replay_and_says_why(monkeypatch):
    spec = markets._US_MARKETS["NYISO"]

    def refused(self, start, end):
        raise requests.HTTPError("403 Forbidden")
    monkeypatch.setattr(spec.adapter, "day_ahead_prices", refused)
    monkeypatch.setattr(spec.adapter, "get_data", lambda self, start, end: [])
    context = markets.load_market("NYISO", "nyc", planner=True, now=NOW)
    assert context.signal_mode.startswith(
        "Replay of the most recent complete data: day-ahead prices "
        "unavailable (403 Forbidden)")
    assert context.price_label == "Day-ahead zonal LBMP · N.Y.C."


def test_us_dashboard_view_still_uses_history(monkeypatch):
    spec = markets._US_MARKETS["MISO"]
    seen = {}

    def history(self, start, end):
        seen["range"] = (start, end)
        return []
    monkeypatch.setattr(spec.adapter, "get_data", history)
    context = markets.load_market("MISO", "indiana", days=7, now=NOW)
    assert context.signal_mode == "Replay of the most recent complete data"
    start, end = seen["range"]
    assert end - start == timedelta(days=7)
    assert context.provenance.startswith(
        "Price: MISO market-report DA ex-post hub LMP. Carbon: ")


def test_us_planner_explains_when_both_sources_fail(monkeypatch):
    spec = markets._US_MARKETS["ERCOT"]

    def refused(self, *args):
        raise requests.HTTPError("403 Forbidden")
    monkeypatch.setattr(spec.adapter, "day_ahead_prices", refused)
    monkeypatch.setattr(spec.adapter, "get_data", refused)
    with pytest.raises(RuntimeError, match="ERCOT: day-ahead prices unavailable "
                       r"\(403 Forbidden\), and the replay failed too"):
        markets.load_market("ERCOT", "houston", planner=True, now=NOW)


def test_us_plan_starts_in_the_current_half_hour(monkeypatch):
    """The price of the hour that has begun is still asked for."""
    asked = []
    prices = {NOW + timedelta(hours=h): 40.0 + h for h in range(20)}

    def fetch(self, start, end):
        asked.append(start)
        return {when: price for when, price in prices.items() if when >= start}
    monkeypatch.setattr(markets._US_MARKETS["ERCOT"].adapter,
                        "day_ahead_prices", fetch)
    context = markets.load_market("ERCOT", "houston", planner=True,
                                  now=NOW + timedelta(minutes=45))
    assert asked == [NOW]
    assert context.series[0].timestamp == NOW + timedelta(minutes=30)
    assert context.series[0].price == 40.0
