from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from adapters import gb_dayahead
from app import markets

NOW = datetime(2026, 12, 21, 5, tzinfo=timezone.utc)


def _rows(day: str, prices: list[float]) -> list[dict]:
    return [{"_id": i, "Date": day,
             "Delivery Period": f"{i:02d}:00 - {(i + 1) % 24:02d}:00",
             "Price": price}
            for i, price in enumerate(prices)]


def test_parse_records_reads_utc_hours_and_skips_bad_rows():
    rows = _rows("2026-12-21", [100.0, 90.5]) + [
        {"Date": "2026-12-21", "Delivery Period": "02:00 - 03:00", "Price": None},
        {"Date": "bad", "Delivery Period": "03:00 - 04:00", "Price": 1.0},
        {"Date": "2026-12-21", "Price": 1.0},
    ]
    prices = gb_dayahead.parse_records(rows)
    assert prices == {
        datetime(2026, 12, 21, 0, tzinfo=timezone.utc): 100.0,
        datetime(2026, 12, 21, 1, tzinfo=timezone.utc): 90.5,
    }


class _Response:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _Session:
    def __init__(self, response):
        self.response, self.params = response, None

    def get(self, url, params=None, **kwargs):
        self.params = params
        return self.response


def test_fetch_day_ahead_asks_for_each_date():
    session = _Session(_Response({"success": True, "result": {
        "records": _rows("2026-12-21", [50.0])}}))
    prices = gb_dayahead.fetch_day_ahead(NOW.date(), NOW.date() + timedelta(days=1),
                                         session=session)
    assert '"2026-12-21"' in session.params["filters"]
    assert '"2026-12-22"' in session.params["filters"]
    assert list(prices.values()) == [50.0]


def test_fetch_day_ahead_reports_a_failure():
    session = _Session(_Response({}, status=503))
    with pytest.raises(gb_dayahead.DayAheadError):
        gb_dayahead.fetch_day_ahead(NOW.date(), NOW.date(), session=session)


def _patch(monkeypatch, prices: dict, carbon: dict):
    monkeypatch.setattr(markets, "published_day_ahead", lambda start, end: prices)
    monkeypatch.setattr(markets, "fetch_forecast_48h", lambda start: carbon)


def test_forward_series_splits_hours_and_stops_at_the_first_gap(monkeypatch):
    prices = {NOW + timedelta(hours=h): 100.0 + h for h in (0, 1, 2, 4)}
    carbon = {NOW + timedelta(minutes=30 * i): 50.0 for i in range(3)}
    _patch(monkeypatch, prices, carbon)
    series = markets.gb_forward_series("national", NOW)
    assert [p.timestamp for p in series] == [
        NOW + timedelta(minutes=30 * i) for i in range(6)]
    assert [p.price for p in series] == [100, 100, 101, 101, 102, 102]
    assert [p.carbon_intensity for p in series] == [50, 50, 50, None, None, None]


def test_planner_uses_day_ahead_prices_when_published(monkeypatch):
    prices = {NOW + timedelta(hours=h): 80.0 for h in range(18)}
    carbon = {NOW + timedelta(minutes=30 * i): 120.0 for i in range(36)}
    _patch(monkeypatch, prices, carbon)
    context = markets.load_market("GB", "national", planner=True, now=NOW)
    assert context.price_label == "N2EX day-ahead auction price"
    assert context.signal_mode == "Day-ahead prices, published up to 21 Dec 23:00 UTC"
    assert context.series[0].timestamp == NOW
    assert len(context.series) == 36
    assert "NESO Open Data Licence" in context.provenance


def test_planner_falls_back_to_the_replay_and_says_why(monkeypatch):
    def unavailable(start, end):
        raise gb_dayahead.DayAheadError("portal down")
    monkeypatch.setattr(markets, "published_day_ahead", unavailable)
    monkeypatch.setattr(markets.GBAdapter, "get_data", lambda self, start, end: [])
    context = markets.load_market("GB", "national", planner=True, now=NOW)
    assert context.signal_mode.startswith("Replay of the most recent complete data")
    assert "portal down" in context.signal_mode


def test_planner_falls_back_when_too_few_hours_are_published(monkeypatch):
    _patch(monkeypatch, {NOW: 80.0}, {})
    monkeypatch.setattr(markets.GBAdapter, "get_data", lambda self, start, end: [])
    context = markets.load_market("GB", "national", planner=True, now=NOW)
    assert "only 1 h of day-ahead prices published" in context.signal_mode


def test_planner_says_when_it_ranks_on_price_alone(monkeypatch):
    prices = {NOW + timedelta(hours=h): 80.0 for h in range(18)}
    _patch(monkeypatch, prices, {})
    context = markets.load_market("GB", "national", planner=True, now=NOW)
    assert context.signal_mode.endswith(
        "Carbon forecast not available, so plans rank on price alone and "
        "carbon is not shown.")


def test_a_plan_starts_in_the_current_half_hour(monkeypatch):
    prices = {NOW + timedelta(hours=h): 80.0 + h for h in range(18)}
    carbon = {NOW + timedelta(minutes=30 * i): 120.0 for i in range(36)}
    _patch(monkeypatch, prices, carbon)
    for minutes, begins in ((29, 0), (30, 30), (59, 30)):
        context = markets.load_market("GB", "national", planner=True,
                                      now=NOW + timedelta(minutes=minutes))
        assert context.series[0].timestamp == NOW + timedelta(minutes=begins)
        assert context.series[0].price == 80.0


def _portal(monkeypatch, prices, fails=()):
    """A portal that fails on the given calls. Returns the dates asked for."""
    monkeypatch.setattr(gb_dayahead, "RETRY_AFTER", 0)
    asked = []

    def fetch(start, end):
        asked.append((start, end))
        if len(asked) in fails:
            raise gb_dayahead.DayAheadError("portal down")
        return {stamp: price for stamp, price in prices.items()
                if start <= stamp.date() <= end}
    monkeypatch.setattr(gb_dayahead, "fetch_day_ahead", fetch)
    return asked


MIDNIGHT = NOW.replace(hour=0)


def test_only_days_that_are_not_held_are_asked_for(monkeypatch):
    prices = {MIDNIGHT + timedelta(hours=h): float(h) for h in range(-20 * 24, 24)}
    asked = _portal(monkeypatch, prices)
    first, today = (NOW - timedelta(days=20)).date(), NOW.date()
    tomorrow = today + timedelta(days=1)
    assert gb_dayahead.published_day_ahead(first, tomorrow) == prices
    assert [(end - start).days + 1 for start, end in asked] == [14, 8]
    asked.clear()
    assert gb_dayahead.published_day_ahead(first, tomorrow) == prices
    assert asked == [(tomorrow, tomorrow)]


def test_a_failed_request_is_tried_again_then_the_copy_is_used(monkeypatch):
    prices = {MIDNIGHT + timedelta(hours=h): 80.0 + h for h in range(23)}
    asked = _portal(monkeypatch, prices, fails=(1, 3, 4, 5, 6))
    day = NOW.date()
    assert gb_dayahead.published_day_ahead(day, day) == prices
    assert gb_dayahead.published_day_ahead(day, day) == prices  # from the copy
    assert len(asked) == 4
    with pytest.raises(gb_dayahead.DayAheadError):  # a day it never had
        gb_dayahead.published_day_ahead(day - timedelta(days=1), day)


def test_a_damaged_copy_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setattr(gb_dayahead, "RETRY_AFTER", 0)
    (tmp_path / "day-ahead.json").write_text("[1, 2")

    def fetch(start, end):
        raise gb_dayahead.DayAheadError("portal down")
    monkeypatch.setattr(gb_dayahead, "fetch_day_ahead", fetch)
    with pytest.raises(gb_dayahead.DayAheadError, match="portal down"):
        gb_dayahead.published_day_ahead(NOW.date(), NOW.date())


def test_without_the_carbon_forecast_real_prices_are_still_used(monkeypatch):
    prices = {NOW + timedelta(hours=h): 80.0 for h in range(18)}
    _patch(monkeypatch, prices, {})

    def unavailable(start):
        raise markets.CarbonIntensityError("down")
    monkeypatch.setattr(markets, "fetch_forecast_48h", unavailable)
    context = markets.load_market("GB", "national", planner=True, now=NOW)
    assert context.signal_mode.startswith("Day-ahead prices")
    assert all(point.carbon_intensity is None for point in context.series)
