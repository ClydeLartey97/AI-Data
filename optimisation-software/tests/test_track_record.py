"""Forecasts are kept as they were made and checked against the real prices."""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pytest

from app import long_jobs as page
from core import outlook, track_record
from core import price_forecast as pf

UTC = timezone.utc
NOW = datetime(2026, 11, 2, 9, tzinfo=UTC)
FIRST = date(2026, 11, 3)


def _prices(until: date, level: float = 80.0) -> dict[datetime, float]:
    """Hourly prices from 56 days before, cheap at night, to the end of a day."""
    begins, found = datetime(2026, 9, 6, tzinfo=UTC), {}
    ends = datetime.combine(until, time(), UTC) + timedelta(days=1)
    while begins < ends:
        found[begins] = level + (0 if begins.date() < FIRST else 10) - 40 * (begins.hour < 6)
        begins += timedelta(hours=1)
    return found


@pytest.fixture()
def kept():
    connection = sqlite3.connect(":memory:")
    month = outlook.build(_prices(FIRST - timedelta(days=1)), NOW, 31)
    assert track_record.newest(connection) is None
    assert track_record.keep(connection, month, NOW)
    assert track_record.newest(connection) == FIRST
    return connection


def test_only_the_first_forecast_of_a_day_is_kept(kept):
    before = kept.execute("SELECT * FROM forecast ORDER BY day").fetchall()
    other = outlook.build(_prices(FIRST - timedelta(days=1), 200.0),
                          NOW + timedelta(hours=2), 31)
    assert not track_record.keep(kept, other, NOW)
    assert kept.execute("SELECT * FROM forecast ORDER BY day").fetchall() == before
    assert len(before) >= track_record.LONGEST
    assert before[0][:3] == (FIRST.isoformat(), FIRST.isoformat(), "pattern")


def test_a_forecast_is_checked_once_its_prices_are_out(kept):
    nothing = track_record.score(kept, _prices(FIRST - timedelta(days=1)))
    assert nothing == {"since": FIRST.isoformat(), "kept": 1, "groups": []}
    partly = _prices(FIRST)
    del partly[datetime.combine(FIRST, time(23), UTC)]
    assert track_record.score(kept, partly)["groups"] == []
    one, = track_record.score(kept, _prices(FIRST))["groups"]
    # The pattern repeats exactly, and every real price came out 10 higher.
    assert one["days_ahead"] == [1, 1] and one["forecasts"] == 1
    assert one["average_miss"] == pytest.approx(10, abs=0.1)
    assert one["share_of_possible"] == 1.0 and 0 <= one["inside_range"] <= 1
    # Two and three days ahead count together, once both are out.
    assert len(track_record.score(kept, _prices(FIRST + timedelta(days=1)))["groups"]) == 1
    assert [row["days_ahead"] for row in track_record.score(
        kept, _prices(FIRST + timedelta(days=27)))["groups"]] == [
            [1, 1], [2, 3], [4, 7], [8, 13], [14, 28]]


def test_flat_prices_have_no_saving_to_find(kept):
    flat = {when: 90.0 for when in _prices(FIRST)}
    one, = track_record.score(kept, flat)["groups"]
    assert one["share_of_possible"] is None and one["average_miss"] > 0


def test_a_forecast_is_made_each_day_even_if_nobody_opens_the_page(monkeypatch):
    made, clock = [], {"now": NOW, "out": FIRST - timedelta(days=1)}

    def load(days):
        made.append(days)
        prices = _prices(clock["out"])
        return outlook.build(prices, clock["now"], days), prices, ""
    monkeypatch.setattr(page, "_now", lambda: clock["now"])
    monkeypatch.setattr(page.gb_month, "load", load)
    monkeypatch.setattr(page, "MONTH", page._Month())
    page.keep_forecast()
    page.MONTH._held = None
    page.keep_forecast()
    assert made == [page.MONTH_DAYS]  # the day's forecast is there already
    clock.update(now=NOW + timedelta(hours=5), out=FIRST)  # tomorrow's prices are out
    page.keep_forecast()
    assert len(made) == 2 and page.record()["kept"] == 2
    assert page.record()["groups"][0]["forecasts"] == 1
