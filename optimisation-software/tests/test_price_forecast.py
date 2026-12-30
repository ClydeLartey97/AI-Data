"""The price forecast, and the month of prices built from it."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from adapters import gb_outlook
from core import outlook
from core import price_forecast as pf

FIRST = date(2026, 11, 2)  # a Monday
UTC = timezone.utc


def _history(level: float = 80.0) -> np.ndarray:
    """56 days with cheap nights, dear evenings and cheaper weekends."""
    day = np.full(pf.SLOTS, level)
    day[:12] -= 30
    day[34:40] += 50
    rows = [day - (15 if pf.weekend(FIRST - timedelta(days=56 - i)) else 0)
            for i in range(pf.HISTORY_DAYS)]
    return np.array(rows)


def test_a_steady_pattern_is_repeated():
    made, spread = pf.usual_pattern(_history(), FIRST, 14)
    for ahead in range(14):
        like = _history()[ahead + 42]
        assert made[ahead] == pytest.approx(like, abs=1e-6)
    assert spread > pf.LEAST_SPREAD


def test_a_recent_rise_fades_over_the_month():
    history = _history()
    history[-7:] += 40
    made, _ = pf.usual_pattern(history, FIRST, 28)
    week = made.reshape(4, 7, pf.SLOTS).mean((1, 2))
    assert week[0] > week[1] > week[2] > week[3] > _history().mean()


def test_the_forecast_never_reads_days_it_is_asked_to_predict():
    history = _history()
    longer = np.concatenate([np.full((10, pf.SLOTS), 9999.0), history])
    assert np.array_equal(pf.usual_pattern(history, FIRST, 7)[0],
                          pf.usual_pattern(longer, FIRST, 7)[0])


def _demand() -> tuple[np.ndarray, np.ndarray]:
    recent = np.full((pf.PATTERN_DAYS, pf.SLOTS), 28.0)
    return recent, np.full((pf.DEMAND_DAYS, pf.SLOTS), 28.0)


def test_high_demand_raises_the_price_and_low_demand_cuts_it():
    recent, usual = _demand()
    same, more, less = (pf.forecast(_history(), FIRST, 5, recent, usual + change)
                        for change in (0.0, 4.0, -4.0))
    assert (more.price.mean(1) > same.price.mean(1)).all()
    assert (less.price.mean(1) < same.price.mean(1)).all()


def test_days_say_whether_they_used_the_demand_forecast():
    recent, coming = _demand()
    coming[6] = np.nan
    made = pf.forecast(_history(), FIRST, 20, recent, coming)
    assert [day.uses_demand for day in made.days] == [True] * 6 + [False] * 14
    assert "demand" in made.days[0].basis and "Only" in made.days[6].basis
    assert not any(day.uses_demand for day in pf.forecast(_history(), FIRST, 5).days)


def test_too_little_recent_demand_is_not_used():
    recent, coming = _demand()
    recent[:8] = np.nan
    assert pf.demand_signal(recent, coming, FIRST) is None


def test_the_range_holds_the_price_and_the_figures_are_kept_with_it():
    made = pf.forecast(_history(), FIRST, 31)
    assert (made.low < made.high).all()
    assert ((made.low <= made.price) & (made.price <= made.high)).mean() > 0.95
    for group in pf.load_model().scores:
        for name in ("pattern", "with_demand"):
            assert 0.7 < group[name]["inside_range"] < 0.9
            assert group[name]["confidence"] in {"good", "fair", "low"}


def test_bad_history_is_refused():
    history = _history()
    with pytest.raises(ValueError, match="whole days"):
        pf.forecast(history[1:], FIRST, 3)
    history[-1, 3] = np.nan
    with pytest.raises(ValueError, match="gaps"):
        pf.forecast(history, FIRST, 3)
    with pytest.raises(ValueError, match="1 to 31"):
        pf.forecast(_history(), FIRST, 32)


def _published(last_day: date, hours: int = 24) -> dict[datetime, float]:
    rows = _history()
    found = {}
    for back in range(pf.HISTORY_DAYS):
        day = last_day - timedelta(days=back)
        for hour in range(24 if back else hours):
            found[datetime(day.year, day.month, day.day, hour, tzinfo=UTC)] = float(
                rows[-1 - back, hour * 2])
    return found


def test_a_month_starts_with_published_prices_and_then_estimates():
    last = FIRST - timedelta(days=1)
    now = datetime(2026, 11, 1, 9, 40, tzinfo=UTC)
    month = outlook.build(_published(last), now, 30)
    assert month.start == datetime(2026, 11, 1, 9, 30, tzinfo=UTC)
    assert len(month) == 1440
    assert (~month.estimated).sum() == 29
    assert np.array_equal(month.low[:29], month.price[:29])
    assert month.basis(0) is None and month.basis(29).day == FIRST


def test_the_newest_days_missing_last_hour_is_an_estimate():
    last = FIRST - timedelta(days=1)
    month = outlook.build(_published(last, 23), datetime(2026, 11, 1, 9, tzinfo=UTC), 5)
    assert not month.estimated[:28].any() and month.estimated[28:].all()
    assert month.low[28] < month.price[28] < month.high[28]


def test_risk_only_moves_estimated_prices():
    month = outlook.build(_published(FIRST - timedelta(days=1)),
                          datetime(2026, 11, 1, tzinfo=UTC), 10)
    known = ~month.estimated
    plain, balanced, safe = (month.for_planning(r) for r in ("saving", "balanced", "safe"))
    assert np.array_equal(plain, month.price)
    assert np.array_equal(safe[known], month.price[known])
    assert (safe[~known] > balanced[~known]).all()
    assert (balanced[~known] > plain[~known]).all()
    with pytest.raises(ValueError, match="risk"):
        month.for_planning("reckless")


def test_unpublished_prices_and_long_gaps_are_refused():
    now = datetime(2026, 11, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="not been published"):
        outlook.build(_published(FIRST - timedelta(days=2)), now, 10)
    prices = _published(FIRST - timedelta(days=1))
    for hour in range(5):
        del prices[datetime(2026, 10, 20, hour, tzinfo=UTC)]
    with pytest.raises(ValueError, match="gaps"):
        outlook.build(prices, now, 10)


def _points(stamp: str, target: str, megawatts: float) -> list[dict]:
    return [{"FORECAST_TIMESTAMP": stamp, "TARGETDATE": target, "CP_ST_TIME": at,
             "FORECASTDEMAND": megawatts} for at in (0, 430, 800, 1200, 1700, 2100, 2330)]


def test_demand_forecasts_use_the_first_issue_and_skip_bad_rows():
    rows = (_points("2026-11-01T09:00:00", "2026-11-04", 30000)
            + _points("2026-11-01T15:00:00", "2026-11-04", 99000)
            + _points("2026-11-01T09:00:00", "2026-11-02", 30000)
            + _points("2026-11-01T09:00:00", "2026-11-05", 30000)[:3]
            + [{"TARGETDATE": "bad"}, {}])
    found = gb_outlook.parse_records(rows)
    assert list(found) == [date(2026, 11, 1)]
    assert list(found[date(2026, 11, 1)]) == [date(2026, 11, 4)]
    assert found[date(2026, 11, 1)][date(2026, 11, 4)] == pytest.approx(np.full(48, 30.0))


def test_demand_forecasts_already_held_are_not_asked_for_again(monkeypatch):
    days, asked = [date(2026, 11, day) for day in (1, 2, 3)], []

    def fetch(made_on, *, ahead=None):
        asked.append(list(made_on))
        if len(asked) > 2:
            raise gb_outlook.OutlookError("portal down")
        return {made: {made + timedelta(days=2): np.full(48, 30.0)}
                for made in made_on}
    monkeypatch.setattr(gb_outlook, "fetch_demand", fetch)
    assert set(gb_outlook.known_demand(days[:2], ahead=2)) == set(days[:2])
    assert set(gb_outlook.known_demand(days, ahead=2)) == set(days)
    assert asked == [days[:2], days[2:]]
    later = date(2026, 11, 4)
    assert set(gb_outlook.known_demand([*days, later], ahead=2)) == set(days)
    with pytest.raises(gb_outlook.OutlookError):
        gb_outlook.known_demand([later], ahead=2)
