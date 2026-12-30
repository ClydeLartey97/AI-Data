"""The price forecast, and the month of prices built from it."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from adapters import gb_outlook, gb_wind
from app import gb_month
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


def _wind(share: float = 0.3) -> dict[str, np.ndarray]:
    return {"recent_wind": np.full((pf.PATTERN_DAYS, gb_wind.BLOCKS), 0.3),
            "coming_wind": np.full((pf.WIND_DAYS, gb_wind.BLOCKS), share)}


def test_windy_days_are_cheaper_and_calm_ones_dearer():
    calm, same, windy = (pf.forecast(_history(), FIRST, 7, *_demand(), **_wind(share))
                         for share in (0.05, 0.3, 0.7))
    assert (windy.price.mean(1) < same.price.mean(1)).all()
    assert (calm.price.mean(1) > same.price.mean(1)).all()


def test_days_past_the_wind_forecast_are_as_they_were_without_it():
    demand, wind = _demand(), _wind(0.7)
    wind["coming_wind"][5:] = np.nan
    made = pf.forecast(_history(), FIRST, 20, *demand, **wind)
    without = pf.forecast(_history(), FIRST, 20, *demand)
    assert [day.uses_wind for day in made.days] == [True] * 5 + [False] * 15
    assert "wind" in made.days[4].basis and "wind" not in made.days[5].basis
    for name in ("price", "low", "high"):
        assert np.array_equal(getattr(made, name)[5:], getattr(without, name)[5:])
        assert not np.array_equal(getattr(made, name)[:5], getattr(without, name)[:5])


def test_wind_is_not_used_without_demand_or_with_too_little_history():
    wind = _wind(0.7)
    assert not any(day.uses_wind
                   for day in pf.forecast(_history(), FIRST, 5, **wind).days)
    wind["recent_wind"][:8] = np.nan
    made = pf.forecast(_history(), FIRST, 5, *_demand(), **wind)
    assert [(day.uses_demand, day.uses_wind) for day in made.days] == [(True, False)] * 5


def test_too_little_recent_demand_is_not_used():
    recent, coming = _demand()
    recent[:8] = np.nan
    assert pf.demand_signal(recent, coming, FIRST) is None


def test_the_range_holds_the_price_and_the_figures_are_kept_with_it():
    made = pf.forecast(_history(), FIRST, 31)
    assert (made.low < made.high).all()
    assert ((made.low <= made.price) & (made.price <= made.high)).mean() > 0.95
    for group in pf.load_model().scores:
        assert set(pf.KINDS) - set(group) <= {"with_wind"}  # it stops at 7 days
        for name in set(pf.KINDS) & set(group):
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


def _blowing(made: str, days: list[date], megawatts: float) -> list[dict]:
    """Rows as NESO gives them, where the time is the end of the half-hour."""
    rows = []
    for day in days:
        for slot in range(1, 49):
            end = datetime(day.year, day.month, day.day) + timedelta(minutes=30 * slot)
            rows.append({"Forecast_Datetime": made, "DATE_GMT": f"{end.date()}T00:00:00",
                         "TIME_GMT": end.strftime("%H:%M"),
                         "EMBEDDED_WIND_FORECAST": megawatts * (2 if slot > 40 else 1),
                         "EMBEDDED_WIND_CAPACITY": 6000})
    return rows


def test_wind_forecasts_are_read_as_whole_days_of_the_first_issue():
    day = date(2026, 11, 3)
    rows = (_blowing("2026-11-02T00:59:00", [day], 1500)
            + _blowing("2026-11-02T05:59:00", [day], 6000)
            + _blowing("2026-11-02T00:59:00", [day + timedelta(days=1)], 1500)[:-1]
            + [{"DATE_GMT": "bad"}, {}])
    found = gb_wind.parse_records(rows)
    assert list(found) == [date(2026, 11, 2)] and list(found[date(2026, 11, 2)]) == [day]
    assert found[date(2026, 11, 2)][day] == pytest.approx([0.25] * 5 + [0.5])


class _Portal:
    """Answers like the NESO data portal."""

    def __init__(self) -> None:
        self.asked = []

    def get(self, url, params, **_):
        self.asked.append(params)
        rows = []
        if url == gb_wind.PACKAGE_URL:
            result = {"resources": [
                {"name": "Embedded Forecast", "id": "now"},
                {"name": "Embedded Solar and Wind Forecast Archive 2026", "id": "a26"}]}
        else:
            only = json.loads(params["filters"])
            for made in (date(2026, 11, day) for day in (1, 2, 3)):
                for hour in ("00:59:00", "10:59:00"):
                    rows += _blowing(f"{made}T{hour}", [made + timedelta(days=i)
                                                       for i in range(14)], 1500)
            for name, wanted in only.items():
                wanted = wanted if isinstance(wanted, list) else [wanted]
                rows = [row for row in rows if row[name] in wanted]
            result = {"records": rows}
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"success": True, "result": result})


def test_past_wind_forecasts_come_from_the_archive_of_their_year():
    portal = _Portal()
    days = [date(2026, 11, day) for day in (1, 2, 3)]
    found = gb_wind.fetch_past([*days, date(2024, 1, 1)], session=portal)
    assert {made: list(about) for made, about in found.items()} == {
        made: [made + timedelta(days=1)] for made in days}
    assert {ask.get("resource_id") for ask in portal.asked} == {None, "a26"}
    whole = gb_wind.fetch_past(days[:1], None, session=portal)
    assert len(whole[days[0]]) == 14


def test_wind_already_held_is_kept_when_the_portal_is_down(monkeypatch):
    days = [date(2026, 11, day) for day in (1, 2)]
    monkeypatch.setattr(gb_wind, "fetch_past", lambda made: {
        day: {day + timedelta(days=1): np.full(6, 0.25)} for day in made})
    assert set(gb_wind.known_next_day(days[:1])) == {days[0]}

    def down(made):
        raise gb_wind.WindError("portal down")
    monkeypatch.setattr(gb_wind, "fetch_past", down)
    assert set(gb_wind.known_next_day(days)) == {days[0]}
    with pytest.raises(gb_wind.WindError):
        gb_wind.known_next_day(days[1:])


def test_the_month_is_still_made_without_the_wind_forecast(monkeypatch):
    now = datetime(2026, 11, 1, 9, tzinfo=UTC)
    monkeypatch.setattr(gb_month, "published_day_ahead",
                        lambda *_: _published(FIRST - timedelta(days=1)))
    monkeypatch.setattr(gb_month, "demand_for", lambda first: _demand())
    monkeypatch.setattr(gb_month, "wind_for", lambda first: tuple(_wind(0.7).values()))
    month, _, note = gb_month.load(now)
    assert note == "" and month.days[0].uses_wind

    def down(first):
        raise gb_wind.WindError("portal down")
    monkeypatch.setattr(gb_month, "wind_for", down)
    month, _, note = gb_month.load(now)
    assert "wind" in note
    assert month.days[0].uses_demand and not month.days[0].uses_wind
