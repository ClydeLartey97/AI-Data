"""The cache fills its own gaps. Nothing called the backfill before, so the
GB history silently stopped in August and the charts showed a 117-day hole."""
from datetime import date, datetime, timedelta, timezone

from adapters.base_adapter import GridDataPoint
from core import backfill, store


def test_blocks_group_consecutive_days_only():
    d = date(2026, 1, 1)
    days = [d, d + timedelta(1), d + timedelta(2), d + timedelta(5)]
    assert backfill._blocks(days, 2) == [[d, d + timedelta(1)], [d + timedelta(2)], [d + timedelta(5)]]


def test_backfill_fetches_only_missing_days(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "grid.sqlite")
    cutoff = store.settled_cutoff()
    have = cutoff - timedelta(days=1)
    store.write_day("GB", have, [store.Row(datetime.combine(have, datetime.min.time(), timezone.utc), 100.0, 50.0)])
    calls = []

    class FakeAdapter:
        def get_data(self, start, end):
            calls.append((start.date(), end.date()))
            out, day = [], start.date()
            while day <= end.date():
                ts = datetime.combine(day, datetime.min.time(), timezone.utc)
                out.append(GridDataPoint(timestamp=ts, carbon_intensity=200.0, price=80.0))
                day += timedelta(days=1)
            return out

    monkeypatch.setattr(backfill, "GBAdapter", FakeAdapter)
    result = backfill.backfill(4, log=lambda m: None)
    assert result["missing"] == 3 and result["failed"] == 0
    fetched = {d for a, b in calls for d in (a, b)}
    assert have not in fetched
    assert backfill.backfill(4, log=lambda m: None)["missing"] == 0


def test_price_history_keeps_real_negative_prices_and_drops_empty_periods(tmp_path, monkeypatch):
    """0 with no trades means missing. Below 0 with trades is a real price."""
    import pandas as pd

    monkeypatch.setattr(store, "DB_PATH", tmp_path / "grid.sqlite")
    day = store.settled_cutoff() - timedelta(days=2)
    start = datetime.combine(day, datetime.min.time(), timezone.utc)

    def prices(first, last):
        rows = []
        for number in range((last - first).days * 48):
            stamp = start + timedelta(days=(first - day).days, minutes=30 * number)
            price, volume = {0: (-12.5, 100.0), 1: (0.0, 0.0)}.get(number % 48, (60.0, 5.0))
            rows += [("APXMIDP", stamp, price, volume), ("N2EXMIDP", stamp, 0.0, 0.0)]
        return pd.DataFrame(rows, columns=["data_provider", "start_time", "price", "volume"])

    monkeypatch.setattr(backfill, "fetch_market_index_range", prices)
    found = backfill.backfill_prices(day, log=lambda message: None)
    assert found["days"] == 3
    kept = store.read(store.PRICE_HISTORY, start, start + timedelta(hours=23, minutes=30))
    assert len(kept) == 47 and kept[0].price == -12.5
    assert store.extent("GB") is None  # the pages do not see it
