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
