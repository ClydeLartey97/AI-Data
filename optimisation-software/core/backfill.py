"""
Fill gaps in the local market cache from the market APIs.

    python -m core.backfill --days 400
    python -m core.backfill --stats

Only settled days that are missing are fetched, so it is safe to re-run and
safe to interrupt: each day is committed as it lands. The server runs
``keep_filled`` in a background thread, so the cache catches up whenever the
app starts and stays current while it runs.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Callable

from adapters.gb import GBAdapter
from core import store

#: How often the running server checks for newly settled days.
REFRESH_SECONDS = 3 * 60 * 60

#: Days are fetched in blocks so the price endpoint's range call is used
#: instead of one request per day.
CHUNK_DAYS = 5


def _blocks(days: list[date], size: int) -> list[list[date]]:
    """Consecutive runs of days, at most ``size`` long."""
    out: list[list[date]] = []
    for day in days:
        if out and len(out[-1]) < size and out[-1][-1] + timedelta(days=1) == day:
            out[-1].append(day)
        else:
            out.append([day])
    return out


def backfill(days: int = 400, market: str = "GB", *,
             log: Callable[[str], None] = print) -> dict:
    """Fetch every missing settled day in the last ``days`` days."""
    adapter = GBAdapter()
    end = store.settled_cutoff()
    start = end - timedelta(days=days - 1)

    conn = store.connect()
    written = failed = 0
    try:
        todo = store.missing_days(market, start, end, conn)
        if not todo:
            return {"missing": 0, "written": 0, "failed": 0, **store.stats(market)}
        log(f"{market}: {len(todo)} missing days between {todo[0]} and {todo[-1]}. Fetching.")
        for block in _blocks(todo, CHUNK_DAYS):
            a, b = block[0], block[-1]
            try:
                points = adapter.get_data(datetime.combine(a, datetime.min.time()),
                                          datetime.combine(b, datetime.max.time()))
            except Exception as exc:
                failed += len(block)
                log(f"  {a} to {b} failed: {str(exc)[:80]}")
                continue
            by_day: dict[date, list[store.Row]] = {d: [] for d in block}
            for p in points:
                d = p.timestamp.astimezone(timezone.utc).date()
                if d in by_day:
                    by_day[d].append(store.Row(p.timestamp, p.carbon_intensity, p.price))
            for d, rows in by_day.items():
                if rows:
                    written += store.write_day(market, d, rows, conn)
                else:
                    failed += 1
    finally:
        conn.close()

    s = store.stats(market)
    log(f"{market}: cache now {s['days']} days, {s['rows']:,} rows, {s['from']} to {s['to']}"
        + (f", {failed} days still missing" if failed else ""))
    return {"missing": len(todo), "written": written, "failed": failed, **s}


def keep_filled(days: int = 400, market: str = "GB", *,
                interval: float = REFRESH_SECONDS,
                log: Callable[[str], None] = print) -> threading.Thread:
    """Run ``backfill`` now and then every ``interval`` seconds, in the background.

    A failed run (no network, API down) is logged and retried on the next
    cycle; it never stops the server.
    """
    def loop() -> None:
        while True:
            try:
                backfill(days, market, log=log)
            except Exception as exc:  # keep the thread alive
                log(f"{market}: backfill failed: {str(exc)[:120]}")
            time.sleep(interval)

    thread = threading.Thread(target=loop, name=f"backfill-{market}", daemon=True)
    thread.start()
    return thread


def main() -> None:
    ap = argparse.ArgumentParser(description="Fill gaps in the local grid cache.")
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--market", default="GB")
    ap.add_argument("--stats", action="store_true", help="show cache state and exit")
    args = ap.parse_args()

    if args.stats:
        s = store.stats(args.market)
        print(f"{args.market}: {s['days']} days, {s['rows']:,} rows, "
              f"{s['from']} to {s['to']}, {s['size_mb']} MB")
        return
    result = backfill(args.days, args.market,
                      log=lambda m: print(m, file=sys.stderr, flush=True))
    if not result["missing"]:
        print("Nothing missing.")


if __name__ == "__main__":
    main()
