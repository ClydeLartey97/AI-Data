"""
Fill gaps in the local market cache from the market APIs.

    python -m core.backfill --days 400
    python -m core.backfill --stats
    python -m core.backfill --repair
    python -m core.backfill --prices-since 2017-01-01

`--repair` asks again for the prices of stored days that lack some. The last one loads years of GB prices, without carbon, for replaying past days.
It is kept apart from the cache the pages read, so they stay quick.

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
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Callable

from adapters.gb import PREFERRED_PRICE_PROVIDER, GBAdapter
from adapters.gb_sources.elexon.prices import fetch_market_index_range
from core import store

#: How often the running server checks for newly settled days.
REFRESH_SECONDS = 3 * 60 * 60

#: Days are fetched in blocks so the price endpoint's range call is used
#: instead of one request per day.
CHUNK_DAYS = 5
REVISED_DAYS = 14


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


def _traded(frame, provider: str) -> dict[datetime, float]:
    """Price by start time. Half-hours with no trades are reported as a price
    and volume of 0, so they are left out. Prices of 0 or less that did trade
    are real and are kept."""
    if frame.empty:
        return {}
    rows = frame[(frame["data_provider"] == provider) & (frame["volume"] > 0)]
    return {row.start_time.to_pydatetime(): float(row.price)
            for row in rows.itertuples(index=False)}


def _fetch_prices(block: list[date], log: Callable[[str], None]
                  ) -> tuple[list[date], dict[datetime, float] | None]:
    """Prices for a run of days, or None if they could not be fetched. A
    settlement day starts at midnight UK time, so in summer the last hour of a
    UTC day belongs to the next one and that is fetched too."""
    try:
        return block, _traded(fetch_market_index_range(
            block[0], block[-1] + timedelta(days=1)), PREFERRED_PRICE_PROVIDER)
    except Exception as exc:
        log(f"  {block[0]} to {block[-1]} failed: {str(exc)[:80]}")
        return block, None


def backfill_prices(since: date, *, log: Callable[[str], None] = print) -> dict:
    """Fetch every settled day of GB prices since a date that is not stored."""
    market, conn = store.PRICE_HISTORY, store.connect()
    failed = 0
    try:
        todo = store.missing_days(market, since, store.settled_cutoff(), conn)
        blocks = _blocks(todo, CHUNK_DAYS - 1)
        log(f"{market}: {len(todo)} days to fetch")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for number, (block, prices) in enumerate(
                    pool.map(lambda b: _fetch_prices(b, log), blocks), 1):
                for day in block:
                    rows = [store.Row(stamp, None, price)
                            for stamp, price in (prices or {}).items()
                            if stamp.astimezone(timezone.utc).date() == day]
                    if rows:
                        store.write_day(market, day, rows, conn)
                    else:
                        failed += 1
                if number % 100 == 0:
                    log(f"  up to {block[-1]}")
    finally:
        conn.close()
    found = store.stats(market)
    log(f"{market}: {found['days']} days, {found['from']} to {found['to']}, "
        f"{failed} with no prices")
    return found


def repair_prices(market: str = "GB", *, log: Callable[[str], None] = print) -> dict:
    """Ask again for the prices of stored days with a half-hour missing, and of
    the last ``REVISED_DAYS`` stored days, which the source may have revised
    since. Carbon is left alone. A period
    with no trades still has no price afterwards."""
    if market != "GB":
        raise ValueError("only GB prices can be repaired")
    conn = store.connect()
    filled = revised = failed = 0
    try:
        days = store.days_to_reprice(market, REVISED_DAYS, conn)
        blocks = _blocks(days, CHUNK_DAYS - 1)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for block, prices in pool.map(lambda b: _fetch_prices(b, log), blocks):
                if prices is None:
                    failed += len(block)
                    continue
                for day in block:
                    a, b = store.set_prices(market, day, prices, conn)
                    filled, revised = filled + a, revised + b
    finally:
        conn.close()
    log(f"{market}: {len(days)} days checked, {filled} prices added, "
        f"{revised} corrected" + (f", {failed} days failed" if failed else ""))
    return {"days": len(days), "filled": filled, "revised": revised, "failed": failed}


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
    ap.add_argument("--prices-since", type=date.fromisoformat, metavar="YYYY-MM-DD",
                    help="load GB prices alone, for replays")
    ap.add_argument("--repair", action="store_true",
                    help="ask again for prices missing from stored days")
    args = ap.parse_args()

    if args.repair:
        repair_prices(args.market)
        return
    if args.prices_since:
        backfill_prices(args.prices_since)
        return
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
