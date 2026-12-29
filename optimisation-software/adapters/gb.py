"""
GB market adapter.

Price comes from one provider, ``APXMIDP``. The other Market Index provider,
``N2EXMIDP``, reports almost all zeros (100% in Aug/Jun/Feb 2026, 99.6% in
Nov 2025), so averaging the two halves most prices and distorts the curve.
A period with no trades is reported as a price and volume of 0, so it has no
price here. Prices of 0 or below that did trade are real, and are kept: GB
prices go negative when there is more wind and sun than demand.

Carbon is the forecast, not settled actual, and price is day-ahead Market
Index, not settlement system price, because a scheduler deciding now only has
forward-looking data. Settled values are only for scoring a schedule
afterwards.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from adapters.base_adapter import GridDataPoint, MarketAdapter
from adapters.gb_sources.carbon_intensity import fetch_intensity_for_date
from adapters.gb_sources.elexon.prices import fetch_market_index_range

# Elexon's MID endpoint caps its window at 7 days and widens it a day either
# side, so callers must keep each request to <=5 days.
_MID_CHUNK_DAYS = 5

#: Market Index data provider to trust. See the module docstring for why this
#: is a single preferred provider rather than a mean across all of them.
PREFERRED_PRICE_PROVIDER = "APXMIDP"


@dataclass
class GBPoint(GridDataPoint):
    """A GB half-hour with extra provenance.

    ``settled_carbon`` is the actual outturn where available. It is only for
    scoring a schedule afterwards, never for making one.
    """

    settlement_period: int = 0
    price_provider: str | None = None
    settled_carbon: float | None = None
    extras: dict = field(default_factory=dict)


#: Requests run side by side, because each one spends almost all its time
#: waiting on the API: three days of carbon and a price window took about
#: 1.5 s one after another and about 0.4 s together. Kept small to stay
#: polite to the public APIs.
_FETCH_WORKERS = 6


def _days(start_date: date, end_date: date) -> list[date]:
    return [start_date + timedelta(days=i)
            for i in range((end_date - start_date).days + 1)]


def _price_chunks(start_date: date, end_date: date) -> list[tuple[date, date]]:
    chunks, day = [], start_date
    while day <= end_date:
        chunk_end = min(day + timedelta(days=_MID_CHUNK_DAYS - 1), end_date)
        chunks.append((day, chunk_end))
        day = chunk_end + timedelta(days=1)
    return chunks


def _fetch_carbon_range(start_date: date, end_date: date) -> pd.DataFrame:
    days = _days(start_date, end_date)
    if not days:
        return pd.DataFrame()
    with ThreadPoolExecutor(max_workers=min(_FETCH_WORKERS, len(days))) as pool:
        frames = list(pool.map(fetch_intensity_for_date, days))
    return pd.concat(frames, ignore_index=True)


def _fetch_price_range(start_date: date, end_date: date) -> pd.DataFrame:
    chunks = _price_chunks(start_date, end_date)
    if not chunks:
        return pd.DataFrame()
    with ThreadPoolExecutor(max_workers=min(_FETCH_WORKERS, len(chunks))) as pool:
        frames = list(pool.map(lambda chunk: fetch_market_index_range(*chunk), chunks))
    return pd.concat(frames, ignore_index=True)


def _clean_price(price: pd.DataFrame, provider: str) -> pd.DataFrame:
    """Reduce provider-level MID rows to one price per settlement period,
    using ``provider`` and dropping periods with no trades. Never averages
    providers."""
    columns = ["settlement_date", "settlement_period", "price", "price_provider"]
    if price.empty:
        return pd.DataFrame(columns=columns)

    usable = price[price["price"].notna() & (price["volume"] > 0)]
    preferred = usable[usable["data_provider"] == provider]
    chosen = preferred if not preferred.empty else usable
    if chosen.empty:
        return pd.DataFrame(columns=columns)

    # One row per period. If the preferred provider somehow double-reports,
    # take the first rather than blending.
    chosen = chosen.sort_values(["settlement_date", "settlement_period", "data_provider"])
    chosen = chosen.groupby(["settlement_date", "settlement_period"], as_index=False).first()
    return chosen.rename(columns={"data_provider": "price_provider"})[columns]


class GBAdapter(MarketAdapter):
    """GB electricity market: Carbon Intensity API + Elexon Insights MID."""

    def __init__(self, price_provider: str = PREFERRED_PRICE_PROVIDER) -> None:
        self.price_provider = price_provider

    @property
    def market_name(self) -> str:
        return "GB"

    @property
    def currency(self) -> str:
        return "GBP"

    def get_data(self, start: datetime, end: datetime) -> list[GBPoint]:
        start_ts, end_ts = _utc(start), _utc(end)

        # Carbon and price come from different APIs, so fetch both at once.
        with ThreadPoolExecutor(max_workers=2) as pool:
            carbon_job = pool.submit(_fetch_carbon_range, start_ts.date(), end_ts.date())
            price_job = pool.submit(_fetch_price_range, start_ts.date(), end_ts.date())
            carbon = carbon_job.result()
            if carbon.empty:
                return []
            price = _clean_price(price_job.result(), self.price_provider)

        merged = carbon.merge(price, on=["settlement_date", "settlement_period"], how="left")
        merged = merged[(merged["start_time"] >= start_ts) & (merged["start_time"] <= end_ts)]
        merged = merged.sort_values("start_time")

        return [
            GBPoint(
                timestamp=row.start_time.to_pydatetime(),
                carbon_intensity=_number(row.forecast_gco2_kwh),
                price=_number(row.price),
                settlement_period=int(row.settlement_period),
                price_provider=row.price_provider if pd.notna(row.price_provider) else None,
                settled_carbon=_number(getattr(row, "actual_gco2_kwh", None)),
            )
            for row in merged.itertuples(index=False)
        ]


def _utc(value: datetime) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _number(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)
