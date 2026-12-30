"""Market and location context shared by the dashboard and planner.

The scheduler takes half-hour price and carbon points. This module handles
the market-specific details around them:

* GB price is national; carbon can be chosen by grid region.
* CAISO price is per pricing node; carbon is balancing-area.
* NYISO price is per zone (eleven); carbon is balancing-area.
* ERCOT price is per hub or load zone; carbon is balancing-area.

For GB the planner uses the day-ahead auction prices that have been
published, from now to the end of the last published day (19 to 43 hours),
with the carbon forecast for the same hours. If they cannot be fetched it
falls back to the most recent 48 hours as a replay and says why. The US
markets do the same with their own day-ahead prices. Their carbon (EIA-930)
only covers past hours, so planning ahead there ranks on price alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from adapters.base_adapter import GridDataPoint
from adapters.caiso import CAISOAdapter, LOCATIONS as CAISO_LOCATIONS
from adapters.ercot import ERCOTAdapter, LOCATIONS as ERCOT_LOCATIONS
from adapters.gb import GBAdapter
from adapters.gb_dayahead import ATTRIBUTION as GB_DAY_AHEAD_ATTRIBUTION
from adapters.gb_dayahead import DayAheadError, published_day_ahead
from adapters.gb_sources.carbon_intensity import (CarbonIntensityError,
                                                  fetch_forecast_48h)
from adapters.gb_regional import GBRegionalAdapter, REGIONS
from adapters.miso import MISOAdapter, LOCATIONS as MISO_LOCATIONS
from adapters.nyiso import NYISOAdapter, LOCATIONS as NYISO_LOCATIONS
from core import feed
from core.planner import PRICE_ONLY_NOTE, carbon_complete


@dataclass(frozen=True)
class LocationChoice:
    key: str
    name: str
    detail: str


@dataclass
class MarketContext:
    market_key: str
    market_name: str
    location_key: str
    location_name: str
    series: list[GridDataPoint]
    currency: str
    symbol: str
    price_label: str
    carbon_label: str
    provenance: str
    signal_mode: str
    locations: list[LocationChoice]
    allows_custom_node: bool = False


def market_locations(market: str) -> list[LocationChoice]:
    if market.upper() == "CAISO":
        return [
            LocationChoice(key, loc.name, f"{loc.kind} · {loc.node}")
            for key, loc in CAISO_LOCATIONS.items()
        ]
    if market.upper() == "NYISO":
        return [
            LocationChoice(key, loc.name, f"NYISO zone · {loc.area}")
            for key, loc in NYISO_LOCATIONS.items()
        ]
    if market.upper() == "MISO":
        return [
            LocationChoice(key, loc.name, f"MISO hub · {loc.area}")
            for key, loc in MISO_LOCATIONS.items()
        ]
    if market.upper() == "ERCOT":
        return [
            LocationChoice(key, loc.name, f"ERCOT {loc.kind} · {loc.area}")
            for key, loc in ERCOT_LOCATIONS.items()
        ]
    return [LocationChoice("national", "GB national", "National carbon and price")] + [
        LocationChoice(key, name, "Regional carbon · national price")
        for key, (_, name) in REGIONS.items()
    ]


def _aligned_hour(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def _aligned_half_hour(value: datetime) -> datetime:
    value = value.astimezone(timezone.utc)
    return value.replace(minute=value.minute // 30 * 30, second=0, microsecond=0)


def _join_gb_region(region_key: str, start: datetime,
                    end: datetime) -> list[GridDataPoint]:
    region_id, _ = REGIONS[region_key]
    prices = GBAdapter().get_data(start, end)
    regional = GBRegionalAdapter().forecast(region_id, start)
    carbon = {p.timestamp: p.carbon_forecast for p in regional}
    return [
        GridDataPoint(
            timestamp=p.timestamp,
            carbon_intensity=carbon.get(p.timestamp),
            price=p.price,
        )
        for p in prices
        if start <= p.timestamp < end
    ]


#: Shortest forward window worth planning on. Below this the replay is used.
MIN_FORWARD_HOURS = 6.0


def gb_forward_series(location_key: str, start: datetime
                      ) -> list[GridDataPoint]:
    """Half-hours from `start` that have a published day-ahead price.

    Stops at the first hour with no price, so the series has no gaps.
    Carbon is the national or regional forecast; a half-hour the forecast
    does not cover has no carbon figure, and if the forecast cannot be fetched
    none do, so plans go by price alone."""
    prices = published_day_ahead(start.date(), (start + timedelta(days=2)).date())
    try:
        if location_key == "national":
            carbon = fetch_forecast_48h(start)
        else:
            region_id, _ = REGIONS[location_key]
            carbon = {point.timestamp: point.carbon_forecast
                      for point in GBRegionalAdapter(
                          timeout_seconds=8, max_attempts=2).forecast(region_id, start)}
    except (CarbonIntensityError, OSError, ValueError):
        carbon = {}
    series: list[GridDataPoint] = []
    moment = start
    while True:
        price = prices.get(moment.replace(minute=0))
        if price is None:
            break
        series.append(GridDataPoint(timestamp=moment,
                                    carbon_intensity=carbon.get(moment),
                                    price=price))
        moment += timedelta(minutes=30)
    return series


@dataclass(frozen=True)
class _USMarket:
    adapter: type
    default_location: str
    market_name: str
    #: EIA-930 balancing-area name used in labels.
    area: str
    location_name: Any
    price_label: Any
    price_source: str
    allows_custom_node: bool = False


_US_MARKETS: dict[str, _USMarket] = {
    "CAISO": _USMarket(
        CAISOAdapter, "sp15", "California ISO", "CAISO",
        lambda loc: loc.name,
        lambda loc: f"Day-ahead LMP · {loc.node}",
        "CAISO OASIS day-ahead LMP", allows_custom_node=True),
    "NYISO": _USMarket(
        NYISOAdapter, "nyc", "New York ISO", "NYISO",
        lambda loc: f"{loc.name} zone",
        lambda loc: f"Day-ahead zonal LBMP · {loc.zone}",
        "NYISO MIS day-ahead zonal LBMP"),
    "MISO": _USMarket(
        MISOAdapter, "indiana", "Midcontinent ISO", "MISO",
        lambda loc: loc.name,
        lambda loc: f"Day-ahead ex-post LMP · {loc.node}",
        "MISO market-report DA ex-post hub LMP"),
    "ERCOT": _USMarket(
        ERCOTAdapter, "houston", "ERCOT", "ERCOT",
        lambda loc: loc.name,
        lambda loc: f"Day-ahead settlement point price · {loc.settlement_point}",
        "ERCOT MIS DAM Settlement Point Prices, keyless"),
}


def forward_series(prices: dict[datetime, float], start: datetime
                   ) -> list[GridDataPoint]:
    """Half-hours from `start` with a published hourly price, stopping at
    the first hour without one. There is no carbon forecast, so carbon is
    left empty."""
    series: list[GridDataPoint] = []
    moment = start
    while (price := prices.get(moment.replace(minute=0))) is not None:
        series.append(GridDataPoint(timestamp=moment, carbon_intensity=None,
                                    price=price))
        moment += timedelta(minutes=30)
    return series


def _load_us(key: str, location: str, *, days: int, planner: bool,
             current: datetime, begins: datetime) -> MarketContext:
    """A US market. Planner mode uses the day-ahead prices published from
    now on and falls back to the replay, saying why. Carbon comes from
    EIA-930, which only covers the past, so planning ahead is on price."""
    spec = _US_MARKETS[key]
    location_key = location or spec.default_location
    adapter = spec.adapter(location_key)
    loc = adapter.location

    def context(series, price_source, carbon_label, carbon_source, mode):
        return MarketContext(
            market_key=key,
            market_name=spec.market_name,
            location_key=location_key,
            location_name=spec.location_name(loc),
            series=series,
            currency="USD",
            symbol="$",
            price_label=spec.price_label(loc),
            carbon_label=carbon_label,
            provenance=f"Price: {price_source}. Carbon: {carbon_source}.",
            signal_mode=mode,
            locations=market_locations(key),
            allows_custom_node=spec.allows_custom_node,
        )

    fallback_reason = ""
    if planner:
        try:
            forward = forward_series(
                adapter.day_ahead_prices(current, current + timedelta(hours=48)),
                begins)
        except (requests.RequestException, OSError, ValueError) as error:
            forward = []
            fallback_reason = f"day-ahead prices unavailable ({error})"
        hours = len(forward) / 2
        if forward and hours >= MIN_FORWARD_HOURS:
            last = forward[-1].timestamp + timedelta(minutes=30)
            return context(
                forward, spec.price_source,
                f"{spec.area} balancing-area carbon · no forecast available",
                "EIA-930 covers past hours only, so there is no carbon "
                "forecast for planning ahead",
                f"Day-ahead prices, published up to {last:%d %b %H:%M} UTC")
        if not fallback_reason:
            fallback_reason = (f"only {hours:g} h of day-ahead prices published"
                               if forward else "no day-ahead prices published")

    end = current - timedelta(days=2)
    start = end - timedelta(days=2 if planner else min(days, 7))
    try:
        series = adapter.get_data(start, end)
    except requests.RequestException as error:
        if not fallback_reason:
            raise
        raise RuntimeError(
            f"{spec.market_name}: {fallback_reason}, and the replay failed "
            f"too ({error})") from error
    methods = {getattr(point, "carbon_method", "") for point in series}
    uses_direct_rate = any("consumption CO2 rate" in method for method in methods)
    carbon_description = (
        "EIA-930 published consumption rate"
        if uses_direct_rate
        else "EIA-930 fuel-mix estimate; imports and unclassified other excluded"
    )
    mode = "Replay of the most recent complete data"
    if fallback_reason:
        mode += f": {fallback_reason}"
    return context(
        series, spec.price_source,
        f"{spec.area} balancing-area carbon · {carbon_description}",
        carbon_description, mode)


def load_market(market: str = "GB", location: str = "national", *,
                days: int = 400, planner: bool = False,
                now: datetime | None = None) -> MarketContext:
    """Load one market/location view. A planning view without complete
    carbon says that plans rank on price alone."""
    context = _load_market(market, location, days=days, planner=planner, now=now)
    if planner and context.series and not carbon_complete(context.series):
        context.signal_mode = f"{context.signal_mode}. {PRICE_ONLY_NOTE}"
    return context


def _load_market(market: str, location: str, *, days: int, planner: bool,
                 now: datetime | None) -> MarketContext:
    """Load one market/location view.

    Planner mode uses a recent complete replay. Dashboard mode uses the long
    cached GB history, but only seven days for CAISO because OASIS queries
    are limited.
    """
    now = now or datetime.now(timezone.utc)
    current = _aligned_hour(now)
    #: A plan starts in the current half-hour, not at the top of the hour.
    begins = _aligned_half_hour(now)
    key = market.upper()

    if key in _US_MARKETS:
        return _load_us(key, location, days=days, planner=planner,
                        current=current, begins=begins)

    if key != "GB":
        raise ValueError(f"unsupported market {market!r}")

    location_key = location if location in REGIONS else "national"
    fallback_reason = ""
    if planner:
        try:
            forward = gb_forward_series(location_key, begins)
        except (DayAheadError, CarbonIntensityError, OSError, ValueError) as error:
            forward, fallback_reason = [], f"day-ahead prices unavailable ({error})"
        hours = len(forward) / 2
        if forward and hours >= MIN_FORWARD_HOURS:
            last = forward[-1].timestamp + timedelta(minutes=30)
            location_name = ("GB national" if location_key == "national"
                             else REGIONS[location_key][1])
            return MarketContext(
                market_key="GB",
                market_name="Great Britain",
                location_key=location_key,
                location_name=location_name,
                series=forward,
                currency="GBP",
                symbol="£",
                price_label="N2EX day-ahead auction price",
                carbon_label=("National carbon forecast" if location_key == "national"
                              else f"{location_name} regional carbon forecast"),
                provenance=("Price: N2EX GB day-ahead auction, hourly, from the "
                            "NESO data portal. Carbon: National Grid ESO Carbon "
                            f"Intensity API forecast. {GB_DAY_AHEAD_ATTRIBUTION}"),
                signal_mode=(f"Day-ahead prices, published up to "
                             f"{last:%d %b %H:%M} UTC"),
                locations=market_locations("GB"),
            )
        if not fallback_reason:
            fallback_reason = (f"only {hours:g} h of day-ahead prices published"
                               if forward else "no day-ahead prices published")
    if planner or location_key != "national":
        end = current - timedelta(hours=1)
        start = end - timedelta(days=2)
        if location_key == "national":
            series = GBAdapter().get_data(start, end)
            location_name = "GB national"
            carbon_label = "National carbon forecast"
        else:
            series = _join_gb_region(location_key, start, end)
            location_name = REGIONS[location_key][1]
            carbon_label = f"{location_name} regional carbon forecast"
        mode = "Replay of the most recent complete data"
        if fallback_reason:
            mode += f": {fallback_reason}"
    else:
        end = current
        series = feed.load(end - timedelta(days=days), end)
        location_name = "GB national"
        carbon_label = "National carbon forecast"
        mode = "Live and cached market data"

    return MarketContext(
        market_key="GB",
        market_name="Great Britain",
        location_key=location_key,
        location_name=location_name,
        series=series,
        currency="GBP",
        symbol="£",
        price_label="National day-ahead Market Index price",
        carbon_label=carbon_label,
        provenance=("Carbon: National Grid ESO Carbon Intensity API. Price: Elexon "
                    "Insights Market Index Data, APXMIDP only."),
        signal_mode=mode,
        locations=market_locations("GB"),
    )


def summarise_market(context: MarketContext, window_hours: float = 4.0
                     ) -> dict[str, Any]:
    """Grid summary for workload energy estimates.

    The lowest-price and lowest-carbon windows are found separately and are
    not shown as a single interval.
    """
    series = context.series
    width = max(1, round(window_hours * 2))

    def latest(attribute: str) -> float | None:
        return next(
            (getattr(point, attribute) for point in reversed(series)
             if getattr(point, attribute) is not None),
            None,
        )

    def best(attribute: str) -> float | None:
        values: list[float] = []
        for start in range(len(series) - width + 1):
            rows = series[start:start + width]
            if not all(
                b.timestamp - a.timestamp == timedelta(minutes=30)
                for a, b in zip(rows, rows[1:])
            ):
                continue
            window = [getattr(point, attribute) for point in rows]
            if any(value is None for value in window):
                continue
            values.append(sum(window) / width)
        return min(values) if values else None

    price_now = latest("price")
    carbon_now = latest("carbon_intensity")
    price_best = best("price")
    carbon_best = best("carbon_intensity")
    return {
        # Carbon can be missing (no forecast); prices alone still give a cost.
        "ok": price_now is not None and price_best is not None,
        "price_now": price_now,
        "price_cheap": price_best,
        "carbon_now": carbon_now,
        "carbon_clean": carbon_best,
        "from": series[0].timestamp.strftime("%d %b %Y") if series else "",
        "to": series[-1].timestamp.strftime("%d %b %Y") if series else "",
        "market_key": context.market_key,
        "market_name": context.market_name,
        "location_key": context.location_key,
        "location_name": context.location_name,
        "symbol": context.symbol,
        "price_label": context.price_label,
        "carbon_label": context.carbon_label,
        "signal_mode": context.signal_mode,
        "allows_custom_node": context.allows_custom_node,
        "locations": [choice.__dict__ for choice in context.locations],
    }
