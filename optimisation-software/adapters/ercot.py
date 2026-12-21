"""ERCOT day-ahead settlement point prices and balancing-area carbon.

ERCOT runs the Texas grid, where a lot of new data centre capacity is being
built, and it is its own interconnection with little import capacity.

No API key is needed. The newer `api.ercot.com` needs a subscription key, but
the older Market Information System does not: the report listing at
`GetReports.do?reportTypeId=12331` ("DAM Settlement Point Prices") and the
`mirDownload` servlet are anonymous and carry the same day-ahead prices.

Times are Central Prevailing Time (with daylight saving), unlike MISO's fixed
offset. `HourEnding` runs 01:00 to 24:00, so HE 01:00 starts at midnight. On
the autumn change the hour repeats and `DSTFlag` tells them apart; `Y` is the
first pass, as ERCOT defines it. If two rows still land on the same UTC hour
the parser keeps the first and drops the second.

The daily listing holds about the last month. Annual archives
(`reportTypeId=13060`) go back over ten years but are XLSX, which would need
`openpyxl`. `historical_archives()` finds them for a future backfill; the live
path does not use them.

Price is per settlement point. Carbon is EIA-930 for the ERCO balancing area,
as in the CAISO, NYISO and MISO adapters.
"""
from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from adapters.base_adapter import GridDataPoint, MarketAdapter
from adapters.caiso import (EIA_930_REGION_URL, EIA_930_URL, _parse_eia_mix,
                            _parse_eia_rate)

#: ERCOT's Market Information System. Anonymous, no subscription key.
REPORT_LIST_URL = "https://www.ercot.com/misapp/GetReports.do?reportTypeId={report}"
DOWNLOAD_URL = ("https://www.ercot.com/misdownload/servlets/mirDownload"
                "?mimic_duns=000000000&doclookupId={doc}")
#: DAM Settlement Point Prices - one CSV per operating day, posted the day
#: before delivery once the day-ahead market clears.
DAM_SPP_REPORT = 12331

#: Central Prevailing Time. ERCOT observes daylight saving, so this is a real
#: zone rather than the fixed offset MISO's files use.
CPT = ZoneInfo("America/Chicago")

USER_AGENT = "optimisation-software/0.13"

#: Rows in the listing look like:
#:   <td class='labelOptional_ind'>cdr.00012331.....DAMSPNP4190_csv.zip</td>
#:   ... <a href='...doclookupId=1266957722'>zip</a>
#: The filename carries the posting date; the id is how it is fetched.
_LISTING_ROW = re.compile(
    r"labelOptional_ind'>(?P<name>[^<]+)</td>.*?doclookupId=(?P<doc>\d+)",
    re.DOTALL)
#: An ERCOT filename has several digit runs and the report ID comes first:
#: `cdr.00012331.0000000000000000.20260826.124146390...`. Taking the first
#: eight digits would read the report ID as a date, so each run is tried.
_DIGIT_RUN = re.compile(r"\.(\d{8})\.")


@dataclass(frozen=True)
class ERCOTLocation:
    key: str
    name: str
    #: The settlement point exactly as ERCOT writes it in the price file.
    settlement_point: str
    kind: str
    area: str


LOCATIONS: dict[str, ERCOTLocation] = {
    loc.key: loc for loc in (
        # Trading hubs. HB_HOUSTON is the one to reach for when siting near
        # the Gulf Coast industrial corridor.
        ERCOTLocation("houston", "Houston Hub", "HB_HOUSTON", "hub", "Houston"),
        ERCOTLocation("north", "North Hub", "HB_NORTH", "hub", "North"),
        ERCOTLocation("south", "South Hub", "HB_SOUTH", "hub", "South"),
        ERCOTLocation("west", "West Hub", "HB_WEST", "hub", "West"),
        ERCOTLocation("panhandle", "Panhandle Hub", "HB_PAN", "hub", "Panhandle"),
        ERCOTLocation("hubavg", "Hub Average", "HB_HUBAVG", "hub", "ERCOT-wide"),
        ERCOTLocation("busavg", "Bus Average", "HB_BUSAVG", "hub", "ERCOT-wide"),
        # Load zones. A load-serving entity settles here rather than at a hub.
        ERCOTLocation("lz-houston", "Houston Load Zone", "LZ_HOUSTON",
                      "load zone", "Houston"),
        ERCOTLocation("lz-north", "North Load Zone", "LZ_NORTH",
                      "load zone", "North"),
        ERCOTLocation("lz-south", "South Load Zone", "LZ_SOUTH",
                      "load zone", "South"),
        ERCOTLocation("lz-west", "West Load Zone", "LZ_WEST",
                      "load zone", "West"),
        ERCOTLocation("lz-aen", "AEN Load Zone", "LZ_AEN",
                      "load zone", "Austin Energy"),
        ERCOTLocation("lz-cps", "CPS Load Zone", "LZ_CPS",
                      "load zone", "CPS Energy"),
        ERCOTLocation("lz-lcra", "LCRA Load Zone", "LZ_LCRA",
                      "load zone", "Lower Colorado River Authority"),
        ERCOTLocation("lz-raybn", "Rayburn Load Zone", "LZ_RAYBN",
                      "load zone", "Rayburn Country"),
    )
}


@dataclass
class ERCOTPoint(GridDataPoint):
    settlement_point: str = ""
    price_component: str = "DAM Settlement Point Price"
    carbon_method: str = "EIA-930 fuel-mix estimate; ERCO BA"


def location(key: str) -> ERCOTLocation:
    normal = key.strip().lower()
    if normal not in LOCATIONS:
        raise ValueError(f"unknown ERCOT settlement point {key!r}")
    return LOCATIONS[normal]


def _parse_listing(payload: str, suffix: str = "_csv.zip"
                   ) -> list[tuple[date, str]]:
    """Pull (posting date, document id) pairs out of a MIS report listing.
    Only the CSV archive is used; the XML has the same data and is larger."""
    found: list[tuple[date, str]] = []
    for match in _LISTING_ROW.finditer(payload):
        name = match.group("name").strip()
        if not name.endswith(suffix):
            continue
        posted = _posting_date(name)
        if posted is None:
            continue
        found.append((posted, match.group("doc")))
    return found


def _posting_date(name: str) -> date | None:
    """The first eight-digit run in a filename that is actually a date."""
    for candidate in _DIGIT_RUN.findall(name):
        try:
            return datetime.strptime(candidate, "%Y%m%d").date()
        except ValueError:
            continue
    return None


def _hour_start(delivery: date, hour_ending: str, dst_flag: str
                ) -> datetime | None:
    """Convert an ERCOT delivery date and hour-ending to a UTC interval start.
    HE 01:00 starts at midnight and HE 24:00 at 23:00."""
    try:
        ending = int(hour_ending.strip().split(":")[0])
    except (AttributeError, ValueError):
        return None
    if not 1 <= ending <= 25:
        return None
    # DSTFlag 'Y' is daylight time still in effect: the first pass through a
    # repeated local hour. `fold=1` selects the second pass.
    fold = 0 if dst_flag.strip().upper() == "Y" else 1
    naive = datetime.combine(delivery, datetime.min.time())
    local = (naive + timedelta(hours=ending - 1)).replace(tzinfo=CPT, fold=fold)
    return local.astimezone(timezone.utc)


def _parse_price_csv(payload: str, selected: ERCOTLocation
                     ) -> dict[datetime, float]:
    """Parse one DAM Settlement Point Prices file into UTC hour starts.

    The delivery date is read from the file, not inferred from the posting
    time, because a delayed posting can land after midnight.
    """
    output: dict[datetime, float] = {}
    for row in csv.DictReader(io.StringIO(payload)):
        if (row.get("SettlementPoint") or "").strip() != selected.settlement_point:
            continue
        try:
            delivery = datetime.strptime(
                (row.get("DeliveryDate") or "").strip(), "%m/%d/%Y").date()
        except ValueError:
            continue
        stamp = _hour_start(delivery, row.get("HourEnding") or "",
                            row.get("DSTFlag") or "")
        if stamp is None:
            continue
        try:
            price = float((row.get("SettlementPointPrice") or "").strip())
        except (TypeError, ValueError):
            continue
        if not math.isfinite(price):
            continue
        # The DST flag did not separate a repeated hour. Keep the first row.
        if stamp in output:
            continue
        output[stamp] = price
    return output


def _csv_from_zip(content: bytes) -> str:
    """ERCOT wraps every report in a zip holding exactly one file."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = [name for name in archive.namelist()
                 if name.lower().endswith(".csv")]
        if not names:
            raise ValueError("ERCOT archive contained no CSV")
        return archive.read(names[0]).decode("utf-8-sig", errors="replace")


def _delivery_dates(start: datetime, end: datetime) -> list[date]:
    first = start.astimezone(CPT).date()
    last = (end - timedelta(microseconds=1)).astimezone(CPT).date()
    return [first + timedelta(days=offset)
            for offset in range((last - first).days + 1)]


class ERCOTAdapter(MarketAdapter):
    """Keyless ERCOT day-ahead settlement point prices plus EIA-930 carbon."""

    def __init__(self, location_key: str = "houston", *, session=None,
                 timeout: float = 60.0) -> None:
        self.location = location(location_key)
        self._session = session or requests.Session()
        self.timeout = timeout

    @property
    def market_name(self) -> str:
        return "ERCOT"

    def _get(self, url: str, **kwargs) -> requests.Response:
        # EIA refuses this app's User-Agent (403), so its requests use the
        # library's default header.
        headers = (None if url in (EIA_930_URL, EIA_930_REGION_URL)
                   else {"User-Agent": USER_AGENT})
        response = self._session.get(
            url, timeout=self.timeout, headers=headers, **kwargs)
        response.raise_for_status()
        return response

    def available_reports(self) -> list[tuple[date, str]]:
        """Posting dates and ids for the day-ahead files currently listed."""
        listing = self._get(REPORT_LIST_URL.format(report=DAM_SPP_REPORT))
        return _parse_listing(listing.text)

    def day_ahead_prices(self, start: datetime, end: datetime
                         ) -> dict[datetime, float]:
        """Published day-ahead prices by UTC hour start, without carbon.
        `start` and `end` must be timezone-aware. Used for planning ahead,
        where there is no carbon forecast to fetch."""
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("start and end must be timezone-aware")
        return self._prices(start.astimezone(timezone.utc),
                            end.astimezone(timezone.utc))

    def _prices(self, start: datetime, end: datetime) -> dict[datetime, float]:
        wanted = set(_delivery_dates(start, end))
        # Day-ahead results are posted the afternoon before delivery. Fetch a
        # day either side of that expectation so a late posting still lands.
        posting_days = {day - timedelta(days=1) for day in wanted}
        posting_days |= wanted
        prices: dict[datetime, float] = {}
        for posted, doc in self.available_reports():
            if posted not in posting_days:
                continue
            response = self._get(DOWNLOAD_URL.format(doc=doc))
            try:
                payload = _csv_from_zip(response.content)
            except (zipfile.BadZipFile, ValueError):
                continue
            for stamp, price in _parse_price_csv(payload, self.location).items():
                prices.setdefault(stamp, price)
        return prices

    def _carbon(self, start: datetime, end: datetime
                ) -> dict[datetime, tuple[float, str]]:
        common = {
            "respondent[]": "ERCO",
            "frequency": "hourly",
            "start": start.strftime("%m%d%Y %H:%M:%S"),
            "end": end.strftime("%m%d%Y %H:%M:%S"),
            "timezone": "UTC",
        }
        rate_response = self._get(
            EIA_930_REGION_URL, params={**common, "type[]": "CO2.CER"})
        mix_response = self._get(
            EIA_930_URL, params={**common, "type[]": "NG"})
        direct = _parse_eia_rate(rate_response.json())
        estimated = _parse_eia_mix(mix_response.json())
        return {
            stamp: (
                direct[stamp],
                "EIA-930 consumption CO2 rate; ERCO BA; includes modelled interchange",
            ) if stamp in direct else (
                estimated[stamp],
                "EIA-930 fuel-mix estimate; ERCO BA; imports/other excluded",
            )
            for stamp in set(direct) | set(estimated)
        }

    def get_data(self, start: datetime, end: datetime) -> list[ERCOTPoint]:
        start = (start.replace(tzinfo=timezone.utc) if start.tzinfo is None
                 else start.astimezone(timezone.utc))
        end = (end.replace(tzinfo=timezone.utc) if end.tzinfo is None
               else end.astimezone(timezone.utc))
        if end <= start:
            raise ValueError("end must be after start")
        if end - start > timedelta(days=31):
            raise ValueError(
                "ERCOT live queries are limited to 31 days; the MIS listing "
                "holds about a month. Use historical_archives() for more.")

        with ThreadPoolExecutor(max_workers=2) as pool:
            price_future = pool.submit(self._prices, start, end)
            carbon_future = pool.submit(self._carbon, start, end)
            prices = price_future.result()
            carbon = carbon_future.result()

        points: list[ERCOTPoint] = []
        for stamp in sorted(prices):
            if not start <= stamp < end:
                continue
            carbon_value, carbon_method = carbon.get(stamp, (None, "Unavailable"))
            # Hourly price, half-hour slots: each hour fills both halves with
            # the same price.
            for offset in (timedelta(0), timedelta(minutes=30)):
                half = stamp + offset
                if half >= end:
                    continue
                points.append(ERCOTPoint(
                    timestamp=half,
                    carbon_intensity=carbon_value,
                    price=prices[stamp],
                    settlement_point=self.location.settlement_point,
                    carbon_method=carbon_method,
                ))
        return points
