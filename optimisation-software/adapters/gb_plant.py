"""Declared availability for a specific GB power station.

Other availability paths model a plant (solar and wind from weather, turbines
from temperature, everything else from an availability factor). In GB the
plant reports this itself every half hour:

- MELS (Maximum Export Limit): the most the unit can export in a half hour.
  Outages, derates and maintenance all show up here.
- PN (Physical Notification): what the unit intends to generate, submitted
  ahead of the settlement period.

Example, checked on 2026-08-20: Sizewell B unit 1 declared 588 MW and Torness
unit 1 declared 637 MW, while Hartlepool unit 1 and Drax unit 1 declared zero.
An availability factor of 0.9 would have shown them at 90% of nameplate.

GB only, because it uses Elexon's per-BM-unit balancing data. US ISOs publish
plant output more coarsely and mostly after the fact.

Plants are identified by BM Unit ID, not coordinates, since units at one
station share coordinates but not availability (`T_HRTL-1` and `T_HRTL-2`).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from adapters.gb_sources.elexon.generation import fetch_actual_generation_per_unit
from adapters.gb_sources.elexon.physical import fetch_physical

#: Elexon's per-unit physical datasets this module reads.
AVAILABILITY_DATASET = "MELS"   # what the unit *can* export
INTENDED_DATASET = "PN"         # what the unit *plans* to export

#: Half-hour settlement periods per day. A clock-change day has 46 or 50, which
#: is why periods are read from the data rather than assumed.
_MW_TO_KW = 1000.0


@dataclass(frozen=True)
class PlantInterval:
    """One half hour of a named unit's declared position."""

    timestamp: datetime
    available_kw: float
    intended_kw: float | None = None

    @property
    def offline(self) -> bool:
        return self.available_kw <= 0


def _to_intervals(frame, column: str) -> dict[datetime, float]:
    """Map an Elexon physical frame onto UTC half-hour starts."""
    out: dict[datetime, float] = {}
    if frame is None or len(frame) == 0:
        return out
    for row in frame.itertuples(index=False):
        stamp = getattr(row, "time_from", None)
        level = getattr(row, column, None)
        if stamp is None or level is None or level != level:
            continue
        moment = stamp.to_pydatetime() if hasattr(stamp, "to_pydatetime") else stamp
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        moment = moment.astimezone(timezone.utc)
        # A unit can submit several ramp segments in one half hour. The
        # lowest one applies.
        value = float(level) * _MW_TO_KW
        key = moment.replace(minute=0 if moment.minute < 30 else 30,
                             second=0, microsecond=0)
        out[key] = value if key not in out else min(out[key], value)
    return out


def fetch_plant(bm_unit: str, start: date, end: date, *,
                include_intended: bool = True) -> list[PlantInterval]:
    """Declared availability, and optionally intended output, for one unit.

    One entry per half hour reported. A day with no rows returns no rows, not
    zeros: filing nothing is different from declaring zero.
    """

    availability: dict[datetime, float] = {}
    intended: dict[datetime, float] = {}
    day = start
    while day <= end:
        availability.update(
            _to_intervals(fetch_physical(bm_unit, AVAILABILITY_DATASET, day),
                          "level_from"))
        if include_intended:
            intended.update(
                _to_intervals(fetch_physical(bm_unit, INTENDED_DATASET, day),
                              "level_from"))
        day += timedelta(days=1)

    return [
        PlantInterval(timestamp=stamp, available_kw=available,
                      intended_kw=intended.get(stamp))
        for stamp, available in sorted(availability.items())
    ]


#: B1610 settles with a lag. Nothing inside this many days is published.
SETTLEMENT_LAG_DAYS = 7

#: Settlement periods in an ordinary day. Clock-change days have 46 or 50, and
#: the fetch simply returns nothing for periods that do not exist.
_PERIODS = 50


def fetch_actual_output(bm_unit: str, day: date) -> dict[datetime, float]:
    """Metered output in kW per half hour, from B1610.

    Settled, after-the-fact output: actual generation rather than a model or
    a declaration. Used to validate the generation model.

    Elexon serves B1610 one settlement period at a time, so a day is one
    request per period. Unpublished periods are left out.
    """

    out: dict[datetime, float] = {}
    for period in range(1, _PERIODS + 1):
        try:
            frame = fetch_actual_generation_per_unit(day, period, bm_unit=bm_unit)
        except Exception:  # noqa: BLE001 - one bad period must not lose a day
            continue
        if frame is None or len(frame) == 0:
            continue
        row = frame.iloc[0]
        quantity = row.get("quantity")
        stamp = row.get("half_hour_end_time")
        if quantity is None or quantity != quantity or stamp is None:
            continue
        moment = _parse_end_time(stamp)
        if moment is None:
            continue
        # B1610 stamps the end of the half hour; everything else here uses
        # the start.
        out[moment - timedelta(minutes=30)] = float(quantity) * _MW_TO_KW
    return out


def _parse_end_time(stamp) -> datetime | None:
    """B1610's half-hour end, as a UTC-aware datetime."""
    if hasattr(stamp, "to_pydatetime"):
        moment = stamp.to_pydatetime()
    elif isinstance(stamp, datetime):
        moment = stamp
    else:
        try:
            moment = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        except ValueError:
            return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def availability_by_timestamp(bm_unit: str, timestamps: list[datetime]
                              ) -> dict[datetime, float]:
    """Declared available power in kW, keyed to the requested half hours.

    Half hours the unit did not report are left out rather than set to zero,
    so the caller can decide. `core/site_profile.py` treats them as
    unavailable.
    """
    if not timestamps:
        return {}
    # A GB settlement day is not a UTC day: under BST it runs 23:00 to 23:00
    # UTC, so the last two half hours of a UTC day are filed under the next
    # date. Fetch a day either side and filter by timestamp below.
    start = min(timestamps).astimezone(timezone.utc).date() - timedelta(days=1)
    end = max(timestamps).astimezone(timezone.utc).date() + timedelta(days=1)
    wanted = {stamp.astimezone(timezone.utc) for stamp in timestamps}
    return {
        interval.timestamp: interval.available_kw
        for interval in fetch_plant(bm_unit, start, end, include_intended=False)
        if interval.timestamp in wanted
    }
