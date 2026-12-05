"""
Weather for a location, from Open-Meteo (public, keyless, worldwide).

Shown next to the carbon figures because wind and sun are what move them,
and used as input for local generation estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from adapters.open_meteo import OpenMeteoClient, fetch_forecast

#: Rough cut-in and rated speeds for a typical utility-scale turbine at 100 m.
#: Only used to describe whether it is windy enough to generate; not a
#: generation forecast.
WIND_CUT_IN_MS = 3.5
WIND_RATED_MS = 12.0


@dataclass(frozen=True)
class Location:
    name: str
    latitude: float
    longitude: float
    postcode: str | None = None


#: A few GB locations spanning the widest carbon spread, for a location picker
#: that is useful the moment it opens. Each sits in a different grid region.
PRESETS = [
    Location("Thurso, North Scotland", 58.59, -3.52, "KW14"),
    Location("Edinburgh", 55.95, -3.19, "EH1"),
    Location("Manchester", 53.48, -2.24, "M1"),
    Location("Cardiff", 51.48, -3.18, "CF10"),
    Location("London", 51.51, -0.13, "SW1A"),
    Location("Nottingham, East Midlands", 52.95, -1.15, "NG1"),
]


@dataclass
class WeatherPoint:
    timestamp: datetime
    temperature_c: float | None
    solar_radiation_wm2: float | None
    wind_speed_100m_ms: float | None
    cloud_cover_pct: float | None

    @property
    def wind_usefulness(self) -> float:
        """0-1, how much of a turbine's working range this wind speed reaches.
        A rough indicator for display, not a power prediction."""
        if self.wind_speed_100m_ms is None:
            return 0.0
        span = WIND_RATED_MS - WIND_CUT_IN_MS
        return max(0.0, min(1.0, (self.wind_speed_100m_ms - WIND_CUT_IN_MS) / span))


class WeatherAdapter:
    """Weather for a location, on the same forward-looking basis as the grid."""

    def __init__(self, *, timeout_seconds: float = 30.0,
                 max_attempts: int = 3) -> None:
        self._client = OpenMeteoClient(
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
        )

    def forecast(self, location: Location, days: int = 2) -> list[WeatherPoint]:
        frame = fetch_forecast(location.latitude, location.longitude, days=days,
                               client=self._client)
        return [
            WeatherPoint(
                timestamp=row.start_time.to_pydatetime(),
                temperature_c=_num(row.temperature_c),
                solar_radiation_wm2=_num(row.solar_radiation_wm2),
                wind_speed_100m_ms=_num(row.wind_speed_100m_ms),
                cloud_cover_pct=_num(row.cloud_cover_pct),
            )
            for row in frame.itertuples(index=False)
        ]


def _num(value) -> float | None:
    try:
        return None if value is None or value != value else float(value)
    except (TypeError, ValueError):
        return None
