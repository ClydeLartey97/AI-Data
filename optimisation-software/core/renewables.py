"""
On-site renewable output from weather: solar and wind capacity factors.

Renewables.ninja models this better (MERRA-2/SARAH reanalysis, real turbine
curves, bias correction), but it needs a token, is heavily rate-limited and
takes seconds per request. The app recomputes when a slider moves, so this
computes locally from the irradiance and 100 m wind speed already fetched
from Open-Meteo.

What this leaves out: each plant's own turbines, shading, soiling and downtime,
and panel tilt and azimuth (irradiance is treated as plane-of-array). Against a
year of real GB output the timing is right and the level is close on average, but
a single wind farm can be well above or below it. These figures are ESTIMATED.
See `docs/generation-validation.md`.

`core/energy.py` uses these capacity factors to match generation against load
for each half hour, since an annual average can hide nightly grid imports.
"""
from __future__ import annotations

from dataclasses import dataclass

# --- PV -------------------------------------------------------------------
#: Standard test condition irradiance, W/m2.
STC_IRRADIANCE = 1000.0
#: Power lost per degree the cell sits above 25 C. Typical crystalline silicon.
PV_TEMP_COEFF = 0.004
#: Nominal operating cell temperature, C - the usual datasheet value.
NOCT = 45.0
#: Everything not captured elsewhere: inverter losses, wiring, soiling,
#: mismatch. 0.80 is the conventional default performance ratio.
PERFORMANCE_RATIO = 0.80

# --- wind -----------------------------------------------------------------
#: Share of its capacity a whole wind farm makes at 0, 1, 2 ... 32 m/s at 100 m.
#: One turbine goes from 3 to 12 m/s with the cube of the speed and stops at 25.
#: Across a farm the wind is never the same everywhere, so this is that curve
#: blurred by 0.8 m/s and 5%, less 4% for turbines in each other's way. The blur
#: and the loss were fitted to the planned output of 26 GB wind farms over a year.
#: Either half of the farms gave the same figures, which were better on the other.
FARM_CURVE = (
    0.0, 0.0, 0.001, 0.008, 0.029, 0.065, 0.119, 0.194, 0.293, 0.419, 0.569,
    0.721, 0.843, 0.914, 0.946, 0.957, 0.959, 0.96, 0.96, 0.96, 0.957, 0.945,
    0.904, 0.811, 0.66, 0.475, 0.3, 0.166, 0.081, 0.035, 0.014, 0.005, 0.0)


def solar_capacity_factor(ghi_wm2: float | None, temp_c: float | None = None) -> float:
    """Fraction of rated DC capacity a PV array would produce, 0-1.

    Cell temperature comes from air temperature and irradiance, since panels
    lose efficiency as they heat up.
    """
    if not ghi_wm2 or ghi_wm2 <= 0:
        return 0.0
    air = 15.0 if temp_c is None else temp_c
    cell = air + (ghi_wm2 / 800.0) * (NOCT - 20.0)
    temp_derate = max(0.0, 1.0 - PV_TEMP_COEFF * (cell - 25.0))
    return max(0.0, min(1.0, (ghi_wm2 / STC_IRRADIANCE) * temp_derate * PERFORMANCE_RATIO))


def wind_capacity_factor(wind_ms: float | None) -> float:
    """Fraction of its capacity a wind farm would produce, 0-1."""
    if wind_ms is None or not 0 < wind_ms < len(FARM_CURVE) - 1:
        return 0.0
    below = int(wind_ms)
    return (FARM_CURVE[below]
            + (wind_ms - below) * (FARM_CURVE[below + 1] - FARM_CURVE[below]))


@dataclass
class SiteCapacity:
    """Installed on-site generation, in kW of rated capacity."""

    solar_kw: float = 0.0
    wind_kw: float = 0.0

    @property
    def total_kw(self) -> float:
        return self.solar_kw + self.wind_kw


