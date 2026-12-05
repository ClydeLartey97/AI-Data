"""What a declared plant will produce, by plant kind.

Plant kinds behave differently:

- Weather-driven (solar, wind): output follows the weather, so there is a
  peak worth scheduling into, and using it absorbs energy that might
  otherwise be curtailed.
- Dispatchable (gas, oil): produces what it is asked for, so availability is
  close to nameplate whenever it runs. Hot air reduces turbine output a
  little, but there is no good hour to wait for.
- Near-constant (nuclear, geothermal, biomass): flat by design. Variation
  comes from planned outages and fuel limits, which are not in a weather
  forecast.

Kinds with no weather model fall back to the declared availability with a
warning. They are never assumed to run at full output.
"""
from __future__ import annotations

from typing import Any

from core.renewables import solar_capacity_factor, wind_capacity_factor

#: Kinds whose output can be derived from the fetched weather. Others use a
#: declared availability and get a warning.
WEATHER_MODELLED_KINDS = frozenset({"solar", "wind", "gas", "oil"})

#: Kinds that produce what the weather gives them, with no operator choice in
#: the matter. These are the ones with a peak worth scheduling into.
MUST_RUN_VARIABLE_KINDS = frozenset({"solar", "wind"})

#: Kinds that run flat by design. Their variation is outages and fuel limits,
#: which no weather forecast contains.
NEAR_CONSTANT_KINDS = frozenset({"nuclear", "geothermal", "biomass", "coal"})

#: Gas and oil turbines are rated at ISO 2314 conditions (15 °C at sea
#: level). Output falls in warmer air, conventionally about 0.6% per degree.
#: ESTIMATED, and bounded rather than extrapolated.
TURBINE_ISO_TEMP_C = 15.0
TURBINE_DERATE_PER_C = 0.006
TURBINE_MIN_FACTOR = 0.80
TURBINE_MAX_FACTOR = 1.05


def can_model_from_weather(kind: str) -> bool:
    """Whether a real forecast exists for this plant kind."""
    return kind in WEATHER_MODELLED_KINDS


def turbine_temperature_factor(temperature_c: float | None) -> float:
    """Combustion-turbine output against ambient temperature, roughly 0-1.

    Bounded at both ends, because the linear derate only holds for ordinary
    temperatures.
    """
    if temperature_c is None:
        return 1.0
    factor = 1.0 - TURBINE_DERATE_PER_C * (temperature_c - TURBINE_ISO_TEMP_C)
    return max(TURBINE_MIN_FACTOR, min(TURBINE_MAX_FACTOR, factor))


def weather_capacity_factor(kind: str, point: Any) -> float | None:
    """Capacity factor for one interval, or None if this kind has no forecast.

    On None the caller must fall back to declared availability and say so.
    """
    if point is None:
        return None
    if kind == "solar":
        return solar_capacity_factor(
            getattr(point, "solar_radiation_wm2", None),
            getattr(point, "temperature_c", None))
    if kind == "wind":
        return wind_capacity_factor(getattr(point, "wind_speed_100m_ms", None))
    if kind in {"gas", "oil"}:
        # Availability, not output. A dispatchable plant can deliver close to
        # nameplate when running; whether it should run is decided by
        # dispatch in core.energy.
        return turbine_temperature_factor(getattr(point, "temperature_c", None))
    return None


def availability_note(kind: str, method: str) -> str | None:
    """Why a declared method will not do what its name suggests, if so.

    A warning rather than an exception, so one plant does not reject the
    whole declaration.
    """
    if method != "weather":
        return None
    if can_model_from_weather(kind):
        return None
    if kind in NEAR_CONSTANT_KINDS:
        return (f"{kind} output is flat by design and varies with planned "
                f"outages and fuel limits, which are not in a weather "
                f"forecast. Using the declared availability instead; set "
                f"'availability_factor', or use 'method': 'series' with a "
                f"real output profile.")
    if kind == "hydro":
        return ("hydro output depends on river flow and reservoir management, "
                "which are not fetched. Using the declared availability "
                "instead; use 'method': 'series' with a real profile for "
                "better results.")
    return (f"no weather model exists for '{kind}'. Using the declared "
            f"availability instead.")


def describe(kind: str) -> dict[str, Any]:
    """How this plant kind behaves, for an operator surface to render."""
    return {
        "kind": kind,
        "weather_modelled": can_model_from_weather(kind),
        "must_run_variable": kind in MUST_RUN_VARIABLE_KINDS,
        "near_constant": kind in NEAR_CONSTANT_KINDS,
        "has_peak_worth_scheduling_into": kind in MUST_RUN_VARIABLE_KINDS,
    }
