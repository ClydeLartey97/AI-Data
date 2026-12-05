"""Score the local generation model against a reference simulation.

`core/renewables.py` computes plant output locally so the scheduler can
recompute quickly on an Open-Meteo forecast. Its shape should be right but its
level is likely optimistic. This module measures the error against
Renewables.ninja, which simulates the same plant from MERRA-2 reanalysis with
real turbine curves and bias correction.

Level error and shape error are reported separately:

- Level error is a capacity error. If the model says 6 MW at noon and the
  array delivers 4 MW, the power envelope is overstated.
- Shape error is a timing error. A model that is 30% high at every hour still
  picks the right window, because a constant factor does not change which
  window is best.

The main metric is window agreement: for a job of a given length, does the
local model pick the same window as the reference, and if not, how much
generation is lost? This scores decisions rather than forecasts, like
`core/backtest.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass(frozen=True)
class WindowAgreement:
    """Whether a modelling error would have changed a placement."""

    duration_hours: float
    local_start: datetime | None
    reference_start: datetime | None
    #: Mean reference capacity factor over the window the local model picked.
    delivered: float
    #: Mean reference capacity factor over the window the reference would pick.
    best_available: float

    @property
    def agrees(self) -> bool:
        return (self.local_start is not None
                and self.local_start == self.reference_start)

    @property
    def regret(self) -> float:
        """Generation lost by using the local model's window, 0-1. Often zero
        even when the windows differ, since two windows can carry the same
        generation."""
        return max(0.0, self.best_available - self.delivered)


@dataclass(frozen=True)
class GenerationComparison:
    """Local model scored against a reference, level and shape kept apart."""

    hours_compared: int
    local_mean: float
    reference_mean: float
    #: Mean absolute error in capacity factor, 0-1.
    mean_absolute_error: float
    #: Pearson correlation of the two hourly series. The shape measure.
    correlation: float | None
    #: Hours between the two models' peak output. The blunt shape measure.
    peak_offset_hours: float | None
    windows: list[WindowAgreement] = field(default_factory=list)

    @property
    def bias_ratio(self) -> float | None:
        """Local mean over reference mean. Above 1.0 is optimistic.

        Multiply the local model by this to correct its level. Returns None
        if the reference produced nothing (e.g. a week of winter fog).
        """
        if self.reference_mean <= 0:
            return None
        return self.local_mean / self.reference_mean

    @property
    def window_agreement_rate(self) -> float | None:
        if not self.windows:
            return None
        return sum(1 for w in self.windows if w.agrees) / len(self.windows)

    @property
    def mean_regret(self) -> float | None:
        """Average generation given up across the tested job durations."""
        if not self.windows:
            return None
        return sum(w.regret for w in self.windows) / len(self.windows)

    def summary(self) -> str:
        lines = [f"Compared {self.hours_compared} hours."]
        if self.bias_ratio is None:
            lines.append("Level: the reference produced nothing, so no bias "
                         "ratio is defined.")
        else:
            direction = "optimistic" if self.bias_ratio > 1 else "conservative"
            lines.append(
                f"Level: local mean {self.local_mean:.3f} against reference "
                f"{self.reference_mean:.3f} - {self.bias_ratio:.2f}x, "
                f"{direction}. Multiply local output by "
                f"{1 / self.bias_ratio:.2f} to correct it.")
        if self.correlation is None:
            lines.append("Shape: undefined - one series does not vary.")
        else:
            lines.append(f"Shape: correlation {self.correlation:.3f}, peak "
                         f"offset {self.peak_offset_hours:+.0f} h.")
        rate = self.window_agreement_rate
        if rate is not None:
            lines.append(
                f"Decisions: the local model picked the reference's own window "
                f"in {rate:.0%} of {len(self.windows)} tested durations, giving "
                f"up {self.mean_regret:.3f} capacity factor on average.")
        return "\n".join(lines)


def _align(local: list[tuple[datetime, float]],
           reference: list[tuple[datetime, float]]
           ) -> tuple[list[datetime], list[float], list[float]]:
    """Inner join on timestamp. Only hours both models cover are compared."""
    ref = {stamp: value for stamp, value in reference}
    stamps, a, b = [], [], []
    for stamp, value in sorted(local, key=lambda row: row[0]):
        if stamp in ref:
            stamps.append(stamp)
            a.append(value)
            b.append(ref[stamp])
    return stamps, a, b


def _correlation(a: list[float], b: list[float]) -> float | None:
    n = len(a)
    if n < 2:
        return None
    mean_a, mean_b = sum(a) / n, sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    if var_a <= 0 or var_b <= 0:
        return None  # a flat series has no shape to agree about
    return cov / math.sqrt(var_a * var_b)


def _best_window(values: list[float], width: int) -> tuple[int, float] | None:
    """Index and mean of the highest-output contiguous window."""
    if width <= 0 or width > len(values):
        return None
    total = sum(values[:width])
    best_index, best_total = 0, total
    for i in range(1, len(values) - width + 1):
        total += values[i + width - 1] - values[i - 1]
        if total > best_total:
            best_index, best_total = i, total
    return best_index, best_total / width


def compare(local: list[tuple[datetime, float]],
            reference: list[tuple[datetime, float]],
            *, durations_hours: tuple[float, ...] = (1, 2, 4, 8, 12)
            ) -> GenerationComparison:
    """Score a local capacity-factor series against a reference series.

    Both are hourly ``(timestamp, capacity_factor)``. Only timestamps in both
    are compared; a missing hour is not treated as zero.
    """
    stamps, a, b = _align(local, reference)
    n = len(stamps)
    if n == 0:
        return GenerationComparison(0, 0.0, 0.0, 0.0, None, None, [])

    local_mean = sum(a) / n
    reference_mean = sum(b) / n
    mae = sum(abs(x - y) for x, y in zip(a, b)) / n

    peak_offset = None
    if n >= 2:
        peak_local = max(range(n), key=lambda i: a[i])
        peak_reference = max(range(n), key=lambda i: b[i])
        peak_offset = (stamps[peak_local]
                       - stamps[peak_reference]).total_seconds() / 3600.0

    windows = []
    for duration in durations_hours:
        width = max(1, int(round(duration)))
        if width > n:
            continue
        local_pick = _best_window(a, width)
        reference_pick = _best_window(b, width)
        if local_pick is None or reference_pick is None:
            continue
        local_index, _ = local_pick
        reference_index, best_available = reference_pick
        delivered = sum(b[local_index:local_index + width]) / width
        windows.append(WindowAgreement(
            duration_hours=duration,
            local_start=stamps[local_index],
            reference_start=stamps[reference_index],
            delivered=delivered,
            best_available=best_available,
        ))

    return GenerationComparison(
        hours_compared=n,
        local_mean=local_mean,
        reference_mean=reference_mean,
        mean_absolute_error=mae,
        correlation=_correlation(a, b),
        peak_offset_hours=peak_offset,
        windows=windows,
    )


@dataclass(frozen=True)
class PlantValidation:
    """A GB plant's day, split into model error and curtailment.

    Comparing a weather model directly with a wind farm's meter mixes two
    things. At Hornsea 1A on 2026-08-14 the raw gap was 3.46x: 1.51x from the
    model being optimistic and 2.26x from curtailment. The meter shows what
    the grid allowed, not what the wind could have produced.

    A GB unit publishes a Physical Notification, the operator's own output
    forecast submitted before the balancing mechanism acts. Model against PN
    measures the model; PN against the meter measures curtailment.
    """

    plant_id: str
    day: date
    #: Our model against the operator's own forecast. The real model score.
    model_vs_forecast: GenerationComparison
    #: The operator's forecast against metered output. Curtailment.
    forecast_vs_metered: GenerationComparison
    planned_mwh: float
    curtailed_mwh: float

    @property
    def curtailed_share(self) -> float | None:
        if self.planned_mwh <= 0:
            return None
        return self.curtailed_mwh / self.planned_mwh

    def summary(self) -> str:
        lines = [f"{self.plant_id} on {self.day}", "",
                 "Our model against the operator's own forecast "
                 "(this is the model score):",
                 self.model_vs_forecast.summary(), "",
                 "The operator's forecast against the meter (this is "
                 "curtailment, not model error):",
                 self.forecast_vs_metered.summary(), ""]
        share = self.curtailed_share
        if share is not None:
            lines.append(
                f"The plant planned {self.planned_mwh:.0f} MWh and was "
                f"curtailed {self.curtailed_mwh:.0f} MWh - {share:.0%} of its "
                f"own plan, in one day.")
        return "\n".join(lines)


def validate_plant(plant_id: str, latitude: float, longitude: float, day: date,
                   *, source: str = "wind") -> PlantValidation:
    """Score the model against a named GB plant, separating out curtailment.

    Intervals where the unit declared itself unavailable are excluded rather
    than counted as zero output.
    """
    from adapters import gb_plant
    from adapters.open_meteo import fetch_archive
    from core.renewables import solar_capacity_factor, wind_capacity_factor

    rows = gb_plant.fetch_plant(plant_id, day, day)
    metered = gb_plant.fetch_actual_output(plant_id, day)
    frame = fetch_archive(latitude, longitude, day, day)
    weather = {row.start_time.to_pydatetime(): row
               for row in frame.itertuples(index=False)}

    predicted, forecast, measured = [], [], []
    planned_mwh = curtailed_mwh = 0.0
    for row in rows:
        if not row.available_kw or row.intended_kw is None:
            continue  # unit unavailable: nothing for a weather model to answer
        point = weather.get(row.timestamp.replace(minute=0))
        actual = metered.get(row.timestamp)
        if point is None or actual is None:
            continue
        if source == "solar":
            factor = solar_capacity_factor(point.solar_radiation_wm2,
                                           point.temperature_c)
        else:
            factor = wind_capacity_factor(point.wind_speed_100m_ms)
        predicted.append((row.timestamp, factor))
        forecast.append((row.timestamp,
                         _clamp(row.intended_kw / row.available_kw)))
        measured.append((row.timestamp, _clamp(actual / row.available_kw)))
        planned_mwh += row.intended_kw * 0.5 / 1000
        curtailed_mwh += max(0.0, row.intended_kw - actual) * 0.5 / 1000

    return PlantValidation(
        plant_id=plant_id, day=day,
        model_vs_forecast=compare(predicted, forecast),
        forecast_vs_metered=compare(forecast, measured),
        planned_mwh=planned_mwh, curtailed_mwh=curtailed_mwh)


def _clamp(value: float) -> float:
    """Capacity factors live in 0-1. A wind farm drawing station load at night
    meters as slightly negative, which is real but is not negative output."""
    return max(0.0, min(1.0, value))


def validate_site(latitude: float, longitude: float, start, end, *,
                  source: str = "solar", tilt: float = 35,
                  azimuth: float = 180) -> GenerationComparison:
    """Score the local model at a real location over a past date range.

    Fetches ERA5 weather for the period, runs the local model on it, fetches
    the reference simulation for the same point and period, and compares.
    """
    from adapters import renewables_ninja
    from adapters.open_meteo import fetch_archive
    from core.renewables import solar_capacity_factor, wind_capacity_factor

    frame = fetch_archive(latitude, longitude, start, end)
    local = []
    for row in frame.itertuples(index=False):
        stamp = row.start_time.to_pydatetime()
        if source == "solar":
            factor = solar_capacity_factor(row.solar_radiation_wm2,
                                           row.temperature_c)
        else:
            factor = wind_capacity_factor(row.wind_speed_100m_ms)
        local.append((stamp, factor))

    client = renewables_ninja.RenewablesNinjaClient()
    if source == "solar":
        points = client.solar(latitude, longitude, start, end,
                              tilt=tilt, azimuth=azimuth)
    else:
        points = client.wind(latitude, longitude, start, end)
    return compare(local, [(p.timestamp, p.capacity_factor) for p in points])


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Score the local generation model against Renewables.ninja.")
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--source", choices=("solar", "wind"), default="solar")
    parser.add_argument(
        "--plant", metavar="BM_UNIT",
        help="Validate against a named GB unit's own forecast and meter "
             "instead of a reference simulation, separating model error from "
             "curtailment. Needs no token. Uses --start as the day.")
    parser.add_argument("--tilt", type=float, default=35)
    parser.add_argument("--azimuth", type=float, default=180)
    args = parser.parse_args()

    if args.plant:
        print(validate_plant(args.plant, args.lat, args.lon, args.start,
                             source=args.source).summary())
        return

    result = validate_site(args.lat, args.lon, args.start, args.end,
                           source=args.source, tilt=args.tilt,
                           azimuth=args.azimuth)
    print(f"{args.source} at {args.lat}, {args.lon} - "
          f"{args.start} to {args.end}\n")
    print(result.summary())


if __name__ == "__main__":
    main()
