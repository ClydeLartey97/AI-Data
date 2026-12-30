"""Interval energy supply and storage dispatch for a facility.

The scheduler decides when compute runs. This module decides which sources
serve facility demand in each interval. On-site and dedicated supply are kept
separate from contractual matching, fixed facility demand is served before
flexible demand, and the source mix for every workload is recorded.

Dispatch is deterministic. Variable and must-take generation is used first,
then storage, then dispatchable sources. Surplus renewable or carbon-free
generation can charge the battery, and the battery is used before a dirtier
or more expensive dispatchable source.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

PERIOD_HOURS = 0.5

SOURCE_KINDS = frozenset({
    "solar", "wind", "hydro", "nuclear", "geothermal", "biomass",
    "gas", "coal", "oil", "grid", "other",
})
DELIVERY_TYPES = frozenset({
    "onsite", "dedicated_wire", "grid", "contractual",
})
PHYSICAL_DELIVERY_TYPES = frozenset({"onsite", "dedicated_wire", "grid"})
VARIABLE_KINDS = frozenset({"solar", "wind"})
RENEWABLE_KINDS = frozenset({
    "solar", "wind", "hydro", "geothermal", "biomass",
})
DISPATCH_PRIORITIES = frozenset({
    "renewable", "carbon_free", "carbon", "cost",
})


def _finite(name: str, value: float, *, minimum: float | None = None,
            maximum: float | None = None) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")


def _coordinate_pair(latitude: float | None, longitude: float | None, *,
                     owner: str) -> None:
    if (latitude is None) != (longitude is None):
        raise ValueError(f"{owner} latitude and longitude must be supplied together")
    if latitude is not None:
        _finite(f"{owner} latitude", latitude, minimum=-90, maximum=90)
        _finite(f"{owner} longitude", longitude, minimum=-180, maximum=180)


def haversine_km(latitude_a: float, longitude_a: float,
                 latitude_b: float, longitude_b: float) -> float:
    """Great-circle distance between two WGS84 coordinate pairs."""
    for name, value, minimum, maximum in (
        ("latitude_a", latitude_a, -90, 90),
        ("longitude_a", longitude_a, -180, 180),
        ("latitude_b", latitude_b, -90, 90),
        ("longitude_b", longitude_b, -180, 180),
    ):
        _finite(name, value, minimum=minimum, maximum=maximum)
    radius_km = 6371.0088
    lat_a, lat_b = math.radians(latitude_a), math.radians(latitude_b)
    delta_lat = lat_b - lat_a
    delta_lon = math.radians(longitude_b - longitude_a)
    term = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
    )
    return radius_km * 2 * math.asin(min(1.0, math.sqrt(term)))


@dataclass(frozen=True)
class FacilitySite:
    """Exact physical facility identity, separate from grid-signal scope."""
    site_id: str
    name: str
    latitude: float
    longitude: float
    grid_connection_id: str = ""
    time_zone: str = "UTC"

    def __post_init__(self) -> None:
        if not self.site_id.strip() or not self.name.strip():
            raise ValueError("facility sites need an ID and name")
        _coordinate_pair(self.latitude, self.longitude, owner="facility site")
        if not isinstance(self.grid_connection_id, str):
            raise ValueError("grid_connection_id must be a string")
        if not isinstance(self.time_zone, str) or not self.time_zone.strip():
            raise ValueError("time_zone must be a non-empty IANA time-zone name")
        try:
            ZoneInfo(self.time_zone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown IANA time zone {self.time_zone!r}") from exc


@dataclass(frozen=True)
class SupplyPoint:
    timestamp: datetime
    available_kw: float
    cost_per_mwh: float
    carbon_g_per_kwh: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("supply timestamps must be timezone-aware")
        _finite("available_kw", self.available_kw, minimum=0)
        _finite("cost_per_mwh", self.cost_per_mwh)
        _finite("carbon_g_per_kwh", self.carbon_g_per_kwh, minimum=0)
        _finite("confidence", self.confidence, minimum=0, maximum=1)

    @property
    def firm_available_kw(self) -> float:
        """Confidence-adjusted power that the scheduler may rely on."""
        return self.available_kw * self.confidence


@dataclass(frozen=True)
class EnergySource:
    source_id: str
    name: str
    kind: str
    points: tuple[SupplyPoint, ...]
    renewable: bool | None = None
    carbon_free: bool = False
    delivery_type: str = "onsite"
    dispatchable: bool = False
    provenance: str = "ESTIMATED"
    latitude: float | None = None
    longitude: float | None = None
    grid_connection_id: str = ""
    delivery_loss_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.name.strip():
            raise ValueError("energy sources need an ID and name")
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"kind must be one of {sorted(SOURCE_KINDS)}")
        if self.delivery_type not in DELIVERY_TYPES:
            raise ValueError(
                f"delivery_type must be one of {sorted(DELIVERY_TYPES)}"
            )
        if not self.points:
            raise ValueError("energy sources need at least one supply point")
        timestamps = [point.timestamp for point in self.points]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("energy source timestamps must be unique")
        if self.renewable is None:
            object.__setattr__(self, "renewable", self.kind in RENEWABLE_KINDS)
        _coordinate_pair(self.latitude, self.longitude, owner="energy source")
        if not isinstance(self.grid_connection_id, str):
            raise ValueError("grid_connection_id must be a string")
        _finite(
            "delivery_loss_fraction", self.delivery_loss_fraction,
            minimum=0, maximum=0.999999,
        )

    @property
    def physical(self) -> bool:
        return self.delivery_type in PHYSICAL_DELIVERY_TYPES

    @property
    def must_take(self) -> bool:
        return self.physical and (not self.dispatchable or self.kind in VARIABLE_KINDS)


@dataclass(frozen=True)
class FacilityPoint:
    timestamp: datetime
    base_load_kw: float = 0.0
    pue: float | None = None

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None:
            raise ValueError("facility timestamps must be timezone-aware")
        _finite("base_load_kw", self.base_load_kw, minimum=0)
        if self.pue is not None:
            _finite("pue", self.pue, minimum=1, maximum=5)


@dataclass(frozen=True)
class BatterySpec:
    capacity_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    initial_energy_kwh: float = 0.0
    round_trip_efficiency: float = 0.9
    initial_cost_per_mwh: float = 0.0
    initial_carbon_g_per_kwh: float = 0.0
    initial_renewable_fraction: float = 0.0
    initial_carbon_free_fraction: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("capacity_kwh", self.capacity_kwh),
            ("max_charge_kw", self.max_charge_kw),
            ("max_discharge_kw", self.max_discharge_kw),
            ("initial_energy_kwh", self.initial_energy_kwh),
            ("initial_cost_per_mwh", self.initial_cost_per_mwh),
            ("initial_carbon_g_per_kwh", self.initial_carbon_g_per_kwh),
        ):
            _finite(name, value, minimum=0)
        if self.initial_energy_kwh > self.capacity_kwh:
            raise ValueError("initial battery energy cannot exceed capacity")
        _finite(
            "round_trip_efficiency", self.round_trip_efficiency,
            minimum=0.000001, maximum=1,
        )
        _finite(
            "initial_renewable_fraction", self.initial_renewable_fraction,
            minimum=0, maximum=1,
        )
        _finite(
            "initial_carbon_free_fraction", self.initial_carbon_free_fraction,
            minimum=0, maximum=1,
        )


@dataclass(frozen=True)
class SiteEnergyProfile:
    market: str
    location: str
    facility_points: tuple[FacilityPoint, ...]
    sources: tuple[EnergySource, ...]
    battery: BatterySpec | None = None
    dispatch_priority: str = "carbon"
    site: FacilitySite | None = None

    def __post_init__(self) -> None:
        if not self.market.strip() or not self.location.strip():
            raise ValueError("site energy profiles need market and location")
        if not self.facility_points:
            raise ValueError("site energy profiles need facility points")
        stamps = [point.timestamp for point in self.facility_points]
        if len(stamps) != len(set(stamps)):
            raise ValueError("facility timestamps must be unique")
        source_ids = [source.source_id for source in self.sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("energy source IDs must be unique")
        if not any(source.physical for source in self.sources):
            raise ValueError("at least one physical energy source is required")
        if self.dispatch_priority not in DISPATCH_PRIORITIES:
            raise ValueError(
                f"dispatch_priority must be one of {sorted(DISPATCH_PRIORITIES)}"
            )
        # Asked for once per job per interval, so it is a dict, not a scan.
        object.__setattr__(self, "_facility", {
            point.timestamp: point for point in self.facility_points})

    @property
    def key(self) -> tuple[str, str]:
        return self.market, self.location

    def facility_at(self, timestamp: datetime) -> FacilityPoint:
        try:
            return self._facility[timestamp]
        except KeyError as exc:
            raise ValueError(
                f"missing facility energy point at {timestamp.isoformat()}"
            ) from exc


@dataclass
class SourceTotals:
    name: str
    kind: str
    renewable: bool
    carbon_free: bool
    delivery_type: str
    provenance: str
    latitude: float | None = None
    longitude: float | None = None
    grid_connection_id: str = ""
    distance_to_site_km: float | None = None
    delivery_loss_fraction: float = 0.0
    delivery_loss_kwh: float = 0.0
    base_kwh: float = 0.0
    ai_kwh: float = 0.0
    battery_charge_input_kwh: float = 0.0
    curtailed_kwh: float = 0.0
    contractual_available_kwh: float = 0.0


@dataclass
class JobEnergyTotals:
    energy_kwh: float = 0.0
    renewable_kwh: float = 0.0
    carbon_free_kwh: float = 0.0
    grid_kwh: float = 0.0
    battery_kwh: float = 0.0
    cost: float = 0.0
    carbon_kg: float = 0.0
    source_kwh: dict[str, float] = field(default_factory=dict)

    @property
    def renewable_match_pct(self) -> float:
        return 0.0 if not self.energy_kwh else self.renewable_kwh / self.energy_kwh * 100

    @property
    def carbon_free_match_pct(self) -> float:
        return 0.0 if not self.energy_kwh else self.carbon_free_kwh / self.energy_kwh * 100


@dataclass
class IntervalDispatch:
    timestamp: datetime
    base_load_kw: float
    ai_load_kw: float
    source_base_kwh: dict[str, float]
    source_ai_kwh: dict[str, float]
    battery_charge_input_kwh: float
    battery_discharge_kwh: float
    battery_state_kwh: float
    curtailed_kwh: float
    unmet_kwh: float


@dataclass
class EnergyDispatchResult:
    market: str
    location: str
    site: FacilitySite | None
    intervals: list[IntervalDispatch]
    sources: dict[str, SourceTotals]
    jobs: dict[str, JobEnergyTotals]
    base_energy_kwh: float
    ai_energy_kwh: float
    ai_renewable_kwh: float
    ai_carbon_free_kwh: float
    ai_grid_kwh: float
    ai_battery_kwh: float
    ai_cost: float
    ai_carbon_kg: float
    curtailed_kwh: float
    final_battery_kwh: float
    feasible: bool

    @property
    def ai_renewable_match_pct(self) -> float:
        return 0.0 if not self.ai_energy_kwh else self.ai_renewable_kwh / self.ai_energy_kwh * 100

    @property
    def ai_carbon_free_match_pct(self) -> float:
        return 0.0 if not self.ai_energy_kwh else self.ai_carbon_free_kwh / self.ai_energy_kwh * 100


class _BatteryState(NamedTuple):
    energy_kwh: float = 0
    cost: float = 0
    carbon_g: float = 0
    renewable_kwh: float = 0
    carbon_free_kwh: float = 0


class _Allocation(NamedTuple):
    source_id: str
    energy_kwh: float
    cost: float
    carbon_g: float
    renewable_fraction: float
    carbon_free_fraction: float
    delivery_type: str


class _Supply(NamedTuple):
    """One physical source in one interval."""

    source: EnergySource
    source_id: str
    energy_kwh: float
    cost_per_mwh: float
    carbon_g_per_kwh: float
    renewable: float
    carbon_free: float
    delivery_type: str
    unit: _Allocation

    def allocation(self, take: float) -> _Allocation:
        return _Allocation(
            self.source_id, take, take * self.cost_per_mwh / 1000,
            take * self.carbon_g_per_kwh, self.renewable, self.carbon_free,
            self.delivery_type,
        )


class _Slot(NamedTuple):
    """What an interval has on offer, worked out once."""

    timestamp: datetime
    base_need: float
    #: Every physical source, including any with nothing in this interval.
    available: dict[str, float]
    must_take: tuple[_Supply, ...]
    dispatchable: tuple[_Supply, ...]
    charging: tuple[_Supply, ...]
    must_take_ids: frozenset[str]


class _Step(NamedTuple):
    """What happened in one interval."""

    state: _BatteryState
    ai_kw: float
    base_allocations: list[_Allocation]
    ai_allocations: list[_Allocation]
    source_base: dict[str, float]
    source_ai: dict[str, float]
    charged: list[tuple[str, float]]
    charge_input: float
    discharge: float
    curtailed_by_source: list[tuple[str, float]]
    curtailed: float
    unmet: float


def _allocation_key(allocation: _Allocation, priority: str) -> tuple:
    intensity = (
        allocation.carbon_g / allocation.energy_kwh
        if allocation.energy_kwh else math.inf
    )
    cost_per_kwh = (
        allocation.cost / allocation.energy_kwh
        if allocation.energy_kwh else math.inf
    )
    if priority == "renewable":
        return (-allocation.renewable_fraction, intensity,
                cost_per_kwh, allocation.source_id)
    if priority == "carbon_free":
        return (-allocation.carbon_free_fraction, intensity,
                cost_per_kwh, allocation.source_id)
    if priority == "cost":
        return (cost_per_kwh, intensity, allocation.source_id)
    return intensity, cost_per_kwh, allocation.source_id


def _job_powers(loads: dict[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple((job_id, max(0.0, power)) for job_id, power in loads.items()
                 if power > 1e-12)


class SiteDispatcher:
    """Serves one site's demand, one interval at a time.

    The search tries thousands of placements at the same site. Everything that
    does not depend on the placement is worked out once here.
    """

    def __init__(self, profile: SiteEnergyProfile,
                 period_hours: float = PERIOD_HOURS) -> None:
        _finite("period_hours", period_hours, minimum=0.000001)
        self.profile = profile
        self.period_hours = period_hours
        self.battery = battery = profile.battery
        if battery is None:
            self.start = _BatteryState()
            self.efficiency = 1.0
        else:
            self.efficiency = math.sqrt(battery.round_trip_efficiency)
            self.start = _BatteryState(
                battery.initial_energy_kwh,
                battery.initial_energy_kwh * battery.initial_cost_per_mwh / 1000,
                battery.initial_energy_kwh * battery.initial_carbon_g_per_kwh,
                battery.initial_energy_kwh * battery.initial_renewable_fraction,
                battery.initial_energy_kwh * battery.initial_carbon_free_fraction,
            )
        points = {
            source.source_id: {point.timestamp: point for point in source.points}
            for source in profile.sources
        }
        self.slots = tuple(
            self._slot(point, points) for point in
            sorted(profile.facility_points, key=lambda item: item.timestamp))
        self.index = {slot.timestamp: number
                      for number, slot in enumerate(self.slots)}
        # Filled in when `score` is first used.
        self._idle: list[tuple[_BatteryState, _Step]] = []
        self._idle_unmet: tuple[int, ...] = ()
        self._steps: dict[tuple, _Step] = {}

    def _slot(self, facility: FacilityPoint, points: dict) -> _Slot:
        available: dict[str, float] = {}
        ordered: list[tuple[tuple, _Supply]] = []
        for source in self.profile.sources:
            if not source.physical:
                continue
            point = points[source.source_id].get(facility.timestamp)
            if point is None:
                available[source.source_id] = 0.0
                continue
            energy = (point.firm_available_kw * self.period_hours
                      * (1 - source.delivery_loss_fraction))
            available[source.source_id] = energy
            renewable = 1.0 if source.renewable else 0.0
            carbon_free = 1.0 if source.carbon_free else 0.0
            unit = _Allocation(
                source.source_id, 1.0, point.cost_per_mwh / 1000,
                point.carbon_g_per_kwh, renewable, carbon_free,
                source.delivery_type,
            )
            ordered.append((
                _allocation_key(unit, self.profile.dispatch_priority),
                _Supply(source, source.source_id, energy, point.cost_per_mwh,
                        point.carbon_g_per_kwh, renewable, carbon_free,
                        source.delivery_type, unit),
            ))
        ordered.sort(key=lambda item: item[0])
        supplies = [supply for _, supply in ordered]
        must_take = tuple(item for item in supplies if item.source.must_take)
        return _Slot(
            facility.timestamp,
            facility.base_load_kw * self.period_hours,
            available,
            must_take,
            tuple(item for item in supplies if not item.source.must_take),
            tuple(item for item in must_take
                  if item.source.renewable or item.source.carbon_free),
            frozenset(item.source_id for item in must_take),
        )

    def step(self, slot: _Slot, state: _BatteryState,
             powers: tuple[tuple[str, float], ...]) -> _Step:
        """Serve one interval, given what is in the battery as it starts."""
        battery, period = self.battery, self.period_hours
        ai_kw = sum([power for _, power in powers])
        base_need = slot.base_need
        ai_need = ai_kw * period
        available = dict(slot.available)
        source_base: dict[str, float] = {}
        source_ai: dict[str, float] = {}
        base_allocations: list[_Allocation] = []
        ai_allocations: list[_Allocation] = []

        def use(supplies: tuple[_Supply, ...], need: float,
                target: dict[str, float], found: list[_Allocation]) -> float:
            for supply in supplies:
                if need <= 1e-12:
                    break
                take = min(need, available[supply.source_id])
                if take <= 1e-12:
                    continue
                available[supply.source_id] -= take
                target[supply.source_id] = target.get(supply.source_id, 0.0) + take
                found.append(supply.allocation(take))
                need -= take
            return need

        base_need = use(slot.must_take, base_need, source_base, base_allocations)
        ai_need = use(slot.must_take, ai_need, source_ai, ai_allocations)

        discharge = 0.0
        energy, cost, carbon_g, renewable_kwh, carbon_free_kwh = state
        if battery is not None and energy > 1e-12:
            efficiency = self.efficiency
            deliverable = min(energy * efficiency,
                              battery.max_discharge_kw * period)

            def from_battery(amount: float) -> _Allocation:
                fraction = amount / efficiency / energy
                return _Allocation(
                    "battery", amount, cost * fraction, carbon_g * fraction,
                    renewable_kwh / energy, carbon_free_kwh / energy, "storage",
                )

            best = next((supply.unit for supply in slot.dispatchable
                         if available[supply.source_id] > 1e-12), None)
            priority = self.profile.dispatch_priority
            if (best is None
                    or _allocation_key(from_battery(min(1.0, deliverable)), priority)
                    <= _allocation_key(best, priority)):
                # Stored surplus goes to flexible load before fixed base
                # demand. This is an operating policy.
                for is_ai in (True, False):
                    need = ai_need if is_ai else base_need
                    if need <= 1e-12 or deliverable <= 1e-12:
                        continue
                    take = min(need, deliverable)
                    allocation = from_battery(take)
                    removed = take / efficiency
                    kept = 1 - removed / energy
                    cost *= kept
                    carbon_g *= kept
                    renewable_kwh *= kept
                    carbon_free_kwh *= kept
                    energy -= removed
                    deliverable -= take
                    discharge += take
                    if is_ai:
                        source_ai["battery"] = source_ai.get("battery", 0) + take
                        ai_allocations.append(allocation)
                        ai_need -= take
                    else:
                        source_base["battery"] = source_base.get("battery", 0) + take
                        base_allocations.append(allocation)
                        base_need -= take

        base_need = use(slot.dispatchable, base_need, source_base, base_allocations)
        ai_need = use(slot.dispatchable, ai_need, source_ai, ai_allocations)

        charge_input = 0.0
        charged: list[tuple[str, float]] = []
        if battery is not None and energy < battery.capacity_kwh - 1e-12:
            room = min(battery.max_charge_kw * period,
                       (battery.capacity_kwh - energy) / self.efficiency)
            for supply in slot.charging:
                if room <= 1e-12:
                    break
                take = min(room, available[supply.source_id])
                if take <= 1e-12:
                    continue
                available[supply.source_id] -= take
                stored = take * self.efficiency
                energy += stored
                cost += take * supply.cost_per_mwh / 1000
                carbon_g += take * supply.carbon_g_per_kwh
                renewable_kwh += stored if supply.source.renewable else 0
                carbon_free_kwh += stored if supply.source.carbon_free else 0
                room -= take
                charge_input += take
                charged.append((supply.source_id, take))

        curtailed = 0.0
        curtailed_by_source: list[tuple[str, float]] = []
        for source_id, left in available.items():
            if left > 1e-12 and source_id in slot.must_take_ids:
                curtailed_by_source.append((source_id, left))
                curtailed += left
        return _Step(
            _BatteryState(energy, cost, carbon_g, renewable_kwh, carbon_free_kwh),
            ai_kw, base_allocations, ai_allocations, source_base, source_ai,
            charged, charge_input, discharge, curtailed_by_source, curtailed,
            max(0.0, base_need) + max(0.0, ai_need),
        )

    # ---- Scoring, for the search ------------------------------------------

    def _prepare(self) -> None:
        state = self.start
        for slot in self.slots:
            step = self.step(slot, state, ())
            self._idle.append((state, step))
            state = step.state
        self._idle_unmet = tuple(
            number for number, (_, step) in enumerate(self._idle)
            if step.unmet > 1e-9)

    def _served(self, number: int, state: _BatteryState,
                powers: tuple[tuple[str, float], ...]) -> _Step:
        key = number, state, powers
        step = self._steps.get(key)
        if step is None:
            if len(self._steps) >= MOST_KEPT_STEPS:
                self._steps.clear()
            step = self._steps[key] = self.step(self.slots[number], state, powers)
        return step

    def score(self, workload_loads_kw: dict[str, dict[int, float]]
              ) -> "SiteScore":
        """The totals `dispatch_energy` gives for these loads, without the
        detail. Loads are by interval number. The sums run in the same order,
        so the figures are the same to the last digit."""
        if not self._idle:
            self._prepare()
        by_slot: dict[int, dict[str, float]] = {}
        for job_id, loads in workload_loads_kw.items():
            for number, power in loads.items():
                if power > 1e-12:
                    by_slot.setdefault(number, {})[job_id] = power
        totals = {job_id: [0.0] * 5 for job_id in workload_loads_kw}
        changed: dict[int, float] = {}
        busy = sorted(by_slot)
        feasible = True
        if self.battery is None:
            feasible = all(number in by_slot for number in self._idle_unmet)
            path = ((number, self.start) for number in busy)
        else:
            path = None
        if path is not None:
            for number, state in path:
                powers = _job_powers(by_slot[number])
                step = self._served(number, state, powers)
                changed[number] = step.curtailed
                feasible = feasible and step.unmet <= 1e-9
                _share(step, powers, totals)
        else:
            first = busy[0] if busy else len(self.slots)
            last = busy[-1] if busy else -1
            feasible = not any(number < first for number in self._idle_unmet)
            state = self._idle[first][0] if busy else self.start
            for number in range(first, len(self.slots)):
                if number > last and state == self._idle[number][0]:
                    # The battery is back where it would have been, so the
                    # rest of the time goes as it would with no jobs.
                    feasible = feasible and not any(
                        other >= number for other in self._idle_unmet)
                    break
                powers = _job_powers(by_slot.get(number, {}))
                step = self._served(number, state, powers)
                changed[number] = step.curtailed
                feasible = feasible and step.unmet <= 1e-9
                _share(step, powers, totals)
                state = step.state
        return SiteScore(self, list(totals.values()), changed, feasible)


#: Intervals kept by `SiteDispatcher.score`. Each takes about 2 KB.
MOST_KEPT_STEPS = 100_000


def _share(step: _Step, powers: tuple[tuple[str, float], ...],
           totals: dict[str, list[float]]) -> None:
    """Add each job's part of an interval to its running totals."""
    if step.ai_kw <= 1e-12:
        return
    for job_id, power in powers:
        share = power / step.ai_kw
        total = totals[job_id]
        for allocation in step.ai_allocations:
            energy = allocation.energy_kwh * share
            total[0] += energy
            total[1] += energy * allocation.renewable_fraction
            total[2] += energy * allocation.carbon_free_fraction
            total[3] += allocation.cost * share
            total[4] += allocation.carbon_g * share / 1000


class SiteScore:
    """Totals for one placement. Curtailment is only added up when asked for,
    because it rarely decides between two plans."""

    __slots__ = ("_site", "jobs", "_changed", "feasible")

    def __init__(self, site: SiteDispatcher, jobs: list[list[float]],
                 changed: dict[int, float], feasible: bool) -> None:
        self._site, self.jobs, self._changed = site, jobs, changed
        self.feasible = feasible

    @property
    def curtailed_kwh(self) -> float:
        changed = self._changed
        return sum([changed[number] if number in changed else step.curtailed
                    for number, (_, step) in enumerate(self._site._idle)])


def dispatch_energy(
    profile: SiteEnergyProfile,
    workload_loads_kw: dict[str, dict[datetime, float]],
    *,
    period_hours: float = PERIOD_HOURS,
) -> EnergyDispatchResult:
    """Dispatch site generation, storage and grid supply interval by interval.

    Fixed facility demand is served first. What remains is the supply that
    flexible work competes for. When workloads overlap, sources are
    attributed proportionally.
    """
    site = SiteDispatcher(profile, period_hours)

    def distance_to_site(source: EnergySource) -> float | None:
        if (profile.site is None or source.latitude is None
                or source.longitude is None):
            return None
        return haversine_km(
            profile.site.latitude, profile.site.longitude,
            source.latitude, source.longitude,
        )

    totals = {
        source.source_id: SourceTotals(
            source.name, source.kind, bool(source.renewable), source.carbon_free,
            source.delivery_type, source.provenance,
            source.latitude, source.longitude, source.grid_connection_id,
            distance_to_site(source), source.delivery_loss_fraction,
        )
        for source in profile.sources
    }
    for source in profile.sources:
        # Before losses, over the intervals the facility covers.
        points = {point.timestamp: point for point in source.points}
        total = totals[source.source_id]
        for slot in site.slots:
            point = points.get(slot.timestamp)
            raw = 0.0 if point is None else point.firm_available_kw * period_hours
            if source.physical:
                total.delivery_loss_kwh += (
                    raw - raw * (1 - source.delivery_loss_fraction))
            else:
                total.contractual_available_kwh += raw
    jobs = {job_id: JobEnergyTotals() for job_id in workload_loads_kw}

    intervals: list[IntervalDispatch] = []
    state = site.start
    for slot in site.slots:
        powers = _job_powers({job_id: loads.get(slot.timestamp, 0.0)
                              for job_id, loads in workload_loads_kw.items()})
        step = site.step(slot, state, powers)
        state = step.state
        for source_id, energy in step.charged:
            totals[source_id].battery_charge_input_kwh += energy
        for source_id, energy in step.curtailed_by_source:
            totals[source_id].curtailed_kwh += energy
        for allocation in step.base_allocations:
            if allocation.source_id in totals:
                totals[allocation.source_id].base_kwh += allocation.energy_kwh
        for allocation in step.ai_allocations:
            if allocation.source_id in totals:
                totals[allocation.source_id].ai_kwh += allocation.energy_kwh

        if step.ai_kw > 1e-12:
            for job_id, power in powers:
                share = power / step.ai_kw
                job = jobs[job_id]
                for allocation in step.ai_allocations:
                    energy = allocation.energy_kwh * share
                    job.energy_kwh += energy
                    job.renewable_kwh += energy * allocation.renewable_fraction
                    job.carbon_free_kwh += energy * allocation.carbon_free_fraction
                    job.grid_kwh += (
                        energy if allocation.delivery_type == "grid" else 0
                    )
                    job.battery_kwh += (
                        energy if allocation.source_id == "battery" else 0
                    )
                    job.cost += allocation.cost * share
                    job.carbon_kg += allocation.carbon_g * share / 1000
                    job.source_kwh[allocation.source_id] = (
                        job.source_kwh.get(allocation.source_id, 0) + energy
                    )

        intervals.append(IntervalDispatch(
            timestamp=slot.timestamp,
            base_load_kw=profile.facility_at(slot.timestamp).base_load_kw,
            ai_load_kw=step.ai_kw,
            source_base_kwh=step.source_base,
            source_ai_kwh=step.source_ai,
            battery_charge_input_kwh=step.charge_input,
            battery_discharge_kwh=step.discharge,
            battery_state_kwh=state.energy_kwh,
            curtailed_kwh=step.curtailed,
            unmet_kwh=step.unmet,
        ))

    ai_energy = sum(job.energy_kwh for job in jobs.values())
    return EnergyDispatchResult(
        market=profile.market,
        location=profile.location,
        site=profile.site,
        intervals=intervals,
        sources=totals,
        jobs=jobs,
        base_energy_kwh=sum(
            point.base_load_kw * period_hours for point in profile.facility_points
        ),
        ai_energy_kwh=ai_energy,
        ai_renewable_kwh=sum(job.renewable_kwh for job in jobs.values()),
        ai_carbon_free_kwh=sum(job.carbon_free_kwh for job in jobs.values()),
        ai_grid_kwh=sum(job.grid_kwh for job in jobs.values()),
        ai_battery_kwh=sum(job.battery_kwh for job in jobs.values()),
        ai_cost=sum(job.cost for job in jobs.values()),
        ai_carbon_kg=sum(job.carbon_kg for job in jobs.values()),
        curtailed_kwh=sum(row.curtailed_kwh for row in intervals),
        final_battery_kwh=state.energy_kwh,
        feasible=all(row.unmet_kwh <= 1e-9 for row in intervals),
    )
