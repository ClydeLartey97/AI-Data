"""Power-capped run modes.

Data centres now cap accelerator power routinely (`nvidia-smi -pl`, node
power capping, RAPL on CPUs). Throughput falls more slowly than power, so a
capped job takes longer but uses less energy per unit of work and draws less
from the site's connection. Published GPU studies (Zeus, NSDI 2023; Patel et
al., ASPLOS 2024; MIT Lincoln Laboratory, 2023) report the same shape: small
throughput loss for the first 15 to 30% of power removed, then a steeper
fall. Memory-bound work such as LLM decoding loses less than compute-bound
work such as training, because it is not using the full compute budget.

The curves below are ESTIMATED from that shape, not measured on any machine
here. Each run mode copies a planning candidate with a longer runtime and a
lower power draw, so the planner and portfolio search choose between full
power and capped power the same way they choose between devices. A measured
curve can be passed in to replace the defaults.

Only part of a server's power follows the cap. Network, storage and fans
keep drawing roughly the same, so `cappable_share` sets how much of the IT
power the cap applies to.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from core.planner import PlanningCandidate

#: Power fraction -> throughput fraction. Must include 1.0 -> 1.0.
CURVES: dict[str, tuple[tuple[float, float], ...]] = {
    # Training, prefill, rendering, HPC: uses most of the compute budget.
    "compute_bound": ((0.6, 0.78), (0.7, 0.86), (0.85, 0.95), (1.0, 1.0)),
    # LLM decoding and other bandwidth-limited work.
    "memory_bound": ((0.6, 0.88), (0.7, 0.95), (0.85, 0.99), (1.0, 1.0)),
    # CPU batch, ETL and mixed work.
    "mixed": ((0.6, 0.83), (0.7, 0.90), (0.85, 0.97), (1.0, 1.0)),
}

#: Caps offered when the caller asks for power modes without listing caps.
DEFAULT_CAPS = (1.0, 0.85, 0.7)
DEFAULT_CAPPABLE_SHARE = 0.75
LOWEST_CAP = 0.5
#: Each cap multiplies the number of options searched.
MAX_CAPS = 6


@dataclass(frozen=True)
class PowerMode:
    cap: float
    throughput: float
    power_factor: float

    @property
    def runtime_factor(self) -> float:
        return 1.0 / self.throughput

    @property
    def energy_factor(self) -> float:
        """Energy per unit of work compared with running uncapped."""
        return self.power_factor / self.throughput


def _check_curve(curve: tuple[tuple[float, float], ...]) -> None:
    if len(curve) < 2:
        raise ValueError("a power curve needs at least two points")
    caps = [cap for cap, _ in curve]
    if caps != sorted(caps) or len(caps) != len(set(caps)):
        raise ValueError("power curve caps must be strictly increasing")
    if not math.isclose(curve[-1][0], 1.0) or not math.isclose(curve[-1][1], 1.0):
        raise ValueError("a power curve must end at (1.0, 1.0)")
    last = 0.0
    for cap, throughput in curve:
        if not (0 < cap <= 1 and 0 < throughput <= 1):
            raise ValueError("power curve values must be in (0, 1]")
        if throughput < last:
            raise ValueError("throughput cannot rise as the cap falls")
        if throughput < cap - 1e-9:
            # Throughput falling faster than power would mean capping costs
            # energy. Real hardware does not do this in the range we offer.
            raise ValueError("throughput cannot fall faster than power")
        last = throughput


def throughput_at(cap: float, curve: tuple[tuple[float, float], ...]) -> float:
    """Linear interpolation on the curve. Refuses caps below its first point."""
    _check_curve(curve)
    if not curve[0][0] - 1e-9 <= cap <= 1.0 + 1e-9:
        raise ValueError(
            f"cap {cap:g} is outside the curve's range "
            f"{curve[0][0]:g} to 1.0")
    for (c0, t0), (c1, t1) in zip(curve, curve[1:]):
        if cap <= c1 + 1e-12:
            return t0 + (t1 - t0) * (cap - c0) / (c1 - c0)
    return 1.0


def power_mode(cap: float, profile: str = "compute_bound", *,
               cappable_share: float = DEFAULT_CAPPABLE_SHARE,
               curve: tuple[tuple[float, float], ...] | None = None
               ) -> PowerMode:
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) \
            or not math.isfinite(cap) or not LOWEST_CAP <= cap <= 1:
        raise ValueError(f"power caps must be between {LOWEST_CAP} and 1")
    if not 0 <= cappable_share <= 1:
        raise ValueError("cappable_share must be between 0 and 1")
    if curve is None:
        if profile not in CURVES:
            raise ValueError(f"power profile must be one of {sorted(CURVES)}")
        curve = CURVES[profile]
    throughput = throughput_at(cap, curve)
    power_factor = (1 - cappable_share) + cappable_share * cap
    return PowerMode(cap=cap, throughput=throughput, power_factor=power_factor)


def profile_for_task(task: str) -> str:
    """Pick a default curve from the workload's task or run mode."""
    task = (task or "").lower()
    if task in {"inference", "decode", "serving", "online_inference",
                "batch_inference"}:
        return "memory_bound"
    if task in {"training", "fine_tuning", "prefill", "rendering",
                "hpc", "simulation"}:
        return "compute_bound"
    return "mixed"


def normalise_caps(value: object) -> tuple[float, ...]:
    """Check a caller's list of caps. Full power is always tried, so a cap
    can never remove an option. An empty result means full power only."""
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or len(value) > MAX_CAPS:
        raise ValueError(f"power_caps must be a list of up to {MAX_CAPS} numbers")
    caps = {power_mode(cap).cap for cap in value}
    if len({cap_suffix(cap) for cap in caps}) != len(caps):
        raise ValueError("power_caps must differ by at least one percent")
    if not caps - {1.0}:
        return ()
    return tuple(sorted(float(cap) for cap in caps | {1.0}))[::-1]


def describe(mode: PowerMode) -> dict[str, float | str]:
    """The mode as plain values, for API responses."""
    return {
        "cap": mode.cap,
        "throughput_factor": mode.throughput,
        "it_power_factor": mode.power_factor,
        "energy_per_work_factor": mode.energy_factor,
        "provenance": "ESTIMATED",
    }


def cap_suffix(cap: float) -> str:
    return "" if math.isclose(cap, 1.0) else f"@cap{round(cap * 100)}"


def apply_mode(candidate: PlanningCandidate, mode: PowerMode) -> PlanningCandidate:
    """A copy of `candidate` that runs at `mode`. The full-power mode
    returns the candidate unchanged."""
    if math.isclose(mode.cap, 1.0):
        return candidate
    provenance = candidate.hardware_provenance
    if provenance == "MEASURED":
        # The cap's effect was not measured, so the combined figure is not.
        provenance = "ESTIMATED"
    return replace(
        candidate,
        key=candidate.key + cap_suffix(mode.cap),
        hardware=f"{candidate.hardware} at {round(mode.cap * 100)}% power",
        runtime_hours=candidate.runtime_hours * mode.runtime_factor,
        it_power_kw=candidate.it_power_kw * mode.power_factor,
        hardware_provenance=provenance,
        notes=candidate.notes + (
            f"Power capped to {round(mode.cap * 100)}%: "
            f"{mode.throughput:.0%} throughput, "
            f"{mode.power_factor:.0%} IT power, "
            f"{mode.energy_factor:.0%} energy per unit of work (ESTIMATED)",
        ),
    )


def with_power_modes(candidates: list[PlanningCandidate],
                     caps: tuple[float, ...] | list[float] | None,
                     profile: str = "compute_bound", *,
                     cappable_share: float = DEFAULT_CAPPABLE_SHARE,
                     curve: tuple[tuple[float, float], ...] | None = None
                     ) -> list[PlanningCandidate]:
    """Every candidate at every cap. `None` or `[1.0]` leaves the list as is."""
    if not caps:
        return list(candidates)
    unique = sorted({float(cap) for cap in caps}, reverse=True)
    modes = [power_mode(cap, profile, cappable_share=cappable_share,
                        curve=curve) for cap in unique]
    return [apply_mode(candidate, mode)
            for candidate in candidates for mode in modes]
