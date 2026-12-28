"""Scale the measured M2 to other Apple chips.

Within one Apple Silicon generation the bigger parts use the same GPU core,
just more of it (an M2 Ultra is two M2 Max dies). So a per-core rate measured
on the M2 also applies to the M2 Pro, Max and Ultra. This does not hold across
generations or vendors, and `derive` refuses both.

Everything here is GPU only, because the anchor is an MLX GEMM. The CPU cores
and the Neural Engine are not measured or modelled. CPU core counts on
`ChipSpec` are for identification only.

Compute scales with GPU cores. Memory bandwidth does not: Apple widens the
bus on its own schedule (100 GB/s on M2, 200 on Pro, 400 on Max, 800 on
Ultra). So what carries over is the achieved fraction of the bus (75.7 of
100 GB/s on the M2), not the bandwidth figure.

Two corrections:

- Multi-die parts lose some throughput crossing the interconnect, so they get
  a derate (`ULTRAFUSION_EFFICIENCY`).
- The M2 was measured fanless. Larger parts have fans and hold their rate
  longer, so derived sustained figures for them are on the low side.
"""
from __future__ import annotations

from dataclasses import dataclass

#: Scaled from a real measurement on the same architecture. Ranked between
#: PUBLISHED and SPEC.
DERIVED = "DERIVED"

#: Weaker than DERIVED. Used across generations, where the per-core rate does
#: not carry over. What carries over is the achieved fraction of the published
#: peak, which depends mostly on the software stack.
PROJECTED = "PROJECTED"

#: Priority order for any figure about a device. A measurement always wins.
PROVENANCE_RANK = {
    "MEASURED": 0,
    "PUBLISHED": 1,
    DERIVED: 2,
    PROJECTED: 3,
    "CONTRACTED": 4,
    "SPEC": 5,
    "ESTIMATED": 6,
    "UNAVAILABLE": 9,
}

#: GPU core count each catalogue peak figure corresponds to.
#:
#: The catalogue's 3.6 TFLOPS for the M2 is the 10-core part, but the measured
#: M2 has 8 cores. Against the 10-core peak the result looks like 72%; against
#: the 8-core peak (2.88 TFLOPS) it is about 90%.
CATALOGUE_REFERENCE_CORES = {
    "m1": 8, "m1-pro": 16, "m1-max": 32, "m1-ultra": 64,
    "m2": 10, "m2-pro": 19, "m2-max": 38, "m2-ultra": 76,
    "m5": 10,
}

#: Interconnect derate per crossing. A rough figure; not measured.
ULTRAFUSION_EFFICIENCY = 0.90


def interconnect_hops(dies: int) -> int:
    """Worst-case interconnect crossings for a package of ``dies`` dies.

    Up to M4 an Ultra was two dies and one crossing. The M5 Ultra is four
    dies (two dual-die Max chips), so it has two levels of crossing. Using the
    two-die derate for it would overstate throughput by about 11%.

    Hops are ``log2(dies)`` because the packaging is hierarchical.
    """
    if dies < 1:
        raise ValueError("a package has at least one die")
    hops = 0
    remaining = dies
    while remaining > 1:
        remaining = (remaining + 1) // 2
        hops += 1
    return hops


def multi_die_efficiency(dies: int) -> float:
    """Compounded interconnect derate for a package of ``dies`` dies."""
    return ULTRAFUSION_EFFICIENCY ** interconnect_hops(dies)


@dataclass(frozen=True)
class ChipSpec:
    """Published Apple configuration for one part.

    Core counts and bus widths are Apple's figures. Only the per-core rate
    comes from our measurement.
    """

    key: str
    family: str
    gpu_cores: int
    performance_cores: int
    efficiency_cores: int
    memory_bandwidth_gbs: float
    max_memory_gb: float
    dies: int = 1
    actively_cooled: bool = True


#: The M2 generation.
#:
#: The base M2 comes with 8 or 10 GPU cores. This uses 8 because that is the
#: machine behind `MEASURED_M2`, and the anchor's core count is the divisor
#: for every derived figure.
M2_FAMILY: dict[str, ChipSpec] = {
    "m2": ChipSpec("m2", "M2", 8, 4, 4, 100.0, 24.0, actively_cooled=False),
    "m2-pro": ChipSpec("m2-pro", "M2", 19, 8, 4, 200.0, 32.0),
    "m2-max": ChipSpec("m2-max", "M2", 38, 8, 4, 400.0, 96.0),
    "m2-ultra": ChipSpec("m2-ultra", "M2", 76, 16, 8, 800.0, 192.0, dies=2),
}


#: The M1 generation, from Apple's published core counts and bus widths.
#:
#: Lets an M1 measurement scale to its family, and lets a projection from the
#: M2 be checked against a real M1 (see `validate_projection`).
#:
#: Core counts are the top configuration of each part. The M1 Ultra ships
#: with 48 or 64 GPU cores and the M1 Max with 24 or 32, so read the actual
#: count from the machine.
M1_FAMILY: dict[str, ChipSpec] = {
    "m1": ChipSpec("m1", "M1", 8, 4, 4, 68.0, 16.0, actively_cooled=False),
    "m1-pro": ChipSpec("m1-pro", "M1", 16, 8, 2, 200.0, 32.0),
    "m1-max": ChipSpec("m1-max", "M1", 32, 8, 2, 400.0, 64.0),
    "m1-ultra": ChipSpec("m1-ultra", "M1", 64, 16, 4, 800.0, 128.0, dies=2),
}

#: Published dense fp16 peaks, in GFLOP/s, for parts a projection can target.
#: From the device catalogue (about 0.325 TFLOPS per GPU core on M1).
PUBLISHED_PEAK_GFLOPS = {
    "m1": 2600.0, "m1-pro": 5200.0, "m1-max": 10400.0, "m1-ultra": 21000.0,
}


@dataclass(frozen=True)
class Measurement:
    """What was actually measured on the anchor part."""

    chip_key: str
    gpu_cores: int
    #: Dense GEMM, the arithmetic ceiling. Not a transformer's throughput.
    gemm_fp16_gflops: float
    #: Streaming read, achieved.
    memory_bandwidth_gbs: float
    #: The part's published bus, so achieved-fraction can be computed.
    spec_bandwidth_gbs: float
    #: The part's published dense fp16 peak, for the achieved fraction.
    spec_peak_gflops: float | None = None
    runs: int = 3
    #: False when the bandwidth probe is known to under-read this part. The
    #: compute figure is still used; bandwidth falls back to the spec.
    bandwidth_trusted: bool = True
    #: Which compute unit this rate belongs to. Always "gpu" so far (MLX GEMM).
    #: A Neural Engine figure must not be scaled against a GPU one.
    compute_unit: str = "gpu"

    @property
    def gflops_per_gpu_core(self) -> float:
        return self.gemm_fp16_gflops / self.gpu_cores

    @property
    def bandwidth_efficiency(self) -> float:
        """Fraction of the theoretical bus this memory system delivers."""
        if self.spec_bandwidth_gbs <= 0:
            return 1.0
        return self.memory_bandwidth_gbs / self.spec_bandwidth_gbs

    @property
    def compute_efficiency(self) -> float | None:
        """Fraction of the published dense peak actually reached.

        This is dense GEMM against peak, not MFU. MFU measures a whole
        transformer and is much lower.
        """
        if not self.spec_peak_gflops or self.spec_peak_gflops <= 0:
            return None
        return self.gemm_fp16_gflops / self.spec_peak_gflops


@dataclass(frozen=True)
class DerivedDevice:
    """A sibling part's figures, scaled from the anchor, with its reasoning."""

    key: str
    gemm_fp16_gflops: float
    memory_bandwidth_gbs: float
    max_memory_gb: float
    gpu_cores: int
    provenance: str
    anchor_key: str
    compute_unit: str = "gpu"
    notes: tuple[str, ...] = ()

    def public_dict(self) -> dict:
        return {
            "key": self.key,
            "compute_unit": self.compute_unit,
            "gemm_fp16_gflops": round(self.gemm_fp16_gflops, 1),
            "memory_bandwidth_gbs": round(self.memory_bandwidth_gbs, 1),
            "max_memory_gb": self.max_memory_gb,
            "gpu_cores": self.gpu_cores,
            "provenance": self.provenance,
            "derived_from": self.anchor_key,
            "notes": list(self.notes),
        }


class DerivationRefused(ValueError):
    """The two parts are not the same silicon, so they cannot be scaled."""


def derive(anchor: Measurement, target: ChipSpec,
           anchor_spec: ChipSpec) -> DerivedDevice:
    """Scale the anchor's measured rates to a sibling part.

    Only works within one family, because that is where the core design is
    the same.
    """
    if anchor_spec.family != target.family:
        raise DerivationRefused(
            f"cannot scale a {anchor_spec.family} measurement to "
            f"{target.family}: a different generation is a different GPU core, "
            f"so a per-core rate from one says nothing about the other. "
            f"Measure {target.family} directly, or leave it at catalogue "
            f"provenance.")
    if anchor.gpu_cores <= 0 or target.gpu_cores <= 0:
        raise DerivationRefused("a core count of zero cannot be scaled")

    notes: list[str] = []

    # Compute follows the cores, because they are the same cores.
    compute = anchor.gflops_per_gpu_core * target.gpu_cores
    if target.dies > 1:
        hops = interconnect_hops(target.dies)
        efficiency = multi_die_efficiency(target.dies)
        compute *= efficiency
        notes.append(
            f"{target.dies} dies over an interconnect, not one large die; "
            f"{hops} worst-case crossing{'s' if hops > 1 else ''} at "
            f"{ULTRAFUSION_EFFICIENCY:.0%} each gives {efficiency:.0%} of "
            f"linear, because work spanning the package pays to cross. The "
            f"per-crossing figure is unmeasured.")
        if hops > 1:
            notes.append(
                f"a {target.dies}-die package applies that unmeasured constant "
                f"{hops} times over, so this figure carries materially wider "
                f"uncertainty than a two-die one. Treat it as a magnitude "
                f"check, not a procurement number.")

    # Bandwidth follows the bus, not the cores. What carries across is the
    # achieved fraction of theoretical, which is a property of the design.
    bandwidth = target.memory_bandwidth_gbs * anchor.bandwidth_efficiency
    notes.append(
        f"bandwidth scaled from the {target.memory_bandwidth_gbs:.0f} GB/s bus "
        f"at the {anchor.bandwidth_efficiency:.0%} achieved fraction measured "
        f"on {anchor.chip_key}, not from the core count - the bus and the "
        f"cores widen on different schedules.")

    if target.actively_cooled and not anchor_spec.actively_cooled:
        notes.append(
            f"the anchor was measured fanless while {target.key} is actively "
            f"cooled, so its sustained rate is likely higher than this. "
            f"Conservative rather than optimistic.")

    notes.append(
        f"{anchor.compute_unit.upper()} scope only. This is the arithmetic "
        f"ceiling of the {anchor.compute_unit}; the Neural Engine is neither "
        f"measured nor included, and Apple runs real inference on it.")

    return DerivedDevice(
        key=target.key,
        gemm_fp16_gflops=compute,
        memory_bandwidth_gbs=bandwidth,
        max_memory_gb=target.max_memory_gb,
        gpu_cores=target.gpu_cores,
        provenance=DERIVED,
        anchor_key=anchor.chip_key,
        compute_unit=anchor.compute_unit,
        notes=tuple(notes),
    )


def derive_family(anchor: Measurement,
                  family: dict[str, ChipSpec] | None = None
                  ) -> dict[str, DerivedDevice]:
    """Every sibling of the anchor, scaled from it. The anchor itself is left
    out because it is measured."""
    family = family or M2_FAMILY
    anchor_spec = family.get(anchor.chip_key)
    if anchor_spec is None:
        raise DerivationRefused(
            f"{anchor.chip_key} is not in the family table, so its siblings "
            f"cannot be identified")
    return {
        key: derive(anchor, spec, anchor_spec)
        for key, spec in family.items()
        if key != anchor.chip_key
    }


@dataclass(frozen=True)
class PublishedPart:
    """A part described only by the vendor's published figures.

    For chips nobody here has run or benchmarked. Output from `project` is
    labelled PROJECTED.
    """

    key: str
    family: str
    #: Published dense fp16 peak. Leave ``None`` and the projection refuses
    #: rather than inventing one.
    spec_peak_gflops: float | None
    memory_bandwidth_gbs: float | None
    max_memory_gb: float | None
    gpu_cores: int | None = None
    dies: int = 1
    actively_cooled: bool = True
    #: Where these figures came from, in the operator's own words. Recorded so
    #: a press announcement never reads like a datasheet.
    source: str = "vendor published"


def project(anchor: Measurement, target: PublishedPart) -> DerivedDevice:
    """Apply the anchor's achieved fractions of peak to a part from another
    generation.

    `derive` cannot cross generations because the core changes. What can carry
    over is the fraction of published peak the software actually reaches: we
    measured about 90% of dense fp16 peak and 76% of the published bus.
    Applying those to a newer part's published figures is better than taking
    its peak at face value, and worse than measuring it.

    This assumes the toolchain gets about as much out of the new chip as the
    old one. That is reasonable for a similar architecture and not for a
    redesigned unit, where the result is only a rough magnitude.
    `PROVENANCE_RANK` keeps a projection below any measurement or published
    result.
    """
    if target.spec_peak_gflops is None and target.memory_bandwidth_gbs is None:
        raise DerivationRefused(
            f"{target.key} publishes neither a peak nor a bus width, so there "
            f"is nothing to apply an achieved fraction to. Leave it "
            f"UNAVAILABLE rather than inventing a figure.")

    efficiency = anchor.compute_efficiency
    if efficiency is None:
        raise DerivationRefused(
            f"the anchor {anchor.chip_key} has no published peak recorded, so "
            f"its achieved fraction is unknown and nothing can be projected "
            f"from it")

    notes: list[str] = [
        f"projected across a generation boundary: {anchor.chip_key} "
        f"({anchor.gemm_fp16_gflops:.0f} GFLOP/s measured over {anchor.runs} "
        f"runs) reaches {efficiency:.0%} of its published peak and "
        f"{anchor.bandwidth_efficiency:.0%} of its published bus. Those "
        f"fractions are applied to {target.key}'s published figures; no "
        f"per-core rate crosses the boundary.",
        f"{target.key} figures sourced as: {target.source}.",
    ]

    compute = None
    if target.spec_peak_gflops is not None:
        compute = target.spec_peak_gflops * efficiency
        if target.dies > 1:
            hops = interconnect_hops(target.dies)
            compute *= multi_die_efficiency(target.dies)
            notes.append(
                f"{target.dies}-die package: {hops} worst-case crossing"
                f"{'s' if hops > 1 else ''} applied on top of the projection.")

    bandwidth = None
    if target.memory_bandwidth_gbs is not None:
        bandwidth = target.memory_bandwidth_gbs * anchor.bandwidth_efficiency

    if target.family != anchor_family(anchor):
        notes.append(
            f"a new generation may extract its silicon better or worse than "
            f"the {anchor_family(anchor)} stack did. Treat this as a magnitude "
            f"check until {target.key} is measured or published.")

    notes.append(
        f"{anchor.compute_unit.upper()} scope only, carried from the anchor. "
        f"The Neural Engine is not measured, modelled or included.")

    return DerivedDevice(
        key=target.key,
        gemm_fp16_gflops=compute if compute is not None else 0.0,
        memory_bandwidth_gbs=bandwidth if bandwidth is not None else 0.0,
        max_memory_gb=target.max_memory_gb or 0.0,
        gpu_cores=target.gpu_cores or 0,
        provenance=PROJECTED,
        anchor_key=anchor.chip_key,
        compute_unit=anchor.compute_unit,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class ProjectionScore:
    """How well a cross-generation projection matched a real measurement."""

    target_key: str
    predicted_gflops: float
    measured_gflops: float
    predicted_bandwidth_gbs: float
    measured_bandwidth_gbs: float
    #: measured / predicted. Above 1 means the projection was conservative.
    compute_ratio: float
    bandwidth_ratio: float
    holds: bool
    tolerance: float
    notes: tuple[str, ...] = ()

    def public_dict(self) -> dict:
        return {
            "target": self.target_key,
            "predicted_gflops": round(self.predicted_gflops, 1),
            "measured_gflops": round(self.measured_gflops, 1),
            "compute_ratio": round(self.compute_ratio, 3),
            "predicted_bandwidth_gbs": round(self.predicted_bandwidth_gbs, 1),
            "measured_bandwidth_gbs": round(self.measured_bandwidth_gbs, 1),
            "bandwidth_ratio": round(self.bandwidth_ratio, 3),
            "holds": self.holds,
            "tolerance": self.tolerance,
            "notes": list(self.notes),
        }


def validate_projection(anchor: Measurement, target: PublishedPart,
                        measured: Measurement, *,
                        tolerance: float = 0.20) -> ProjectionScore:
    """Score a cross-generation projection against a measurement of the target.

    With two Apple chips from different generations, project from the anchor
    onto the other chip using only its published figures, then measure it and
    compare. Direction does not matter. If the projection is close, the method
    can be used for newer chips; if not, it needs widening or dropping.

    ``tolerance`` is loose on purpose: this is a magnitude check, not a
    calibration.
    """
    if not 0 < tolerance < 1:
        raise ValueError("tolerance must be a fraction between 0 and 1")
    if anchor.compute_unit != measured.compute_unit:
        raise DerivationRefused(
            f"cannot score a {anchor.compute_unit} projection against a "
            f"{measured.compute_unit} measurement. They are different "
            f"architectures on the same die, and agreement or disagreement "
            f"between them would mean nothing.")

    predicted = project(anchor, target)
    if measured.gemm_fp16_gflops <= 0 or measured.memory_bandwidth_gbs <= 0:
        raise DerivationRefused(
            "a projection cannot be scored against a measurement of zero")

    compute_ratio = measured.gemm_fp16_gflops / predicted.gemm_fp16_gflops
    bandwidth_ratio = (measured.memory_bandwidth_gbs
                       / predicted.memory_bandwidth_gbs)
    within = (abs(compute_ratio - 1) <= tolerance
              and abs(bandwidth_ratio - 1) <= tolerance)

    notes = [
        f"projected from {anchor.chip_key} using published {target.key} "
        f"figures only; no {target.key} measurement fed the prediction.",
        f"compute came in {compute_ratio:.2f}x the projection, bandwidth "
        f"{bandwidth_ratio:.2f}x, against a {tolerance:.0%} tolerance.",
    ]
    if within:
        notes.append(
            "the method held on this pair, so it can be used as a rough "
            "estimate for chips that have not been measured.")
    else:
        notes.append(
            "the method did not hold on this pair. Widen the PROJECTED "
            "uncertainty or stop using it.")
    if target.dies > 1:
        notes.append(
            f"{target.key} is a {target.dies}-die part, so this also bounds "
            f"the interconnect derate: any shortfall against the projection "
            f"includes the crossing cost, which is otherwise unmeasured.")
    return ProjectionScore(
        target_key=target.key,
        predicted_gflops=predicted.gemm_fp16_gflops,
        measured_gflops=measured.gemm_fp16_gflops,
        predicted_bandwidth_gbs=predicted.memory_bandwidth_gbs,
        measured_bandwidth_gbs=measured.memory_bandwidth_gbs,
        compute_ratio=compute_ratio,
        bandwidth_ratio=bandwidth_ratio,
        holds=within,
        tolerance=tolerance,
        notes=tuple(notes),
    )


def published_part(key: str, family: str, spec: ChipSpec, *,
                   source: str = "vendor published") -> PublishedPart:
    """A `PublishedPart` assembled from a family table and the published peak."""
    return PublishedPart(
        key=key,
        family=family,
        spec_peak_gflops=PUBLISHED_PEAK_GFLOPS.get(key),
        memory_bandwidth_gbs=spec.memory_bandwidth_gbs,
        max_memory_gb=spec.max_memory_gb,
        gpu_cores=spec.gpu_cores,
        dies=spec.dies,
        actively_cooled=spec.actively_cooled,
        source=source,
    )


def anchor_family(anchor: Measurement) -> str:
    """The generation the anchor belongs to, from the family table."""
    spec = M2_FAMILY.get(anchor.chip_key)
    return spec.family if spec else anchor.chip_key.upper()


def best(*candidates: tuple[str, float | None]) -> tuple[str, float | None]:
    """Pick the best-sourced of several figures for the same quantity.

    ``candidates`` are ``(provenance, value)``. Measured wins, then published,
    then derived. ``None`` never wins.
    """
    usable = [(p, v) for p, v in candidates if v is not None]
    if not usable:
        return ("UNAVAILABLE", None)
    return min(usable, key=lambda pair: PROVENANCE_RANK.get(pair[0], 99))


#: The M2 measurement: three preflight-validated runs, 0.3% spread.
MEASURED_M2 = Measurement(
    chip_key="m2",
    # 8 GPU cores on this machine. This is the divisor for the whole family.
    gpu_cores=8,
    gemm_fp16_gflops=2583.2,
    memory_bandwidth_gbs=75.7,
    spec_bandwidth_gbs=100.0,
    # 8-core peak: 0.36 TFLOPS per core x 8. The catalogue's 3.6 TFLOPS is
    # the 10-core part.
    spec_peak_gflops=2880.0,
    runs=3,
)


#: The M1 Ultra measurement: a 48-core Mac Studio, three accepted runs on
#: 9 Dec 2026 (MLX 0.32.2, macOS 27.2), 0.5% spread on fp16 GEMM. It held
#: 99.8% of this rate over 15 minutes at full load.
#:
#: The M2-based projection predicted 12,714 GFLOP/s, within 11% of this, so
#: projecting compute across generations holds. It predicted 606 GB/s of
#: bandwidth against 262 GB/s read here. The probe sums a 128 MiB buffer,
#: about 0.5 ms per pass on this chip, which is too short to fill an
#: 800 GB/s bus, so the bandwidth reading is not used until the probe is
#: rerun at a larger size.
MEASURED_M1_ULTRA = Measurement(
    chip_key="m1-ultra",
    gpu_cores=48,
    gemm_fp16_gflops=11292.3,
    memory_bandwidth_gbs=262.3,
    spec_bandwidth_gbs=800.0,
    # 48-core peak: the catalogue's 21 TFLOPS is the 64-core part.
    spec_peak_gflops=21000.0 * 48 / 64,
    runs=3,
    bandwidth_trusted=False,
)

#: The M5 measurement: a 10-core, 16 GB MacBook Pro, three accepted runs on
#: 24 Dec 2026 (MLX 0.32.2, macOS 27.3), 0.2% spread between runs on fp16
#: GEMM. It held 13,284 GFLOP/s over 15 minutes at full load, drawing 25.9 W
#: by Apple's own estimate for the CPU, GPU and Neural Engine. That leaves out
#: memory and everything else in the laptop.
#:
#: No ``spec_peak_gflops``: Apple does not publish one.
MEASURED_M5 = Measurement(
    chip_key="m5",
    gpu_cores=10,
    gemm_fp16_gflops=13250.5,
    memory_bandwidth_gbs=110.8,
    spec_bandwidth_gbs=153.0,
    runs=3,
)

#: Every part measured here, by catalogue key.
MEASURED_ANCHORS: dict[str, Measurement] = {
    anchor.chip_key: anchor for anchor in (MEASURED_M2, MEASURED_M1_ULTRA,
                                             MEASURED_M5)
}
