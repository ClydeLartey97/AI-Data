"""Split jobs into sections and place each section in its own time window.

A job is cut into sections. Each section has a time estimate and an energy
coefficient: its average power divided by the job's average power. The
coefficients are relative to the job's other sections, and the sections
always add up to the job's total energy. Sections are also ranked by energy,
1 being the heaviest.

How a job may be split comes from its flags in `core/workload_types.py`:

- whole: not splittable. One section, placed as one block, as today.
- chain: checkpointable only (training, or HPC with checkpoints that is not
  MPI-coupled). Sections keep their order and the job can only pause between
  them, at a checkpoint. Resuming after a pause can cost restart time.
- free: interruptible or parallelisable (inference, rendering, data
  processing). Sections can run in any order. Pipeline stages still run in
  order.

A job's sections never overlap each other, because the job's power figure is
for one set of hardware. Running sections side by side would need more
hardware than the job describes. Separate jobs can overlap within the site's
power limit.

Where the power varies inside a job comes from a phase profile. Each
workload type has a default profile (for training: data preparation low,
training high, evaluation medium). These defaults are ESTIMATED from the
usual shape of such work, not measured. A caller can supply its own profile.

Placement ranks windows by price, with carbon breaking ties, so the heaviest
sections land in the cheapest hours. `objective="carbon"` ranks by carbon
first instead. When the site has its own generation, a window's price is what
the power would cost there: generation left over after the site's base load
and the jobs already placed, then grid power. Battery power is left out while
placing and counted in the final totals. A chain is placed exactly with a dynamic
programme over (section, start slot). A free job is placed exactly too when it has
few enough different sections. A larger one starts from a good order and is
improved a few sections at a time, which `scripts/check_sections.py` compares with
the true best. Jobs are placed one after another in dependency and priority
order, so a schedule with several jobs is not exact overall. To
make sure splitting never does worse than not splitting, each job is also
placed whole and the cheaper of the two is kept. The finished schedules are
then improved one job at a time, and compared with an all-whole schedule.

With `power_levels`, the power each section runs at is chosen together with
its time slot. A section at 70% power takes longer but uses less energy, so
the planner turns power down where the deadline leaves room and keeps full
power where time is short or electricity is nearly free. How much a limit
slows a section comes from the curves in `core/power_modes.py`, one per
phase, which are ESTIMATED. Power is only turned down when that makes the
whole schedule cheaper, so the result never costs more than timing alone.
Starts are then on a 15-second grid, because a slowed section rarely ends
on the half hour.

When a candidate has a `hardware_cost_per_hour`, plans rank on electricity plus
the worth of the hardware's time until the job finishes. A job then waits or
slows down only when the electricity saved is worth more than the extra time.

With `keep_running` a job starts as soon as it can and never pauses. Only its
power changes: more in cheap hours, less in expensive ones. It suits
work whose sections have a fixed order, such as training, where there is
nothing to move around. It takes longer than full power, within the deadline.

With `price_limit` a job runs whenever the grid price is at or below the limit
and is idle above it. It still pauses only where it can, and pays the restart
time. The deadline comes first: if the limit leaves too few hours, the lowest
limit that finishes in time is used instead.

`section_count` sets how many sections a job is cut into, from 1 up to a
limit worked out from the job (`section_limit`). Every change of power in the
job's profile gets its own section, however small, down to one minute. Steady
work is then cut further, to ten minutes at the shortest: prices change every
half hour, so finer cuts of steady work would find nothing new. An ordered job
can change power at any cut, but can only pause at a checkpoint or where one
phase ends and the next begins.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from itertools import permutations

import numpy as np

from core import power_modes
from core.energy import EnergyDispatchResult, SiteEnergyProfile, dispatch_energy
from core.planner import PERIOD_HOURS, PlanningCandidate
from core.portfolio import (PortfolioJob, PortfolioPolicy, _dependency_order,
                            hardware_costs)
from core.workload_types import (Flexibility, WorkloadSpec, WorkloadType,
                                 definition, to_portfolio_job)

#: Most sections one job is cut into. Longer jobs get longer sections.
MAX_SECTIONS = 48

#: Default section length for free jobs: one half-hour price period.
FREE_SECTION_HOURS = PERIOD_HOURS

#: Times each job is tried again once a full schedule exists.
IMPROVE_PASSES = 2

OBJECTIVES = frozenset({"cost", "carbon"})

#: Most jobs in a schedule for every two of them to be tried again together.
MOST_PAIRED = 4

#: Start times per half-hour slot when sections can run at lower power.
TICKS_PER_SLOT = 120
TICK_HOURS = PERIOD_HOURS / TICKS_PER_SLOT

#: Most work the exact placement of a free job may take, in ticks looked at.
EXACT_WORK = 20_000_000

#: The same for improving a larger free job, a few sections at a time.
IMPROVE_WORK = 20_000_000

#: The least work for each job in a long queue. It is enough to try every section
#: again on its own a few times.
LEAST_WORK = 3_000_000

#: Sections lifted out together while improving.
LIFTED = 5

#: Later finishes tried for a free job when hardware time has a cost, in hours
#: after its earliest possible finish.
FINISH_OFFSETS = (0, .5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48)

#: Most sections a job can be cut into when a count is asked for. Only jobs
#: longer than two days reach it, and their shortest section grows instead.
MOST_COUNTED = 288

#: Shortest section steady work is cut into, in minutes.
SHORTEST_STEADY_MINUTES = 10

#: Phases closer in power than this share are treated as the same.
SAME_POWER = 0.01

_PERIOD = timedelta(hours=PERIOD_HOURS)
_EPS = 1e-9


class SplitMode(str, Enum):
    WHOLE = "whole"
    CHAIN = "chain"
    FREE = "free"


@dataclass(frozen=True)
class Phase:
    """One part of a job's run. `share` is its share of the run time and
    `coefficient` its power relative to the other phases. Both are
    normalised, so only their ratios matter."""

    label: str
    share: float
    coefficient: float
    #: Which curve in `core/power_modes.py` says how a power limit slows
    #: this phase. None uses the workload type's own.
    power_profile: str | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("a phase needs a label")
        if (self.power_profile is not None
                and self.power_profile not in power_modes.CURVES):
            raise ValueError("a phase's power profile must be one of "
                             f"{sorted(power_modes.CURVES)}")
        for name in ("share", "coefficient"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"phase {name} must be finite and positive")


def _phases(*rows: tuple) -> tuple[Phase, ...]:
    return tuple(Phase(*row) for row in rows)


#: Default phase profiles. ESTIMATED from the usual shape of each kind of
#: work, not measured. They only set how power is shared out inside a job;
#: the job's total energy stays what the caller gave.
DEFAULT_PROFILES: dict[WorkloadType, tuple[Phase, ...]] = {
    WorkloadType.AI_TRAINING: _phases(
        ("data preparation", 0.05, 0.35, "mixed"),
        ("training", 0.85, 1.0),
        ("evaluation", 0.10, 0.6, "mixed"),
    ),
    WorkloadType.AI_INFERENCE: _phases(
        ("model load", 0.03, 0.3, "mixed"),
        ("batch inference", 0.97, 1.0),
    ),
    WorkloadType.RENDERING: _phases(
        ("scene load", 0.05, 0.4, "mixed"),
        ("render", 0.90, 1.0),
        ("encode and write", 0.05, 0.5, "mixed"),
    ),
    WorkloadType.HPC: _phases(
        ("setup", 0.05, 0.5, "mixed"),
        ("solve", 0.90, 1.0),
        ("write results", 0.05, 0.4, "mixed"),
    ),
    WorkloadType.DATA_PROCESSING: _phases(
        ("extract", 0.30, 0.6),
        ("transform", 0.50, 1.0),
        ("load", 0.20, 0.7),
    ),
    WorkloadType.BATCH: _phases(("run", 1.0, 1.0)),
    WorkloadType.CUSTOM: _phases(("run", 1.0, 1.0)),
}

#: The curve for phases that do not name one.
POWER_PROFILES: dict[WorkloadType, str] = {
    WorkloadType.AI_TRAINING: "compute_bound",
    WorkloadType.AI_INFERENCE: "memory_bound",
    WorkloadType.RENDERING: "compute_bound",
    WorkloadType.HPC: "compute_bound",
}

PROFILE_PROVENANCE = "ESTIMATED"


def split_mode(flexibility: Flexibility, attributes: dict | None = None
               ) -> SplitMode:
    """How the flags let a job be split."""
    attributes = attributes or {}
    if flexibility.interruptible or flexibility.parallelisable:
        return SplitMode.FREE
    if flexibility.checkpointable:
        # An MPI-coupled run cannot be split across time windows, and a
        # checkpoint interval of zero means the run cannot be interrupted.
        if attributes.get("mpi_coupled"):
            return SplitMode.WHOLE
        interval = attributes.get("checkpoint_interval_hours")
        if interval is not None and interval <= 0:
            return SplitMode.WHOLE
        return SplitMode.CHAIN
    return SplitMode.WHOLE


@dataclass(frozen=True)
class SplitSettings:
    workload_type: WorkloadType
    mode: SplitMode
    #: Section length. For a chain this is the checkpoint interval.
    section_hours: float
    phases: tuple[Phase, ...]
    #: "type default" or "supplied".
    profile_source: str = "type default"
    profile_provenance: str = PROFILE_PROVENANCE
    #: Time lost each time a chain resumes after a pause, at the job's
    #: average power: reloading the checkpoint and warming back up.
    restart_hours: float = 0.0
    #: Pipeline stages of a free job. Stages run in order.
    stage_count: int = 1
    #: How many sections to cut the job into, held to `section_limit`. None
    #: cuts by `section_hours` instead.
    section_count: int | None = None
    #: False for hardware with no power limit setting, such as Apple chips.
    #: Its sections stay at full power and only their timing changes.
    power_adjustable: bool = True
    #: Start as soon as possible and never pause, so only power changes.
    keep_running: bool = False
    #: Run as soon as possible while the grid price, per MWh, is at or below
    #: this, and stay idle while it is above.
    price_limit: float | None = None

    @property
    def can_move(self) -> bool:
        """Whether the job's sections can run in a different order."""
        return self.mode is SplitMode.FREE

    def __post_init__(self) -> None:
        if not self.phases:
            raise ValueError("a profile needs at least one phase")
        for name in ("section_hours", "restart_hours"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.mode is not SplitMode.WHOLE and self.section_hours <= 0:
            raise ValueError("section_hours must be positive to split a job")
        if self.section_count is not None and (
                isinstance(self.section_count, bool)
                or not isinstance(self.section_count, int)
                or self.section_count < 1):
            raise ValueError("section_count must be a whole number of at least 1")
        if (isinstance(self.stage_count, bool)
                or not isinstance(self.stage_count, int)
                or self.stage_count < 1):
            raise ValueError("stage_count must be a whole number of at least 1")
        if self.price_limit is not None:
            if (isinstance(self.price_limit, bool)
                    or not isinstance(self.price_limit, (int, float))
                    or not math.isfinite(self.price_limit)):
                raise ValueError("price_limit must be a finite number")
            if self.keep_running:
                raise ValueError("price_limit and keep_running cannot both be set")


def settings_for(workload_type: WorkloadType | str,
                 flexibility: Flexibility | None = None, *,
                 attributes: dict | None = None,
                 section_hours: float | None = None,
                 phases: tuple[Phase, ...] | list[Phase] | None = None,
                 profile_provenance: str = PROFILE_PROVENANCE,
                 restart_hours: float = 0.0,
                 mode: SplitMode | None = None,
                 section_count: int | None = None,
                 power_adjustable: bool = True,
                 keep_running: bool = False) -> SplitSettings:
    """Split settings for a workload type, from its flags and fields.

    `phases` replaces the type's default profile. A profile typed in by a
    user is still ESTIMATED unless the caller says it was measured.
    """
    entry = definition(workload_type)
    attributes = attributes or {}
    flexibility = flexibility or entry.default_flexibility
    resolved = mode or split_mode(flexibility, attributes)
    if section_hours is None:
        if resolved is SplitMode.CHAIN:
            section_hours = attributes.get("checkpoint_interval_hours") or 1.0
        else:
            section_hours = FREE_SECTION_HOURS
    stage_count = int(attributes.get("stage_count") or 1)
    supplied = phases is not None
    return SplitSettings(
        workload_type=entry.type,
        mode=resolved,
        section_hours=float(section_hours),
        phases=tuple(phases) if supplied else DEFAULT_PROFILES[entry.type],
        profile_source="supplied" if supplied else "type default",
        profile_provenance=profile_provenance if supplied else PROFILE_PROVENANCE,
        restart_hours=float(restart_hours),
        stage_count=stage_count if resolved is SplitMode.FREE else 1,
        section_count=section_count,
        power_adjustable=power_adjustable,
        keep_running=keep_running,
    )


@dataclass(frozen=True)
class Section:
    index: int
    label: str
    hours: float
    #: Average power relative to the job's average power.
    coefficient: float
    it_power_kw: float
    #: Sections in a later stage start after every section of the stage
    #: before. In a chain every section is its own stage.
    stage: int
    #: 1 is the heaviest section of the job by energy.
    rank: int = 0
    power_profile: str = "mixed"
    #: Accelerator power limit as a fraction of full power. `hours` and
    #: `it_power_kw` already include its effect. `coefficient` and `rank`
    #: always describe the section at full power.
    power_level: float = 1.0
    #: Whether an ordered job may pause just before this section.
    can_pause: bool = True

    @property
    def it_energy_kwh(self) -> float:
        return self.it_power_kw * self.hours


def _round_up_periods(hours: float) -> float:
    return max(1, math.ceil(hours / PERIOD_HOURS - _EPS)) * PERIOD_HOURS


def _cut(total: float, length: float) -> list[float]:
    """Cut `total` hours into pieces of `length`, the last one shorter."""
    pieces = []
    left = total
    while left > _EPS:
        piece = min(length, left)
        pieces.append(piece)
        left -= piece
    return pieces or [total]


def _steady_parts(runtime_hours: float, settings: SplitSettings
                  ) -> list[tuple[int, int, float, int]]:
    """The job as stretches of steady power: (first minute, last minute,
    coefficient, stage). Neighbouring phases with the same power are joined."""
    minutes = max(1, math.ceil(runtime_hours * 60 - _EPS))
    share_total = sum(phase.share for phase in settings.phases)
    edges: list[tuple[int, float]] = []
    position = 0.0
    for phase in settings.phases:
        edges.append((round(position * minutes), phase.coefficient))
        position += phase.share / share_total
    parts: list[tuple[int, int, float]] = []
    for (start, power), end in zip(edges, [e[0] for e in edges[1:]] + [minutes]):
        if end <= start:
            continue  # under a minute
        if parts and abs(parts[-1][2] - power) <= SAME_POWER * max(parts[-1][2], power):
            parts[-1] = parts[-1][0], end, parts[-1][2]
        else:
            parts.append((start, end, power))
    stages = settings.stage_count if settings.mode is SplitMode.FREE else 1
    limits = [round(minutes * stage / stages) for stage in range(stages + 1)]
    return [(max(start, low), min(end, high), power, stage)
            for stage, (low, high) in enumerate(zip(limits, limits[1:]))
            for start, end, power in parts if min(end, high) > max(start, low)]


def _shortest(parts) -> int:
    minutes = parts[-1][1]
    room = max(1, MOST_COUNTED - len(parts))
    return max(SHORTEST_STEADY_MINUTES, math.ceil(minutes / room))


def section_limit(runtime_hours: float, settings: SplitSettings) -> int:
    """The most sections this job can usefully be cut into."""
    if settings.mode is SplitMode.WHOLE:
        return 1
    parts = _steady_parts(runtime_hours, settings)
    shortest = _shortest(parts)
    return min(MOST_COUNTED, sum(max(1, (end - start) // shortest)
                                 for start, end, _, _ in parts))


def power_steps(runtime_hours: float, settings: SplitSettings) -> int:
    """How many stretches of different power the job's profile has."""
    return len(_steady_parts(runtime_hours, settings))


def _counted_pieces(runtime_hours: float, settings: SplitSettings
                    ) -> list[tuple[float, int, bool]]:
    """(hours, stage, can pause before) for `section_count` sections."""
    parts = _steady_parts(runtime_hours, settings)
    count = min(settings.section_count, section_limit(runtime_hours, settings))
    phase_edges = {part[0] for part in parts}
    # Too few sections for every change of power: join the neighbours whose
    # power differs least, counting how long each lasts.
    joined = list(parts)
    while len(joined) > count:
        def loss(index: int) -> float:
            a, b = joined[index], joined[index + 1]
            x, y = a[1] - a[0], b[1] - b[0]
            return x * y / (x + y) * (a[2] - b[2]) ** 2
        i = min(range(len(joined) - 1), key=loss)
        a, b = joined[i], joined[i + 1]
        x, y = a[1] - a[0], b[1] - b[0]
        joined[i:i + 2] = [(a[0], b[1], (a[2] * x + b[2] * y) / (x + y), a[3])]
    # Spare sections go to whichever stretch has the longest ones.
    shortest = _shortest(parts)
    pieces = [1] * len(joined)
    for _ in range(count - len(joined)):
        open_ = [i for i, (start, end, _, _) in enumerate(joined)
                 if (end - start) / (pieces[i] + 1) >= shortest]
        if not open_:
            break
        longest = max(open_, key=lambda i: ((joined[i][1] - joined[i][0]) / pieces[i], -i))
        pieces[longest] += 1
    checkpoint = max(1, round(settings.section_hours * 60))
    cuts: list[tuple[int, int]] = []
    for (start, end, _, stage), number in zip(joined, pieces):
        length = (end - start) / number
        inner = [start + round(length * k) for k in range(1, number)]
        # Move cuts onto checkpoints where one is near, so the job can pause.
        for mark in range(checkpoint * (start // checkpoint + 1), end, checkpoint):
            if not inner:
                break
            near = min(range(len(inner)), key=lambda i: abs(inner[i] - mark))
            if inner[near] % checkpoint and abs(inner[near] - mark) <= length / 2:
                low = inner[near - 1] if near else start
                high = inner[near + 1] if near + 1 < len(inner) else end
                if low < mark < high:
                    inner[near] = mark
        cuts += [(cut, stage) for cut in [start, *inner]]
    ends = [cut for cut, _ in cuts[1:]] + [None]
    return [((runtime_hours if end is None else end / 60) - start / 60, stage,
             settings.mode is SplitMode.FREE or start in phase_edges
             or start % checkpoint == 0)
            for (start, stage), end in zip(cuts, ends)]


def split_sections(runtime_hours: float, it_power_kw: float,
                   settings: SplitSettings) -> tuple[Section, ...]:
    """Cut one run into sections with a time and an energy coefficient.

    `it_power_kw` is the job's average power. The coefficients are scaled so
    the sections add up to `it_power_kw * runtime_hours` exactly.
    """
    if runtime_hours <= 0 or not math.isfinite(runtime_hours):
        raise ValueError("runtime_hours must be finite and positive")
    if it_power_kw < 0 or not math.isfinite(it_power_kw):
        raise ValueError("it_power_kw must be finite and non-negative")

    if settings.mode is SplitMode.WHOLE:
        label = max(settings.phases, key=lambda p: p.share).label
        return (Section(0, label, runtime_hours, 1.0, it_power_kw, 0, 1,
                        POWER_PROFILES.get(settings.workload_type, "mixed")),)

    length = _round_up_periods(settings.section_hours)
    if math.ceil(runtime_hours / length - _EPS) > MAX_SECTIONS:
        length = _round_up_periods(runtime_hours / MAX_SECTIONS)

    # (hours, stage) for each section, in run order.
    pieces: list[tuple[float, int]] = []
    pauses = None
    if settings.section_count is not None:
        counted = _counted_pieces(runtime_hours, settings)
        pauses = [pause for _, _, pause in counted]
        pieces = [(hours, index if settings.mode is SplitMode.CHAIN else stage)
                  for index, (hours, stage, _) in enumerate(counted)]
    elif settings.mode is SplitMode.FREE and settings.stage_count > 1:
        stage_hours = runtime_hours / settings.stage_count
        per_stage = max(1, MAX_SECTIONS // settings.stage_count)
        stage_length = length
        if math.ceil(stage_hours / stage_length - _EPS) > per_stage:
            stage_length = _round_up_periods(stage_hours / per_stage)
        for stage in range(settings.stage_count):
            pieces += [(hours, stage) for hours in _cut(stage_hours, stage_length)]
    elif settings.mode is SplitMode.CHAIN:
        pieces = [(hours, index)
                  for index, hours in enumerate(_cut(runtime_hours, length))]
    else:
        pieces = [(hours, 0) for hours in _cut(runtime_hours, length)]

    # Lay the phase profile over the run and average it over each section.
    share_total = sum(phase.share for phase in settings.phases)
    bounds = []
    position = 0.0
    for phase in settings.phases:
        width = phase.share / share_total * runtime_hours
        bounds.append((position, position + width, phase))
        position += width

    default_curve = POWER_PROFILES.get(settings.workload_type, "mixed")
    curves = {phase.label: phase.power_profile or default_curve
              for phase in settings.phases}
    raw: list[tuple[float, str]] = []
    start = 0.0
    for hours, _ in pieces:
        end = start + hours
        weighted = 0.0
        best_label, best_overlap = settings.phases[0].label, -1.0
        for low, high, phase in bounds:
            overlap = max(0.0, min(end, high) - max(start, low))
            weighted += overlap * phase.coefficient
            if overlap > best_overlap + _EPS:
                best_label, best_overlap = phase.label, overlap
        raw.append((weighted / hours, best_label))
        start = end

    scale = runtime_hours / sum(value * hours
                                for (value, _), (hours, _) in zip(raw, pieces))
    sections = [
        Section(index, label, hours, value * scale,
                it_power_kw * value * scale, stage)
        for index, ((value, label), (hours, stage))
        in enumerate(zip(raw, pieces))
    ]
    order = sorted(sections, key=lambda s: (-s.it_energy_kwh, s.index))
    ranks = {section.index: rank for rank, section in enumerate(order, 1)}
    return tuple(
        Section(s.index, s.label, s.hours, s.coefficient, s.it_power_kw,
                s.stage, ranks[s.index], curves[s.label],
                can_pause=pauses is None or pauses[s.index])
        for s in sections
    )


# --------------------------------------------------------------------------
# jobs and results
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SectionedJob:
    job: PortfolioJob
    settings: SplitSettings

    @property
    def job_id(self) -> str:
        return self.job.job_id


def sectioned_job(spec: WorkloadSpec, candidates, *,
                  section_hours: float | None = None,
                  phases: tuple[Phase, ...] | list[Phase] | None = None,
                  restart_hours: float = 0.0) -> SectionedJob:
    """Turn one workload into a job the section planner takes."""
    return SectionedJob(
        to_portfolio_job(spec, candidates),
        settings_for(spec.type, spec.flexibility, attributes=spec.attributes,
                     section_hours=section_hours, phases=phases,
                     restart_hours=restart_hours),
    )


@dataclass(frozen=True)
class PlacedSection:
    section: Section
    start_time: datetime
    finish_time: datetime
    #: True when this section starts after a pause, so it pays restart time.
    resumed: bool
    restart_hours: float
    facility_energy_kwh: float
    cost: float
    carbon_kg: float

    @property
    def average_price(self) -> float:
        """Price paid per MWh over this section."""
        if self.facility_energy_kwh <= 0:
            return 0.0
        return self.cost / self.facility_energy_kwh * 1000.0


@dataclass
class SectionedJobPlan:
    job: PortfolioJob
    candidate: PlanningCandidate
    settings: SplitSettings
    #: The mode actually used. A job that could split may still be placed
    #: whole when that is cheaper or when the split did not fit.
    mode_used: SplitMode
    method: str
    sections: list[PlacedSection]
    #: The price the job stayed at or below. Above `settings.price_limit` when
    #: the deadline needed more hours.
    price_limit_used: float | None = None
    #: Nothing cheaper exists for this job with the others where they are.
    proven: bool = False

    @property
    def start_time(self) -> datetime:
        return min(item.start_time for item in self.sections)

    @property
    def finish_time(self) -> datetime:
        return max(item.finish_time for item in self.sections)

    @property
    def cost(self) -> float:
        return sum(item.cost for item in self.sections)

    @property
    def carbon_kg(self) -> float:
        return sum(item.carbon_kg for item in self.sections)

    @property
    def facility_energy_kwh(self) -> float:
        return sum(item.facility_energy_kwh for item in self.sections)

    @property
    def restarts(self) -> int:
        return sum(1 for item in self.sections if item.resumed)


@dataclass
class SectionedResult:
    plans: list[SectionedJobPlan]
    unscheduled_job_ids: list[str]
    rejected: dict[str, str]
    objective: str
    total_energy_kwh: float
    total_cost: float
    total_carbon_kg: float
    #: The same jobs placed whole by the same method, for comparison.
    whole_total_cost: float
    whole_total_carbon_kg: float
    whole_total_energy_kwh: float
    #: False when keeping every job whole was better, so nothing was split.
    split_used: bool
    #: The best schedule with every section at full power, so the saving from
    #: timing can be told apart from the saving from lower power. None when
    #: the jobs only fit at lower power.
    timing_total_cost: float | None = None
    timing_total_carbon_kg: float | None = None
    timing_total_energy_kwh: float | None = None
    #: The power levels that could be chosen. Empty means full power only.
    power_levels: tuple[float, ...] = ()
    energy_dispatches: tuple[EnergyDispatchResult, ...] = ()
    #: Jobs are placed one after another, so this is never a proof of the
    #: best schedule across jobs.
    exact: bool = False
    notes: list[str] = field(default_factory=list)
    #: False when the plan ranked on price alone. Carbon totals are then 0
    #: and mean nothing.
    carbon_available: bool = True
    #: Worth of the hardware's time, by job and in all. Not in `total_cost`.
    hardware_cost: dict[str, float] = field(default_factory=dict)
    whole_total_hardware_cost: float = 0.0
    timing_total_hardware_cost: float | None = None

    @property
    def total_hardware_cost(self) -> float:
        return sum(self.hardware_cost.values())

    @property
    def completed_utility(self) -> float:
        return sum(plan.job.utility for plan in self.plans)


# --------------------------------------------------------------------------
# placement
# --------------------------------------------------------------------------

@dataclass
class _Grid:
    """One candidate's grid series, laid out for quick window checks."""

    candidate: PlanningCandidate
    stamps: list[datetime]
    prices: list[float | None]
    carbons: list[float | None]
    pues: list[float]
    base: list[float]
    limits: list[float]
    #: run[t] is how many slots from t onward are 30 minutes apart.
    run: list[int]
    #: No carbon figures, so carbon counts as nothing.
    price_only: bool = False
    #: For each slot, the power left for jobs after the base load, in the
    #: order the site uses it: (kWh, cost per kWh, gCO2 per kWh). None when
    #: there is no site profile, and everything comes from the grid.
    supply: list[list[tuple[float, float, float]]] | None = None

    @property
    def site(self) -> tuple[str, str]:
        return self.candidate.market, self.candidate.location


def _source_order(source, point, priority: str) -> tuple:
    """The order `dispatch_energy` uses its sources in."""
    cost, carbon = point.cost_per_mwh, point.carbon_g_per_kwh
    if priority == "renewable":
        return (not source.renewable, carbon, cost, source.source_id)
    if priority == "carbon_free":
        return (not source.carbon_free, carbon, cost, source.source_id)
    if priority == "cost":
        return (cost, carbon, source.source_id)
    return (carbon, cost, source.source_id)


def _site_supply(profile: SiteEnergyProfile, stamps: list[datetime]
                 ) -> list[list[tuple[float, float, float]]]:
    points = {source.source_id: {point.timestamp: point for point in source.points}
              for source in profile.sources if source.physical}
    base = {point.timestamp: point.base_load_kw
            for point in profile.facility_points}
    supply = []
    for stamp in stamps:
        available = [(source, points[source.source_id][stamp])
                     for source in profile.sources
                     if source.physical and stamp in points[source.source_id]]
        # Must-take generation is used before anything dispatchable.
        available.sort(key=lambda pair: (
            not pair[0].must_take,
            *_source_order(*pair, profile.dispatch_priority)))
        need = base.get(stamp, 0.0) * PERIOD_HOURS
        left = []
        for source, point in available:
            kwh = (point.firm_available_kw * PERIOD_HOURS
                   * (1 - source.delivery_loss_fraction))
            used = min(need, kwh)
            need -= used
            if kwh - used > _EPS:
                left.append((kwh - used, point.cost_per_mwh / 1000.0,
                             point.carbon_g_per_kwh))
        supply.append(left)
    return supply


def _supply_cost(tiers: list[tuple[float, float, float]], used: float,
                 kwh: float, grid_price: float, grid_carbon: float
                 ) -> tuple[float, float]:
    """Cost and gCO2 of `kwh` more, after `used` kWh of the slot's supply."""
    cost = carbon = 0.0
    for size, price, intensity in tiers:
        if kwh <= _EPS:
            break
        skipped = min(used, size)
        used -= skipped
        take = min(kwh, size - skipped)
        cost += take * price
        carbon += take * intensity
        kwh -= take
    if kwh > _EPS:
        cost += kwh * grid_price
        carbon += kwh * grid_carbon
    return cost, carbon


def _grid(candidate: PlanningCandidate, capacity, profile: SiteEnergyProfile | None,
          price_only: bool = False) -> _Grid:
    series = candidate.series
    stamps = [point.timestamp for point in series]
    pues, base = [], []
    for stamp in stamps:
        pue = candidate.pue
        load = 0.0
        if profile is not None:
            interval = profile.facility_at(stamp)
            if interval.pue is not None:
                pue = interval.pue
            load = interval.base_load_kw
        pues.append(pue)
        base.append(load)
    run = [0] * len(series)
    for index in range(len(series) - 1, -1, -1):
        run[index] = 1 + (run[index + 1] if index + 1 < len(series)
                          and stamps[index + 1] - stamps[index] == _PERIOD else 0)
    return _Grid(candidate, stamps,
                 [point.price for point in series],
                 [point.carbon_intensity for point in series],
                 pues, base, [capacity.limit_at(stamp) for stamp in stamps], run,
                 price_only,
                 None if profile is None else _site_supply(profile, stamps))


@dataclass
class _Window:
    start: int
    #: (slot, facility kWh, peak facility kW) for each slot used.
    slots: list[tuple[int, float, float]]
    finish_time: datetime
    energy: float
    cost: float
    carbon: float
    start_time: datetime


def _window(grid: _Grid, start: int, segments: tuple[tuple[float, float], ...],
            usage: dict, earliest: datetime, latest: datetime,
            offset: float = 0.0, share_supply: bool = False
            ) -> _Window | None:
    """Price one placement of `segments` (hours, IT kW) from slot `start`,
    `offset` hours into it. With `share_supply`, a load that fills part of a
    slot gets only that part of the slot's on-site power, because the job's
    next section may use the rest.

    Returns None if the window leaves the job's time window, runs past the
    grid data, crosses a gap in it, lacks a price or carbon figure, or goes
    over the site's power limit."""
    total = sum(hours for hours, _ in segments)
    periods = max(1, math.ceil((offset + total) / PERIOD_HOURS - _EPS))
    if start + periods > len(grid.stamps) or grid.run[start] < periods:
        return None
    begin = grid.stamps[start] + timedelta(hours=offset)
    finish = begin + timedelta(hours=total)
    if begin < earliest or finish > latest:
        return None

    # Spread the segments over the half-hour slots.
    per_slot_kwh = [0.0] * periods
    per_slot_peak = [0.0] * periods
    per_slot_hours = [0.0] * periods
    position = offset
    for hours, power in segments:
        left = hours
        while left > _EPS:
            slot = min(periods - 1, int(position / PERIOD_HOURS + _EPS))
            room = (slot + 1) * PERIOD_HOURS - position
            take = min(left, room) if room > _EPS else left
            per_slot_kwh[slot] += power * take
            per_slot_hours[slot] += take
            per_slot_peak[slot] = max(per_slot_peak[slot], power)
            position += take
            left -= take

    site = grid.site
    slots, energy, cost, carbon_g = [], 0.0, 0.0, 0.0
    for index in range(periods):
        slot = start + index
        price, intensity = grid.prices[slot], grid.carbons[slot]
        if grid.price_only:
            intensity = 0.0
        if price is None or intensity is None:
            return None
        pue = grid.pues[slot]
        peak = per_slot_peak[index] * pue
        used_kw = usage.get((*site, grid.stamps[slot]), 0.0)
        if grid.base[slot] + used_kw + peak > grid.limits[slot] + _EPS:
            return None
        kwh = per_slot_kwh[index] * pue
        slots.append((slot, kwh, peak))
        energy += kwh
        if grid.supply is None:
            slot_cost, slot_carbon = kwh * price / 1000.0, kwh * intensity
        else:
            part = (min(1.0, per_slot_hours[index] / PERIOD_HOURS)
                    if share_supply else 1.0)
            slot_cost, slot_carbon = (value * part for value in _supply_cost(
                grid.supply[slot], used_kw * PERIOD_HOURS, kwh / part,
                price / 1000.0, intensity))
        cost += slot_cost
        carbon_g += 0.0 if grid.price_only else slot_carbon
    return _Window(start, slots, finish, energy, cost, carbon_g / 1000.0, begin)


def _score(objective: str, cost: float, carbon: float) -> tuple[float, float]:
    return (cost, carbon) if objective == "cost" else (carbon, cost)


def _hours(length: timedelta) -> float:
    return length / timedelta(hours=1)


def _segments(section: Section, resumed: bool, restart_hours: float,
              average_kw: float) -> tuple[tuple[float, float], ...]:
    if resumed and restart_hours > 0:
        return ((restart_hours, average_kw), (section.hours, section.it_power_kw))
    return ((section.hours, section.it_power_kw),)


def _placed(section: Section, window: _Window, grid: _Grid, resumed: bool,
            restart_hours: float) -> PlacedSection:
    return PlacedSection(
        section=section,
        start_time=window.start_time,
        finish_time=window.finish_time,
        resumed=resumed,
        restart_hours=restart_hours if resumed else 0.0,
        facility_energy_kwh=window.energy,
        cost=window.cost,
        carbon_kg=window.carbon,
    )


def _place_chain(grid: _Grid, sections: tuple[Section, ...], restart_hours: float,
                 average_kw: float, usage: dict, earliest: datetime,
                 latest: datetime, objective: str, time_rate: float = 0.0
                 ) -> list[tuple[Section, _Window, bool]] | None:
    """Exact placement of an ordered chain by dynamic programming.

    State: the slot where the previous section ended. A section that starts
    exactly there runs on; one that starts later resumes from a checkpoint
    and pays the restart time first."""
    slots = len(grid.stamps)
    inf = (math.inf, math.inf, math.inf)
    # by_end[e] = (score, back-pointer) for the best placement of the
    # sections so far that ends at slot e.
    previous: list[tuple[tuple, tuple | None]] = [(inf, None)] * (slots + 1)
    history: list[list[tuple[tuple, tuple | None]]] = []

    for position, section in enumerate(sections):
        current: list[tuple[tuple, tuple | None]] = [(inf, None)] * (slots + 1)
        if position:
            # best ending strictly before t, for resumes
            prefix: list[tuple[tuple, int | None]] = []
            best: tuple[tuple, int | None] = (inf, None)
            for end in range(slots + 1):
                prefix.append(best)
                if previous[end][0] < best[0]:
                    best = (previous[end][0], end)
        for start in range(slots):
            choices = []
            if position == 0:
                choices.append((False, (0.0, 0.0, 0.0), None))
            else:
                runs_on = (start > 0 and grid.stamps[start] - grid.stamps[start - 1]
                           == _PERIOD)
                if previous[start][0] < inf:
                    # Ending right before this slot runs on, unless there is
                    # a gap in the grid data, which counts as a pause.
                    choices.append((not runs_on, previous[start][0], start))
                if prefix[start][1] is not None:
                    choices.append((True, prefix[start][0], prefix[start][1]))
            for resumed, so_far, prev_end in choices:
                window = _window(
                    grid, start,
                    _segments(section, resumed, restart_hours, average_kw),
                    usage, earliest, latest)
                if window is None:
                    continue
                cost = window.cost
                if position == len(sections) - 1:
                    cost += time_rate * _hours(window.finish_time - earliest)
                primary, secondary = _score(objective, cost, window.carbon)
                total = (so_far[0] + primary, so_far[1] + secondary,
                         so_far[2] + start)
                end = start + len(window.slots)
                if total < current[end][0]:
                    current[end] = (total, (start, resumed, prev_end, window))
        history.append(current)
        previous = current

    best_end = min(range(slots + 1), key=lambda e: (previous[e][0], e))
    if previous[best_end][0] == inf:
        return None
    placed = []
    end = best_end
    for position in range(len(sections) - 1, -1, -1):
        _, pointer = history[position][end]
        start, resumed, prev_end, window = pointer
        placed.append((sections[position], window, resumed))
        end = prev_end
    placed.reverse()
    return placed


def _place_free(grid: _Grid, sections: tuple[Section, ...], usage: dict,
                earliest: datetime, latest: datetime, objective: str
                ) -> list[tuple[Section, _Window, bool]] | None:
    """Heaviest section first, each into the cheapest window still free.

    Stages run in order. While placing one stage, enough time is held back
    before the deadline for the stages after it."""
    taken: set[int] = set()
    placed: list[tuple[Section, _Window, bool]] = []
    stages = sorted({section.stage for section in sections})
    stage_start = earliest
    for stage in stages:
        members = [s for s in sections if s.stage == stage]
        later = sum(s.hours for s in sections if s.stage > stage)
        stage_latest = latest - timedelta(hours=later)
        stage_finish = stage_start
        for section in sorted(members, key=lambda s: (-s.it_energy_kwh, s.index)):
            best: tuple | None = None
            for start in range(len(grid.stamps)):
                window = _window(grid, start, ((section.hours, section.it_power_kw),),
                                 usage, stage_start, stage_latest)
                if window is None or any(slot in taken for slot, _, _ in window.slots):
                    continue
                key = (*_score(objective, window.cost, window.carbon), start)
                if best is None or key < best[0]:
                    best = (key, window)
            if best is None:
                return None
            window = best[1]
            taken.update(slot for slot, _, _ in window.slots)
            placed.append((section, window, False))
            stage_finish = max(stage_finish, window.finish_time)
        stage_start = stage_finish
    placed.sort(key=lambda item: item[1].start)
    return placed


def _ticks(hours: float) -> int:
    return max(1, math.ceil(hours / TICK_HOURS - _EPS))


def _at_level(section: Section, level: float) -> Section:
    mode = power_modes.power_mode(level, section.power_profile)
    return replace(section, hours=section.hours * mode.runtime_factor,
                   it_power_kw=section.it_power_kw * mode.power_factor,
                   power_level=level)


#: Weights that turn (objective, other measure, start) into one number to
#: sort by. They only break ties.
_TIE_OTHER, _TIE_START = 1e-7, 1e-10


class _TickGrid:
    """The 15-second grid between two times. Prices a steady load at every
    start at once."""

    def __init__(self, grid: _Grid, usage: dict, earliest: datetime,
                 latest: datetime, objective: str) -> None:
        self.grid, self.usage, self.objective = grid, usage, objective
        self.earliest, self.latest = earliest, latest
        origin = grid.stamps[0]
        minute = timedelta(minutes=1)
        slots = np.array([(stamp - origin) / minute for stamp in grid.stamps])
        within = np.arange(TICKS_PER_SLOT) * (TICK_HOURS * 60)
        self.minutes = (slots[:, None] + within).ravel()
        self.size = len(self.minutes)
        self.first_minute = (earliest - origin) / minute
        self.last_minute = (latest - origin) / minute
        #: Ticks with the same number have no gap in the grid data between.
        self.block = np.repeat(np.cumsum(np.concatenate(
            ([0], np.diff(slots) != PERIOD_HOURS * 60))), TICKS_PER_SLOT)
        self.after_gap = np.concatenate(([False], np.diff(self.block) != 0))
        self._rates: dict[float, tuple] = {}
        self._priced: dict[tuple[float, float], tuple[int, np.ndarray]] = {}

    def _running(self, it_kw: float) -> tuple[np.ndarray, np.ndarray]:
        """Running totals of the score and of unusable ticks."""
        key = round(it_kw, 9)
        if key in self._rates:
            return self._rates[key]
        grid = self.grid
        score, blocked = [], []
        for slot, stamp in enumerate(grid.stamps):
            price = grid.prices[slot]
            intensity = 0.0 if grid.price_only else grid.carbons[slot]
            used = self.usage.get((*grid.site, stamp), 0.0)
            kw = it_kw * grid.pues[slot]
            usable = (price is not None and intensity is not None
                      and grid.base[slot] + used + kw <= grid.limits[slot] + _EPS)
            cost = carbon = 0.0
            if usable:
                tiers = grid.supply[slot] if grid.supply is not None else []
                cost, carbon = _supply_cost(
                    tiers, used * PERIOD_HOURS, kw * PERIOD_HOURS,
                    price / 1000.0, intensity)
            primary, other = _score(self.objective, cost, carbon / 1000.0)
            score.append((primary + _TIE_OTHER * other) / TICKS_PER_SLOT)
            blocked.append(not usable)
        found = tuple(np.concatenate(([0.0], np.cumsum(np.repeat(values, TICKS_PER_SLOT))))
                      for values in (score, blocked))
        self._rates[key] = found
        return found

    def price(self, it_kw: float, hours: float) -> tuple[int, np.ndarray]:
        """(ticks used, score at every start). The score is infinite where
        the load cannot run."""
        key = round(it_kw, 9), round(hours, 9)
        if key in self._priced:
            return self._priced[key]
        ticks = _ticks(hours)
        scores = np.full(self.size + 1, np.inf)
        count = self.size - ticks + 1
        if count > 0:
            total, blocked = self._running(it_kw)
            unused = ticks - hours / TICK_HOURS  # of the last tick
            start, end = np.arange(count), np.arange(ticks, self.size + 1)
            value = (total[end] - total[start]
                     - unused * (total[end] - total[end - 1])
                     + _TIE_START * start)
            fits = ((blocked[end] == blocked[start])
                    & (self.block[start] == self.block[end - 1])
                    & (self.minutes[start] >= self.first_minute - 1e-6)
                    & (self.minutes[start] + hours * 60 <= self.last_minute + 1e-6))
            scores[:count] = np.where(fits, value, np.inf)
        self._priced[key] = ticks, scores
        return self._priced[key]

    def at(self, when: datetime) -> int:
        """The first tick at or after a time."""
        minute = (when - self.grid.stamps[0]) / timedelta(minutes=1)
        return int(np.searchsorted(self.minutes, minute - 1e-6))

    def time_cost(self, rate: float, hours: float) -> np.ndarray:
        """Worth of the hardware's time if the job's last section starts at
        each tick."""
        if not rate or self.objective != "cost":
            return np.zeros(self.size + 1)
        return np.append(
            rate * ((self.minutes - self.first_minute) / 60 + hours), 0.0)

    def window(self, start: int, segments) -> _Window | None:
        return _window(self.grid, start // TICKS_PER_SLOT, segments, self.usage,
                       self.earliest, self.latest,
                       (start % TICKS_PER_SLOT) * TICK_HOURS, share_supply=True)


def _place_chain_at_levels(ticks: _TickGrid, sections: tuple[Section, ...],
                           levels: tuple[float, ...], restart_hours: float,
                           average_kw: float, time_rate: float = 0.0,
                           begin: int | None = None,
                           idle: np.ndarray | None = None
                           ) -> list[tuple[Section, _Window, bool]] | None:
    """`_place_chain` on the 15-second grid, with a power level chosen for
    every section too. With `begin`, the job starts at that tick and runs to
    the end without a pause. `idle` is a running total of what waiting costs,
    for a job that should only wait at certain times."""
    size = ticks.size
    wait, waiting = (ticks.price(average_kw, restart_hours) if restart_hours > 0
                     else (0, np.zeros(size + 1)))
    every = np.arange(size + 1)
    gap = np.append(ticks.after_gap, False)
    # best[e]: lowest score of the sections so far, the last ending at tick e.
    best: np.ndarray | None = None
    history = []
    for section in sections:
        options = [_at_level(section, level) for level in levels]
        if best is not None:
            # Lowest score ending before each tick, for a pause. After a gap
            # in the grid data, ending right at the tick counts as well.
            ended = best if idle is None else best - idle
            lowest = np.minimum.accumulate(ended)
            where = np.maximum.accumulate(np.where(ended <= lowest, every, 0))
            before = np.concatenate(([np.inf], lowest[:-1]))
            before_at = np.concatenate(([0], where[:-1]))
            before = np.where(gap, lowest, before)
            before_at = np.where(gap, where, before_at)
        ends = np.full((2 * len(options), size + 1), np.inf)
        for number, option in enumerate(options):
            length, scores = ticks.price(option.it_power_kw, option.hours)
            if length > size:
                continue
            if section is sections[-1]:
                scores = scores + ticks.time_cost(time_rate, option.hours)
            if best is None and begin is not None:
                scores = np.where(every == begin, scores, np.inf)
            if best is None and idle is not None:
                scores = scores + idle
            on = scores if best is None else np.where(gap, np.inf, best + scores)
            ends[2 * number, length:] = on[:size + 1 - length]
            used = wait + length
            if (best is None or begin is not None or not section.can_pause
                    or used > size):
                continue
            count = size + 1 - used
            joined = np.append(ticks.block, -1)
            same = joined[:count] == joined[wait:wait + count]
            ends[2 * number + 1, used:] = np.where(
                same, before[:count] + waiting[:count] + scores[wait:wait + count]
                + (0.0 if idle is None else idle[:count]),
                np.inf)
        choice = np.argmin(ends, axis=0)
        best = ends[choice, every]
        if not np.isfinite(best).any():
            return None
        history.append((choice, options, None if len(history) == 0 else before_at))
    end = int(np.argmin(best))
    placed = []
    for choice, options, before_at in reversed(history):
        number, resumed = divmod(int(choice[end]), 2)
        option, resumed = options[number], bool(resumed)
        start = end - _ticks(option.hours) - (wait if resumed else 0)
        window = ticks.window(start, _segments(option, resumed, restart_hours,
                                               average_kw))
        if window is None:
            return None
        placed.append((option, window, resumed))
        end = int(before_at[start]) if resumed else start
    placed.reverse()
    return placed


def _place_exactly(ticks: _TickGrid, sections, levels: tuple[float, ...],
                   end: int, time_rate: float = 0.0, others=(),
                   most_work: float = math.inf
                   ) -> tuple[float, dict[int, tuple[float, int, int, Section]]] | None:
    """The cheapest way to place free sections, at any level and start.

    Sections of the same stage, length and power are interchangeable, so a state
    is how many of each kind are done. For every state there is a row: the lowest
    score with those finished by each tick. `others` are sections already placed,
    as (stage, start, end), which these go around. Gives nothing if there is no
    room or it would take more than `most_work`."""
    kinds: dict[tuple, list[Section]] = {}
    for section in sorted(sections, key=lambda s: (s.stage, s.index)):
        kinds.setdefault((section.stage, round(section.hours, 9),
                          round(section.it_power_kw, 9), section.power_profile),
                         []).append(section)
    counts = tuple(len(members) for members in kinds.values())
    stages = [key[0] for key in kinds]
    if math.prod(n + 1 for n in counts) * len(counts) * len(levels) * end > most_work:
        return None
    busy = np.zeros(end + 1, dtype=np.int64)
    for _, start, stop in others:
        busy[start + 1:stop + 1] = 1
    busy = np.cumsum(busy)
    choices = []
    for stage, members in zip(stages, kinds.values()):
        first = max((stop for other, _, stop in others if other < stage), default=0)
        last = min((start for other, start, _ in others if other > stage), default=end)
        options = []
        for level in levels:
            option = _at_level(members[0], level)
            length, scores = ticks.price(option.it_power_kw, option.hours)
            if length > last - first:
                continue
            scores = scores[:end + 1 - length].copy()
            scores[busy[length:] != busy[:end + 1 - length]] = np.inf
            scores[:first] = np.inf
            scores[last - length + 1:] = np.inf
            options.append((level, length, scores))
        choices.append(options)
    rows = {(0,) * len(counts): np.zeros(end + 1)}

    def steps(state):
        """The states one section earlier, with the ways to place that section."""
        latest = max(stage for stage, n in zip(stages, state) if n)
        if any(n < count for n, count, stage in zip(state, counts, stages)
               if stage < latest):
            return
        for kind, n in enumerate(state):
            if n and stages[kind] == latest:
                before = rows.get(state[:kind] + (n - 1,) + state[kind + 1:])
                if before is not None:
                    yield kind, before

    for state in np.ndindex(*(n + 1 for n in counts)):
        if state in rows:
            continue
        row = np.full(end + 1, np.inf)
        for kind, before in steps(state):
            for _, length, scores in choices[kind]:
                np.minimum(row[length:], before[:end + 1 - length] + scores,
                           out=row[length:])
        if np.isfinite(row[np.argmin(row)]):
            rows[state] = np.minimum.accumulate(row)
    if counts not in rows:
        return None
    total = rows[counts]
    if time_rate:
        total = total + np.concatenate((
            [0.0], ticks.time_cost(time_rate, TICK_HOURS)[:end]))
    at, state, placed = int(np.argmin(total)), counts, {}
    score = float(total[at])
    while any(state):
        row = rows[state]
        at = int(np.argmax(row <= row[at]))
        kind, before, (level, length, scores) = next(
            (kind, before, option) for kind, before in steps(state)
            for option in choices[kind] if option[1] <= at
            and before[at - option[1]] + option[2][at - option[1]] == row[at])
        state = state[:kind] + (state[kind] - 1,) + state[kind + 1:]
        section = list(kinds.values())[kind][state[kind]]
        at -= length
        placed[section.index] = (float(scores[at]), at, at + length,
                                 _at_level(section, level))
    return score, placed


def _place_free_at_levels(ticks: _TickGrid, sections: tuple[Section, ...],
                          levels: tuple[float, ...], end: int | None = None,
                          time_rate: float = 0.0, effort: float = 1.0
                          ) -> tuple[list[tuple[Section, _Window, bool]] | None, bool]:
    """Free sections, each at any level and start, and whether that is proven to
    be the best. Everything ends by tick `end`. `effort` is the share of the usual
    work to do.

    A job with few enough kinds of section is placed exactly. A larger one starts
    in its own order, and from heaviest first, and the cheaper is improved: the
    order it has is placed exactly, then a few sections at a time are lifted out
    and put back exactly around the rest. In a long queue only one is."""
    size = ticks.size if end is None else min(end, ticks.size)
    known = {section.index: section for section in sections}
    #: section index -> (score, start, end, section at its level)
    Placed = dict[int, tuple[float, int, int, Section]]

    def finished(placed: Placed):
        rows = []
        for _, start, _, option in placed.values():
            window = ticks.window(start, ((option.hours, option.it_power_kw),))
            if window is None:
                return None
            rows.append((option, window, False))
        return sorted(rows, key=lambda row: row[1].start_time)

    def total(placed: Placed) -> float:
        last = max(row[2] for row in placed.values())
        return (sum(row[0] for row in placed.values())
                + float(ticks.time_cost(time_rate, TICK_HOURS)[last - 1]))

    def in_order(order) -> Placed | None:
        ordered = tuple(replace(known[index], can_pause=True) for index in order)
        found = _place_chain_at_levels(ticks, ordered, levels, 0.0, 0.0, time_rate)
        if found is None:
            return None
        placed = {}
        for option, window, _ in found:
            start = ticks.at(window.start_time)
            length, scores = ticks.price(option.it_power_kw, option.hours)
            placed[option.index] = float(scores[start]), start, start + length, option
        return placed if max(row[2] for row in placed.values()) <= size else None

    exact = _place_exactly(ticks, sections, levels, size, time_rate,
                           most_work=EXACT_WORK * effort)
    if exact is not None:
        return finished(exact[1]), True
    as_given = [s.index for s in sorted(sections, key=lambda s: (s.stage, s.index))]
    allowed = max(IMPROVE_WORK * effort, LEAST_WORK)
    careful = allowed > 4 * len(sections) * len(levels) * size
    starts = [placed for placed in (_heaviest_first(ticks, sections, level, size)
                                    for level in levels) if placed is not None]
    if careful or not starts:
        starts += [placed for placed in [in_order(as_given)] if placed is not None]
    if not starts:
        return None, False
    best = min(starts, key=total)
    lifted = LIFTED if careful else 1
    # The same groups every time, so the same job always gets the same plan.
    chance = np.random.default_rng(0)
    work = 0
    while work < allowed:
        before = total(best)
        order = sorted(best, key=lambda index: best[index][1])
        if careful:
            again = in_order(order)
            work += len(order) * len(levels) * size
            if again is not None and total(again) < total(best):
                best = again
            order = sorted(best, key=lambda index: best[index][1])
        groups = [order[i:i + lifted] for i in range(0, len(order), max(1, lifted - 2))]
        if careful:
            groups += [list(chance.choice(order, min(lifted, len(order)),
                                          replace=False)) for _ in groups]
        for group in groups:
            others = [(known[index].stage, row[1], row[2])
                      for index, row in best.items() if index not in group]
            now = {**best}
            # When finishing later costs money, nothing moves past the end.
            until = max(row[2] for row in best.values()) if time_rate else size
            found = _place_exactly(ticks, [known[index] for index in group], levels,
                                   until, 0.0, others)
            work += 2 ** len(group) * len(levels) * size
            if found is None:
                continue
            now.update(found[1])
            if total(now) < total(best) - 1e-12:
                best = now
            if work >= allowed:
                break
        if total(best) > before - 1e-6 * abs(before):
            break
    return finished(best), False


def _heaviest_first(ticks: _TickGrid, sections, level: float, size: int):
    """Each section at one level into the cheapest room left, heaviest first."""
    placed, first = {}, 0
    busy = np.zeros(size + 1, dtype=np.int64)
    stages = sorted({section.stage for section in sections})
    options = {section.index: _at_level(section, level) for section in sections}
    for stage in stages:
        last = size - sum(_ticks(options[s.index].hours)
                          for s in sections if s.stage > stage)
        for section in sorted((s for s in sections if s.stage == stage),
                              key=lambda s: (-s.it_energy_kwh, s.index)):
            option = options[section.index]
            length, scores = ticks.price(option.it_power_kw, option.hours)
            if last - length + 1 <= first:
                return None
            taken = np.cumsum(busy)
            row = np.where(taken[first + length:last + 1] == taken[first:last - length + 1],
                           scores[first:last - length + 1], np.inf)
            at = int(np.argmin(row))
            if not np.isfinite(row[at]):
                return None
            start = first + at
            placed[section.index] = float(row[at]), start, start + length, option
            busy[start + 1:start + length + 1] = 1
        first = max(placed[s.index][2] for s in sections if s.stage == stage)
    return placed


def _add_usage(usage: dict, grid: _Grid, windows: list[_Window]) -> None:
    """Add one job's load. Its sections never overlap, so where two share a
    slot the higher of them counts, not the sum."""
    peaks: dict[int, float] = {}
    for window in windows:
        for slot, _, peak in window.slots:
            peaks[slot] = max(peaks.get(slot, 0.0), peak)
    for slot, peak in peaks.items():
        key = (*grid.site, grid.stamps[slot])
        usage[key] = usage.get(key, 0.0) + peak


def _plan_running(item: SectionedJob, grid: _Grid, usage: dict,
                  earliest: datetime, latest: datetime, objective: str,
                  levels: tuple[float, ...]) -> SectionedJobPlan | None:
    """One job that starts as soon as it can and never pauses. Every
    combination of power levels is covered for that start."""
    candidate = grid.candidate
    # Power can change at any time, so even a job that has to stay in one
    # piece is priced in sections here.
    settings = replace(item.settings, mode=SplitMode.CHAIN, stage_count=1,
                       section_count=MOST_COUNTED,
                       section_hours=item.settings.section_hours or PERIOD_HOURS)
    sections = split_sections(candidate.runtime_hours, candidate.it_power_kw, settings)
    ticks = _TickGrid(grid, usage, earliest, latest, objective)
    rate = candidate.hardware_cost_per_hour if objective == "cost" else 0.0
    first = ticks.at(earliest)
    # Later starts are only for when the site has no room yet.
    later = range((first // TICKS_PER_SLOT + 1) * TICKS_PER_SLOT, ticks.size,
                  TICKS_PER_SLOT)
    for begin in (first, *later):
        placed = _place_chain_at_levels(ticks, sections, levels or (1.0,), 0.0,
                                        candidate.it_power_kw, rate, begin)
        if placed is not None:
            break
    else:
        return None
    _add_usage(usage, grid, [window for _, window, _ in placed])
    return SectionedJobPlan(
        job=item.job, candidate=candidate, settings=item.settings,
        mode_used=SplitMode.CHAIN, method="best power for each section, with no pauses",
        sections=[_placed(section, window, grid, False, 0.0)
                  for section, window, _ in placed])


def _plan_below_price(item: SectionedJob, grid: _Grid, usage: dict,
                      earliest: datetime, latest: datetime, objective: str,
                      levels: tuple[float, ...]) -> SectionedJobPlan | None:
    """One job that runs whenever the price is at or below its limit, and is
    idle above it. If that would miss the deadline, the limit is raised to the
    lowest price that meets it."""
    candidate, settings = grid.candidate, item.settings
    whole = settings.mode is SplitMode.WHOLE
    chain = settings if whole else replace(
        settings, mode=SplitMode.CHAIN, stage_count=1, section_count=MOST_COUNTED)
    sections = split_sections(candidate.runtime_hours, candidate.it_power_kw, chain)
    restart = settings.restart_hours if settings.mode is SplitMode.CHAIN else 0.0
    rate = candidate.hardware_cost_per_hour if objective == "cost" else 0.0

    def place(limit: float):
        allowed = replace(grid, prices=[
            price if price is not None and price <= limit else None
            for price in grid.prices])
        ticks = _TickGrid(allowed, usage, earliest, latest, objective)
        total, blocked = ticks._running(candidate.it_power_kw)
        free = np.diff(blocked) == 0
        free &= ticks.minutes >= ticks.first_minute - 1e-6
        if not free.any():
            return None
        # Waiting in an hour the job may use has to cost more than any cheaper
        # hour could save, so it never does so by choice.
        worst = float(np.abs(np.diff(total)[free]).max())
        idle = np.concatenate(([0.0], np.cumsum(free))) * (4 * worst + 1e-9)
        placed = _place_chain_at_levels(ticks, sections, levels or (1.0,), restart,
                                        candidate.it_power_kw, rate, idle=idle)
        return placed and (placed, allowed)

    known = sorted({price for price in grid.prices if price is not None})
    limits = [settings.price_limit] + [p for p in known if p > settings.price_limit]
    found, limit = place(limits[0]), limits[0]
    if found is None:
        # A higher limit never leaves less room, so halve the range each time.
        low, high = 1, len(limits) - 1
        while low <= high:
            middle = (low + high) // 2
            trial = place(limits[middle])
            if trial is None:
                low = middle + 1
            else:
                found, limit, high = trial, limits[middle], middle - 1
    if found is None:
        return None
    placed, allowed = found
    _add_usage(usage, grid, [window for _, window, _ in placed])
    return SectionedJobPlan(
        job=item.job, candidate=candidate, settings=settings,
        mode_used=chain.mode, method="runs whenever the price is at or below the limit",
        sections=[_placed(section, window, allowed, resumed, restart)
                  for section, window, resumed in placed],
        price_limit_used=limit)


def _plan_one(item: SectionedJob, grid: _Grid, usage: dict, earliest: datetime,
              latest: datetime, objective: str, allow_split: bool,
              levels: tuple[float, ...] = (), effort: float = 1.0
              ) -> SectionedJobPlan | None:
    job, settings, candidate = item.job, item.settings, grid.candidate
    if not settings.power_adjustable:
        levels = ()
    if settings.keep_running:
        return _plan_running(item, grid, usage, earliest, latest, objective, levels)
    if settings.price_limit is not None:
        return _plan_below_price(item, grid, usage, earliest, latest, objective,
                                 levels)
    rate = candidate.hardware_cost_per_hour if objective == "cost" else 0.0
    ends = [latest]
    if rate:
        # A free job is placed by price alone, so it is tried with a range of
        # finish times and the best total is kept.
        first = earliest + timedelta(hours=candidate.runtime_hours)
        ends = [end for end in (first + timedelta(hours=extra)
                                for extra in FINISH_OFFSETS) if end < latest] + ends
    whole_settings = SplitSettings(
        settings.workload_type, SplitMode.WHOLE, settings.section_hours,
        settings.phases, settings.profile_source, settings.profile_provenance)
    modes = [(SplitMode.WHOLE, whole_settings)]
    if allow_split and settings.mode is not SplitMode.WHOLE:
        modes.append((settings.mode, settings))
    # Counted sections can be shorter than a half-hour slot, and a free job's can
    # start at any time, so both are placed on the 15-second grid even at full
    # power. In a long queue half-hour starts are enough for free jobs.
    fine = (settings.mode is SplitMode.FREE and effort >= 1 / MOST_PAIRED ** 2
            or settings.section_count is not None
            and settings.mode is not SplitMode.WHOLE)
    attempts = [(*mode, (1.0,) if fine and mode[0] is not SplitMode.WHOLE else ())
                for mode in modes]
    if fine and settings.mode is SplitMode.FREE and settings.section_count is None:
        # Half-hour starts as well, which are as good when the lengths suit.
        attempts += [(*mode, ()) for mode in modes[1:]]
    whole_only = ends[-1:]
    ticks = None
    if levels or fine:
        ticks = _TickGrid(grid, usage, earliest, latest, objective)
    if levels:
        # Only the last mode. A splittable job is always priced section by
        # section here, because one flat average would hide which parts are
        # light. Its sections may still run back to back.
        attempts.append((*modes[-1], levels))

    best: tuple | None = None
    for (mode, attempt_settings, tried), end in (
            (row, end) for row in attempts
            for end in (ends if row[0] is SplitMode.FREE and not row[2]
                        else whole_only)):
        sections = split_sections(candidate.runtime_hours, candidate.it_power_kw,
                                  attempt_settings)
        proven = False
        if tried and mode is SplitMode.FREE:
            placed, proven = _place_free_at_levels(ticks, sections, tried,
                                                   ticks.at(end), rate, effort)
            what = "power and start time" if len(tried) > 1 else "start time"
            method = (f"best {what} for each section" if proven else
                      f"a few sections at a time, improved over {what}")
        elif tried:
            placed = _place_chain_at_levels(
                ticks, sections, tried, attempt_settings.restart_hours,
                candidate.it_power_kw, rate)
            method = ("best power and start time for each section in order"
                      if len(tried) > 1 else
                      "best start time for each section in order")
        elif mode is SplitMode.FREE:
            placed = _place_free(grid, sections, usage, earliest, end, objective)
            method = "heaviest first into the cheapest window"
        else:
            placed = _place_chain(grid, sections, attempt_settings.restart_hours,
                                  candidate.it_power_kw, usage, earliest, latest,
                                  objective, rate)
            method = ("exact over start times" if mode is SplitMode.WHOLE
                      else "exact over ordered sections")
        if placed is None:
            continue
        plan = SectionedJobPlan(
            job=job, candidate=candidate, settings=settings, mode_used=mode,
            method=method, proven=proven and grid.supply is None,
            sections=[_placed(section, window, grid, resumed,
                              attempt_settings.restart_hours)
                      for section, window, resumed in placed],
        )
        key = (*_score(objective, plan.cost + rate * _hours(
                   plan.finish_time - earliest), plan.carbon_kg),
               len(tried) > 1, mode is not SplitMode.WHOLE, plan.finish_time)
        if best is None or key < best[0]:
            best = (key, plan, placed)
    if best is None:
        return None
    plan, placed = best[1], best[2]
    _add_usage(usage, grid, [window for _, window, _ in placed])
    return plan


def _plan_again(seen: dict, item: SectionedJob, grid: _Grid, usage: dict,
                earliest: datetime, latest: datetime, objective: str,
                allow_split: bool, levels: tuple[float, ...]
                ) -> SectionedJobPlan | None:
    """`_plan_one`, remembered in `seen`. The same job is often placed again
    with the other jobs where they were. The more jobs, the more often each is
    placed, so the less work goes into each time."""
    key = (item.job_id, grid.candidate.key, earliest, latest, allow_split, levels,
           frozenset((slot, round(kw, 9)) for slot, kw in usage.items()))
    if key not in seen:
        after = dict(usage)
        plan = _plan_one(item, grid, after, earliest, latest, objective,
                         allow_split, levels, seen["effort"])
        seen[key] = plan, after
    plan, after = seen[key]
    usage.update(after)
    return plan


_MODE_ORDER = {SplitMode.WHOLE: 0, SplitMode.CHAIN: 1, SplitMode.FREE: 2}


def _placement_order(jobs: list[SectionedJob]) -> list[SectionedJob]:
    """Dependency order. Among jobs that are ready, mandatory work goes
    first, then the least flexible: whole jobs need an unbroken window, while
    free sections can fill whatever room is left."""
    _dependency_order([item.job for item in jobs])  # checks for cycles
    by_id = {item.job_id: item for item in jobs}
    waiting = {item.job_id: set(item.job.depends_on) for item in jobs}

    def key(item: SectionedJob) -> tuple:
        job = item.job
        return (not job.mandatory, _MODE_ORDER[item.settings.mode],
                -job.utility, job.deadline, job.job_id)

    ordered: list[SectionedJob] = []
    while waiting:
        ready = sorted((by_id[job_id] for job_id, deps in waiting.items()
                        if not deps), key=key)
        chosen = ready[0]
        ordered.append(chosen)
        del waiting[chosen.job_id]
        for deps in waiting.values():
            deps.discard(chosen.job_id)
    return ordered


def _run(jobs: list[SectionedJob], policy: PortfolioPolicy, objective: str,
         allow_split: bool, levels: tuple[float, ...], seen: dict
         ) -> tuple[list[SectionedJobPlan], dict[str, str]]:
    ordered = _placement_order(jobs)
    capacity = {item.key: item for item in policy.capacities}
    profiles = {profile.key: profile for profile in policy.energy_profiles}
    # Jobs are placed one at a time, so a job must leave room before the
    # deadline for the jobs that depend on it: their shortest run time.
    latest_finish = {job.job_id: job.deadline for job in (i.job for i in jobs)}
    for item in reversed(ordered):
        job = item.job
        shortest = min(c.runtime_hours for c in job.candidates)
        must_start = latest_finish[job.job_id] - timedelta(hours=shortest)
        for dependency in job.depends_on:
            latest_finish[dependency] = min(latest_finish[dependency], must_start)
    usage: dict = {}
    plans: dict[str, SectionedJobPlan] = {}
    rejected: dict[str, str] = {}
    total_cost = total_carbon = 0.0

    for item in ordered:
        job = item.job
        missing = [dep for dep in job.depends_on if dep not in plans]
        if missing:
            reason = "dependency was not scheduled: " + ", ".join(missing)
            rejected[job.job_id] = reason
            if job.mandatory:
                raise ValueError(f"mandatory job {job.job_id!r} is infeasible: {reason}")
            continue
        earliest = max([job.earliest_start]
                       + [plans[dep].finish_time for dep in job.depends_on])
        best: tuple | None = None
        for candidate in job.candidates:
            if not candidate.memory_ok or not candidate.series:
                continue
            site = candidate.market, candidate.location
            if site not in capacity:
                raise ValueError(
                    f"no facility capacity supplied for {site[0]}/{site[1]}")
            grid = _grid(candidate, capacity[site], profiles.get(site),
                         policy.price_only)
            trial_usage = dict(usage)
            plan = _plan_again(seen, item, grid, trial_usage, earliest,
                               latest_finish[job.job_id], objective, allow_split,
                               levels)
            if plan is None:
                continue
            key = (*_score(objective, plan.cost + candidate.hardware_cost_per_hour
                           * _hours(plan.finish_time - earliest), plan.carbon_kg),
                   plan.finish_time, candidate.key)
            if best is None or key < best[0]:
                best = (key, plan, trial_usage)
        reason = None
        if best is None:
            reason = "no window fits the job's time window, the grid data and the site's power limit"
        else:
            plan = best[1]
            if (policy.max_total_cost is not None
                    and total_cost + plan.cost > policy.max_total_cost + 1e-12):
                reason = "over the total cost limit"
            elif (policy.max_total_carbon_kg is not None
                  and total_carbon + plan.carbon_kg
                  > policy.max_total_carbon_kg + 1e-12):
                reason = "over the total carbon limit"
        if reason is not None:
            rejected[job.job_id] = reason
            if job.mandatory:
                raise ValueError(f"mandatory job {job.job_id!r} is infeasible: {reason}")
            continue
        plans[job.job_id] = plan
        usage = best[2]
        total_cost += plan.cost
        total_carbon += plan.carbon_kg
    return list(plans.values()), rejected


def _windows(plan: SectionedJobPlan, grid: _Grid) -> list[_Window]:
    """The slots a placed job uses."""
    windows = []
    for placed in plan.sections:
        slot = bisect_right(grid.stamps, placed.start_time) - 1
        windows.append(_window(
            grid, slot,
            _segments(placed.section, placed.resumed, placed.restart_hours,
                      plan.candidate.it_power_kw),
            {}, placed.start_time, placed.finish_time,
            (placed.start_time - grid.stamps[slot]) / timedelta(hours=1)))
    return windows


def _dispatch(plans: list[SectionedJobPlan], policy: PortfolioPolicy
              ) -> tuple[EnergyDispatchResult, ...]:
    profiles = {profile.key: profile for profile in policy.energy_profiles}
    if not profiles:
        return ()
    loads: dict[tuple[str, str], dict[str, dict[datetime, float]]] = {
        key: {} for key in profiles}
    for plan in plans:
        site = plan.candidate.market, plan.candidate.location
        grid = _grid(plan.candidate, next(c for c in policy.capacities
                                          if c.key == site), profiles[site],
                     policy.price_only)
        job_loads = loads[site].setdefault(plan.job.job_id, {})
        for window in _windows(plan, grid):
            for slot, kwh, _ in window.slots:
                stamp = grid.stamps[slot]
                job_loads[stamp] = job_loads.get(stamp, 0.0) + kwh / PERIOD_HOURS
    dispatches = tuple(dispatch_energy(profile, loads[key])
                       for key, profile in sorted(profiles.items()))
    if not all(dispatch.feasible for dispatch in dispatches):
        raise ValueError("the section schedule has unmet physical energy demand")
    return dispatches


def _whole_plan(item: SectionedJob, grid: _Grid, start_time: datetime
                ) -> SectionedJobPlan | None:
    """One job kept whole at a start time chosen elsewhere."""
    settings = replace(item.settings, mode=SplitMode.WHOLE)
    section, = split_sections(grid.candidate.runtime_hours,
                              grid.candidate.it_power_kw, settings)
    if start_time not in grid.stamps:
        return None
    window = _window(grid, grid.stamps.index(start_time),
                     _segments(section, False, 0.0, grid.candidate.it_power_kw),
                     {}, item.job.earliest_start, item.job.deadline)
    if window is None:
        return None
    return SectionedJobPlan(
        job=item.job, candidate=grid.candidate, settings=item.settings,
        mode_used=SplitMode.WHOLE, method="kept from the whole-job schedule",
        sections=[_placed(section, window, grid, False, 0.0)])


def _improve(plans: list[SectionedJobPlan], items: dict[str, SectionedJob],
             policy: PortfolioPolicy, objective: str, levels: tuple[float, ...],
             seen: dict, in_pairs: bool = False) -> list[SectionedJobPlan]:
    """Lift one job out at a time and split it into the room that leaves. With
    `in_pairs`, then two at a time, for jobs in each other's way.

    A change is kept only when the whole schedule gets better, so the result
    is never worse than the schedule it starts from. Jobs stay between the
    jobs they depend on and the jobs that depend on them."""
    capacity = {item.key: item for item in policy.capacities}
    profiles = {profile.key: profile for profile in policy.energy_profiles}
    grids: dict[tuple[str, str], _Grid] = {}

    def grid_for(job_id: str, candidate: PlanningCandidate) -> _Grid:
        key = job_id, candidate.key
        if key not in grids:
            site = candidate.market, candidate.location
            grids[key] = _grid(candidate, capacity[site], profiles.get(site),
                               policy.price_only)
        return grids[key]

    current = {plan.job.job_id: plan for plan in plans}
    order = sorted(current, key=lambda job_id: (
        -current[job_id].facility_energy_kwh, job_id))
    totals = _totals(list(current.values()), _dispatch(plans, policy))

    def placed_again(job_ids) -> dict[str, SectionedJobPlan] | None:
        """The schedule with these jobs lifted out and put back in this order,
        each where it is cheapest."""
        trial = {job_id: plan for job_id, plan in current.items()
                 if job_id not in job_ids}
        for job_id in job_ids:
            item, usage = items[job_id], {}
            for other, plan in trial.items():
                grid = grid_for(other, plan.candidate)
                _add_usage(usage, grid, _windows(plan, grid))
            earliest = max([item.job.earliest_start] + [
                trial[dep].finish_time for dep in item.job.depends_on
                if dep in trial])
            latest = min([item.job.deadline] + [
                plan.start_time for plan in trial.values()
                if job_id in plan.job.depends_on])
            found = [plan for plan in (
                _plan_again(seen, item, grid_for(job_id, candidate), dict(usage),
                            earliest, latest, objective, True, levels)
                for candidate in item.job.candidates
                if candidate.memory_ok and candidate.series) if plan is not None]
            if not found:
                return None
            trial[job_id] = min(found, key=lambda plan: (_ranked(
                objective, (plan.cost, plan.carbon_kg), [plan]), plan.finish_time))
        return {job_id: trial[job_id] for job_id in current}

    def keep_if_better(trial) -> bool:
        nonlocal current, totals
        if trial is None:
            return False
        try:
            found = _totals(list(trial.values()), _dispatch(list(trial.values()), policy))
        except ValueError:
            return False
        if (policy.max_total_cost is not None
                and found[0] > policy.max_total_cost + 1e-12):
            return False
        if (policy.max_total_carbon_kg is not None
                and found[1] > policy.max_total_carbon_kg + 1e-12):
            return False
        if (_ranked(objective, found, trial.values())
                < _ranked(objective, totals, current.values()) - 1e-9):
            current, totals = trial, found
            return True
        return False

    movable = [job_id for job_id in order
               if items[job_id].settings.mode is not SplitMode.WHOLE or levels]
    # Whole jobs count here, because one of them moving can make room for another.
    pairs = [pair for pair in permutations(order, 2)
             if pair[0] not in items[pair[1]].job.depends_on
             and pair[1] not in items[pair[0]].job.depends_on
             ] if in_pairs and len(order) <= MOST_PAIRED else []
    for _ in range(IMPROVE_PASSES):
        changed = False
        for job_ids in [*((job_id,) for job_id in movable), *pairs]:
            changed |= keep_if_better(placed_again(job_ids))
        if not changed:
            break
    return list(current.values())


def _hardware(plans) -> dict[str, float]:
    return hardware_costs((plan.job, plan.candidate, plan.finish_time)
                          for plan in plans)


def _ranked(objective: str, totals: tuple[float, float], plans) -> float:
    """What a schedule is judged on first."""
    cost, carbon = totals
    return (cost + sum(_hardware(plans).values()) if objective == "cost"
            else carbon)


def _totals(plans, dispatches) -> tuple[float, float]:
    """Cost and carbon, with site generation and battery if there are any."""
    if dispatches:
        return (sum(d.ai_cost for d in dispatches),
                sum(d.ai_carbon_kg for d in dispatches))
    return sum(p.cost for p in plans), sum(p.carbon_kg for p in plans)


def plan_sections(jobs: list[SectionedJob], policy: PortfolioPolicy,
                  objective: str = "cost", *,
                  whole_schedule: list[tuple[str, str, datetime]] | None = None,
                  power_levels: tuple[float, ...] | list[float] | None = None,
                  earliest_schedule: list[tuple[str, str, datetime]] | None = None,
                  ) -> SectionedResult:
    """Place every job's sections in their own time windows.

    `whole_schedule` is a whole-job schedule already found, as (job ID,
    candidate key, start time). The result is then never worse than it.
    `earliest_schedule` is the same for running everything as soon as possible,
    and is used only if it is within the policy's limits.

    `power_levels` lists the power limits each section may run at, as
    fractions of full power. Full power is always tried as well."""
    levels = power_modes.normalise_caps(power_levels)
    if not jobs:
        raise ValueError("the section planner needs at least one job")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(OBJECTIVES)}")
    ids = [item.job_id for item in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("job IDs must be unique")
    currencies = {c.currency for item in jobs for c in item.job.candidates}
    if len(currencies) > 1:
        raise ValueError("cannot rank costs in mixed currencies")
    notes = []
    if policy.price_only and objective == "carbon":
        objective = "cost"
        notes.append("Ranked by price because there is no carbon forecast.")

    def option(plans, rejected):
        dispatches = _dispatch(plans, policy)
        totals = _totals(plans, dispatches)
        key = (-sum(p.job.utility for p in plans), *_score(
            objective, totals[0] + sum(_hardware(plans).values()), totals[1]))
        return key, plans, rejected, dispatches, totals

    errors: list[ValueError] = []
    seen: dict = {"effort": 1 / len(jobs) ** 2}

    def attempt(allow_split: bool, levels: tuple[float, ...] = ()):
        try:
            return [option(*_run(jobs, policy, objective, allow_split, levels, seen))]
        except ValueError as error:
            errors.append(error)
            return []

    whole, split = attempt(False), attempt(True)
    items = {item.job_id: item for item in jobs}

    def given(schedule):
        """An option from a whole-job schedule made elsewhere, if it fits."""
        capacity = {item.key: item for item in policy.capacities}
        profiles = {profile.key: profile for profile in policy.energy_profiles}
        plans = []
        for job_id, candidate_key, start_time in schedule:
            candidate = next(c for c in items[job_id].job.candidates
                             if c.key == candidate_key)
            site = candidate.market, candidate.location
            plans.append(_whole_plan(
                items[job_id], _grid(candidate, capacity[site],
                                     profiles.get(site), policy.price_only),
                start_time))
        if any(plan is None for plan in plans):
            return []
        placed = {row[0] for row in schedule}
        return [option(plans, {job_id: "not in the whole-job schedule"
                               for job_id in items if job_id not in placed})]

    # A job that keeps running starts as soon as it can, so a schedule that
    # moves it later is not an option.
    soonest = {row[0]: row[2] for row in earliest_schedule or ()}
    moves = any(items[job_id].settings.keep_running
                and start > soonest.get(job_id, items[job_id].job.earliest_start)
                for job_id, _, start in whole_schedule or ())
    # Schedules made elsewhere know nothing about a job's price limit.
    limited = any(item.settings.price_limit is not None for item in jobs)
    if whole_schedule is not None and not moves and not limited:
        whole += given(whole_schedule)
    if earliest_schedule is not None and not limited:
        cost_limit, carbon_limit = policy.max_total_cost, policy.max_total_carbon_kg
        split += [row for row in given(earliest_schedule)
                  if (cost_limit is None or row[4][0] <= cost_limit + 1e-12)
                  and (carbon_limit is None or row[4][1] <= carbon_limit + 1e-12)]
    for _, plans, rejected, _, _ in [*whole, *split]:
        split.append(option(
            _improve(plans, items, policy, objective, (), seen), rejected))
    timing = min([*split, *whole], key=lambda row: row[0], default=None)
    if timing and len(timing[1]) > 1:
        timing = option(_improve(timing[1], items, policy, objective, (), seen,
                                 in_pairs=True), timing[2])
        split.append(timing)
    if levels:
        starts = attempt(True, levels) + ([timing] if timing else [])
        for _, plans, rejected, _, _ in starts:
            split.append(option(
                _improve(plans, items, policy, objective, levels, seen), rejected))
        if starts and len(split[-1][1]) > 1:
            _, plans, rejected, _, _ = min(split, key=lambda row: row[0])
            split.append(option(_improve(plans, items, policy, objective, levels,
                                         seen, in_pairs=True), rejected))
    if not whole and not split:
        raise errors[0]
    best_split = min(split, key=lambda row: row[0])
    best_whole = min(whole, key=lambda row: row[0]) if whole else best_split
    split_used = best_split[0] <= best_whole[0]
    _, plans, rejected, dispatches, (total_cost, total_carbon) = (
        best_split if split_used else best_whole)
    whole_plans, whole_totals = best_whole[1], best_whole[4]
    if not split_used:
        notes.append("Keeping every job whole was better than splitting, so "
                     "nothing was split.")
    plans.sort(key=lambda plan: (plan.start_time, plan.job.job_id))
    scheduled = {plan.job.job_id for plan in plans}
    return SectionedResult(
        plans=plans,
        unscheduled_job_ids=sorted(set(ids) - scheduled),
        rejected=rejected,
        objective=objective,
        total_energy_kwh=sum(p.facility_energy_kwh for p in plans),
        total_cost=total_cost,
        total_carbon_kg=total_carbon,
        whole_total_cost=whole_totals[0],
        whole_total_carbon_kg=whole_totals[1],
        whole_total_energy_kwh=sum(p.facility_energy_kwh for p in whole_plans),
        split_used=split_used,
        timing_total_cost=timing[4][0] if timing else None,
        timing_total_carbon_kg=timing[4][1] if timing else None,
        timing_total_energy_kwh=(sum(p.facility_energy_kwh for p in timing[1])
                                 if timing else None),
        power_levels=levels,
        energy_dispatches=dispatches,
        exact=(len(plans) == 1 and (plans[0].proven if plans[0].mode_used is SplitMode.FREE
                                    else not levels)
               and not any(p.battery for p in policy.energy_profiles)),
        notes=notes,
        carbon_available=not policy.price_only,
        hardware_cost=_hardware(plans),
        whole_total_hardware_cost=sum(_hardware(whole_plans).values()),
        timing_total_hardware_cost=(sum(_hardware(timing[1]).values())
                                    if timing else None),
    )


@dataclass(frozen=True)
class ModeOutcome:
    """What one way of running a job saves, and the time it takes, against
    running it at once at full power."""

    keep_running: bool
    cost_saved: float
    hardware_cost_added: float
    #: Cost of running at once, to turn the saving into a share.
    cost_now: float
    hardware_cost_now: float
    #: Time spent running, restarts included, as a multiple of full power.
    #: 1.2 means it runs for 20% longer.
    time_factor: float
    #: How much later it finishes, waiting included.
    finishes_later_hours: float
    #: Hours spent running, restarts included, and pauses on the way.
    running_hours: float = 0.0
    pauses: int = 0
    #: The price limit asked for, and the one that met the deadline.
    price_limit: float | None = None
    price_limit_used: float | None = None


#: Waiting has to save at least this much more than keeping the job running,
#: in the market's currency. One penny, or one cent.
LEAST_WAITING_SAVES = 0.01


def _pauses(plan: SectionedJobPlan) -> int:
    """Times the job stops and starts again. Sections start on a 15-second
    grid, so a gap of seconds is not a pause."""
    parts = sorted(plan.sections, key=lambda part: part.start_time)
    return sum(after.start_time - before.finish_time > timedelta(minutes=1)
               for before, after in zip(parts, parts[1:]))


def worth_waiting(outcomes: list[ModeOutcome]) -> bool:
    """Whether the later finish buys anything. True as well when a way does not
    fit, because then there is nothing to choose between."""
    by_mode = {outcome.keep_running: outcome for outcome in outcomes
               if outcome.price_limit is None}
    if len(by_mode) < 2:
        return True
    keep, move = by_mode[True], by_mode[False]
    extra = ((move.cost_saved - move.hardware_cost_added)
             - (keep.cost_saved - keep.hardware_cost_added))
    return (extra >= LEAST_WAITING_SAVES
            or move.finishes_later_hours <= keep.finishes_later_hours)


def compare_modes(item: SectionedJob, policy: PortfolioPolicy,
                  objective: str = "cost",
                  power_levels: tuple[float, ...] | list[float] | None = None,
                  price_limit: float | None = None) -> list[ModeOutcome]:
    """Both ways of running one job, planned with the site to itself, and a
    third if there is a price limit. A way that does not fit is left out."""
    job = replace(item.job, depends_on=())
    capacity = {site.key: site for site in policy.capacities}
    profiles = {profile.key: profile for profile in policy.energy_profiles}
    now = None
    for candidate in job.candidates:
        if not candidate.memory_ok or not candidate.series:
            continue
        site = candidate.market, candidate.location
        grid = _grid(candidate, capacity[site], profiles.get(site), policy.price_only)
        start = next((s for s in grid.stamps if s >= job.earliest_start), None)
        plan = start and _whole_plan(SectionedJob(job, item.settings), grid, start)
        if plan and (now is None or plan.finish_time < now.finish_time):
            now = plan
    if now is None:
        return []
    cost_now = _totals([now], _dispatch([now], policy))[0]
    hardware_now = sum(_hardware([now]).values())
    found = []
    ways = [(True, None), (False, None)]
    if price_limit is not None:
        ways.append((False, price_limit))
    for keep_running, limit in ways:
        settings = replace(item.settings, keep_running=keep_running,
                           price_limit=limit)
        try:
            result = plan_sections(
                [SectionedJob(job, settings)], policy, objective,
                power_levels=power_levels, earliest_schedule=[
                    (job.job_id, now.candidate.key, now.start_time)])
        except ValueError:
            continue
        if not result.plans:
            continue
        plan, = result.plans
        running = sum(part.section.hours + part.restart_hours for part in plan.sections)
        found.append(ModeOutcome(
            keep_running=keep_running,
            cost_saved=cost_now - result.total_cost,
            hardware_cost_added=result.total_hardware_cost - hardware_now,
            cost_now=cost_now, hardware_cost_now=hardware_now,
            time_factor=running / now.candidate.runtime_hours,
            finishes_later_hours=_hours(plan.finish_time - now.finish_time),
            running_hours=running, pauses=_pauses(plan),
            price_limit=limit, price_limit_used=plan.price_limit_used))
    return found
