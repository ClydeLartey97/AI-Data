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
first instead. A chain is placed exactly with a dynamic programme over
(section, start slot). A free job is placed heaviest section first into the
cheapest window left, which is exact when every section is one half hour and
power is not the limit. Jobs are placed one after another in dependency and
priority order, so a schedule with several jobs is not exact overall. To
make sure splitting never does worse than not splitting, each job is also
placed whole and the cheaper of the two is kept, and the whole schedule is
compared with an all-whole schedule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

from core.energy import EnergyDispatchResult, SiteEnergyProfile, dispatch_energy
from core.planner import PERIOD_HOURS, PlanningCandidate
from core.portfolio import PortfolioJob, PortfolioPolicy, _dependency_order
from core.workload_types import (Flexibility, WorkloadSpec, WorkloadType,
                                 definition, to_portfolio_job)

#: Most sections one job is cut into. Longer jobs get longer sections.
MAX_SECTIONS = 48

#: Default section length for free jobs: one half-hour price period.
FREE_SECTION_HOURS = PERIOD_HOURS

OBJECTIVES = frozenset({"cost", "carbon"})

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

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("a phase needs a label")
        for name in ("share", "coefficient"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"phase {name} must be finite and positive")


def _phases(*rows: tuple[str, float, float]) -> tuple[Phase, ...]:
    return tuple(Phase(label, share, coefficient)
                 for label, share, coefficient in rows)


#: Default phase profiles. ESTIMATED from the usual shape of each kind of
#: work, not measured. They only set how power is shared out inside a job;
#: the job's total energy stays what the caller gave.
DEFAULT_PROFILES: dict[WorkloadType, tuple[Phase, ...]] = {
    WorkloadType.AI_TRAINING: _phases(
        ("data preparation", 0.05, 0.35),
        ("training", 0.85, 1.0),
        ("evaluation", 0.10, 0.6),
    ),
    WorkloadType.AI_INFERENCE: _phases(
        ("model load", 0.03, 0.3),
        ("batch inference", 0.97, 1.0),
    ),
    WorkloadType.RENDERING: _phases(
        ("scene load", 0.05, 0.4),
        ("render", 0.90, 1.0),
        ("encode and write", 0.05, 0.5),
    ),
    WorkloadType.HPC: _phases(
        ("setup", 0.05, 0.5),
        ("solve", 0.90, 1.0),
        ("write results", 0.05, 0.4),
    ),
    WorkloadType.DATA_PROCESSING: _phases(
        ("extract", 0.30, 0.6),
        ("transform", 0.50, 1.0),
        ("load", 0.20, 0.7),
    ),
    WorkloadType.BATCH: _phases(("run", 1.0, 1.0)),
    WorkloadType.CUSTOM: _phases(("run", 1.0, 1.0)),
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
        if (isinstance(self.stage_count, bool)
                or not isinstance(self.stage_count, int)
                or self.stage_count < 1):
            raise ValueError("stage_count must be a whole number of at least 1")


def settings_for(workload_type: WorkloadType | str,
                 flexibility: Flexibility | None = None, *,
                 attributes: dict | None = None,
                 section_hours: float | None = None,
                 phases: tuple[Phase, ...] | list[Phase] | None = None,
                 profile_provenance: str = PROFILE_PROVENANCE,
                 restart_hours: float = 0.0,
                 mode: SplitMode | None = None) -> SplitSettings:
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
        return (Section(0, label, runtime_hours, 1.0, it_power_kw, 0, 1),)

    length = _round_up_periods(settings.section_hours)
    if math.ceil(runtime_hours / length - _EPS) > MAX_SECTIONS:
        length = _round_up_periods(runtime_hours / MAX_SECTIONS)

    # (hours, stage) for each section, in run order.
    pieces: list[tuple[float, int]] = []
    if settings.mode is SplitMode.FREE and settings.stage_count > 1:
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
                s.stage, ranks[s.index])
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
    energy_dispatches: tuple[EnergyDispatchResult, ...] = ()
    #: Jobs are placed one after another, so this is never a proof of the
    #: best schedule across jobs.
    exact: bool = False
    notes: list[str] = field(default_factory=list)
    #: False when the plan ranked on price alone. Carbon totals are then 0
    #: and mean nothing.
    carbon_available: bool = True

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

    @property
    def site(self) -> tuple[str, str]:
        return self.candidate.market, self.candidate.location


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
                 price_only)


@dataclass
class _Window:
    start: int
    #: (slot, facility kWh, peak facility kW) for each slot used.
    slots: list[tuple[int, float, float]]
    finish_time: datetime
    energy: float
    cost: float
    carbon: float


def _window(grid: _Grid, start: int, segments: tuple[tuple[float, float], ...],
            usage: dict, earliest: datetime, latest: datetime) -> _Window | None:
    """Price one placement of `segments` (hours, IT kW) from slot `start`.

    Returns None if the window leaves the job's time window, runs past the
    grid data, crosses a gap in it, lacks a price or carbon figure, or goes
    over the site's power limit."""
    total = sum(hours for hours, _ in segments)
    periods = max(1, math.ceil(total / PERIOD_HOURS - _EPS))
    if start + periods > len(grid.stamps) or grid.run[start] < periods:
        return None
    begin = grid.stamps[start]
    finish = begin + timedelta(hours=total)
    if begin < earliest or finish > latest:
        return None

    # Spread the segments over the half-hour slots.
    per_slot_kwh = [0.0] * periods
    per_slot_peak = [0.0] * periods
    position = 0.0
    for hours, power in segments:
        left = hours
        while left > _EPS:
            slot = min(periods - 1, int(position / PERIOD_HOURS + _EPS))
            room = (slot + 1) * PERIOD_HOURS - position
            take = min(left, room) if room > _EPS else left
            per_slot_kwh[slot] += power * take
            per_slot_peak[slot] = max(per_slot_peak[slot], power)
            position += take
            left -= take

    site = grid.site
    slots, energy, cost, carbon_g = [], 0.0, 0.0, 0.0
    for offset in range(periods):
        slot = start + offset
        price, intensity = grid.prices[slot], grid.carbons[slot]
        if grid.price_only:
            intensity = 0.0
        if price is None or intensity is None:
            return None
        pue = grid.pues[slot]
        peak = per_slot_peak[offset] * pue
        if (grid.base[slot] + usage.get((*site, grid.stamps[slot]), 0.0) + peak
                > grid.limits[slot] + _EPS):
            return None
        kwh = per_slot_kwh[offset] * pue
        slots.append((slot, kwh, peak))
        energy += kwh
        cost += kwh * price / 1000.0
        carbon_g += kwh * intensity
    return _Window(start, slots, finish, energy, cost, carbon_g / 1000.0)


def _score(objective: str, cost: float, carbon: float) -> tuple[float, float]:
    return (cost, carbon) if objective == "cost" else (carbon, cost)


def _segments(section: Section, resumed: bool, restart_hours: float,
              average_kw: float) -> tuple[tuple[float, float], ...]:
    if resumed and restart_hours > 0:
        return ((restart_hours, average_kw), (section.hours, section.it_power_kw))
    return ((section.hours, section.it_power_kw),)


def _placed(section: Section, window: _Window, grid: _Grid, resumed: bool,
            restart_hours: float) -> PlacedSection:
    return PlacedSection(
        section=section,
        start_time=grid.stamps[window.start],
        finish_time=window.finish_time,
        resumed=resumed,
        restart_hours=restart_hours if resumed else 0.0,
        facility_energy_kwh=window.energy,
        cost=window.cost,
        carbon_kg=window.carbon,
    )


def _place_chain(grid: _Grid, sections: tuple[Section, ...], restart_hours: float,
                 average_kw: float, usage: dict, earliest: datetime,
                 latest: datetime, objective: str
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
                primary, secondary = _score(objective, window.cost, window.carbon)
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


def _plan_one(item: SectionedJob, grid: _Grid, usage: dict, earliest: datetime,
              latest: datetime, objective: str, allow_split: bool
              ) -> SectionedJobPlan | None:
    job, settings, candidate = item.job, item.settings, grid.candidate
    whole_settings = SplitSettings(
        settings.workload_type, SplitMode.WHOLE, settings.section_hours,
        settings.phases, settings.profile_source, settings.profile_provenance)
    attempts = [(SplitMode.WHOLE, whole_settings)]
    if allow_split and settings.mode is not SplitMode.WHOLE:
        attempts.append((settings.mode, settings))

    best: tuple | None = None
    for mode, attempt_settings in attempts:
        sections = split_sections(candidate.runtime_hours, candidate.it_power_kw,
                                  attempt_settings)
        if mode is SplitMode.FREE:
            placed = _place_free(grid, sections, usage, earliest, latest, objective)
            method = "heaviest first into the cheapest window"
        else:
            placed = _place_chain(grid, sections, attempt_settings.restart_hours,
                                  candidate.it_power_kw, usage, earliest, latest,
                                  objective)
            method = ("exact over start times" if mode is SplitMode.WHOLE
                      else "exact over ordered sections")
        if placed is None:
            continue
        plan = SectionedJobPlan(
            job=job, candidate=candidate, settings=settings, mode_used=mode,
            method=method,
            sections=[_placed(section, window, grid, resumed,
                              attempt_settings.restart_hours)
                      for section, window, resumed in placed],
        )
        key = (*_score(objective, plan.cost, plan.carbon_kg),
               mode is not SplitMode.WHOLE, plan.finish_time)
        if best is None or key < best[0]:
            best = (key, plan, placed)
    if best is None:
        return None
    plan, placed = best[1], best[2]
    for _, window, _ in placed:
        for slot, _, peak in window.slots:
            key = (*grid.site, grid.stamps[slot])
            usage[key] = usage.get(key, 0.0) + peak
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
         allow_split: bool) -> tuple[list[SectionedJobPlan], dict[str, str]]:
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
            plan = _plan_one(item, grid, trial_usage, earliest,
                             latest_finish[job.job_id], objective, allow_split)
            if plan is None:
                continue
            key = (*_score(objective, plan.cost, plan.carbon_kg),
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
        for placed in plan.sections:
            start = grid.stamps.index(placed.start_time)
            window = _window(
                grid, start,
                _segments(placed.section, placed.resumed, placed.restart_hours,
                          plan.candidate.it_power_kw),
                {}, placed.start_time, placed.finish_time)
            for slot, kwh, _ in window.slots:
                stamp = grid.stamps[slot]
                job_loads[stamp] = job_loads.get(stamp, 0.0) + kwh / PERIOD_HOURS
    dispatches = tuple(dispatch_energy(profile, loads[key])
                       for key, profile in sorted(profiles.items()))
    if not all(dispatch.feasible for dispatch in dispatches):
        raise ValueError("the section schedule has unmet physical energy demand")
    return dispatches


def plan_sections(jobs: list[SectionedJob], policy: PortfolioPolicy,
                  objective: str = "cost") -> SectionedResult:
    """Place every job's sections in their own time windows."""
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

    split_plans, split_rejected = _run(jobs, policy, objective, allow_split=True)
    whole_plans, whole_rejected = _run(jobs, policy, objective, allow_split=False)

    def key(plans):
        return (-sum(p.job.utility for p in plans),
                *_score(objective, sum(p.cost for p in plans),
                        sum(p.carbon_kg for p in plans)))

    split_used = key(split_plans) <= key(whole_plans)
    plans, rejected = ((split_plans, split_rejected) if split_used
                       else (whole_plans, whole_rejected))
    if not split_used:
        notes.append("Keeping every job whole was better than splitting, so "
                     "nothing was split.")
    dispatches = _dispatch(plans, policy)
    plans.sort(key=lambda plan: (plan.start_time, plan.job.job_id))
    scheduled = {plan.job.job_id for plan in plans}
    return SectionedResult(
        plans=plans,
        unscheduled_job_ids=sorted(set(ids) - scheduled),
        rejected=rejected,
        objective=objective,
        total_energy_kwh=sum(p.facility_energy_kwh for p in plans),
        total_cost=sum(p.cost for p in plans),
        total_carbon_kg=sum(p.carbon_kg for p in plans),
        whole_total_cost=sum(p.cost for p in whole_plans),
        whole_total_carbon_kg=sum(p.carbon_kg for p in whole_plans),
        whole_total_energy_kwh=sum(p.facility_energy_kwh for p in whole_plans),
        split_used=split_used,
        energy_dispatches=dispatches,
        exact=len(plans) == 1 and plans[0].mode_used is not SplitMode.FREE,
        notes=notes,
        carbon_available=not policy.price_only,
    )
