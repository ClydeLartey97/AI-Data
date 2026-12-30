"""What the controller needs from a cluster, and the job hints both share."""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Protocol

from core.dispatch import ClusterJob

PROFILES = {"compute": "compute_bound", "memory": "memory_bound",
            "mixed": "mixed"}


class ClusterError(RuntimeError):
    """The cluster could not be read, or refused a change."""


@dataclass(frozen=True)
class Power:
    """Turns accelerators into power at the meter."""

    gpu_kw: float
    idle_gpu_kw: float = 0.0
    pue: float = 1.0

    @property
    def busy(self) -> float:
        return self.gpu_kw * self.pue

    @property
    def idle(self) -> float:
        return self.idle_gpu_kw * self.pue


@dataclass
class ClusterView:
    gpus: int
    jobs: list[ClusterJob]
    names: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class Cluster(Protocol):
    name: str
    can_cap: bool

    def view(self, now: datetime) -> ClusterView: ...
    def start(self, job_id: str) -> None: ...
    def hold(self, job_id: str) -> None: ...
    def pause(self, job_id: str) -> None: ...
    def set_caps(self, caps: dict[str, float], resting: float) -> None: ...
    def restore(self) -> None: ...


Runner = Callable[[list[str]], str]


def run_command(command: list[str], timeout: float = 30) -> str:
    """Run one command without a shell and return what it printed."""
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              timeout=timeout)
    except FileNotFoundError as exc:
        raise ClusterError(f"{command[0]} is not installed here") from exc
    except subprocess.TimeoutExpired as exc:
        raise ClusterError(f"{command[0]} did not answer in {timeout:g} s") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip().splitlines()
        raise ClusterError(
            f"{' '.join(command[:3])}: {detail[-1] if detail else 'failed'}")
    return done.stdout


def parse_hints(text: str) -> dict[str, str]:
    """`optimise,checkpoint,deadline=12h` as a dict. Empty when the job did
    not opt in, so nothing is ever controlled by accident."""
    words = [word.strip() for word in (text or "").split(",")]
    if "optimise" not in words:
        return {}
    hints = {}
    for word in words:
        key, _, value = word.partition("=")
        if key:
            hints[key.strip().lower()] = value.strip()
    return hints


def _positive(value: str, name: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def job_from_hints(hints: dict[str, str], *, job_id: str, gpus: int,
                   power: Power, hours_left: float, submitted: datetime,
                   **fields) -> ClusterJob:
    """A schedulable job. Raises ValueError when a hint makes no sense, and
    the caller then leaves the job alone."""
    deadline = None
    if hints.get("deadline"):
        text = hints["deadline"]
        if text.endswith("h"):
            deadline = submitted + timedelta(
                hours=_positive(text[:-1], "deadline"))
        else:
            deadline = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
    profile = hints.get("profile", "compute")
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
    flexible = "flexible" in hints
    if flexible and deadline is None:
        raise ValueError("a flexible job needs a deadline")
    kw = (_positive(hints["power_kw"], "power_kw") * power.pue
          if "power_kw" in hints else gpus * power.busy)
    if "hours" in hints:
        hours_left = min(hours_left, _positive(hints["hours"], "hours"))
    return ClusterJob(
        job_id=job_id, gpus=gpus, power_kw=kw, hours_left=hours_left,
        submitted=submitted, deadline=deadline, profile=PROFILES[profile],
        checkpointable="checkpoint" in hints, flexible=flexible,
        priority=int(hints.get("priority") or 0),
        plan_id=hints.get("plan", ""), **fields)
