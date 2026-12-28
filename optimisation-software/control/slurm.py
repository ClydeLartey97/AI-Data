"""Slurm, through `scontrol`.

A job opts in with its comment:

    sbatch --begin=now+10minutes --requeue \\
           --comment="optimise,checkpoint,deadline=24h" train.sh

Holding a job sets its earliest start a few minutes ahead and renews it. If
the controller stops, the time passes and Slurm starts the job as normal, so
nothing is left stuck. Pausing requeues the job; its script then starts again
from the top and must load its own checkpoint. That needs `--requeue` and the
`checkpoint` hint, and a job without both is never stopped.

Jobs held by a user or an administrator are left alone, and so are job arrays
and multi-part (heterogeneous) jobs. They still count towards power.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timedelta

from control.cluster import (ClusterError, ClusterView, Power, Runner,
                             job_from_hints, parse_hints, run_command)
from core.dispatch import ClusterJob

_FIELD = re.compile(r"([A-Za-z][\w/:.-]*)=(.*?)(?=\s+[A-Za-z][\w/:.-]*=|\s*$)")
_JOB_ID = re.compile(r"^\d+$")
_NODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_GRES = re.compile(r"gpu(?::[^\s:(),]+)?:(\d+)\(IDX:([\d,-]+)\)")
_UNAVAILABLE = ("DOWN", "DRAIN", "FAIL", "MAINT", "POWERED_DOWN", "UNKNOWN",
                "NOT_RESPONDING")
UNLIMITED_HOURS = 24.0 * 30


def fields(line: str) -> dict[str, str]:
    """`scontrol -o` prints one record per line as Key=Value pairs. The first
    value wins, because per-node details repeat some keys."""
    found: dict[str, str] = {}
    for key, value in _FIELD.findall(line):
        found.setdefault(key, value.strip())
    return found


def gpu_count(tres: str) -> int:
    match = re.search(r"(?:^|,)gres/gpu=(\d+)", tres or "")
    if match:
        return int(match.group(1))
    # Some sites only count typed accelerators, e.g. gres/gpu:h100=8.
    return sum(int(n) for n in re.findall(r"gres/gpu:[^=,]+=(\d+)", tres or ""))


def hours(text: str) -> float:
    """Slurm's days-hours:minutes:seconds."""
    if not text or text in {"UNLIMITED", "Partition_Limit", "NOT_SET", "INVALID"}:
        return UNLIMITED_HOURS
    days, _, clock = text.rpartition("-")
    parts = [int(part) for part in clock.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return (int(days or 0) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600)


def _indexes(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out.extend(range(int(first), int(last or first) + 1))
    return out


def node_names(text: str) -> list[str]:
    """`gpu[01-03],login1` as separate names."""
    names: list[str] = []
    for part in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", text or ""):
        match = re.fullmatch(r"(.*)\[([^\]]*)\]", part)
        if not match:
            names.append(part)
            continue
        for item in match.group(2).split(","):
            first, _, last = item.partition("-")
            for number in range(int(first), int(last or first) + 1):
                names.append(match.group(1) + str(number).zfill(len(first)))
    return names


class SlurmCluster:
    name = "Slurm"

    def __init__(self, power: Power, *, run: Runner = run_command,
                 hold_minutes: int = 10,
                 cap_command: list[str] | None = None,
                 gpu_watts: float = 0.0) -> None:
        if cap_command and not gpu_watts > 0:
            raise ValueError("cap_command needs gpu_watts, the full board limit")
        self.power = power
        self.run = run
        self.hold_minutes = hold_minutes
        self.cap_command = cap_command
        self.gpu_watts = gpu_watts
        #: (node, accelerator) -> cap last applied. One that is missing has
        #: not been set since this process started, so its state is unknown.
        self.applied: dict[tuple[str, int], float] = {}
        self.places: dict[str, list[tuple[str, int]]] = {}
        self.all_gpus: list[tuple[str, int]] = []

    @property
    def can_cap(self) -> bool:
        return bool(self.cap_command)

    def view(self, now: datetime) -> ClusterView:
        view = ClusterView(self._nodes(), [])
        self.places = {}
        text = self.run(["scontrol", "show", "job", "-d", "-o"])
        for line in text.splitlines():
            record = fields(line)
            if "JobId" in record:
                self._add(view, record, line, now)
        return view

    def _nodes(self) -> int:
        total, self.all_gpus = 0, []
        for line in self.run(["scontrol", "show", "node", "-o"]).splitlines():
            record = fields(line)
            count = gpu_count(record.get("CfgTRES", ""))
            if not count or any(word in record.get("State", "").upper()
                                for word in _UNAVAILABLE):
                continue
            total += count
            self.all_gpus += [(record["NodeName"], i) for i in range(count)]
        return total

    def _add(self, view: ClusterView, record: dict[str, str], line: str,
             now: datetime) -> None:
        state = record.get("JobState", "")
        running = state in {"RUNNING", "COMPLETING", "CONFIGURING"}
        if not running and state != "PENDING":
            return
        gpus = gpu_count(record.get("AllocTRES" if running else "ReqTRES", "")
                         or record.get("TRES", ""))
        if not gpus:
            return
        job_id = record["JobId"]
        view.names[job_id] = record.get("JobName", "")
        limit, ran = hours(record.get("TimeLimit", "")), hours(
            record.get("RunTime", "0:0"))
        common = dict(job_id=job_id, gpus=gpus,
                      hours_left=max(0.05, limit - ran),
                      submitted=self._time(record.get("SubmitTime"), now),
                      running=running,
                      started=(now - timedelta(hours=ran) if running else None))
        if running:
            self.places[job_id] = self._places(line)
        hints = parse_hints(record.get("Comment", ""))
        left_alone = (
            not _JOB_ID.match(job_id) or "ArrayJobId" in record
            or "HetJobId" in record or state in {"COMPLETING", "CONFIGURING"}
            or record.get("Reason") in {"JobHeldUser", "JobHeldAdmin"}
            or (not running and record.get("Dependency", "(null)")
                not in {"", "(null)"}))
        if hints and not left_alone:
            try:
                if record.get("Requeue") != "1":
                    hints.pop("checkpoint", None)
                view.jobs.append(job_from_hints(
                    hints, power=self.power, cappable=self.can_cap,
                    cap=self._cap_of(job_id) if running else 1.0, **common))
                return
            except ValueError as exc:
                view.notes.append(f"Job {job_id} is left alone: {exc}")
        if running:
            view.jobs.append(ClusterJob(
                power_kw=gpus * self.power.busy, managed=False, **common))

    @staticmethod
    def _time(text: str | None, default: datetime) -> datetime:
        try:
            # scontrol prints the cluster's local time with no offset.
            return datetime.fromisoformat(text or "").astimezone()
        except ValueError:
            return default

    @staticmethod
    def _places(line: str) -> list[tuple[str, int]]:
        """Which accelerators on which nodes, from `Nodes=n1 ... GRES=...`."""
        found = []
        for part in re.split(r"(?=\sNodes=)", line)[1:]:
            record = fields(part)
            gres = _GRES.search(record.get("GRES", ""))
            if gres:
                found += [(node, index)
                          for node in node_names(record["Nodes"])
                          for index in _indexes(gres.group(2))]
        return found

    def _cap_of(self, job_id: str) -> float:
        caps = [self.applied.get(place, 1.0)
                for place in self.places.get(job_id, [])]
        return max(caps, default=1.0)

    def _check(self, job_id: str) -> str:
        if not _JOB_ID.match(job_id):
            raise ClusterError(f"not a Slurm job ID: {job_id!r}")
        return job_id

    def start(self, job_id: str) -> None:
        self.run(["scontrol", "update", f"JobId={self._check(job_id)}",
                  "StartTime=now"])

    def hold(self, job_id: str) -> None:
        self.run(["scontrol", "update", f"JobId={self._check(job_id)}",
                  f"StartTime=now+{self.hold_minutes}minutes"])

    def pause(self, job_id: str) -> None:
        # Slurm waits about two minutes before starting a requeued job again,
        # and the controller holds it well before that.
        self.run(["scontrol", "requeue", self._check(job_id)])

    def set_caps(self, caps: dict[str, float], resting: float) -> None:
        """Limit accelerators job by job. Empty ones rest at `resting`, so a
        job that lands there starts slow and is raised on the next pass."""
        if not self.can_cap:
            return
        wanted = {place: resting for place in self.all_gpus}
        for job_id, places in self.places.items():
            for place in places:
                # A job that is not ours always gets full power.
                wanted[place] = caps.get(job_id, 1.0)
        changes = {place: cap for place, cap in wanted.items()
                   if self.applied.get(place) != cap}
        # Lower first, so the total never rises above the plan on the way.
        lower = {place: cap for place, cap in changes.items()
                 if cap < self.applied.get(place, 1.0)}
        self._apply(lower)
        self._apply({place: cap for place, cap in changes.items()
                     if place not in lower})

    def _apply(self, changes: dict[tuple[str, int], float]) -> None:
        groups: dict[tuple[str, float], list[int]] = defaultdict(list)
        for (node, index), cap in changes.items():
            groups[node, cap].append(index)
        for (node, cap), indexes in sorted(groups.items()):
            if not _NODE.match(node):
                raise ClusterError(f"unexpected node name {node!r}")
            values = {"node": node, "watts": str(round(self.gpu_watts * cap)),
                      "gpus": ",".join(map(str, sorted(indexes)))}
            self.run([part.format(**values) for part in self.cap_command])
            for index in indexes:
                self.applied[node, index] = cap

    def restore(self) -> None:
        """Put accelerators back to full power. A fresh process does not know
        which were limited, so it sets them all."""
        if self.can_cap:
            if not self.all_gpus:
                self._nodes()
            self._apply({place: 1.0 for place in self.applied or self.all_gpus
                         if self.applied.get(place) != 1.0})
