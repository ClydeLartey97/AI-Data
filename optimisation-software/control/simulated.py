"""A pretend cluster. It drives the example day on the Control page and the
tests, using the same controller that runs a real one."""
from __future__ import annotations

import random
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from control.cluster import ClusterError, ClusterView
from control.controller import Controller
from control.store import Store
from core.dispatch import ClusterJob, Policy, factors, job_power

STEP = timedelta(minutes=5)


class SimulatedCluster:
    name = "Example cluster"
    can_cap = True

    def __init__(self, gpus: int, jobs: list[tuple[datetime, ClusterJob, str]]
                 ) -> None:
        self.gpus = gpus
        self.arrivals = sorted(jobs, key=lambda item: item[0])
        self.jobs: dict[str, ClusterJob] = {}
        self.names: dict[str, str] = {}
        self.finished: dict[str, datetime] = {}
        self.work = 0.0
        self.now: datetime | None = None

    def view(self, now: datetime) -> ClusterView:
        while self.arrivals and self.arrivals[0][0] <= now:
            _, job, name = self.arrivals.pop(0)
            self.jobs[job.job_id], self.names[job.job_id] = job, name
        self.now = now
        return ClusterView(self.gpus, list(self.jobs.values()), self.names)

    def _change(self, job_id: str, **fields) -> None:
        if job_id not in self.jobs:
            raise ClusterError(f"no job {job_id}")
        self.jobs[job_id] = replace(self.jobs[job_id], **fields)

    def start(self, job_id: str) -> None:
        job = self.jobs[job_id]
        if not job.running and job.gpus <= self.gpus - sum(
                other.gpus for other in self.jobs.values() if other.running):
            self._change(job_id, running=True, started=self.now, cap=0.6)

    def hold(self, job_id: str) -> None:
        self._change(job_id)

    def pause(self, job_id: str) -> None:
        job = self.jobs[job_id]
        if not job.checkpointable:
            raise ClusterError(f"{job_id} cannot be paused")
        self._change(job_id, running=False, started=None, cap=1.0,
                     hours_left=job.hours_left + job.restart_hours)

    def set_caps(self, caps: dict[str, float], resting: float) -> None:
        for job_id, cap in caps.items():
            if job_id in self.jobs and self.jobs[job_id].running:
                self._change(job_id, cap=cap)

    def restore(self) -> None:
        for job_id, job in list(self.jobs.items()):
            self._change(job_id, cap=1.0)

    def advance(self, step: timedelta = STEP) -> None:
        for job_id, job in list(self.jobs.items()):
            if not job.running:
                continue
            speed = factors(job, job.cap)[0]
            hours = step.total_seconds() / 3600 * speed
            self.work += min(hours, job.hours_left) * job.gpus
            if job.hours_left <= hours + 1e-9:
                del self.jobs[job_id]
                self.finished[job_id] = self.now + step
            else:
                self._change(job_id, hours_left=job.hours_left - hours)


#: How the example's jobs are grouped on the chart.
GROUPS = {"customer-model": "Customer models", "fine-tune": "Fine-tuning",
          "evaluation": "Evaluation and batch",
          "batch-inference": "Evaluation and batch",
          "pretraining": "Pretraining"}
IDLE = "Empty accelerators"

GPU_KW, IDLE_KW = 1.53, 0.3
EXAMPLE_GPUS = 64
EXAMPLE_LIMIT_KW = 72.0


def example_jobs(origin: datetime) -> list[tuple[datetime, ClusterJob, str]]:
    rng = random.Random(7)
    kinds = (  # name, accelerators, hours, priority, profile, can resume
        ("customer-model", (8,), (3, 6), 2, "memory_bound", False),
        ("pretraining", (16,), (8, 14), 0, "compute_bound", True),
        ("fine-tune", (4, 8), (1, 4), 1, "compute_bound", True),
        ("evaluation", (1, 2), (0.5, 2), 0, "memory_bound", True),
        ("batch-inference", (4, 8), (1, 5), 0, "memory_bound", True),
    )
    weights = (2, 2, 5, 8, 4)
    jobs = []
    for number in range(75):
        name, sizes, hours, priority, profile, resumes = rng.choices(
            kinds, weights)[0]
        gpus, length = rng.choice(sizes), rng.uniform(*hours)
        at = origin + timedelta(hours=0 if number < 14 else rng.uniform(0, 22))
        jobs.append((at, ClusterJob(
            f"{number + 1}", gpus, gpus * GPU_KW, length, at, priority,
            profile=profile, checkpointable=resumes), f"{name}-{number + 1}"))
    return jobs


def example_day(cut_percent: float = 30, cut_from: float = 16,
                cut_hours: float = 3) -> dict:
    """A day on a small power-limited site, with one grid power cut."""
    if not 0 <= cut_percent <= 60 or not 0 <= cut_from <= 23:
        raise ValueError("the cut must be 0 to 60% and start within the day")
    if not 0 < cut_hours <= 8:
        raise ValueError("the cut must last up to 8 hours")
    origin = datetime(2026, 1, 5, tzinfo=timezone.utc)
    cluster = SimulatedCluster(EXAMPLE_GPUS, example_jobs(origin))
    store = Store(":memory:")
    if cut_percent:
        store.add_limit(EXAMPLE_LIMIT_KW * (1 - cut_percent / 100),
                        origin + timedelta(hours=cut_from), cut_hours,
                        "Grid power cut", origin)
    controller = Controller(cluster, store, mode="auto",
                            limit_kw=EXAMPLE_LIMIT_KW, idle_gpu_kw=IDLE_KW,
                            policy=Policy(use_price=False))
    points, now = [], origin
    while now < origin + timedelta(days=1):
        controller.tick(now)
        # Power after this pass, which is what the site draws until the next.
        view = cluster.view(now)
        limit = controller.limit(now)
        running = [job for job in view.jobs if job.running]
        groups = {name: 0.0 for name in (*dict.fromkeys(GROUPS.values()), IDLE)}
        for job in running:
            kind = cluster.names[job.job_id].rsplit("-", 1)[0]
            groups[GROUPS[kind]] += job_power(job, job.cap)
        groups[IDLE] = IDLE_KW * (
            EXAMPLE_GPUS - sum(job.gpus for job in running))
        points.append({
            "groups": {name: round(kw, 2) for name, kw in groups.items()},
            "hour": (now - origin).total_seconds() / 3600,
            "power_kw": round(controller.expected_power(view, 0.0), 2),
            "limit_kw": limit, "running": len(running),
            "slowed": sum(1 for job in running if job.cap < 1),
            "waiting": len(view.jobs) - len(running)})
        cluster.advance()
        now += STEP
    log = [{"hour": (datetime.fromisoformat(row["at"]) - origin
                     ).total_seconds() / 3600,
            "job": cluster.names.get(row["job_id"], row["job_id"]),
            "kind": row["kind"], "cap": row["cap"], "reason": row["reason"]}
           for row in reversed(store.log(5000))]
    store.close()
    in_cut = [p for p in points
              if cut_percent and cut_from <= p["hour"] < cut_from + cut_hours]
    return {
        "gpus": EXAMPLE_GPUS, "limit_kw": EXAMPLE_LIMIT_KW,
        "cut": {"percent": cut_percent, "from": cut_from, "hours": cut_hours},
        "points": points, "log": log,
        "summary": {
            "jobs_finished": len(cluster.finished),
            "jobs_sent": len(cluster.finished) + len(cluster.jobs),
            "work_gpu_hours": round(cluster.work, 1),
            "peak_kw": max(p["power_kw"] for p in points),
            "steps_over_limit": sum(
                p["power_kw"] > p["limit_kw"] + 1e-6 for p in points),
            "paused": sum(row["kind"] == "pause" for row in log),
            "peak_kw_in_cut": max((p["power_kw"] for p in in_cut),
                                  default=None)},
    }
