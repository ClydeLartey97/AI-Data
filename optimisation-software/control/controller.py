"""The loop that keeps a cluster under its power limit.

Each pass reads the cluster, asks `core/dispatch.decide` what should run, and
turns the difference into actions. Nothing is remembered between passes except
the log, so every pass replans from what is really there: a job that overran, a
price that moved or a new power limit is dealt with on the next one.

Modes:
    watch    record what it would do, and change nothing
    approve  ask on the Control page first
    auto     act

Changes that cut power always go first. If one fails, or is still waiting for
approval, nothing that adds power happens on that pass.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable

from control.cluster import Cluster, ClusterError, ClusterView
from control.plans import Plan
from control.store import Store
from core.dispatch import (ClusterJob, ClusterState, Decision, Policy, decide,
                           factors, job_power)

MODES = ("watch", "approve", "auto")
#: Kinds that cut power or stop it rising, in the order they are carried out.
REDUCES = ("pause", "slow", "hold")
ADDS = ("start", "speed")

Prices = Callable[[datetime], tuple[float | None, ...]]


@dataclass(frozen=True)
class Action:
    job_id: str
    kind: str
    reason: str
    cap: float | None = None


def plan_actions(view: ClusterView, decision: Decision) -> list[Action]:
    """What has to change to get from the cluster as it is to the decision."""
    jobs = {job.job_id: job for job in view.jobs}
    actions = [Action(job_id, "pause", decision.reasons.get(job_id, ""))
               for job_id in decision.pause]
    actions += [Action(job_id, "hold", decision.reasons.get(job_id, ""))
                for job_id in decision.hold]
    starting = set(decision.start)
    actions += [Action(job_id, "start", "fits the power limit")
                for job_id in decision.start]
    for job_id, cap in decision.run.items():
        job = jobs[job_id]
        if not job.managed or not job.cappable or job_id in starting:
            continue
        if cap < job.cap - 1e-9:
            actions.append(Action(job_id, "slow", "makes room under the limit",
                                  cap))
        elif cap > job.cap + 1e-9:
            actions.append(Action(job_id, "speed", "power is spare", cap))
    order = {kind: index for index, kind in enumerate(REDUCES + ADDS)}
    return sorted(actions, key=lambda action: order[action.kind])


class Controller:
    def __init__(self, cluster: Cluster, store: Store, *, mode: str = "watch",
                 limit_kw: float | None = None, base_load_kw: float = 0.0,
                 idle_gpu_kw: float = 0.0, policy: Policy = Policy(),
                 prices: Prices | None = None,
                 meter: Callable[[], float] | None = None,
                 plans: Callable[[str], Plan] | None = None,
                 currency: str = "GBP") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.cluster, self.store, self.mode = cluster, store, mode
        self.limit_kw, self.base_load_kw = limit_kw, base_load_kw
        self.idle_gpu_kw = idle_gpu_kw
        self.policy = (policy if cluster.can_cap
                       else replace(policy, caps=(1.0,)))
        self.prices, self.meter, self.currency = prices, meter, currency
        self.plans = plans
        self.capping = False

    # Reading ----------------------------------------------------------
    def limit(self, now: datetime) -> float | None:
        limits = [row["limit_kw"] for row in self.store.limits(now)
                  if row["active"]]
        if self.limit_kw is not None:
            limits.append(self.limit_kw)
        return min(limits) if limits else None

    def expected_power(self, view: ClusterView, base: float) -> float:
        """What the site should be drawing, from the jobs that are running."""
        busy = sum(job.gpus for job in view.jobs if job.running)
        return (base + max(0, view.gpus - busy) * self.idle_gpu_kw
                + sum(job_power(job, job.cap)
                      for job in view.jobs if job.running))

    def with_plan(self, job: ClusterJob, now: datetime) -> ClusterJob:
        """The job with its saved plan and the work it has left. The cluster
        does not know the second once a job has been paused, so it is counted
        here from the time the job has run and how fast."""
        plan = self.plans(job.plan_id)
        kept = self.store.progress(job.job_id)
        if kept is None:
            left = min(job.hours_left, plan.work_hours)
        else:
            since, left = kept
            if job.running:
                ran = now - max(since, job.started or since)
                left -= (max(0.0, ran.total_seconds() / 3600)
                         * factors(job, job.cap)[0])
        left = max(0.05, left)
        self.store.save_progress(job.job_id, job.plan_id, now, left)
        return replace(job, plan=plan.stretches, hours_left=left,
                       deadline=job.deadline or plan.deadline,
                       restart_hours=plan.restart_hours)

    def tick(self, now: datetime) -> dict:
        """One pass. Always leaves a status behind, even when it fails."""
        try:
            view = self.cluster.view(now)
        except ClusterError as exc:
            status = {**(self.store.status() or {}), "error": str(exc),
                      "mode": self.mode, "cluster": self.cluster.name}
            status.pop("updated", None)
            self.store.save_status(status, now)
            return status
        notes = list(view.notes)
        for index, job in enumerate(view.jobs):
            if not (self.plans and job.managed and job.plan_id):
                continue
            try:
                view.jobs[index] = self.with_plan(job, now)
            except ValueError as exc:
                notes.append(f"Job {job.job_id} runs without a plan: {exc}")
        prices: tuple[float | None, ...] = ()
        if self.prices:
            try:
                prices = self.prices(now)
            except Exception as exc:  # any feed failure means no prices
                notes.append(f"No prices, so jobs do not wait for them: {exc}")
        expected = self.expected_power(view, self.base_load_kw)
        base, metered = self.base_load_kw, None
        if self.meter:
            try:
                metered = self.meter()
                # Whatever the estimates miss is treated as extra base load.
                base = max(0.0, base + metered - expected)
            except (ClusterError, ValueError) as exc:
                notes.append(f"The power meter could not be read: {exc}")
        limit = self.limit(now)
        decision = decide(ClusterState(
            now, view.gpus, limit, tuple(view.jobs), base_load_kw=base,
            idle_gpu_kw=self.idle_gpu_kw, prices=prices), self.policy)
        actions = plan_actions(view, decision)
        problems = self._carry_out(actions, view, decision, now)
        power = metered if metered is not None else expected
        price = prices[0] if prices else None
        running = [job for job in view.jobs if job.running]
        status = {
            "cluster": self.cluster.name, "mode": self.mode,
            "currency": self.currency, "gpus": view.gpus,
            "gpus_busy": sum(job.gpus for job in running),
            "power_kw": power, "power_metered": metered is not None,
            "planned_kw": decision.power_kw, "limit_kw": limit,
            "usual_limit_kw": self.limit_kw,
            "shortfall_kw": decision.shortfall_kw, "price": price,
            "can_cap": self.cluster.can_cap, "notes": notes,
            "error": "; ".join(problems),
            "jobs": [self._describe(job, view, decision)
                     for job in sorted(view.jobs, key=lambda job: (
                         not job.running, -job.priority, job.submitted))][:200],
            "job_count": len(view.jobs),
        }
        self.store.save_status(status, now)
        self.store.add_sample(now, power, limit, price, len(running),
                              len(view.jobs) - len(running))
        return status

    @staticmethod
    def _describe(job, view: ClusterView, decision: Decision) -> dict:
        return {"job_id": job.job_id, "name": view.names.get(job.job_id, ""),
                "running": job.running, "managed": job.managed,
                "gpus": job.gpus, "cap": job.cap if job.running else None,
                "power_kw": job_power(job, job.cap) if job.running else 0.0,
                "deadline": job.deadline.isoformat() if job.deadline else None,
                "reason": ("" if job.job_id in decision.run and not job.plan
                           else decision.reasons.get(job.job_id, ""))}

    # Acting -----------------------------------------------------------
    def _carry_out(self, actions: list[Action], view: ClusterView,
                   decision: Decision, now: datetime) -> list[str]:
        last = self.store.last_actions()
        if self.mode == "watch":
            for action in actions:
                if not self._same(last.get(action.job_id), action):
                    self._record(action, now, "would")
            return []
        ready, blocked = actions, False
        records: dict[Action, int] = {}
        if self.mode == "approve":
            ready, records, blocked = self._approved(actions, last, now)
        problems: list[str] = []
        paused = False
        caps = {job.job_id: job.cap for job in view.jobs if job.running}
        # A lower cap is applied before anything that adds power.
        for kinds in (REDUCES, ADDS):
            if kinds is ADDS and (blocked or paused or problems):
                # Paused jobs take a while to stop, so anything that uses
                # their power waits for the next pass.
                break
            now_ready = [action for action in ready if action.kind in kinds]
            for action in now_ready:
                if action.cap is not None:
                    caps[action.job_id] = action.cap
                    continue
                repeat = (action.kind in {"hold", "start"}
                          and self._same(last.get(action.job_id), action)
                          and last[action.job_id]["status"] == "done")
                try:
                    getattr(self.cluster, action.kind)(action.job_id)
                except ClusterError as exc:
                    problems.append(str(exc))
                    self._finish(action, now, records, "failed", str(exc))
                    continue
                paused = paused or action.kind == "pause"
                if action.kind == "pause":
                    caps.pop(action.job_id, None)
                    self._note_restart(view, action.job_id, now)
                if not repeat:
                    self._finish(action, now, records, "done")
            capping = [action for action in now_ready
                       if action.cap is not None]
            # Runs on every pass, not only when a limit changes. Empty
            # accelerators are set to the lowest limit so a new job cannot
            # begin at full power, and a job that did not opt in is lifted
            # back to full if it lands on one.
            if not (self.cluster.can_cap
                    and (self.mode == "auto" or ready or self.capping)
                    and (capping or kinds is REDUCES)):
                continue
            self.capping = True
            managed = {job.job_id for job in view.jobs if job.managed}
            error = ""
            try:
                self.cluster.set_caps(
                    {job_id: cap for job_id, cap in caps.items()
                     if job_id in managed}, min(self.policy.caps))
            except ClusterError as exc:
                error = str(exc)
                problems.append(error)
            for action in capping:
                self._finish(action, now, records,
                             "failed" if error else "done", error)
        return problems

    def _note_restart(self, view: ClusterView, job_id: str,
                      now: datetime) -> None:
        """A paused job has to load again before it makes progress."""
        job = next(job for job in view.jobs if job.job_id == job_id)
        if job.plan:
            self.store.save_progress(job_id, job.plan_id, now,
                                     job.hours_left + job.restart_hours)

    @staticmethod
    def _same(row: dict | None, action: Action) -> bool:
        return (row is not None and row["kind"] == action.kind
                and row["cap"] == action.cap)

    def _record(self, action: Action, now: datetime, status: str,
                error: str = "") -> int:
        return self.store.add_action(now, action.job_id, action.kind,
                                     action.cap, action.reason, status, error)

    def _finish(self, action: Action, now: datetime,
                records: dict[Action, int], status: str,
                error: str = "") -> None:
        if action in records:
            self.store.set_action(records[action], status, error)
        else:
            self._record(action, now, status, error)

    def _approved(self, actions: list[Action], last: dict[str, dict],
                  now: datetime
                  ) -> tuple[list[Action], dict[Action, int], bool]:
        """Match actions to what has been approved. Returns the ones to carry
        out, their log rows, and whether a power cut is still unanswered."""
        open_rows = {(row["job_id"], row["kind"], row["cap"]): row
                     for row in self.store.open_actions()}
        ready, records, blocked = [], {}, False
        for action in actions:
            row = open_rows.pop((action.job_id, action.kind, action.cap), None)
            before = last.get(action.job_id)
            if row is None and self._same(before, action):
                if before["status"] == "done":
                    ready.append(action)  # already agreed; this renews it
                    continue
                if before["status"] == "refused":
                    blocked = blocked or action.kind in REDUCES
                    continue
            if row is None:
                self._record(action, now, "waiting")
                blocked = blocked or action.kind in REDUCES
            elif row["status"] == "approved":
                ready.append(action)
                records[action] = row["id"]
            else:
                blocked = blocked or action.kind in REDUCES
        for row in open_rows.values():
            self.store.set_action(row["id"], "out of date")
        return ready, records, blocked

    def release(self, now: datetime) -> list[str]:
        """Let every job this controller is holding start, and lift every
        power limit. Used when it stops, so nothing is left stuck."""
        problems = []
        if self.mode == "watch":
            return problems
        for row in self.store.open_actions():
            self.store.set_action(row["id"], "out of date")
        try:
            view = self.cluster.view(now)
        except ClusterError as exc:
            return [str(exc)]
        last = self.store.last_actions()
        for job in view.jobs:
            row = last.get(job.job_id)
            if (job.running or not job.managed or not row
                    or row["kind"] not in {"hold", "pause"}
                    or row["status"] != "done"):
                continue
            action = Action(job.job_id, "start", "controller stopped")
            try:
                self.cluster.start(job.job_id)
                self._record(action, now, "done")
            except ClusterError as exc:
                problems.append(str(exc))
                self._record(action, now, "failed", str(exc))
        try:
            self.cluster.restore()
        except ClusterError as exc:
            problems.append(str(exc))
        return problems
