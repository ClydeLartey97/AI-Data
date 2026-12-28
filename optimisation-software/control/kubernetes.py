"""Kubernetes, through `kubectl`.

A Job opts in with a label, and says the rest in annotations:

    metadata:
      labels:      {optimisation-software/managed: "true"}
      annotations: {optimisation-software/hints: "checkpoint,deadline=24h",
                    optimisation-software/hours: "6"}
    spec:
      suspend: true

Holding and pausing both set the Job's own `spec.suspend` field. Suspending a
running Job deletes its pods, so only Jobs with the `checkpoint` hint are ever
paused. A suspended Job stays suspended if the controller is killed; run
`python -m control.run --release` to let everything go.

Power limits per job are not supported here yet, so on Kubernetes the
controller manages power by choosing what runs.
"""
from __future__ import annotations

import json
from datetime import datetime

from control.cluster import (ClusterError, ClusterView, Power, Runner,
                             job_from_hints, parse_hints, run_command)
from core.dispatch import ClusterJob

PREFIX = "optimisation-software"
LABEL = f"{PREFIX}/managed"
GPU = "nvidia.com/gpu"
DEFAULT_HOURS = 24.0


def _time(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


def _gpus(pod_spec: dict) -> int:
    return sum(int((container.get("resources", {}).get("limits") or {})
                   .get(GPU, 0)) for container in pod_spec.get("containers", []))


class KubernetesCluster:
    name = "Kubernetes"
    can_cap = False

    def __init__(self, power: Power, *, run: Runner = run_command,
                 context: str = "") -> None:
        self.power = power
        self.run = run
        self.base = ["kubectl"] + (["--context", context] if context else [])

    def _get(self, *what: str) -> list[dict]:
        text = self.run([*self.base, "get", *what, "-o", "json"])
        try:
            return json.loads(text)["items"]
        except (json.JSONDecodeError, KeyError) as exc:
            raise ClusterError("kubectl did not return a list") from exc

    def view(self, now: datetime) -> ClusterView:
        gpus = sum(int(node.get("status", {}).get("allocatable", {}).get(GPU, 0))
                   for node in self._get("nodes")
                   if not node.get("spec", {}).get("unschedulable"))
        view = ClusterView(gpus, [])
        ours = set()
        for item in self._get("jobs", "-A", "-l", f"{LABEL}=true"):
            meta, spec = item["metadata"], item["spec"]
            status = item.get("status", {})
            if any(c.get("type") in {"Complete", "Failed"}
                   and c.get("status") == "True"
                   for c in status.get("conditions") or []):
                continue
            job_id = f"{meta['namespace']}/{meta['name']}"
            count = _gpus(spec["template"]["spec"]) * spec.get("parallelism", 1)
            if not count:
                continue
            notes = meta.get("annotations") or {}
            # Pods that are still pending draw no power yet.
            running = (not spec.get("suspend")
                       and (status.get("ready") or 0) > 0)
            began = _time(status.get("startTime")) if running else None
            ran = (now - began).total_seconds() / 3600 if began else 0.0
            try:
                asked = float(notes.get(f"{PREFIX}/hours") or
                              spec.get("activeDeadlineSeconds", 0) / 3600
                              or DEFAULT_HOURS)
                job = job_from_hints(
                    parse_hints("optimise," + notes.get(f"{PREFIX}/hints", "")),
                    job_id=job_id, gpus=count, power=self.power,
                    hours_left=max(0.05, asked - ran),
                    submitted=_time(meta["creationTimestamp"]) or now,
                    running=running, started=began, cappable=False)
            except ValueError as exc:
                view.notes.append(f"Job {job_id} is left alone: {exc}")
                continue  # its pods are counted below
            ours.add(meta.get("uid") or job_id)
            view.jobs.append(job)
            view.names[job_id] = meta["name"]
        for pod in self._get("pods", "-A",
                             "--field-selector=status.phase=Running"):
            meta = pod["metadata"]
            if any(owner.get("uid") in ours
                   for owner in meta.get("ownerReferences") or []):
                continue
            count = _gpus(pod["spec"])
            if count:
                job_id = f"pod:{meta['namespace']}/{meta['name']}"
                view.names[job_id] = meta["name"]
                view.jobs.append(ClusterJob(
                    job_id, count, count * self.power.busy, DEFAULT_HOURS,
                    _time(meta["creationTimestamp"]) or now, managed=False,
                    running=True,
                    started=_time(pod.get("status", {}).get("startTime"))))
        return view

    def _suspend(self, job_id: str, value: bool) -> None:
        namespace, _, name = job_id.partition("/")
        if not name or job_id.startswith(("pod:", "-")) or name.startswith("-"):
            raise ClusterError(f"not a managed Job: {job_id!r}")
        self.run([*self.base, "patch", "job", name, "-n", namespace,
                  "--type=merge", "-p",
                  json.dumps({"spec": {"suspend": value}})])

    def start(self, job_id: str) -> None:
        self._suspend(job_id, False)

    def hold(self, job_id: str) -> None:
        self._suspend(job_id, True)

    def pause(self, job_id: str) -> None:
        self._suspend(job_id, True)

    def set_caps(self, caps: dict[str, float], resting: float) -> None:
        return None

    def restore(self) -> None:
        return None
