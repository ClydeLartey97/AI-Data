"""The controller against stand-ins for Slurm and Kubernetes. They answer the
way the tools' documentation describes; no real cluster is used."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from control import run as command
from control.cluster import (ClusterError, ClusterView, Power, job_from_hints,
                             parse_hints)
from control.controller import Controller
from control.kubernetes import KubernetesCluster
from control.simulated import SimulatedCluster, example_day
from control.slurm import SlurmCluster, fields, gpu_count, hours, node_names
from control.store import Store
from core.dispatch import ClusterJob, Policy

NOW = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
POWER = Power(1.0)
CAP = ["ssh", "{node}", "sudo", "nvidia-smi", "-i", "{gpus}", "-pl", "{watts}"]


class FakeSlurm:
    """Keeps a job table and applies the scontrol commands it is sent."""

    def __init__(self, *jobs, nodes=2):
        self.jobs = {row["JobId"]: row for row in jobs}
        self.nodes, self.sent, self.fail = nodes, [], ()

    def __call__(self, words):
        self.sent.append(words)
        if any(bad in " ".join(words) for bad in self.fail):
            raise ClusterError("refused")
        if words[:3] == ["scontrol", "show", "node"]:
            return "".join(
                f"NodeName=gpu{i} Arch=x86_64 CfgTRES=cpu=64,gres/gpu=4 "
                f"State=MIXED OS=Linux 5.15 #1 SMP\n" for i in range(self.nodes))
        if words[:3] == ["scontrol", "show", "job"]:
            return "".join(" ".join(f"{k}={v}" for k, v in row.items()) + "\n"
                           for row in self.jobs.values())
        if words[:2] == ["scontrol", "requeue"]:
            row = self.jobs[words[2]]
            row.update(JobState="PENDING", Reason="BeginTime", RunTime="0:0")
            row.pop("Nodes", None), row.pop("GRES", None)
        return ""

    def changes(self):
        return [" ".join(words) for words in self.sent
                if words[:2] != ["scontrol", "show"]]


def slurm_job(number, gpus=2, state="PENDING", comment="optimise", place=None,
              **extra):
    row = {"JobId": str(number), "JobName": f"job{number}", "Priority": "10",
           "JobState": state, "Reason": "None", "Dependency": "(null)",
           "Requeue": "1", "RunTime": "02:00:00" if state == "RUNNING" else "0:0",
           "TimeLimit": "1-00:00:00", "SubmitTime": "2026-01-05T08:00:00",
           "ReqTRES": f"cpu=8,gres/gpu={gpus}",
           "AllocTRES": (f"cpu=8,gres/gpu={gpus}" if state == "RUNNING"
                         else "(null)"), "Comment": comment, **extra}
    if place:
        row.update(Nodes=place[0], GRES=f"gpu:h100:{gpus}(IDX:{place[1]})")
    return row


def controller(fake, mode="auto", limit=None, cap=False, **more):
    cluster = SlurmCluster(POWER, run=fake,
                           **({"cap_command": CAP, "gpu_watts": 700}
                              if cap else {}))
    return Controller(cluster, Store(":memory:"), mode=mode, limit_kw=limit,
                      policy=Policy(use_price=False), **more)


# Reading Slurm ----------------------------------------------------------
def test_slurm_records_are_read_even_with_spaces_in_values():
    row = fields("JobId=7 JobName=my long job Comment=optimise,deadline=12h "
                 "TRES=cpu=1,gres/gpu=2 Command=/a/b c.sh")
    assert row["JobName"] == "my long job"
    assert row["Comment"] == "optimise,deadline=12h"
    assert row["TRES"] == "cpu=1,gres/gpu=2"


def test_slurm_counts_times_and_node_lists():
    assert gpu_count("cpu=4,gres/gpu=8,gres/gpu:h100=8") == 8
    assert gpu_count("cpu=4,gres/gpu:h100=8") == 8
    assert gpu_count("cpu=4") == 0
    assert hours("2-03:30:00") == 51.5
    assert hours("30:00") == 0.5
    assert hours("UNLIMITED") == 720
    assert node_names("gpu[01-03,07],login") == [
        "gpu01", "gpu02", "gpu03", "gpu07", "login"]


def test_only_jobs_that_opted_in_are_controlled():
    fake = FakeSlurm(
        slurm_job(1), slurm_job(2, comment="(null)"),
        slurm_job(3, Reason="JobHeldUser"), slurm_job(4, ArrayJobId="4"),
        slurm_job(5, state="RUNNING", comment="(null)", place=("gpu0", "0-1")),
        slurm_job(6, comment="optimise,flexible"),
        slurm_job(7, Dependency="afterok:1(unfulfilled)"))
    view = SlurmCluster(POWER, run=fake).view(NOW)
    assert view.gpus == 8
    assert {j.job_id: j.managed for j in view.jobs} == {"1": True, "5": False}
    assert view.notes == ["Job 6 is left alone: a flexible job needs a deadline"]


def test_nodes_that_are_down_are_not_counted():
    fake = FakeSlurm()
    down = fake(["scontrol", "show", "node", "-o"]).replace(
        "State=MIXED", "State=IDLE+DRAIN", 1)
    cluster = SlurmCluster(POWER, run=lambda words: down)
    assert cluster._nodes() == 4


def test_a_job_without_requeue_cannot_be_paused():
    view = SlurmCluster(POWER, run=FakeSlurm(slurm_job(
        1, comment="optimise,checkpoint", Requeue="0"))).view(NOW)
    assert view.jobs[0].checkpointable is False


# Acting on Slurm --------------------------------------------------------
def test_watch_mode_changes_nothing():
    fake = FakeSlurm(slurm_job(1), slurm_job(2, 4), slurm_job(3, 4))
    watching = controller(fake, "watch", limit=5)
    watching.tick(NOW)
    assert fake.changes() == []
    log = watching.store.log()
    assert {row["status"] for row in log} == {"would"}
    watching.tick(NOW + timedelta(minutes=1))
    assert len(watching.store.log()) == len(log)  # not repeated every pass
    assert watching.release(NOW) == [] and fake.changes() == []


def test_auto_mode_starts_what_fits_and_holds_the_rest():
    fake = FakeSlurm(slurm_job(1, 4), slurm_job(2, 4))
    auto = controller(fake, limit=5)
    status = auto.tick(NOW)
    assert fake.changes() == [
        "scontrol update JobId=2 StartTime=now+10minutes",
        "scontrol update JobId=1 StartTime=now"]
    assert status["error"] == ""
    fake.sent.clear()
    auto.tick(NOW + timedelta(minutes=1))
    # The hold is renewed so it does not lapse, but is logged only once.
    assert "scontrol update JobId=2 StartTime=now+10minutes" in fake.changes()
    assert len(auto.store.log()) == 2


def test_a_power_cut_pauses_then_starts_again_when_it_ends():
    fake = FakeSlurm(
        slurm_job(1, 4, "RUNNING", "optimise,checkpoint", ("gpu0", "0-3")),
        slurm_job(2, 4, "RUNNING", "optimise,priority=3", ("gpu1", "0-3")))
    auto = controller(fake, limit=10)
    assert auto.tick(NOW)["power_kw"] == 8 and fake.changes() == []
    cut = auto.store.add_limit(5, NOW, 1, "Grid power cut", NOW)
    status = auto.tick(NOW + timedelta(minutes=1))
    assert fake.changes() == ["scontrol requeue 1"]
    assert status["limit_kw"] == 5
    auto.tick(NOW + timedelta(minutes=2))
    assert fake.changes()[-1] == "scontrol update JobId=1 StartTime=now+10minutes"
    auto.store.cancel_limit(cut)
    auto.tick(NOW + timedelta(minutes=3))
    assert fake.changes()[-1] == "scontrol update JobId=1 StartTime=now"


def test_power_limits_reach_the_right_accelerators():
    fake = FakeSlurm(
        slurm_job(1, 4, "RUNNING", place=("gpu0", "0-3")),
        slurm_job(2, 2, "RUNNING", "(null)", place=("gpu1", "0-1")))
    auto = controller(fake, limit=5.2, cap=True)
    auto.tick(NOW)
    sent = fake.changes()
    assert "ssh gpu0 sudo nvidia-smi -i 0,1,2,3 -pl 490" in sent
    # Empty accelerators rest low. The job that did not opt in gets full power.
    assert "ssh gpu1 sudo nvidia-smi -i 2,3 -pl 420" in sent
    assert "ssh gpu1 sudo nvidia-smi -i 0,1 -pl 700" in sent
    fake.sent.clear()
    auto.tick(NOW + timedelta(minutes=1))
    assert fake.changes() == []  # nothing to change
    auto.release(NOW)
    assert sorted(fake.changes()) == [
        "ssh gpu0 sudo nvidia-smi -i 0,1,2,3 -pl 700",
        "ssh gpu1 sudo nvidia-smi -i 2,3 -pl 700"]


def test_a_restart_after_a_crash_does_not_trust_old_power_limits():
    fake = FakeSlurm(slurm_job(1, 4, "RUNNING", place=("gpu0", "0-3")))
    controller(fake, cap=True).tick(NOW)
    # The accelerators may still be limited from the last run, so they are set.
    assert "ssh gpu0 sudo nvidia-smi -i 0,1,2,3 -pl 700" in fake.changes()


def test_nothing_that_adds_power_happens_after_a_failed_cut():
    fake = FakeSlurm(
        slurm_job(1, 4, "RUNNING", "optimise,checkpoint", ("gpu0", "0-3")),
        slurm_job(2, 1, comment="optimise,priority=5"))
    fake.fail = ("requeue",)
    auto = controller(fake, limit=2)
    status = auto.tick(NOW)
    assert "refused" in status["error"]
    assert not any(line.endswith("StartTime=now") for line in fake.changes())
    assert auto.store.log()[0]["status"] == "failed"


def test_a_failed_power_limit_is_logged_as_failed():
    fake = FakeSlurm(slurm_job(1, 4, "RUNNING", place=("gpu0", "0-3")))
    fake.fail = ("nvidia-smi",)
    auto = controller(fake, limit=3.5, cap=True)
    assert auto.tick(NOW)["error"]
    assert auto.store.log()[0]["status"] == "failed"


def test_stopping_lets_held_jobs_go():
    fake = FakeSlurm(slurm_job(1, 4), slurm_job(2, 4))
    auto = controller(fake, limit=5)
    auto.tick(NOW)
    fake.sent.clear()
    assert auto.release(NOW) == []
    assert fake.changes() == ["scontrol update JobId=2 StartTime=now"]


# Approval ---------------------------------------------------------------
def test_approve_mode_waits_and_puts_power_cuts_first():
    fake = FakeSlurm(
        slurm_job(1, 4, "RUNNING", "optimise,checkpoint", ("gpu0", "0-3")),
        slurm_job(2, 1, comment="optimise,priority=5"))
    asking = controller(fake, "approve", limit=2)
    asking.tick(NOW)
    assert fake.changes() == []
    kinds = {row["kind"]: row["id"] for row in asking.store.open_actions()}
    assert set(kinds) == {"pause", "start"}
    # Approving only the start does nothing while the cut is unanswered.
    asking.store.answer([kinds["start"]], True)
    asking.tick(NOW + timedelta(minutes=1))
    assert fake.changes() == []
    asking.store.answer([kinds["pause"]], True)
    asking.tick(NOW + timedelta(minutes=2))
    assert fake.changes() == ["scontrol requeue 1"]


def test_a_refused_action_is_not_asked_again():
    fake = FakeSlurm(slurm_job(1))
    asking = controller(fake, "approve")
    asking.tick(NOW)
    row, = asking.store.open_actions()
    assert asking.store.answer([row["id"]], False) == 1
    assert asking.store.answer([row["id"]], True) == 0
    asking.tick(NOW + timedelta(minutes=1))
    assert asking.store.open_actions() == [] and fake.changes() == []


def test_requests_that_no_longer_apply_go_out_of_date():
    fake = FakeSlurm(slurm_job(1))
    asking = controller(fake, "approve")
    asking.tick(NOW)
    fake.jobs.clear()
    asking.tick(NOW + timedelta(minutes=1))
    assert asking.store.open_actions() == []
    assert asking.store.log()[0]["status"] == "out of date"


# Failure ----------------------------------------------------------------
def test_an_unreadable_cluster_is_reported_and_nothing_is_done():
    fake = FakeSlurm(slurm_job(1))
    fake.fail = ("show",)
    auto = controller(fake)
    assert auto.tick(NOW)["error"] == "refused"
    assert fake.changes() == []


def test_a_failed_price_feed_does_not_stop_the_controller():
    def broken(now):
        raise OSError("offline")
    fake = FakeSlurm(slurm_job(1))
    status = controller(fake, prices=broken).tick(NOW)
    assert "offline" in status["notes"][0]
    assert fake.changes() == ["scontrol update JobId=1 StartTime=now"]


def test_a_meter_reading_above_the_estimate_leaves_less_room():
    jobs = (slurm_job(1, 4, "RUNNING", place=("gpu0", "0-3")), slurm_job(2, 2))
    assert controller(FakeSlurm(*jobs), limit=7).tick(NOW)["planned_kw"] == 6
    fake = FakeSlurm(*jobs)
    status = controller(fake, limit=7, meter=lambda: 6.0).tick(NOW)
    assert status["power_kw"] == 6 and status["power_metered"]
    assert fake.changes() == ["scontrol update JobId=2 StartTime=now+10minutes"]


# Kubernetes -------------------------------------------------------------
class FakeKube:
    def __init__(self, jobs, pods=()):
        self.jobs, self.pods, self.sent = {j["metadata"]["name"]: j
                                           for j in jobs}, list(pods), []

    def __call__(self, words):
        self.sent.append(words)
        if words[1] == "patch":
            self.jobs[words[3]]["spec"].update(json.loads(words[-1])["spec"])
            return ""
        items = {"nodes": [{"status": {"allocatable": {"nvidia.com/gpu": "8"}}},
                           {"spec": {"unschedulable": True}, "status": {
                               "allocatable": {"nvidia.com/gpu": "8"}}}],
                 "jobs": list(self.jobs.values()), "pods": self.pods}[words[2]]
        return json.dumps({"items": items})


def pod_spec(gpus):
    return {"containers": [{"resources": {"limits": {
        "nvidia.com/gpu": str(gpus)}}}]}


def kube_job(name, gpus=4, active=False, hints="", **spec):
    return {"metadata": {"name": name, "namespace": "ml", "uid": name,
                         "creationTimestamp": "2026-01-05T08:00:00Z",
                         "annotations": {"optimisation-software/hints": hints}},
            "spec": {"suspend": not active, "template": {
                "spec": pod_spec(gpus)}, **spec},
            "status": ({"ready": 1, "startTime": "2026-01-05T09:00:00Z"}
                       if active else {})}


def kube(fake, **more):
    return Controller(KubernetesCluster(POWER, run=fake), Store(":memory:"),
                      mode="auto", policy=Policy(use_price=False), **more)


def test_kubernetes_jobs_are_suspended_and_resumed():
    fake = FakeKube([kube_job("a", active=True, hints="checkpoint"),
                     kube_job("b", hints="priority=2")])
    auto = kube(fake, limit_kw=4)
    auto.tick(NOW)
    assert fake.jobs["b"]["spec"]["suspend"] is True  # a holds the power
    cut = auto.store.add_limit(1, NOW, 1, "cut", NOW)
    auto.tick(NOW + timedelta(minutes=1))
    assert fake.jobs["a"]["spec"]["suspend"] is True
    fake.jobs["a"]["status"] = {}
    auto.store.cancel_limit(cut)
    auto.tick(NOW + timedelta(minutes=2))
    assert fake.jobs["b"]["spec"]["suspend"] is False  # more important


def test_kubernetes_counts_other_peoples_pods_and_skips_finished_jobs():
    done = kube_job("done")
    done["status"] = {"conditions": [{"type": "Complete", "status": "True"}]}
    fake = FakeKube([kube_job("a", active=True), done], [
        {"metadata": {"name": "web", "namespace": "x",
                      "creationTimestamp": "2026-01-05T08:00:00Z"},
         "spec": pod_spec(3)},
        {"metadata": {"name": "a-1", "namespace": "ml",
                      "creationTimestamp": "2026-01-05T08:00:00Z",
                      "ownerReferences": [{"uid": "a"}]}, "spec": pod_spec(4)}])
    view = KubernetesCluster(POWER, run=fake).view(NOW)
    assert view.gpus == 8
    assert {j.job_id: (j.gpus, j.managed) for j in view.jobs} == {
        "ml/a": (4, True), "pod:x/web": (3, False)}


# Hints, store, settings -------------------------------------------------
def test_hints():
    assert parse_hints("optimised, deadline=3h") == {}
    assert parse_hints("") == {}
    hints = parse_hints("optimise, checkpoint, deadline=12h, profile=memory")
    made = job_from_hints(hints, job_id="1", gpus=2, power=Power(1.0, pue=1.5),
                          hours_left=4, submitted=NOW)
    assert made.deadline == NOW + timedelta(hours=12)
    assert (made.power_kw, made.profile) == (3.0, "memory_bound")
    for bad in ("deadline=soon", "profile=fast", "power_kw=-1", "priority=x",
                "flexible"):
        with pytest.raises(ValueError):
            job_from_hints(parse_hints("optimise," + bad), job_id="1", gpus=1,
                           power=POWER, hours_left=1, submitted=NOW)


@pytest.mark.parametrize("job_id", ["1; rm -rf /", "--help", "", "1,2"])
def test_job_ids_that_are_not_numbers_never_reach_slurm(job_id):
    fake = FakeSlurm()
    cluster = SlurmCluster(POWER, run=fake)
    for act in (cluster.start, cluster.hold, cluster.pause):
        with pytest.raises(ClusterError):
            act(job_id)
    assert fake.sent == []


def test_limits_are_checked_and_expire():
    store = Store(":memory:")
    for limit, length in ((-1, 1), (float("nan"), 1), (5, 0), (5, 200), (True, 1)):
        with pytest.raises(ValueError):
            store.add_limit(limit, NOW, length, "", NOW)
    store.add_limit(5, NOW + timedelta(hours=1), 1, "later", NOW)
    assert store.limits(NOW)[0]["active"] is False
    assert store.limits(NOW + timedelta(hours=1))[0]["active"] is True
    assert store.limits(NOW + timedelta(hours=2)) == []


def test_settings_are_checked(tmp_path, capsys):
    path = tmp_path / "control.json"
    path.write_text(json.dumps(command.EXAMPLE))
    config = command.load_config(path)
    assert config["mode"] == "watch"
    made = command.build(config, Store(":memory:"))
    assert made.cluster.name == "Slurm" and made.policy.caps == (1.0,)
    for change in ({"mode": "yolo"}, {"typo": 1}, {"pue": .5}, {"gpu_kw": "x"},
                   {"interval_seconds": 5}, {"cap_command": "rm -rf"}):
        path.write_text(json.dumps({**command.EXAMPLE, **change}))
        with pytest.raises(ValueError):
            command.load_config(path)
    assert command.main(["--config", str(tmp_path / "none.json")]) == 2
    assert "--example-config" in capsys.readouterr().err


def test_past_prices_are_never_treated_as_a_forecast(monkeypatch):
    from types import SimpleNamespace
    old = SimpleNamespace(series=[SimpleNamespace(
        timestamp=NOW - timedelta(days=1), price=5)])
    monkeypatch.setattr("app.markets.load_market", lambda *a, **k: old)
    with pytest.raises(ValueError, match="hours ahead"):
        command.MarketPrices("GB", "national")(NOW)


# The example day --------------------------------------------------------
def test_the_example_day_stays_under_the_limit_through_a_cut():
    day = example_day()
    assert day["summary"]["steps_over_limit"] == 0
    assert day["summary"]["peak_kw_in_cut"] <= day["limit_kw"] * 0.7
    assert day["summary"]["paused"] > 0
    assert day["summary"]["jobs_finished"] > 50
    assert example_day() == day  # the same every time
    # Jobs that cannot resume are never paused.
    assert not any(row["kind"] == "pause" and row["job"].startswith("customer")
                   for row in day["log"])
    with pytest.raises(ValueError):
        example_day(cut_percent=90)
