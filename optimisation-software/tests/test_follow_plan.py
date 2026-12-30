"""The controller carries out a plan saved on the Long jobs page. A pretend
cluster and a stand-in for Slurm are used; no real cluster is."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from control.controller import Controller
from control.plans import SavedPlans, stretches
from control.simulated import STEP, SimulatedCluster
from control.slurm import SlurmCluster
from control.store import Store
from core.dispatch import (ClusterJob, ClusterState, Policy, decide, job_power,
                           plan_finish)
from core.long_jobs import LongJob
from tests.test_control import POWER, FakeSlurm, slurm_job

NOW = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
PLAN_ID = "0123456789ab"


def at(hours):
    return NOW + timedelta(hours=hours)


def long_job(hours, *, deadline=24, work=None, **more):
    """A saved plan from (first hour, last hour, power level) stretches."""
    slots = int(deadline * 2)
    running, level = [0.0] * slots, [0.0] * slots
    for first, last, power in hours:
        for slot in range(int(first * 2), int(last * 2)):
            running[slot], level[slot] = 1.0, power
    return LongJob(
        name="Big run", power_kw=4.0, begin=NOW.isoformat(), slots=slots,
        work_hours=sum(running) / 2 if work is None else work, id=PLAN_ID,
        created=NOW.isoformat(), running=running, level=level, **more)


def save(path, job):
    with sqlite3.connect(path) as kept:
        kept.execute("CREATE TABLE IF NOT EXISTS job (id TEXT PRIMARY KEY, "
                     "created TEXT, body TEXT)")
        kept.execute("INSERT OR REPLACE INTO job VALUES (?, ?, ?)",
                     (job.id, job.created, json.dumps(job.as_dict())))
    kept.close()


def cluster_job(hours_left=4.0, **more):
    return ClusterJob("1", 4, 4.0, hours_left, NOW, plan_id=PLAN_ID,
                      **{"checkpointable": True, **more})


def ended(cluster, hour):
    """Whether it ended then, or one pass later: a new job spends its first
    pass at the resting power limit."""
    return at(hour) <= cluster.finished["1"] <= at(hour) + STEP


def follow(tmp_path, saved, job, *, limit=None, hours=24.0, change=None,
           others=()):
    """Run the pretend cluster and return (cluster, log, power by time)."""
    path = tmp_path / "long-jobs.sqlite"
    save(path, saved)
    cluster = SimulatedCluster(8, [(NOW, job, "big")] + list(others))
    store = Store(":memory:")
    controller = Controller(cluster, store, mode="auto", limit_kw=limit,
                            policy=Policy(use_price=False),
                            plans=SavedPlans(path))
    now, power = NOW, {}
    while now < at(hours) and "1" not in cluster.finished:
        if change and now == change[0]:
            save(path, change[1])
        controller.tick(now)
        here = cluster.jobs["1"]
        power[now] = job_power(here, here.cap) if here.running else 0.0
        cluster.advance()
        now += STEP
    return cluster, store.log(1000)[::-1], power


# Reading plans ----------------------------------------------------------
def test_a_plan_is_joined_up_where_the_power_stays_the_same():
    assert stretches(long_job([(1, 3, 1.0), (3, 4, 0.7), (8, 9, 0.7)])) == (
        (at(1), at(3), 1.0), (at(3), at(4), 0.7), (at(8), at(9), 0.7))


@pytest.mark.parametrize("plan_id, saved, why", [
    ("../../x", None, "not the id"),
    ("aaaaaaaaaaaa", long_job([(0, 1, 1.0)]), "was not found"),
    (PLAN_ID, long_job([(0, 1, 1.0)], status="stopped"), "was stopped"),
])
def test_a_plan_that_cannot_be_followed_says_why(tmp_path, plan_id, saved, why):
    path = tmp_path / "plans.sqlite"
    if saved:
        save(path, saved)
    with pytest.raises(ValueError, match=why):
        SavedPlans(path)(plan_id)


def test_reading_plans_never_creates_the_file(tmp_path):
    with pytest.raises(ValueError, match="could not be read"):
        SavedPlans(tmp_path / "none.sqlite")(PLAN_ID)
    assert not (tmp_path / "none.sqlite").exists()


# Following them ---------------------------------------------------------
def test_a_job_waits_pauses_and_slows_as_planned(tmp_path):
    """Four hours of work: three at full power, a pause that costs a restart,
    then the rest at 70% power."""
    saved = long_job([(2, 5, 1.0), (10, 13, 0.7)], work=4)
    cluster, log, power = follow(tmp_path, saved, cluster_job())
    kinds = [(row["kind"], row["at"][11:16]) for row in log]
    assert ("hold", "12:00") in kinds and ("start", "14:00") in kinds
    assert ("pause", "17:00") in kinds and ("start", "22:00") in kinds
    assert all(power[at(h)] == 0 for h in (0, 1, 6, 9))
    assert power[at(3)] == pytest.approx(4.0)
    slow = power[at(11)]
    assert 0 < slow < 4.0
    # An hour and a quarter of work at the slower speed, from 22:00.
    assert at(11) < cluster.finished["1"] <= at(12)


def test_the_electricity_matches_the_plan(tmp_path):
    prices = [100.0] * 10 + [10.0] * 9 + [100.0] * 29
    saved = long_job([(5, 9, 1.0)])  # prices are low from 17:00
    _, _, power = follow(tmp_path, saved, cluster_job())
    hours = STEP.total_seconds() / 3600
    cost = sum(kw * hours * prices[int((when - NOW) / timedelta(minutes=30))]
               for when, kw in power.items()) / 1000
    assert cost == pytest.approx(4 * 4.0 * 10 / 1000, rel=0.02)  # all cheap


def test_the_site_limit_comes_before_the_plan(tmp_path):
    """Another job uses the power, so the planned one cannot start on time."""
    other = ClusterJob("2", 4, 4.0, 3.0, NOW, 5, checkpointable=False,
                       cappable=False)
    saved = long_job([(1, 5, 1.0)])
    cluster, _, power = follow(tmp_path, saved, cluster_job(), limit=5.0,
                               others=[(NOW, other, "other")])
    assert max(power[at(h)] for h in (1, 2, 2.5)) == 0
    assert power[at(4.5)] > 0
    assert cluster.finished["1"] <= at(24)


def test_a_plan_that_would_now_miss_the_deadline_is_not_followed(tmp_path):
    """The job turns out to need 6 hours, not 4. Waiting for the planned start
    at 20 h would finish after the deadline at 24 h."""
    saved = long_job([(20, 24, 1.0)], work=6)
    cluster, _, _ = follow(tmp_path, saved, cluster_job(6.0))
    assert cluster.finished["1"] <= at(24)


def test_running_late_does_not_make_it_stop_and_start(tmp_path):
    saved = long_job([(0, 1, 1.0), (21, 24, 1.0)], work=5)
    cluster, log, _ = follow(tmp_path, saved, cluster_job(5.0))
    assert cluster.finished["1"] <= at(24)
    assert sum(row["kind"] == "pause" for row in log) <= 1


def test_a_changed_plan_is_followed_from_the_next_pass(tmp_path):
    before = long_job([(10, 14, 1.0)])
    after = long_job([(3, 7, 1.0)])
    cluster, _, _ = follow(tmp_path, before, cluster_job(),
                           change=(at(2), after))
    assert ended(cluster, 7)


def test_a_job_that_cannot_resume_is_never_paused(tmp_path):
    saved = long_job([(1, 2, 1.0), (10, 13, 1.0)])
    cluster, log, _ = follow(tmp_path, saved,
                             cluster_job(checkpointable=False))
    assert not any(row["kind"] == "pause" for row in log)
    assert ended(cluster, 5)


def test_work_left_after_the_plan_ends_is_still_done(tmp_path):
    saved = long_job([(1, 3, 1.0)], work=4)
    cluster, _, _ = follow(tmp_path, saved, cluster_job(4.0))
    assert ended(cluster, 5)


def test_plan_finish_counts_the_restart_and_the_slower_speed():
    job = cluster_job(2.0, running=True, plan=(
        (at(0), at(1), 1.0), (at(5), at(9), 1.0)))
    assert plan_finish(job, NOW) == at(6.25)
    slower = replace(job, plan=((at(0), at(9), 0.7),))
    assert at(2) < plan_finish(slower, NOW) < at(3)


def test_jobs_without_a_plan_are_decided_as_before():
    jobs = (cluster_job(), replace(cluster_job(), job_id="2", running=True))
    plain = tuple(replace(job, plan_id="") for job in jobs)
    limit = dict(limit_kw=7.0)
    one = decide(ClusterState(NOW, 8, jobs=jobs, **limit))
    assert one == decide(ClusterState(NOW, 8, jobs=plain, **limit))
    assert "following its plan" not in one.reasons.values()


# On a real scheduler's terms --------------------------------------------
def slurm_controller(tmp_path, fake, mode="auto"):
    return Controller(SlurmCluster(POWER, run=fake), Store(":memory:"),
                      mode=mode, policy=Policy(use_price=False),
                      plans=SavedPlans(tmp_path / "plans.sqlite"))


def test_slurm_jobs_are_held_paused_and_started_to_plan(tmp_path):
    save(tmp_path / "plans.sqlite", long_job([(1, 3, 1.0), (8, 10, 1.0)]))
    fake = FakeSlurm(slurm_job(1, comment=f"optimise,checkpoint,plan={PLAN_ID}"))
    run = slurm_controller(tmp_path, fake)
    status = run.tick(NOW)
    assert fake.changes() == ["scontrol update JobId=1 StartTime=now+10minutes"]
    assert status["jobs"][0]["reason"] == "planned to run from 13:00 on 5 Jan UTC"
    fake.sent.clear()
    run.tick(at(1))
    assert fake.changes() == ["scontrol update JobId=1 StartTime=now"]
    fake.sent.clear()
    fake.jobs["1"].update(JobState="RUNNING", RunTime="02:00:00",
                          AllocTRES="cpu=8,gres/gpu=2")
    run.tick(at(3))
    assert "scontrol requeue 1" in fake.changes()


def test_work_done_before_a_pause_is_remembered(tmp_path):
    """Slurm gives a requeued job its whole time limit again."""
    save(tmp_path / "plans.sqlite", long_job([(0, 2, 1.0), (8, 10, 1.0)]))
    fake = FakeSlurm(slurm_job(1, state="RUNNING", RunTime="0:0",
                               comment=f"optimise,checkpoint,plan={PLAN_ID}"))
    run = slurm_controller(tmp_path, fake)
    run.tick(NOW)
    fake.jobs["1"]["RunTime"] = "02:00:00"
    run.tick(at(2))
    assert fake.jobs["1"]["JobState"] == "PENDING"
    run.tick(at(3))
    assert run.store.progress("1")[1] == pytest.approx(2.25)  # and a restart


def test_a_job_whose_plan_is_missing_runs_as_usual_and_says_so(tmp_path):
    fake = FakeSlurm(slurm_job(1, comment=f"optimise,plan={PLAN_ID}"))
    status = slurm_controller(tmp_path, fake).tick(NOW)
    assert fake.changes() == ["scontrol update JobId=1 StartTime=now"]
    assert "Job 1 runs without a plan" in status["notes"][0]


def test_watch_mode_only_records_what_the_plan_asks_for(tmp_path):
    save(tmp_path / "plans.sqlite", long_job([(1, 3, 1.0)]))
    fake = FakeSlurm(slurm_job(1, comment=f"optimise,plan={PLAN_ID}"))
    run = slurm_controller(tmp_path, fake, mode="watch")
    run.tick(NOW)
    assert fake.changes() == []
    assert run.store.log(5)[0]["status"] == "would"
