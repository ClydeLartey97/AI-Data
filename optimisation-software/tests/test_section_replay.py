from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core import section_replay as replay
from core.cluster_replay import Scenario, run as constant_run, sample_jobs, synthetic_prices
from core.dispatch import ClusterJob, ClusterState, Policy, decide
from core.workload_types import WorkloadType
from tests.test_cluster_replay import _trace

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)
SMALL = Scenario(gpus=32, days=4, load=1.2)


@pytest.mark.parametrize("kind", [WorkloadType.AI_TRAINING, WorkloadType.AI_INFERENCE,
                                  WorkloadType.DATA_PROCESSING, WorkloadType.CUSTOM])
def test_sections_cover_the_whole_job_in_order(kind):
    parts = replay.lay_out(kind, 9.0)
    ends = [part.end for part in parts]
    assert ends == sorted(ends) and ends[-1] == 9.0
    assert max(part.draw for part in parts) == 1


def test_steady_jobs_give_the_same_answer_as_the_constant_power_replay():
    jobs = sample_jobs(_trace(), SMALL)
    for name in ("fixed limit 70%", "this scheduler"):
        old = constant_run(jobs, SMALL, name, synthetic_prices(4))
        new = replay.run(jobs, SMALL, name, queue="steady")
        assert new["work_gpu_hours"] == pytest.approx(old["work_gpu_hours"], rel=5e-3)


@pytest.mark.parametrize("name", replay.SCHEDULERS)
def test_no_scheduler_goes_over_the_limit(name):
    jobs = sample_jobs(_trace(), SMALL)
    cut = Scenario(gpus=32, days=4, load=1.2, cut=(60, 64, 0.75))
    for scenario in (SMALL, cut):
        row = replay.run(jobs, scenario, name, queue="mixed", timing="rough", important=0.1)
        assert row["hours_over_limit"] == 0
        assert row["work_gpu_hours"] > 0


def test_a_job_waits_when_a_coming_section_would_not_fit():
    def job(name, ahead, **more):
        return ClusterJob(name, 1, 40.0, 5.0, NOW, ahead_kw=ahead, **more)

    def started(ahead):
        busy = job("busy", (30.0, 80.0), running=True, started=NOW)
        return decide(ClusterState(NOW, 4, 100.0, (busy, job("new", ahead))),
                      Policy(use_price=False)).start

    assert started((30.0, 10.0)) == ["new"]
    assert started((30.0, 30.0)) == []
    assert started(()) == ["new"]  # unknown sections change nothing


def test_summary_compares_on_the_same_samples():
    rows = [{"policy": name, "seed": seed, "queue": "training", "limit_share": .6,
             "load": .8, "work_gpu_hours": work * seed, "mean_turnaround_hours": hours,
             "important_run_time": None, "other_run_time": 1.0, "pauses": 0,
             "hours_over_limit": 0}
            for seed in (1, 2) for name, work, hours in
            ((replay.METERED, 100, 5), ("this scheduler, sections", 102, 4))]
    ours = replay.summarise(rows)[-1]
    assert ours["more_work_percent"] == pytest.approx(2)
    assert ours["later_finish_hours"] == pytest.approx(-1)
