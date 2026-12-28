from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.cluster_replay import (POLICIES, Scenario, idle_table, run,
                                 sample_jobs, summarise, synthetic_prices)
from core.trace_replay import TraceJob, load_jobs


def _trace():
    start = datetime(2017, 10, 2, tzinfo=timezone.utc)
    return [TraceJob(str(i), start + timedelta(hours=i * 1.7), start,
                     0.3 + (i * 7) % 11, 1 + i % 4) for i in range(200)]


def test_every_scheduler_sees_the_same_jobs_and_keeps_the_limit():
    scenario = Scenario(gpus=32, days=4, load=1.2)
    jobs = sample_jobs(_trace(), scenario)
    assert jobs == sample_jobs(_trace(), scenario)
    rows = [run(jobs, scenario, name, synthetic_prices(4)) for name in POLICIES]
    assert {row["jobs"] for row in rows} == {len(jobs)}
    assert all(row["hours_over_limit"] == 0 for row in rows)
    work = {row["policy"]: row["work_gpu_hours"] for row in rows}
    assert work["this scheduler"] > work["full power"]
    out = summarise([{**row, "limit_share": .7, "cappable_share": .65,
                      "load": 1.2, "memory_bound_share": 0.0, "cut": False}
                     for row in rows])
    assert sum(entry["best_fixed"] for entry in out) == 1


def test_waiting_for_cheap_power_stops_paying_once_idle_time_has_a_price():
    free, small, real = idle_table(synthetic_prices(10), values=(0, 0.05, 2))
    assert free["net_saving_percent"] > small["net_saving_percent"]
    assert real["net_saving_percent"] == pytest.approx(0, abs=1e-9)


def test_a_retried_job_holds_its_gpus_once_per_attempt(tmp_path):
    attempt = {"detail": [{"gpus": ["g0", "g1"]}]}
    path = tmp_path / "trace"
    path.write_text("""[{"status": "Pass", "jobid": "a",
      "submitted_time": "2017-10-02 00:00:00", "attempts": [
      {"start_time": "2017-10-02 00:00:00", "end_time": "2017-10-02 01:00:00",
       "detail": [{"gpus": ["g0", "g1"]}]},
      {"start_time": "2017-10-02 03:00:00", "end_time": "2017-10-02 04:00:00",
       "detail": [{"gpus": ["g2", "g3"]}]}]}]""")
    job, = load_jobs(path)
    assert job.gpus == len(attempt["detail"][0]["gpus"])
    assert job.runtime_hours == 4
    assert job.gpu_hours == 4  # two GPUs for two one-hour attempts
