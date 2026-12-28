from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

from core.dispatch import (ClusterJob, ClusterState, Policy, decide, factors,
                           job_power, wait_saving)

NOW = datetime(2026, 1, 5, 12, tzinfo=timezone.utc)
PLAIN = Policy(use_price=False)


def job(key, gpus=1, kw=None, hours=2.0, **fields):
    fields.setdefault("submitted", NOW)
    return ClusterJob(key, gpus, gpus * 1.0 if kw is None else kw, hours,
                      **fields)


def running(key, gpus=1, **fields):
    fields.setdefault("started", NOW - timedelta(hours=3))
    return job(key, gpus, running=True, **fields)


def state(*jobs, gpus=8, limit=None, **fields):
    return ClusterState(NOW, gpus, limit, tuple(jobs), **fields)


def test_no_limit_runs_everything_at_full_power():
    out = decide(state(job("a", 4), job("b", 4)), PLAIN)
    assert out.run == {"a": 1.0, "b": 1.0}
    assert not out.hold


def test_a_tight_limit_runs_more_jobs_slower_and_does_more_work():
    jobs = [job(f"j{i}") for i in range(8)]
    full = decide(state(*jobs, limit=6), Policy(caps=(1.0,), use_price=False))
    ours = decide(state(*jobs, limit=6), PLAIN)
    assert len(full.run) == 6 and len(ours.run) == 8
    work = sum(factors(jobs[0], cap)[0] for cap in ours.run.values())
    assert work > 6
    assert ours.power_kw <= 6


def test_the_limit_is_never_exceeded_when_jobs_can_be_stopped():
    rng = random.Random(3)
    for _ in range(300):
        jobs = [job(f"j{i}", rng.choice([1, 2, 4]), hours=rng.uniform(.1, 20),
                    priority=rng.randrange(3), running=True, started=NOW,
                    checkpointable=True) for i in range(rng.randrange(1, 6))]
        jobs += [job(f"w{i}", rng.choice([1, 2, 4, 8]),
                     hours=rng.uniform(.1, 20), priority=rng.randrange(3))
                 for i in range(rng.randrange(8))]
        limit = rng.uniform(4, 30)
        out = decide(state(*jobs, gpus=24, limit=limit, idle_gpu_kw=.1), PLAIN)
        power = sum(job_power(j, out.run[j.job_id])
                    for j in jobs if j.job_id in out.run)
        used = sum(j.gpus for j in jobs if j.job_id in out.run)
        assert out.power_kw == pytest.approx(power + (24 - used) * .1)
        assert out.power_kw <= limit + 1e-6
        assert used <= 24
        assert set(out.run) | set(out.hold) | set(out.pause) \
            == {j.job_id for j in jobs}


def test_a_power_cut_slows_jobs_before_pausing_any():
    jobs = [running(f"r{i}", checkpointable=True) for i in range(4)]
    out = decide(state(*jobs, limit=3), PLAIN)
    assert not out.pause and len(out.run) == 4
    assert out.power_kw <= 3


def test_a_deep_cut_pauses_the_least_important_job_first():
    out = decide(state(
        running("urgent", 4, priority=5, checkpointable=True),
        running("spare", 4, priority=0, checkpointable=True), limit=4), PLAIN)
    assert out.pause == ["spare"]
    assert out.run == {"urgent": 1.0}


def test_pausing_stops_no_more_jobs_than_needed():
    # The newest go first, but once the large one stops the small ones fit.
    small = [running(f"s{i}", 1, checkpointable=True,
                     started=NOW - timedelta(hours=1)) for i in range(3)]
    large = running("large", 8, checkpointable=True)
    out = decide(state(*small, large, gpus=16, limit=5), PLAIN)
    assert out.pause == ["large"]


def test_a_job_that_cannot_resume_is_never_stopped():
    out = decide(state(running("a", 4), limit=1), PLAIN)
    assert out.run == {"a": 0.6} and not out.pause
    assert out.shortfall_kw == pytest.approx(out.power_kw - 1)


def test_jobs_that_did_not_opt_in_are_counted_but_not_touched():
    out = decide(state(running("theirs", 4, managed=False, checkpointable=True),
                       job("theirs-waiting", managed=False),
                       job("ours", 2), limit=5), PLAIN)
    assert out.run["theirs"] == 1.0
    assert "theirs-waiting" not in {**out.run, **out.reasons}
    assert out.power_kw <= 5


def test_backfill_does_not_delay_the_job_at_the_front():
    jobs = [running("now", 6, hours=2), job("front", 8, priority=1),
            job("short", 2, hours=1), job("long", 2, hours=9)]
    out = decide(state(*jobs), Policy(caps=(1.0,), use_price=False))
    assert out.start == ["short"]
    assert out.reasons["long"] == "would delay a job ahead of it"


def test_a_job_too_big_for_the_limit_does_not_block_the_queue():
    out = decide(state(job("huge", 8, kw=100, priority=9), job("small", 1),
                       limit=10), PLAIN)
    assert out.start == ["small"]


def test_spare_power_goes_to_the_most_important_job():
    out = decide(state(job("low", 4), job("high", 4, priority=1), limit=6.7),
                 PLAIN)
    assert out.run["high"] > out.run["low"]


def test_waiting_for_cheap_power_must_beat_the_cost_of_idle_accelerators():
    flexible = job("f", 8, kw=10, hours=1, flexible=True,
                   deadline=NOW + timedelta(hours=12))
    prices = (100,) * 6 + (20,) * 20
    assert wait_saving(flexible, NOW, prices, Policy())[0] == 3
    # £0.80 of electricity against 8 accelerators idle for 3 hours.
    dear = Policy(gpu_hour_value=0.5)
    assert wait_saving(flexible, NOW, prices, dear) == (0.0, 0.0)
    assert decide(state(flexible, prices=prices), Policy()).hold == ["f"]
    assert decide(state(flexible, prices=prices), dear).start == ["f"]


def test_a_flexible_job_is_never_held_past_its_deadline():
    late = job("f", hours=5, flexible=True, deadline=NOW + timedelta(hours=5.2))
    assert decide(state(late, prices=(100, 1) * 20)).start == ["f"]


def test_missing_prices_never_hold_a_job():
    flexible = job("f", flexible=True, deadline=NOW + timedelta(hours=12))
    for prices in ((), (None,) * 30, (50, None, 1, 1, 1, 1, 1)):
        assert decide(state(flexible, prices=prices)).start == ["f"]


def test_a_running_job_pauses_for_price_only_after_its_minimum_run():
    fields = dict(hours=2, kw=10, flexible=True, checkpointable=True,
                  deadline=NOW + timedelta(hours=20))
    prices = (200,) * 6 + (10,) * 34
    settled = running("a", **fields)
    fresh = running("a", started=NOW, **fields)
    assert decide(state(settled, prices=prices)).pause == ["a"]
    assert decide(state(fresh, prices=prices)).run == {"a": 1.0}


def test_repeated_job_ids_are_refused():
    with pytest.raises(ValueError, match="unique"):
        decide(state(job("a"), job("a")))
