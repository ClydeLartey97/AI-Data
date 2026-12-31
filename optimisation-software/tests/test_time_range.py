"""The range shown around a training time, and what it is based on."""
from __future__ import annotations

import json
import math

import pytest

from core import long_jobs
from hardware import saved
from training import learned

SETUP = saved.ModelSetup(id="saved-1", name="Setup", model="smollm2-360m", method="lora",
                         precision="fp16", batch_size=8, sequence_length=512, passes=1)
DATA = saved.Dataset(id="saved-2", name="Data", examples=5000, tokens_each=200,
                     test_share=0.0)
MAC = saved.SavedDevice("detected-1", "This Mac", "m5", 1, source="detected")


@pytest.fixture()
def finish(monkeypatch, tmp_path):
    """Pretend runs that took this many times their estimate."""
    monkeypatch.setenv("TRAINING_RUNS", str(tmp_path))

    def add(*ratios, data=DATA, device=MAC):
        hours = saved.estimate(device, SETUP, DATA, learn=False)["runtime_hours"]
        for ratio in ratios:
            folder = tmp_path / f"run-{len(list(tmp_path.iterdir()))}"
            folder.mkdir()
            (folder / "run.json").write_text(json.dumps({
                "device": device.description, "setup": SETUP.stored(),
                "data": data.stored(), "stages": [{"label": "training"}],
                "trainer": learned.TRAINER}))
            (folder / "state.json").write_text(json.dumps({
                "status": "finished", "finished": 1.0, "stages": {
                    "training": {"seconds": hours * 3600 * ratio}}}))
    return add


def _range(**kwargs):
    found = saved.estimate(MAC, SETUP, DATA, **kwargs)
    return (found["runtime_low_hours"] / found["runtime_hours"],
            found["runtime_high_hours"] / found["runtime_hours"], found["range_runs"])


def test_until_enough_runs_finish_the_range_is_a_wide_judgement(finish):
    finish(*[1.0] * 7)
    low, high, runs = _range()
    assert runs == 0 and high >= 1.25 and low == pytest.approx(1 / high)


def test_after_enough_runs_the_range_is_what_they_show(finish):
    finish(1.0, 1.02, 0.98, 1.1, 0.9, 1.05, 1.0, 1.3, 1.01, 0.97)
    _, high, runs = _range()
    # The ninth of ten misses: 8 in 10, counting one run more than there are.
    assert runs == 10 and high == pytest.approx(math.exp(abs(math.log(0.9))), rel=1e-6)


def test_a_device_that_is_always_slower_gets_a_longer_time_not_a_wider_range(finish):
    finish(*[1.4] * 12)
    plain = saved.estimate(MAC, SETUP, DATA, learn=False)["runtime_hours"]
    assert saved.estimate(MAC, SETUP, DATA)["runtime_hours"] == pytest.approx(1.4 * plain, rel=0.01)
    assert _range()[1] == pytest.approx(1 + learned.LEAST_MISS)


def test_the_range_is_never_tighter_than_runs_vary(finish):
    finish(*[1.0] * 20)
    assert _range()[1] == pytest.approx(1 + learned.LEAST_MISS)


def test_another_devices_runs_do_not_count(finish):
    finish(*[1.0] * 20, device=saved.SavedDevice("saved-9", "Other", "m2", 1))
    assert _range()[2] == 0


def test_an_estimate_without_learning_has_no_range(finish):
    assert _range(learn=False) == (1.0, 1.0, 0)


def test_a_plan_leaves_time_for_the_longer_end():
    # 10 hours of work in 48: normally half an hour is kept free, here 3 hours.
    assert long_jobs.spare_slots(10, 96) == 1
    assert long_jobs.spare_slots(10, 96, 0.3) == 6
    # But never more than a quarter of the time there is to play with.
    assert long_jobs.spare_slots(10, 24, 0.3) == 1
