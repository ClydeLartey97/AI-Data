"""The power limit test, against a pretend GPU. It has not run on a real one."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from core import power_modes

PATH = Path(__file__).resolve().parents[1] / "scripts" / "measure_power_limits.py"
spec = importlib.util.spec_from_file_location("measure_power_limits", PATH)
limits = importlib.util.module_from_spec(spec)
spec.loader.exec_module(limits)


class Gpu:
    """300 W, and slower by the square root of its power. Time only passes in
    training steps."""

    def __init__(self, least=150.0, fails_at=None, allowed=True):
        self.limit, self.least, self.now = 300.0, least, 0.0
        self.fails_at, self.allowed, self.set, self.fading = fails_at, allowed, [], 0.0

    def smi(self, *args):
        if "-pl" in args:
            if not self.allowed:
                raise limits.PowerTestError("Insufficient Permissions")
            self.limit = float(args[-1])
            self.set.append(self.limit)
            return ""
        answers = {"name": "Pretend GPU", "driver_version": "1.0",
                   "power.limit": self.limit, "power.min_limit": self.least,
                   "power.max_limit": 300.0, "power.draw": self.limit - 5}
        return ", ".join(str(answers[name]) for name in
                         args[2].removeprefix("--query-gpu=").split(","))

    def step(self):
        if self.limit == self.fails_at:
            raise RuntimeError("the GPU stopped")
        self.now += 0.5 / (self.limit / 300) ** 0.5 * (1 + self.fading * self.now)
        return 1000


@pytest.fixture()
def pretend(monkeypatch):
    def make(**kwargs):
        gpu = Gpu(**kwargs)
        monkeypatch.setattr(limits, "smi", gpu.smi)
        monkeypatch.setattr(limits, "SAMPLE_EVERY", 0.001)
        return gpu
    return make


def test_speed_and_power_are_measured_at_each_limit(pretend):
    gpu = pretend()
    found = limits.run(0, gpu, 10, 100, lambda: gpu.now, lambda _: None)
    assert [row["share"] for row in found["rows"]] == [1.0, 0.85, 0.7, 0.6, 0.5]
    for row in found["rows"]:
        assert row["speed"] == pytest.approx(row["share"] ** 0.5, rel=0.02)
    assert found["steady"] and gpu.limit == 300 and gpu.set[-1] == 300
    assert "70%" in limits.table(found) and "86%" in limits.table(found)


def test_the_limit_is_put_back_after_an_error(pretend):
    gpu = pretend(fails_at=210.0)
    with pytest.raises(RuntimeError):
        limits.run(0, gpu, 10, 50, lambda: gpu.now, lambda _: None)
    assert gpu.limit == 300


def test_limits_the_gpu_does_not_allow_are_left_out(pretend):
    gpu = pretend(least=200.0)
    found = limits.run(0, gpu, 1, 20, lambda: gpu.now, lambda _: None)
    assert [row["share"] for row in found["rows"]] == [1.0, 0.85, 0.7]
    pretend(least=290.0)
    with pytest.raises(limits.PowerTestError, match="lowered enough"):
        limits.run(0, gpu, 1, 20, lambda: gpu.now, lambda _: None)


def test_a_gpu_that_slows_down_meanwhile_is_not_relied_on(pretend):
    gpu = pretend()
    gpu.fading = 0.001
    found = limits.run(0, gpu, 1, 50, lambda: gpu.now, lambda _: None)
    assert not found["steady"] and "run it again" in limits.table(found)


def test_without_permission_it_says_what_to_do(pretend):
    pretend(allowed=False)
    with pytest.raises(limits.PowerTestError, match="administrator"):
        limits.set_limit(0, 200)


def test_the_estimates_it_shows_are_the_planners():
    curve = dict(power_modes.CURVES["compute_bound"])
    assert {share: limits.ESTIMATED[share] for share in curve} == curve
