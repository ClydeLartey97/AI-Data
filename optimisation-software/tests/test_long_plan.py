"""Planning one job over days or weeks."""
from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from core import long_plan, power_modes


def _prices(slots: int, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).normal(70, 35, slots)


def test_it_does_exactly_the_work_asked_for():
    prices = _prices(1440)
    for hours in (0.3, 10, 250.25, 700):
        plan = long_plan.plan(prices, hours, 100.0, levels=(0.85, 0.7), restart_hours=0.25)
        assert plan.work.sum() == pytest.approx(hours, abs=1e-6)
        assert ((plan.running >= 0) & (plan.running <= 1)).all()


def test_it_finds_the_cheapest_half_hours_when_pausing_is_free():
    prices = _prices(336)
    plan = long_plan.plan(prices, 40, 100.0)
    assert plan.cost(prices) == pytest.approx(np.sort(prices)[:80].sum() * 0.05)


def test_it_is_close_to_the_best_of_every_possible_plan():
    extra = []
    for seed in range(12):
        prices = np.abs(_prices(10, seed)) + 5
        best = np.inf
        for on in product((0, 1), repeat=10):
            slots = np.flatnonzero(on)
            if not len(slots):
                continue
            again = (np.diff(slots) > 1).sum()
            spare = len(slots) * 0.5 - again * 0.25 - 2.0
            if 0 <= spare <= 0.5:
                best = min(best, prices[slots].sum() * 0.05
                           - prices[slots[-1]] * 0.05 * spare / 0.5)
        plan = long_plan.plan(prices, 2.0, 100.0, restart_hours=0.25)
        extra.append(plan.cost(prices) / best - 1)
    assert np.mean(extra) < 0.08


def test_a_longer_restart_means_fewer_pauses():
    prices = _prices(720)
    free, slow = (long_plan.plan(prices, 100, 100.0, restart_hours=hours)
                  for hours in (0.0, 0.45))
    assert slow.pauses < free.pauses


def test_lower_power_is_used_only_where_it_saves():
    prices = np.concatenate([np.full(20, 20.0), np.full(20, 200.0)])
    plan = long_plan.plan(prices, 17, 100.0, levels=(0.7,))
    assert (plan.level[:20] == 1.0).all()
    assert (plan.level[20:][plan.level[20:] > 0] == 0.7).all()
    assert plan.kw.max() == pytest.approx(100.0)
    assert plan.kw[plan.level == 0.7].max() == pytest.approx(
        100 * power_modes.power_mode(0.7).power_factor)


def test_a_job_that_does_not_fit_is_refused():
    assert long_plan.plan(_prices(10), 5.1, 100.0) is None
    assert long_plan.plan(_prices(10), 5.0, 100.0, restart_hours=0.25,
                          state="paused") is None
    full = long_plan.plan(_prices(10), 5.0, 100.0)
    assert full.running.tolist() == [1.0] * 10


def test_prices_below_zero_are_used():
    prices = np.full(48, 60.0)
    prices[10:14] = -20.0
    plan = long_plan.plan(prices, 2, 100.0)
    assert plan.cost(prices) == pytest.approx(-4.0)


def test_running_now_starts_at_once_and_does_not_stop():
    prices = _prices(48)
    now = long_plan.run_now(prices, 3.25, 100.0, 1.2)
    assert now.running[:7].tolist() == [1, 1, 1, 1, 1, 1, 0.5]
    assert now.pauses == 0 and now.finish_slot == 6
    assert now.kw[0] == pytest.approx(120.0)


@pytest.mark.parametrize("change", [
    {"work_hours": 0}, {"power_kw": 0}, {"restart_hours": 0.5}, {"prices": [1.0, np.nan]}])
def test_bad_input_is_refused(change):
    given = {"prices": [50.0] * 10, "work_hours": 2, "power_kw": 100.0, **change}
    with pytest.raises(ValueError):
        long_plan.plan(**given)


def test_a_running_job_pays_a_restart_if_the_new_plan_pauses_it():
    prices = np.array([90.0] * 4 + [10.0] * 8)
    fresh = long_plan.plan(prices, 3.5, 100.0, restart_hours=0.25)
    going = long_plan.plan(prices, 3.5, 100.0, restart_hours=0.25, state="running")
    assert fresh.running[:4].sum() == going.running[:4].sum() == 0
    assert going.running.sum() == pytest.approx(fresh.running.sum() + 0.5)
    with pytest.raises(ValueError, match="state"):
        long_plan.plan(prices, 1, 100.0, state="asleep")
