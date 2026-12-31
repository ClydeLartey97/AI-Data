"""Several jobs on one computer: the order they run in."""
from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest

from core import batch, long_plan
from core.batch import Part, Timeline


def _case(seed: int):
    chance = np.random.default_rng(seed)
    prices = chance.uniform(20, 200, 48)
    parts = [Part(float(chance.uniform(0.2, 3)), float(chance.uniform(0.01, 1)))
             for _ in range(int(chance.integers(2, 7)))]
    plan = long_plan.plan(prices, sum(part.hours for part in parts), 0.5,
                          restart_hours=1 / 60)
    return parts, Timeline(plan.work, prices)


@pytest.mark.parametrize("seed", range(20))
def test_no_other_order_costs_less(seed):
    parts, line = _case(seed)
    found = batch.cheapest_order(parts, line, reload_hours=1 / 60)
    assert sorted(found) == list(range(len(parts)))
    least = min(batch.order_cost(parts, order, line, reload_hours=1 / 60)
                for order in permutations(range(len(parts))))
    assert batch.order_cost(parts, found, line, reload_hours=1 / 60) == pytest.approx(least)


def test_the_heaviest_job_gets_the_cheapest_hours():
    line = Timeline([0.5] * 6, [100, 100, 60, 60, 20, 20])
    assert batch.cheapest_order([Part(1, 5), Part(1, 1), Part(1, 3)], line) == [1, 2, 0]


def test_jobs_keep_their_order_when_nothing_is_gained():
    line = Timeline([0.5] * 6, [50] * 6)
    assert batch.cheapest_order([Part(1, 1), Part(1, 5), Part(1, 3)], line) == [0, 1, 2]


def test_a_pause_falls_between_jobs_when_it_can():
    line = Timeline([0.5, 0.5, 0, 0, 0.5, 0.5, 0.5, 0.5], [50] * 8)
    # The two-hour job would be split if it went first.
    assert batch.cheapest_order([Part(2, 1), Part(1, 1)], line, reload_hours=0.1) == [1, 0]
    assert line.cost(Part(2, 1), 0.0, 0.1) == pytest.approx((2 + 0.1) * 50 / 1000)


def test_the_pieces_of_every_job_make_up_the_plan():
    parts, line = _case(3)
    begin, total = 0.0, {}
    for part in parts:
        rows = line.pieces(begin, part.hours)
        assert sum(hours for _, _, hours in rows) == pytest.approx(part.hours)
        for slot, _, hours in rows:
            total[slot] = total.get(slot, 0.0) + hours
        begin += part.hours
    assert list(total) == line.slots.tolist()
    assert list(total.values()) == pytest.approx((line.ends - line.starts).tolist())


def test_too_many_jobs_are_refused():
    with pytest.raises(ValueError, match="up to 12"):
        batch.cheapest_order([Part(1, 1)] * 13, Timeline([0.5] * 26, [1] * 26))


@pytest.mark.parametrize("seed", range(20))
def test_a_job_comes_after_the_one_it_needs_at_the_least_cost(seed):
    parts, line = _case(seed)
    after = {number: {number // 2} for number in range(1, len(parts), 2)}
    found = batch.cheapest_order(parts, line, reload_hours=1 / 60, after=after)

    def allowed(order):
        return all(order.index(first) < order.index(then)
                   for then, firsts in after.items() for first in firsts)
    assert sorted(found) == list(range(len(parts))) and allowed(found)
    least = min(batch.order_cost(parts, order, line, reload_hours=1 / 60)
                for order in permutations(range(len(parts))) if allowed(order))
    assert batch.order_cost(parts, found, line, reload_hours=1 / 60) == pytest.approx(least)
