"""Puts several jobs that share one computer in the cheapest order.

`core.long_jobs` picks the half-hours for all the work together. This decides
which job runs in which of them. The jobs run one after another, so where a job
begins depends only on which jobs came before it, not on their order. That makes
it possible to find the cheapest order exactly by building up from smaller sets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The time to find the best order doubles with each job.
MOST_JOBS = 12
_EPS = 1e-9


@dataclass(frozen=True)
class Part:
    """One job: its hours of work and the power it draws, in kW."""

    hours: float
    kw: float


class Timeline:
    """The half-hours a plan runs in, seen as one long stretch of work."""

    def __init__(self, work, prices) -> None:
        work = np.asarray(work, dtype=float)
        prices = np.asarray(prices, dtype=float)
        self.slots = np.flatnonzero(work > 0)
        if not len(self.slots):
            raise ValueError("the plan has no work in it")
        self.ends = np.cumsum(work[self.slots])
        self.starts = self.ends - work[self.slots]
        self.prices = prices[self.slots]
        #: Price times hours of work, added up to each point of the work.
        self._paid = np.concatenate([[0.0], np.cumsum(work[self.slots] * self.prices)])
        self._at = np.concatenate([[0.0], self.ends])
        #: Where the plan carries on after a pause, and the price there.
        after = np.flatnonzero(np.diff(self.slots) > 1) + 1
        self.pauses, self.pause_prices = self.starts[after], self.prices[after]

    def price_hours(self, begin: float, end: float) -> float:
        low, high = np.interp([begin, end], self._at, self._paid)
        return float(high - low)

    def cost(self, part: Part, begin: float, reload_hours: float = 0.0) -> float:
        """Electricity for a job that begins after `begin` hours of work. A pause
        in the middle of a job means loading it again. One between two does not."""
        end = begin + part.hours
        inside = (self.pauses > begin + _EPS) & (self.pauses < end - _EPS)
        paid = (self.price_hours(begin, end)
                + reload_hours * float(self.pause_prices[inside].sum()))
        return part.kw * paid / 1000

    def pieces(self, begin: float, hours: float) -> list[tuple[int, float, float]]:
        """The half-hours a job runs in: which, how far into its work the job
        begins there, and the hours of work it does there."""
        end, found = begin + hours, []
        for slot, start, stop in zip(self.slots, self.starts, self.ends):
            low, high = max(begin, start), min(end, stop)
            if high - low > _EPS:
                found.append((int(slot), low - start, high - low))
        return found


def order_cost(parts: list[Part], order, line: Timeline, begin: float = 0.0,
               reload_hours: float = 0.0) -> float:
    total = 0.0
    for number in order:
        total += line.cost(parts[number], begin, reload_hours)
        begin += parts[number].hours
    return total


def cheapest_order(parts: list[Part], line: Timeline, begin: float = 0.0,
                   reload_hours: float = 0.0, after: dict[int, set[int]] | None = None
                   ) -> list[int]:
    """The order that costs least. Jobs keep the order they were given in unless
    another costs less. `after` names the jobs that have to come before another, which
    have to come first in the order given too."""
    count = len(parts)
    if count > MOST_JOBS:
        raise ValueError(f"up to {MOST_JOBS} jobs can be put in order")
    given = list(range(count))
    if count < 2:
        return given
    best, came = {0: 0.0}, {}
    needs = [sum(1 << first for first in (after or {}).get(number, ()))
             for number in given]
    hours = [begin] * (1 << count)
    for group in range(1, 1 << count):
        first = (group & -group).bit_length() - 1
        hours[group] = hours[group & (group - 1)] + parts[first].hours
        lowest = None
        for last in given:
            if not group >> last & 1:
                continue
            before = group & ~(1 << last)
            if needs[last] & ~before or before not in best:
                continue
            cost = best[before] + line.cost(parts[last], hours[before], reload_hours)
            if lowest is None or cost <= lowest[0]:
                lowest = cost, last
        if lowest:  # none, if a job in it needs one that is not
            best[group], came[group] = lowest
    order, group = [], (1 << count) - 1
    while group:
        order.append(came[group])
        group &= ~(1 << came[group])
    order.reverse()
    kept = order_cost(parts, given, line, begin, reload_hours)
    if kept - best[(1 << count) - 1] <= 1e-9 + 1e-6 * abs(kept):
        return given
    return order
