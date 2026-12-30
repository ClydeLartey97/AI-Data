"""Plans one job over days or weeks, in half-hours.

`core.sections` places every section of a job on a 15-second grid, which is
right for a day or two but far too slow for a month. Over weeks a job is close
to steady work, so here each half-hour is either idle or runs at one power
level, and the plan is the cheapest set of half-hours that finishes the work.

It works by putting a value on an hour of progress. For any one value the best
plan is exact: run in the half-hours where progress is worth more than its
electricity, allowing for the restart after each pause. The value is then moved
until just enough work gets done, and what is left over is trimmed. The last
step means the result is very close to the cheapest, not proven to be it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core import power_modes

SLOT_HOURS = 0.5
_EPS = 1e-9
#: What the job is doing as the plan begins.
STATES = ("not started", "paused", "running")


@dataclass(frozen=True)
class LongPlan:
    #: Share of each half-hour spent running, from 0 to 1.
    running: np.ndarray
    #: Power level in each half-hour. 0 where the job is idle.
    level: np.ndarray
    #: Facility power in each half-hour, averaged over it, in kW.
    kw: np.ndarray
    #: Hours of full-power work done in each half-hour.
    work: np.ndarray

    @property
    def pauses(self) -> int:
        on = np.flatnonzero(self.running > 0)
        return int((np.diff(on) > 1).sum())

    @property
    def finish_slot(self) -> int:
        """The half-hour the job ends in."""
        return int(np.flatnonzero(self.running > 0)[-1])

    @property
    def running_hours(self) -> float:
        return float(self.running.sum()) * SLOT_HOURS

    def cost(self, prices: np.ndarray) -> float:
        """Electricity cost at the given prices per MWh."""
        return float((self.kw * prices[:len(self.kw)]).sum()) * SLOT_HOURS / 1000


def _modes(levels: tuple[float, ...], profile: str) -> tuple[np.ndarray, ...]:
    levels = tuple(sorted({1.0, *levels}, reverse=True))
    modes = [power_modes.power_mode(level, profile) for level in levels]
    return (np.array(levels), np.array([mode.throughput for mode in modes]),
            np.array([mode.power_factor for mode in modes]))


def _best_for(value: float, cost: np.ndarray, speed: np.ndarray, restart: float,
              state: str) -> tuple[np.ndarray, np.ndarray]:
    """The best level in each slot (-1 for idle) if an hour of progress is worth
    `value`, and which slots begin with a restart."""
    net = cost - value * speed[None, :] * SLOT_HOURS
    pick = np.argmin(net, axis=1)
    run = net[np.arange(len(net)), pick]
    # A restart draws power but makes no progress for its first part.
    again = run + value * speed[pick] * restart
    # Lowest score so far if the job has not started, is paused, or is running.
    waiting, paused, going = (0.0 if state == name else float("inf")
                              for name in STATES)
    came = np.empty((len(run), 2), dtype=np.int8)
    for slot, (on, resumed) in enumerate(zip(run.tolist(), again.tolist())):
        options = (waiting + on, paused + resumed, going + on)
        best = min(range(3), key=options.__getitem__)
        came[slot] = (0 if paused <= going else 1), best
        paused, going = min(paused, going), options[best]
    choice = np.full(len(run), -1)
    resumed = np.zeros(len(run), dtype=bool)
    now = min(((waiting, 0), (paused, 1), (going, 2)))[1]
    for slot in range(len(run) - 1, -1, -1):
        if now == 2:
            choice[slot] = pick[slot]
            now = int(came[slot, 1])
            resumed[slot] = now == 1
        elif now == 1:
            now = 1 if came[slot, 0] == 0 else 2
        else:
            break
    return choice, resumed


def plan(prices, work_hours: float, power_kw: float, *,
         levels: tuple[float, ...] = (), restart_hours: float = 0.0,
         profile: str = "compute_bound", state: str = "not started",
         pue=1.0) -> LongPlan | None:
    """The cheapest way to do `work_hours` of full-power work in the half-hours
    priced, or None if it does not fit. A job that is paused as the plan begins, or
    that pauses during it, starts again with a restart."""
    prices = np.asarray(prices, dtype=float)
    if not np.isfinite(prices).all() or work_hours <= 0 or power_kw <= 0:
        raise ValueError("prices must be numbers, and work and power above 0")
    if state not in STATES:
        raise ValueError(f"state must be one of {', '.join(STATES)}")
    if not 0 <= restart_hours < SLOT_HOURS:
        raise ValueError("a restart must take less than half an hour")
    level, speed, power = _modes(levels, profile)
    pue = np.broadcast_to(np.asarray(pue, dtype=float), prices.shape)
    cost = (prices * pue)[:, None] * power[None, :] * power_kw * SLOT_HOURS / 1000

    def amount(choice, resumed) -> np.ndarray:
        hours = np.where(resumed, SLOT_HOURS - restart_hours, SLOT_HOURS)
        return np.where(choice >= 0, speed[choice] * hours, 0.0)

    most = len(prices) * SLOT_HOURS - (restart_hours if state == "paused" else 0.0)
    if work_hours > most + _EPS:
        return None
    low, high = 0.0, max(1.0, float(np.abs(cost).max()) * 4)
    best = None
    for _ in range(60):
        found = _best_for(high, cost, speed, restart_hours, state)
        if amount(*found).sum() >= work_hours - _EPS:
            best = found
            break
        high *= 4
    if best is None:
        return None
    for _ in range(45):
        middle = (low + high) / 2
        found = _best_for(middle, cost, speed, restart_hours, state)
        if amount(*found).sum() >= work_hours - _EPS:
            high, best = middle, found
        else:
            low = middle
        if high - low < 1e-6 * max(1.0, high):
            break
    choice, resumed = best[0].copy(), best[1].copy()
    done = amount(choice, resumed)
    # Drop the dearest half-hour at the edge of a run while there is work to spare.
    while (spare := done.sum() - work_hours) > _EPS:
        on = np.flatnonzero(choice >= 0)
        edges = [slot for slot in on
                 if (slot + 1 >= len(choice) or choice[slot + 1] < 0
                     or (choice[slot - 1] < 0 if slot else state != "running"))
                 and done[slot] <= spare + _EPS
                 and not (resumed[slot] and slot + 1 < len(choice)
                          and choice[slot + 1] >= 0)]
        if not edges:
            break
        worst = max(edges, key=lambda slot: cost[slot, choice[slot]]
                    / max(done[slot], _EPS))
        if cost[worst, choice[worst]] <= 0:
            break
        choice[worst], resumed[worst], done[worst] = -1, False, 0.0
    running = (choice >= 0).astype(float)
    spare = done.sum() - work_hours
    # Part of a half-hour can be left unused, at the end of the job.
    for slot in np.flatnonzero(choice >= 0)[::-1]:
        if spare <= _EPS:
            break
        cut = min(spare, done[slot])
        running[slot] -= cut / speed[choice[slot]] / SLOT_HOURS
        done[slot] -= cut
        spare -= cut
        if done[slot] <= _EPS:
            running[slot], choice[slot], done[slot] = 0.0, -1, 0.0
    on = choice >= 0
    kw = np.where(on, power[choice] * power_kw * pue * running, 0.0)
    return LongPlan(running, np.where(on, level[choice], 0.0), kw, done)


def run_now(prices, work_hours: float, power_kw: float, pue=1.0) -> LongPlan:
    """The job started at once at full power, without a pause."""
    slots = len(prices)
    left = np.clip(work_hours / SLOT_HOURS - np.arange(slots), 0.0, 1.0)
    pue = np.broadcast_to(np.asarray(pue, dtype=float), (slots,))
    return LongPlan(left, (left > 0).astype(float), left * power_kw * pue,
                    left * SLOT_HOURS)
