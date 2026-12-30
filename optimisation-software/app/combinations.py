"""Finds the cheapest combination of device, batch size and way of running one job.

The planner works out the ways of running a job on one device. This asks it about
every saved device the job fits, and about other batch sizes, then ranks the lot by
electricity plus what the hardware's time costs. The model, the data, the passes
and the training method are never changed, because those are what the job is.

Batch size is different from the rest: it can change what the model learns. Those
combinations are marked, and are never the one suggested first.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Callable

from core.sections import LEAST_WAITING_SAVES
from hardware import saved

#: Batch sizes tried, as multiples of the one asked for.
BATCHES = (0.25, 0.5, 2.0, 4.0)
#: A device costs nothing extra to compare, but each one is a whole plan.
MOST_DEVICES = 12
#: A different device has to save this much of the total, or it is not worth moving.
LEAST_GAIN = 0.01


def _fits(device, setup, data) -> dict | None:
    try:
        found = saved.estimate(device, setup, data)
    except saved.DeviceError:
        return None
    return found if found["fits"] else None


def _asked(request: dict, estimate: dict) -> dict:
    """The planner's request with this device and setup in place of the job's own."""
    request = copy.deepcopy(request)
    job = request["jobs"][0]
    # Every way is compared, so the way picked on the page must not matter.
    job["plan_mode"] = "auto"
    job["section_profile"] = estimate["section_profile"]
    job["power_limit_supported"] = estimate["power_limit_supported"]
    job["variants"] = [{
        **job["variants"][0],
        **{key: estimate[key] for key in (
            "hardware", "compute_unit", "runtime_hours", "it_power_kw",
            "memory_required_gb", "memory_available_gb", "hardware_cost_per_hour")}}]
    request.update(split=True, compare_plan_modes=True)
    request.pop("save_to_history", None)
    return request


def _ways(device, setup, estimate: dict, reply: dict, asked_batch: int) -> list[dict]:
    """One row for each way the planner found, and one for starting now."""
    jobs = (reply.get("sections") or {}).get("jobs") or []
    options = jobs[0]["mode_options"] if jobs else []
    if not options:
        return []
    base = {
        "device_id": device.id, "device": device.name,
        "batch_size": setup.batch_size, "changes_batch": setup.batch_size != asked_batch,
        "hardware_cost_known": device.hourly_cost is not None}
    first = options[0]
    rows = [{**base, "plan_mode": "now", "cost": first["cost_now"],
             "hardware_cost": first["hardware_cost_now"],
             "running_hours": estimate["runtime_hours"],
             "finishes_after_hours": estimate["runtime_hours"], "pauses": 0}]
    for option in options:
        rows.append({
            **base, "plan_mode": option["plan_mode"],
            "cost": option["cost_now"] - option["cost_saved"],
            "hardware_cost": option["hardware_cost_now"] + option["hardware_cost_added"],
            "running_hours": option["running_hours"],
            "finishes_after_hours": (estimate["runtime_hours"]
                                     + option["finishes_later_hours"]),
            "pauses": option["pauses"]})
    for row in rows:
        row["total"] = row["cost"] + row["hardware_cost"]
    return rows


def _worth_it(rows: list[dict]) -> dict | None:
    """The cheapest row, unless one that finishes sooner costs almost the same.
    The planner has the same rule for a single job."""
    if not rows:
        return None
    close = [row for row in rows
             if row["total"] - rows[0]["total"] < LEAST_WAITING_SAVES]
    soonest = min(row["finishes_after_hours"] for row in close)
    return next(row for row in close
                if row["finishes_after_hours"] <= soonest + 0.02)


def rank(request: dict[str, Any], picked: tuple, devices: list,
         plan: Callable[[dict], dict]) -> dict:
    """Every combination, cheapest first. `request` is what Overview sends the
    planner for one job, `picked` the device, setup and data it names, and `plan`
    answers one such request."""
    if not isinstance(request, dict) or len(request.get("jobs") or []) != 1:
        raise ValueError("combinations are worked out for one job at a time")
    if not request["jobs"][0].get("variants"):
        raise ValueError("the job needs a device before others can be compared with it")
    device, setup, data = picked
    # The example devices are not anybody's, so they are never suggested.
    others = [item for item in devices
              if item.id != device.id and item.source != "example"][:MOST_DEVICES - 1]
    batches = [replace(setup, batch_size=int(setup.batch_size * share))
               for share in BATCHES
               if setup.trains and setup.batch_size * share >= 1]
    rows, left_out = [], []
    for item in [device, *others]:
        for tried in [setup, *batches]:
            estimate = _fits(item, tried, data)
            if estimate is None:
                if tried is setup:
                    left_out.append({"device": item.name, "why": "It does not fit."})
                continue
            try:
                found = _ways(item, tried, estimate, plan(_asked(request, estimate)),
                              setup.batch_size)
            except ValueError:
                found = []
            if not found and tried is setup:
                left_out.append({"device": item.name,
                                 "why": "It would not finish by the deadline."})
            rows += found
    # At the same cost, the one that finishes first, then the one asked for.
    rows.sort(key=lambda row: (round(row["total"], 6), row["finishes_after_hours"],
                               row["device_id"] != device.id, row["changes_batch"],
                               row["plan_mode"] == "now"))
    same = [row for row in rows if not row["changes_batch"]]
    mine = [row for row in same if row["device_id"] == device.id]
    now = next((row for row in mine if row["plan_mode"] == "now"), None)
    best, own = _worth_it(same), _worth_it(mine)
    if best and own and best["device_id"] != device.id and (
            own["total"] - best["total"]
            < max(LEAST_WAITING_SAVES, LEAST_GAIN * own["total"])):
        best = own
    # Without the cost of an hour for both, electricity alone decides.
    fair = best is None or now is None or best["device_id"] == device.id or (
        best["hardware_cost_known"] and now["hardware_cost_known"])
    return {"best": best, "now": now, "as_asked": own,
            "batch": next((row for row in rows if best and row["changes_batch"]
                           and row["device_id"] == best["device_id"]
                           and best["total"] - row["total"]
                           >= max(LEAST_WAITING_SAVES, LEAST_GAIN * best["total"])), None),
            "combinations": rows, "left_out": left_out, "hardware_compared": fair}
