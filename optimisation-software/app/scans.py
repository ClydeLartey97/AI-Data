"""Scans of this computer, for the Components page.

A scan runs as a separate program. If the user has allowed it, one that is due
starts by itself.
"""
from __future__ import annotations

import functools
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from hardware import known, quick_scan
from training import runs

PROJECT = Path(__file__).resolve().parents[1]
#: A scan takes about 35 seconds. One that takes this long has stuck.
LONGEST = 300
CHECK_EVERY = 3600
_LOCK = threading.Lock()
_NOW: dict = {"running": False, "error": None}

#: Read once, because asking the system takes about half a second.
this_hardware = functools.lru_cache(maxsize=1)(quick_scan.this_hardware)


def busy() -> bool:
    return _NOW["running"]


def _training() -> bool:
    run = runs.latest()
    return bool(run and run["status"] in ("starting", "running"))


def status() -> dict:
    hardware, scans, computer = this_hardware(), known.load(), known.machine()
    reply = {"hardware": None, "running": _NOW["running"], "error": _NOW["error"],
             "allowed": known.allowed(), "problem": None}
    if hardware is None:
        return {**reply, "problem": "This computer's hardware was not recognised."}
    found = known.figures(scans, hardware)
    return {**reply, "hardware": hardware.name, "problem": quick_scan.problem(),
            "decision": known.decide(scans, hardware, computer),
            "figures": [{"name": name, "value": value, "unit": known.UNITS[name]}
                        for name, value in found.items()]}


def _run() -> None:
    error = None
    try:
        done = subprocess.run([sys.executable, "-m", "hardware.quick_scan"],
                              cwd=PROJECT, capture_output=True, text=True,
                              timeout=LONGEST)
        lines = done.stdout.strip().splitlines()
        error = json.loads(lines[-1]).get("error") if lines else "The scan did not finish."
    except (OSError, ValueError, subprocess.TimeoutExpired):
        error = "The scan did not finish."
    _NOW.update(running=False, error=error)


def start() -> None:
    if this_hardware() is None:
        raise known.ScanError("This computer's hardware was not recognised.")
    reason = quick_scan.problem()
    if reason:
        raise known.ScanError(reason)
    if _training():
        raise known.ScanError("A training run is going. Scan when it has finished.")
    with _LOCK:
        if _NOW["running"]:
            raise known.ScanError("A scan is already running.")
        _NOW.update(running=True, error=None)
    threading.Thread(target=_run, daemon=True, name="hardware-scan").start()


def start_if_due() -> bool:
    """Start a scan the user has allowed, if the rules ask for one."""
    hardware = this_hardware() if known.allowed() else None
    if hardware is None or not known.decide(
            known.load(), hardware, known.machine())["scan"]:
        return False
    try:
        start()
    except known.ScanError:
        return False  # not a good moment, so it is tried again later
    return True


def keep_checking(first: float = 60) -> None:
    """Look for a scan that is due, now and then, for as long as the app runs."""
    def loop() -> None:
        time.sleep(first)
        while True:
            try:
                start_if_due()
            except Exception as exc:  # a failed check must not stop the app
                print(f"Hardware scan check failed: {exc}", flush=True)
            time.sleep(CHECK_EVERY)

    threading.Thread(target=loop, daemon=True, name="scan-check").start()
