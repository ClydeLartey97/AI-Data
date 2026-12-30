"""Run the controller.

    python -m control.run --example-config > data/control.json
    python -m control.run --once                 # one pass, prints the plan
    python -m control.run                        # keep going, in the set mode
    python -m control.run --mode auto            # act without asking
    python -m control.run --release              # let every held job start

The mode is `watch` unless you change it: it reads the cluster, records what
it would do and changes nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from control.cluster import Power, run_command
from control.controller import MODES, Controller
from control.kubernetes import KubernetesCluster
from control.plans import SavedPlans
from control.slurm import SlurmCluster
from control.store import DEFAULT_PATH, Store
from core.dispatch import DEFAULT_CAPS, Policy

CONFIG = Path(__file__).resolve().parents[1] / "data" / "control.json"
PRICE_SECONDS = 900

EXAMPLE = {
    "cluster": "slurm",
    "mode": "watch",
    "interval_seconds": 60,
    "limit_kw": 500,
    "base_load_kw": 20,
    "gpu_kw": 1.275,
    "idle_gpu_kw": 0.25,
    "pue": 1.2,
    "gpu_hour_value": 2.0,
    "market": "GB",
    "location": "national",
}
_DEFAULTS = {
    **EXAMPLE, "limit_kw": None, "base_load_kw": 0.0, "idle_gpu_kw": 0.0,
    "pue": 1.0, "gpu_hour_value": 0.0, "market": None, "location": None,
    "caps": list(DEFAULT_CAPS), "cap_command": None, "gpu_watts": 0,
    "meter_command": None, "kube_context": "",
}


def load_config(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ValueError(
            f"no settings at {path}. Make some with: python -m control.run "
            f"--example-config > {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must hold one JSON object")
    unknown = sorted(set(raw) - set(_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(unknown)}")
    config = {**_DEFAULTS, **raw}
    if "gpu_kw" not in raw:
        raise ValueError("gpu_kw is required: the power of one busy "
                         "accelerator with its share of the server")
    for name in ("limit_kw", "base_load_kw", "gpu_kw", "idle_gpu_kw", "pue",
                 "gpu_hour_value", "gpu_watts", "interval_seconds"):
        value = config[name]
        if value is None and name == "limit_kw":
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a number of at least 0")
    if config["cluster"] not in {"slurm", "kubernetes"}:
        raise ValueError("cluster must be slurm or kubernetes")
    if config["mode"] not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if config["pue"] < 1:
        raise ValueError("pue must be at least 1")
    # Held Slurm jobs are renewed every pass and lapse after ten minutes.
    if not 10 <= config["interval_seconds"] <= 300:
        raise ValueError("interval_seconds must be between 10 and 300")
    for name in ("cap_command", "meter_command"):
        value = config[name]
        if value is not None and not (isinstance(value, list) and value and
                                      all(isinstance(x, str) for x in value)):
            raise ValueError(f"{name} must be a list of words")
    return config


class MarketPrices:
    """Prices from the current half-hour onwards, refreshed every 15 minutes."""

    def __init__(self, market: str, location: str) -> None:
        self.market, self.location = market, location
        self.series: list = []
        self.loaded = -math.inf

    def __call__(self, now: datetime) -> tuple[float | None, ...]:
        if time.monotonic() - self.loaded > PRICE_SECONDS:
            from app.markets import load_market
            context = load_market(self.market, self.location, days=2,
                                  planner=True)
            self.series, self.loaded = context.series, time.monotonic()
        ahead = tuple(point.price for point in self.series
                      if point.timestamp > now - timedelta(minutes=30))
        if not ahead:
            # The planner falls back to past prices, which say nothing about
            # the hours ahead.
            raise ValueError("no published prices for the hours ahead")
        return ahead


def build(config: dict, store: Store) -> Controller:
    power = Power(config["gpu_kw"], config["idle_gpu_kw"], config["pue"])
    if config["cluster"] == "slurm":
        cluster = SlurmCluster(power, cap_command=config["cap_command"],
                               gpu_watts=config["gpu_watts"])
    else:
        if config["cap_command"]:
            raise ValueError("cap_command only works with Slurm")
        cluster = KubernetesCluster(power, context=config["kube_context"])
    prices = (MarketPrices(config["market"], config["location"] or "national")
              if config["market"] else None)
    meter = None
    if config["meter_command"]:
        def meter() -> float:
            value = float(run_command(config["meter_command"], 10).strip())
            if not math.isfinite(value) or value < 0:
                raise ValueError("the reading is not a positive number")
            return value
    return Controller(
        cluster, store, mode=config["mode"], limit_kw=config["limit_kw"],
        base_load_kw=config["base_load_kw"], idle_gpu_kw=power.idle,
        policy=Policy(caps=tuple(config["caps"]),
                      gpu_hour_value=config["gpu_hour_value"]),
        prices=prices, meter=meter, plans=SavedPlans(),
        currency="GBP" if config["market"] in {None, "GB"} else "USD")


def describe(status: dict) -> str:
    limit = status.get("limit_kw")
    line = (f"{status['mode']}: {status.get('gpus_busy', 0)} of "
            f"{status.get('gpus', 0)} accelerators busy, "
            f"{status.get('power_kw', 0):.0f} kW"
            + (f" of {limit:.0f} kW" if limit is not None else ""))
    if status.get("shortfall_kw"):
        line += f", {status['shortfall_kw']:.0f} kW over and nothing left to stop"
    if status.get("error"):
        line += f". Problem: {status['error']}"
    return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Keep a Slurm or Kubernetes cluster under a power limit.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--once", action="store_true", help="one pass, then stop")
    parser.add_argument("--release", action="store_true",
                        help="let held jobs start and lift power limits")
    parser.add_argument("--example-config", action="store_true")
    parser.add_argument("--store", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    if args.example_config:
        print(json.dumps(EXAMPLE, indent=2))
        return 0
    try:
        config = load_config(args.config)
        if args.mode:
            config["mode"] = args.mode
        if args.release and config["mode"] == "watch":
            config["mode"] = "auto"
        controller = build(config, Store(args.store))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.release:
        problems = controller.release(datetime.now(timezone.utc))
        print("\n".join(problems) or "Held jobs released.")
        return 1 if problems else 0
    if args.once:
        status = controller.tick(datetime.now(timezone.utc))
        print(describe(status))
        return 1 if status.get("error") else 0

    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    while not stop.is_set():
        began = time.monotonic()
        try:
            print(datetime.now().strftime("%H:%M:%S"),
                  describe(controller.tick(datetime.now(timezone.utc))),
                  flush=True)
        except Exception as exc:  # one bad pass must not end the loop
            print(f"pass failed: {exc}", file=sys.stderr, flush=True)
        stop.wait(max(1.0, config["interval_seconds"]
                      - (time.monotonic() - began)))
    for problem in controller.release(datetime.now(timezone.utc)):
        print(problem, file=sys.stderr)
    print("Stopped. Held jobs can start.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
