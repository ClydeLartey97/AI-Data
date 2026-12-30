#!/usr/bin/env python3
"""Measure how much slower an NVIDIA GPU trains when its power is limited.

    sudo python3 measure_power_limits.py

The planner's figures for this are estimates from published studies
(`core/power_modes.py`). This measures them on a real GPU in about 15 minutes.
It trains a small language model on made-up text at full power and then at lower
limits, and notes the speed and the power drawn at each. Full power is measured
again at the end, to show whether the GPU changed meanwhile.

It needs PyTorch and permission to set the power limit, which means administrator
rights on the machine itself. Most rented containers do not allow it, so rent a
whole virtual machine or server. Nothing is downloaded. The power limit is put back
at the end, also after an error or Ctrl+C. The result is one JSON file in this folder.
"""
from __future__ import annotations

import argparse
import json
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "optimisation-software-power-limits-v1"
SHARES = (1.0, 0.85, 0.7, 0.6, 0.5)
#: What the planner uses for training until there is a measurement.
ESTIMATED = {1.0: 1.0, 0.85: 0.95, 0.7: 0.86, 0.6: 0.78}
#: Full power at the end has to be this close to full power at the start.
MOST_DRIFT = 0.03
SETTLE, MEASURE, SAMPLE_EVERY = 20.0, 90.0, 0.5


class PowerTestError(RuntimeError):
    """The test cannot be run. The message is shown to the user."""


def smi(*args: str) -> str:
    try:
        done = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                              timeout=20, check=False)
    except FileNotFoundError as error:
        raise PowerTestError("nvidia-smi was not found. This needs an NVIDIA GPU and "
                             "its driver.") from error
    if done.returncode:
        raise PowerTestError((done.stdout + done.stderr).strip() or "nvidia-smi failed")
    return done.stdout.strip()


def query(gpu: int, *names: str) -> list[str]:
    return [value.strip() for value in smi(
        "-i", str(gpu), f"--query-gpu={','.join(names)}",
        "--format=csv,noheader,nounits").split(",")]


def watts(value: str, what: str) -> float:
    try:
        return float(value)
    except ValueError as error:
        raise PowerTestError(f"this GPU does not report its {what}") from error


def set_limit(gpu: int, limit: float) -> None:
    try:
        smi("-i", str(gpu), "-pl", f"{limit:.0f}")
    except PowerTestError as error:
        raise PowerTestError(
            f"The power limit could not be set to {limit:.0f} W: {error}\nRun this as "
            "administrator (sudo). In most rented containers it is not allowed at "
            "all.") from error


class Training:
    """A small language model learning made-up text."""

    def __init__(self, gpu: int) -> None:
        try:
            import torch
        except ImportError as error:
            raise PowerTestError("This needs PyTorch: pip install torch") from error
        if not torch.cuda.is_available():
            raise PowerTestError("PyTorch cannot use this GPU.")
        self.torch, self.device = torch, torch.device("cuda", gpu)
        torch.manual_seed(0)
        width, layers, words, self.length = 1024, 12, 32000, 512
        layer = torch.nn.TransformerEncoderLayer(
            width, 16, 4 * width, dropout=0.0, batch_first=True, norm_first=True,
            activation="gelu")
        self.model = torch.nn.Sequential(
            torch.nn.Embedding(words, width),
            torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False),
            torch.nn.Linear(width, words)).to(self.device)
        self.optimiser = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.kind = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.words, self.batch = words, 0
        for batch in (64, 32, 16, 8, 4, 2, 1):  # the largest that fits
            try:
                self.batch = batch
                self.text = torch.randint(words, (batch, self.length + 1),
                                          device=self.device)
                for _ in range(3):
                    self.step()
                break
            except torch.cuda.OutOfMemoryError:
                self.optimiser.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        else:
            raise PowerTestError("There is not enough free memory on this GPU.")

    def step(self) -> int:
        """Train on one batch. Returns how many tokens it had."""
        torch = self.torch
        with torch.autocast("cuda", dtype=self.kind):
            guess = self.model(self.text[:, :-1])
            loss = torch.nn.functional.cross_entropy(
                guess.reshape(-1, self.words), self.text[:, 1:].reshape(-1))
        loss.backward()
        self.optimiser.step()
        self.optimiser.zero_grad(set_to_none=True)
        torch.cuda.synchronize(self.device)
        return self.batch * self.length


def measure(gpu: int, work, settle: float, seconds: float, clock=time.perf_counter
            ) -> dict:
    """Speed and power while training for `seconds`, after `settle` to steady."""
    until = clock() + settle
    while clock() < until:
        work.step()
    drawn, stop = [], threading.Event()

    def sample() -> None:
        while not stop.is_set():
            try:
                drawn.append(float(query(gpu, "power.draw")[0]))
            except (PowerTestError, ValueError):
                pass
            stop.wait(SAMPLE_EVERY)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    begun, tokens = clock(), 0
    try:
        while clock() - begun < seconds:
            tokens += work.step()
        took = clock() - begun
    finally:
        stop.set()
        thread.join(timeout=25)
    if not drawn:
        raise PowerTestError("this GPU does not report the power it draws")
    return {"tokens_per_second": tokens / took, "watts": statistics.fmean(drawn),
            "samples": len(drawn), "seconds": took}


def run(gpu: int, work, settle: float = SETTLE, seconds: float = MEASURE,
        clock=time.perf_counter, say=print) -> dict:
    name, driver, limit, least, most = query(
        gpu, "name", "driver_version", "power.limit", "power.min_limit",
        "power.max_limit")
    before = watts(limit, "power limit")
    least, most = watts(least, "lowest power limit"), watts(most, "highest power limit")
    full = min(before, most)
    asked = [share for share in SHARES if share * full >= least - 0.5]
    if len(asked) < 2:
        raise PowerTestError("this GPU's power limit cannot be lowered enough to test")
    rows = []
    try:
        for share in (*asked, 1.0):
            set_limit(gpu, share * full)
            row = {"share": share, "limit_watts": round(share * full),
                   **measure(gpu, work, settle, seconds, clock)}
            rows.append(row)
            say(f"{share:4.0%} limit, {row['limit_watts']:4} W: drew {row['watts']:4.0f} W, "
                f"{row['tokens_per_second']:,.0f} tokens a second")
    finally:
        set_limit(gpu, before)
        say(f"The power limit is back at {before:.0f} W.")
    again = rows.pop()
    first = rows[0]
    drift = again["tokens_per_second"] / first["tokens_per_second"] - 1
    # Compare with the middle of the two full-power readings.
    speed = (first["tokens_per_second"] + again["tokens_per_second"]) / 2
    power = (first["watts"] + again["watts"]) / 2
    for row in rows:
        row["speed"] = 1.0 if row is first else row["tokens_per_second"] / speed
        row["power"] = 1.0 if row is first else row["watts"] / power
        row["energy_per_token"] = row["power"] / row["speed"]
        row["estimated_speed"] = ESTIMATED.get(row["share"])
    return {"schema": SCHEMA, "gpu": name, "driver": driver,
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "batch": getattr(work, "batch", None), "rows": rows, "full_power_again": again,
            "drift": drift, "steady": abs(drift) <= MOST_DRIFT}


def table(found: dict) -> str:
    lines = [f"{found['gpu']}, driver {found['driver']}",
             f"{'Limit':>6}{'Speed':>8}{'Estimated':>11}{'Power':>8}{'Energy per token':>18}"]
    for row in found["rows"]:
        guess = row["estimated_speed"]
        lines.append(f"{row['share']:6.0%}{row['speed']:8.1%}"
                     f"{f'{guess:.0%}' if guess else '–':>11}{row['power']:8.1%}"
                     f"{row['energy_per_token']:18.1%}")
    if not found["steady"]:
        lines.append(f"Full power changed by {found['drift']:+.1%} during the test, so do "
                     "not rely on this. Close other programs and run it again.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", type=int, default=0, help="which GPU, from 0")
    parser.add_argument("--quick", action="store_true", help="a shorter, rougher test")
    args = parser.parse_args()
    # So that closing the window or ending the program also puts the limit back.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    try:
        # Ask for the limit it already has, to find out now if that is allowed.
        set_limit(args.gpu, watts(query(args.gpu, "power.limit")[0], "power limit"))
        found = run(args.gpu, Training(args.gpu), *((8, 20) if args.quick else ()))
    except PowerTestError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 1
    path = Path(f"power-limits-{datetime.now():%Y%m%d-%H%M}.json")
    path.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(f"\n{table(found)}\n\nSaved in {path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
