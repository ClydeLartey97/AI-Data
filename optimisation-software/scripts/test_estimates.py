#!/usr/bin/env python3
"""Test the time, power and memory estimates on short training runs.

    python scripts/test_estimates.py                  # what would be run
    python scripts/test_estimates.py --run            # run them, one at a time
    python scripts/test_estimates.py --run --until 04:45
    python scripts/test_estimates.py --results        # the estimates against the runs

Each job is a different mix of model, dataset and settings, cut to a few minutes.
Its estimate is written to `data/runs/estimate-tests.jsonl` before the run starts and
is not changed afterwards. Jobs already tested are skipped. The runs are on
History like any other, and later estimates learn from them, so each line also
keeps the estimate without what was learned.

The Mac should be doing nothing else. Only models already on it are used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from app import serve  # noqa: E402
from core import models  # noqa: E402
from hardware import saved  # noqa: E402
from training import learned, runs  # noqa: E402

RESULTS = PROJECT / "data" / "runs" / "estimate-tests.jsonl"
#: Model, dataset, passes, batch size, longest example in tokens, and the
#: minutes to aim for. The method follows if it is not LoRA.
JOBS = (
    # Run on 31 December, after the trainer became quicker and its figures were set
    # again from short tests on made-up text. None of these was used to set them.
    ("smollm2-360m", "example-gsm8k", 1, 8, 512, 4),
    ("qwen25-0.5b", "example-dolly", 1, 4, 512, 4),
    ("smollm2-135m", "example-gsm8k", 1, 8, 512, 4, "fine_tuning"),
    ("qwen3-0.6b", "example-cnn", 1, 2, 1024, 4),
    ("tinyllama-1.1b", "example-wikipedia", 1, 4, 512, 4),
    ("smollm2-360m", "example-alpaca", 1, 4, 256, 4, "fine_tuning"),
    ("smollm2-1.7b", "example-gsm8k", 1, 2, 512, 4),
    ("qwen25-0.5b", "example-music", 1, 8, 512, 4),
    ("qwen25-1.5b", "example-dolly", 1, 2, 512, 4),
    ("smollm2-360m", "example-openmath", 1, 16, 512, 4),
    ("qwen25-0.5b", "example-ultrachat", 1, 1, 512, 4, "fine_tuning"),
    ("qwen3-0.6b", "example-gsm8k", 2, 4, 512, 4),
    ("tinyllama-1.1b", "example-alpaca", 1, 8, 256, 4),
    ("smollm2-135m", "example-wikipedia", 1, 2, 1024, 4),
    ("smollm2-360m", "example-tinystories", 1, 2, 256, 4, "fine_tuning"),
    ("qwen3-1.7b", "example-gsm8k", 1, 2, 512, 4),
    ("qwen25-0.5b", "example-gsm8k", 2, 4, 512, 6),
    ("smollm2-360m", "example-tinystories", 1, 8, 512, 5),
    ("qwen3-0.6b", "example-dolly", 1, 2, 512, 7),
    ("smollm2-360m", "example-openmath", 2, 4, 512, 6),
    ("qwen25-0.5b", "example-wikipedia", 1, 2, 512, 6),
    ("smollm2-360m", "example-cnn", 1, 2, 1024, 7),
    ("tinyllama-1.1b", "example-gsm8k", 1, 1, 256, 7),
    ("qwen3-0.6b", "example-tinystories", 2, 4, 256, 6),
    ("smollm2-360m", "example-gsm8k", 3, 1, 256, 6),
    ("qwen25-0.5b", "example-music", 2, 8, 512, 5),
    ("smollm2-360m", "example-ultrachat", 1, 4, 512, 6),
    ("qwen25-0.5b", "example-openmath", 1, 1, 512, 6),
    ("qwen3-0.6b", "example-cnn", 1, 2, 512, 6),
    ("smollm2-360m", "example-openwebtext", 1, 2, 1024, 7),
    ("tinyllama-1.1b", "example-tinystories", 1, 2, 256, 7),
    ("qwen25-0.5b", "example-dolly", 3, 4, 256, 6),
    ("smollm2-360m", "example-fineweb-10b", 1, 8, 256, 5),
    ("qwen3-0.6b", "example-openmath", 1, 1, 512, 7),
    ("smollm2-360m", "example-music", 4, 16, 256, 5),
    ("qwen25-0.5b", "example-fineweb-10b", 2, 2, 512, 6),
    # Added after the first 18 had been used to set the figures in
    # hardware/makers.py, so these test them on runs they were not set from.
    ("qwen25-0.5b", "example-wikipedia", 1, 4, 512, 6),
    ("smollm2-360m", "example-dolly", 1, 16, 512, 6),
    ("qwen3-0.6b", "example-gsm8k", 1, 8, 512, 6),
    ("tinyllama-1.1b", "example-dolly", 1, 4, 512, 7),
    ("smollm2-360m", "example-wikipedia", 1, 2, 1024, 7),
    ("qwen25-0.5b", "example-ultrachat", 1, 2, 1024, 7),
    ("smollm2-360m", "example-alpaca", 2, 8, 256, 6),
    ("qwen3-0.6b", "example-music", 1, 4, 512, 5),
    ("tinyllama-1.1b", "example-cnn", 1, 2, 512, 7),
    # Added after the figures for long texts and for memory were set again from
    # all of the runs above.
    ("qwen3-0.6b", "example-wikipedia", 1, 2, 1024, 7),
    ("tinyllama-1.1b", "example-ultrachat", 1, 1, 1024, 7),
    ("smollm2-360m", "example-cnn", 1, 4, 1024, 7),
    ("qwen25-0.5b", "example-openwebtext", 1, 1, 2048, 7),
    ("qwen25-0.5b", "example-dolly", 1, 8, 512, 6),
    ("smollm2-360m", "example-alpaca", 1, 32, 256, 5),
    ("qwen3-0.6b", "example-tinystories", 1, 8, 256, 5),
    ("tinyllama-1.1b", "example-gsm8k", 1, 8, 256, 6),
    # Added after the memory rule was set once more, to test it.
    ("qwen3-0.6b", "example-dolly", 1, 8, 512, 3),
    ("qwen25-0.5b", "example-wikipedia", 1, 8, 512, 3),
    ("tinyllama-1.1b", "example-dolly", 1, 8, 512, 3),
    # The same two jobs on different sizes from the same three families, to see
    # whether the family changes the time or only the size. SmolLM2 135M, Qwen2.5
    # 1.5B and Qwen3 1.7B were new, so nothing had been set from them.
    ("smollm2-135m", "example-gsm8k", 1, 4, 512, 5),
    ("qwen25-1.5b", "example-gsm8k", 1, 4, 512, 5),
    ("qwen3-1.7b", "example-gsm8k", 1, 4, 512, 5),
    ("smollm2-360m", "example-gsm8k", 1, 4, 512, 5),
    ("qwen3-0.6b", "example-gsm8k", 1, 4, 512, 5),
    # Four examples at once needed more memory than was free for these two.
    ("qwen25-1.5b", "example-gsm8k", 1, 2, 512, 5),
    ("qwen3-1.7b", "example-gsm8k", 1, 2, 512, 5),
    ("smollm2-135m", "example-dolly", 1, 2, 512, 5),
    ("qwen25-1.5b", "example-dolly", 1, 2, 512, 5),
    ("qwen3-1.7b", "example-dolly", 1, 2, 512, 5),
    ("smollm2-360m", "example-dolly", 1, 2, 512, 5),
    ("qwen25-0.5b", "example-dolly", 1, 2, 512, 5),
    # Two runs in the group below took 23% and 16% longer than estimated. These
    # repeat them, and try other models on batches as large.
    ("smollm2-360m", "example-ultrachat", 1, 8, 1024, 4),
    ("smollm2-1.7b", "example-gsm8k", 1, 4, 512, 4),
    ("qwen3-0.6b", "example-cnn", 1, 8, 1024, 4),
    ("qwen25-0.5b", "example-ultrachat", 1, 8, 1024, 4),
    ("smollm2-360m", "example-wikipedia", 1, 16, 512, 4),
    # Added on the afternoon of 30 December: bigger batches of longer texts, a
    # larger model, and data not used before. The last three repeat a job above
    # for a different length of time, to see how much the same work varies.
    ("smollm2-360m", "example-ultrachat", 1, 8, 1024, 5),
    ("qwen25-0.5b", "example-cnn", 1, 4, 1024, 5),
    ("qwen3-0.6b", "example-alpaca", 1, 16, 256, 5),
    ("tinyllama-1.1b", "example-wikipedia", 1, 4, 512, 5),
    ("smollm2-1.7b", "example-gsm8k", 1, 4, 512, 5),
    ("qwen25-0.5b", "example-tinystories", 1, 16, 256, 5),
    ("smollm2-360m", "example-openthoughts", 1, 1, 2048, 5),
    ("qwen3-0.6b", "example-openwebtext", 1, 4, 512, 5),
    ("tinyllama-1.1b", "example-alpaca", 1, 16, 256, 5),
    ("smollm2-1.7b", "example-dolly", 1, 2, 512, 5),
    ("qwen25-0.5b", "example-fineweb-10b", 1, 4, 1024, 5),
    ("smollm2-360m", "example-openmath", 1, 16, 512, 5),
    ("qwen3-0.6b", "example-ultrachat", 1, 4, 512, 5),
    ("tinyllama-1.1b", "example-openmath", 1, 4, 512, 5),
    ("qwen25-0.5b", "example-openthoughts", 1, 2, 1024, 5),
    ("smollm2-1.7b", "example-music", 1, 1, 512, 5),
    ("qwen3-0.6b", "example-dolly", 1, 8, 512, 5),
    ("smollm2-360m", "example-alpaca", 1, 32, 256, 6),
    ("qwen25-0.5b", "example-gsm8k", 2, 4, 512, 5),
    # Full training, whose rule was set on 31 December from single steps on made-up
    # text. These are the first real runs of it.
    ("smollm2-360m", "example-gsm8k", 1, 4, 512, 4, "fine_tuning"),
    ("qwen25-0.5b", "example-dolly", 1, 2, 512, 4, "fine_tuning"),
    ("smollm2-135m", "example-ultrachat", 1, 8, 512, 4, "fine_tuning"),
    ("smollm2-360m", "example-tinystories", 1, 1, 256, 4, "fine_tuning"),
    ("smollm2-135m", "example-alpaca", 1, 16, 256, 4, "fine_tuning"),
)


def job(device, model: str, dataset: str, passes: int, batch: int, longest: int,
        minutes: float, method: str = "lora") -> tuple:
    """The setup, the part of the dataset that takes about `minutes`, and the
    estimate for them."""
    setup = saved.ModelSetup(f"test-{model}", f"Estimate test, {model}", model, method,
                             passes=passes, batch_size=batch, sequence_length=longest,
                             goal="Test the estimates")
    data = next(item for item in saved.available_datasets() if item.id == dataset)
    tried = replace(data, examples=1000, test_share=0.05)
    hours = saved.estimate(device, setup, tried)["runtime_hours"]
    count = min(data.examples, max(100, round(1000 * minutes / 60 / hours, -1)))
    data = replace(tried, examples=int(count))
    return setup, data, saved.estimate(device, setup, data)


def read() -> list[dict]:
    """The runs so far, without those by a slower trainer."""
    if not RESULTS.is_file():
        return []
    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line]
    return [row for row in rows if row.get("trainer", 1) == learned.TRAINER]


def busy() -> bool:
    run = runs.latest()
    return run is not None and run["status"] in runs.ACTIVE


def run_all(until: datetime) -> None:
    device = next(item for item in serve._devices() if item.source == "detected")
    done = {tuple(row["job"]) for row in read()}
    for asked in JOBS:
        if asked in done:
            continue
        while busy():
            time.sleep(3)
        if datetime.now() + timedelta(minutes=1.3 * asked[5] + 1) > until:
            print(f"stopping before {until:%H:%M}", flush=True)
            return
        time.sleep(15)  # let the chip and the memory settle
        setup, data, estimate = job(device, *asked)
        found = estimate.get("learned") or {}
        applied = found.get("applied")
        try:
            run = runs.start("estimate-test", device, setup, data, estimate, None, [], "GBP")
        except runs.RunError as error:
            print(f"{asked[0]} on {asked[1]}: not run. {error}", flush=True)
            continue
        row = {"job": asked, "run": run["id"], "trainer": learned.TRAINER, "examples": data.examples,
               "seconds": estimate["runtime_hours"] * 3600,
               "watts": estimate["it_power_kw"] * 1000, "tokens": estimate["tokens"],
               "memory_gb": estimate["memory_required_gb"],
               "learned_time": found["time"] if applied else 1.0,
               "learned_power": found["power"] if applied else 1.0}
        with RESULTS.open("a") as kept:
            kept.write(json.dumps(row) + "\n")
        print(f"{datetime.now():%H:%M} {asked[0]} on {asked[1]}, "
              f"{row['seconds'] / 60:.1f} min estimated", flush=True)
        while busy():
            time.sleep(3)


def results() -> None:
    device = next(item for item in serve._devices() if item.source == "detected")
    datasets = {item.id: item for item in saved.available_datasets()}
    finished = {run["id"]: run for run in runs._all(None)}
    off: dict[str, list[float]] = {}
    print(f"{'':40}{'minutes':>15}{'tokens':>8}{'given':>8}{'watts':>8}{'memory':>8}")
    for row in read():
        run = finished.get(row["run"])
        model, dataset, passes, batch, longest, _, *method = row["job"]
        name = f"{model}, {dataset.removeprefix('example-')} {passes}x{batch}x{longest}"
        name += ", full" if method else ""
        if run is None or run["status"] != "finished":
            print(f"{name:40}{run['status'] if run else 'gone':>15}")
            continue
        took = (sum(stage["seconds"] or 0 for stage in run["stages"])
                - run["data_seconds"])
        joules = sum(stage["joules"] or 0 for stage in run["stages"])
        # The same estimate, had the length of the text been known.
        setup, _, _ = job(device, *row["job"])
        data = replace(datasets[dataset], examples=row["examples"], test_share=0.05)
        data = replace(data, tokens_each=data.counted(
            run["tokens"] / passes / row["examples"], longest)
            / models.TEXT_TOKENS.get(model, 1.0))
        exact = saved.estimate(device, setup, data)
        exact_hours = exact["runtime_hours"]
        now = exact.get("learned") or {}
        if now.get("applied"):
            exact_hours *= row["learned_time"] / now["time"]
        misses = {
            "time": row["seconds"] / took - 1,
            "time, nothing learned": row["seconds"] / row["learned_time"] / took - 1,
            "tokens": row["tokens"] / run["tokens"] - 1,
            "time, text length known": exact_hours * 3600 / took - 1,
            "power": row["watts"] / (joules / took) - 1 if joules else None,
            "memory": row["memory_gb"] / run["memory_gb"] - 1 if run["memory_gb"] else None}
        for key, value in misses.items():
            if value is not None:
                off.setdefault(key, []).append(value)
        print(f"{name:40}{row['seconds'] / 60:7.1f}{took / 60:8.1f}" + "".join(
            f"{misses[key]:+8.0%}" if misses[key] is not None else f"{'–':>8}"
            for key in ("tokens", "time, text length known", "power", "memory")))
    for key, values in off.items():
        values = np.array(values)
        print(f"{key:26} {len(values):2} runs, middle {np.median(values):+.1%}, usually off by "
              f"{np.median(np.abs(values)):.1%}, at worst {np.abs(values).max():.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="start the runs")
    parser.add_argument("--results", action="store_true", help="compare finished runs")
    parser.add_argument("--until", help="start none that would end after this time, HH:MM")
    args = parser.parse_args()
    if args.results:
        return results()
    if args.run:
        until = datetime.now() + timedelta(days=1)
        if args.until:
            at = datetime.strptime(args.until, "%H:%M").time()
            until = datetime.combine(datetime.now(), at)
            until += timedelta(days=until < datetime.now())
        return run_all(until)
    device = next(item for item in serve._devices() if item.source == "detected")
    for asked in JOBS:
        setup, data, estimate = job(device, *asked)
        print(f"{asked[0]:15} {asked[1].removeprefix('example-'):13} {data.examples:6,} examples, "
              f"{'full' if asked[6:] else 'LoRA'}, {asked[2]} passes, batch {asked[3]:2}, up to {asked[4]:4} tokens: "
              f"{estimate['runtime_hours'] * 60:4.1f} min, "
              f"{runs.problem(device, setup, data, estimate['fits']) or 'can run'}")


if __name__ == "__main__":
    main()
