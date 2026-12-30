"""Tests what batch size does to the time, energy and quality of a training run.

The same model learns from the same text with the same passes and learning rate.
Only the batch size changes. Quality is the error on held-back examples, which are
the same in every run, and lower is better. The runs start from the same random
numbers, so a repeat gives the same error.

    python scripts/test_batch_sizes.py --run        about 6 minutes for each
    python scripts/test_batch_sizes.py --results
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from datetime import datetime

import test_estimates as tests
from app import serve
from hardware import saved
from training import runs

RESULTS = tests.RESULTS.with_name("batch-tests.jsonl")
#: Model, dataset, examples and passes. Every batch size is tried on each.
JOBS = (("smollm2-360m", "example-music", 5521, 1),
        ("qwen25-0.5b", "example-music", 5521, 1))
BATCHES = (8, 2, 32, 4, 16)


def read() -> list[dict]:
    if not RESULTS.is_file():
        return []
    return [json.loads(line) for line in RESULTS.read_text().splitlines() if line]


def run_all() -> None:
    device = next(item for item in serve._devices() if item.source == "detected")
    texts = {item.id: item for item in saved.available_datasets()}
    done = {(*row["job"], row["batch"]) for row in read()}
    for job in JOBS:
        model, dataset, examples, passes = job
        for batch in BATCHES:
            if (*job, batch) in done:
                continue
            while tests.busy():
                time.sleep(3)
            time.sleep(15)  # let the chip and the memory settle
            setup = saved.ModelSetup(f"batch-{model}", f"Batch test, {model}", model,
                                     "lora", passes=passes, batch_size=batch,
                                     sequence_length=512, goal="Test batch sizes")
            data = replace(texts[dataset], examples=examples, test_share=0.05)
            estimate = saved.estimate(device, setup, data)
            try:
                run = runs.start("batch-test", device, setup, data, estimate, None, [], "GBP")
            except runs.RunError as error:
                print(f"{model}, batches of {batch}: not run. {error}", flush=True)
                continue
            with RESULTS.open("a") as kept:
                kept.write(json.dumps({"job": job, "batch": batch, "run": run["id"]}) + "\n")
            print(f"{datetime.now():%H:%M} {model}, batches of {batch}", flush=True)
    while tests.busy():
        time.sleep(3)


def results() -> None:
    finished = {run["id"]: run for run in runs._all(None)}
    print(f"{'':32}{'batch':>6}{'minutes':>9}{'Wh':>7}{'memory':>8}{'error':>8}")
    for row in sorted(read(), key=lambda row: (row["job"], row["batch"])):
        run = finished.get(row["run"])
        name = f"{row['job'][0]}, {row['job'][1].removeprefix('example-')}"
        if run is None or run["status"] != "finished":
            print(f"{name:32}{row['batch']:6}   {run['status'] if run else 'gone'}")
            continue
        minutes = sum(stage["seconds"] or 0 for stage in run["stages"]) / 60
        energy = sum(stage["joules"] or 0 for stage in run["stages"]) / 3600
        print(f"{name:32}{row['batch']:6}{minutes:9.1f}{energy:7.2f}"
              f"{run['memory_gb']:8.2f}{run['test_losses'][-1]:8.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", help="start the runs")
    parser.add_argument("--results", action="store_true", help="compare finished runs")
    asked = parser.parse_args()
    if asked.run:
        run_all()
    if asked.results or not asked.run:
        results()
