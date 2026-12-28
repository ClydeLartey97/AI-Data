#!/usr/bin/env python3
"""Measure an Apple Silicon Mac for the hardware library. One file, no setup.

A full measurement, about 25 minutes:

1. Three separate runs. Each one times dense matrix multiply (GEMM), memory
   bandwidth and one-token matrix-vector work three times, then times a small
   language model reading a prompt (prefill) and writing an answer (decode).
2. A 15-minute test at full load, to find the rate the chip holds once hot.
3. Power for each step, if the launcher was given an administrator password
   for Apple's powermetrics tool. Without it the speed results still count.

It measures the GPU and the shared memory system through MLX. It does not
measure the Neural Engine. No repository checkout is needed: the launcher
brings its own Python, installs what it needs in a temporary folder, saves
one JSON file to the Desktop and deletes the rest:

    curl -fsSL <raw URL of measure_mac.command> | bash

The method matches `hardware/microbench.py` and `hardware/inference_bench.py`
so results are comparable with runs made inside the project.

MLX is lazy, so every timed region calls `mx.eval`; without it a matmul once
timed at about 30x the theoretical peak. Each step is repeated and the spread
checked, because a busy machine can give readings that are too high as well
as too low.
"""
from __future__ import annotations

import json
import argparse
import math
import importlib.metadata
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Matched to hardware/microbench.py. Do not change without changing both.
GEMM_SIZES = (512, 1024, 2048)
DTYPES = ("float32", "float16")
BANDWIDTH_ELEMENTS = 32 << 20          # 32 Mi float32 = 128 MiB
WARMUP_ITERATIONS = 3
MEASURED_ITERATIONS = 10
#: Each timed sample lasts at least this long; see the timing function.
MIN_SAMPLE_SECONDS = 0.05
MAX_BATCH = 1000
#: Seconds of full load before each repeat, so the GPU clock is already up.
GPU_WARMUP_SECONDS = 2.0
#: Tries for one measurement whose own readings wobble; see steady().
MAX_ATTEMPTS = 3
#: Whole-benchmark repeats. A single reading can be too high as easily as
#: too low.
REPEATS = 3
SCHEMA = "ai-energy-hardware-measurement-v1"
BUNDLE_SCHEMA = "ai-energy-hardware-bundle-v1"
COLLECTOR_VERSION = "3.0"
#: Separate runs in a full measurement. Matches hardware/baseline_store.MIN_RUNS.
FULL_RUNS = 3
COOLDOWN_SECONDS = 45
#: Long test at full load, to find the rate once the chip is hot.
SUSTAINED_MINUTES = 15.0
SAMPLE_SECONDS = 10.0
#: Language-model test. Matches hardware/inference_bench.py.
MODEL_ID = "Qwen/Qwen3-1.7B-MLX-4bit"
MODEL_PRECISION = "4bit"
PROMPT_TOKENS = (128, 512, 2048)
GENERATION_TOKENS = 128
MAX_RELATIVE_SPREAD = 0.05
MIN_FREE_MEMORY_GB = 3.0
MAX_ACTIVE_SWAP_MB = 1024.0
MAX_BUSY_PERCENT = 25.0
#: How long to wait for a busy CPU to settle, and the gap between looks.
MAX_WAIT_MINUTES = 20.0
WAIT_STEP_SECONDS = 20.0

VENV_MARKER = "AI_ENERGY_BENCH_VENV"


# --------------------------------------------------------------------------
# Host description. Needs nothing installed, so it works even if MLX fails.
# --------------------------------------------------------------------------

def _run(command: list[str], timeout: float = 15.0) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              timeout=timeout, check=False)
        return done.stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def describe_host() -> dict:
    """Chip, cores and memory from the operating system.

    The GPU core count is the divisor for every derived figure. An M1 Ultra
    ships with 48 or 64 GPU cores and an M1 Max with 24 or 32, so it has to
    be read, not assumed.
    """
    profile = _run(["system_profiler", "SPHardwareDataType"])
    display = _run(["system_profiler", "SPDisplaysDataType"])

    def field(pattern: str, text: str) -> str | None:
        found = re.search(pattern, text)
        return found.group(1).strip() if found else None

    gpu_cores = field(r"Total Number of Cores:\s*(\d+)", display)
    return {
        "chip": field(r"(?:Chip|Processor Name):\s*(.+)", profile),
        "model": field(r"Model Name:\s*(.+)", profile),
        "model_identifier": field(r"Model Identifier:\s*(.+)", profile),
        "memory": field(r"Memory:\s*(.+)", profile),
        "cpu_cores": field(r"Total Number of Cores:\s*(.+)", profile),
        "gpu_cores": int(gpu_cores) if gpu_cores and gpu_cores.isdigit() else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def host_conditions() -> dict:
    """Starting load, so the numbers can be judged. A lighter version of
    `hardware/preflight.py` using only what ships with macOS."""
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
    cpu_percent = None
    storage_free_gb = None
    page_size = 4096
    free_pages = 0
    vm = _run(["vm_stat"])
    size_match = re.search(r"page size of (\d+) bytes", vm)
    if size_match:
        page_size = int(size_match.group(1))
    for name in ("Pages free", "Pages inactive", "Pages speculative"):
        found = re.search(rf"{name}:\s+(\d+)", vm)
        if found:
            free_pages += int(found.group(1))
    swap = _run(["sysctl", "-n", "vm.swapusage"])
    swap_used = re.search(r"used\s*=\s*([\d.]+)M", swap)
    approximate_free_gb = round(free_pages * page_size / 1e9, 2)
    swap_used_mb = float(swap_used.group(1)) if swap_used else None

    # The launcher supplies psutil in the temporary environment. Keep the
    # operating-system fallbacks above so this file remains useful by itself.
    try:
        import psutil
        cpu_percent = psutil.cpu_percent(interval=1.0)
        approximate_free_gb = round(psutil.virtual_memory().available / 1e9, 2)
        swap_used_mb = round(psutil.swap_memory().used / 1e6, 1)
        storage_free_gb = round(shutil.disk_usage(Path.home()).free / 1e9, 2)
    except ImportError:
        pass

    power = _run(["pmset", "-g", "batt"])
    settings = _run(["pmset", "-g"])
    thermal = _run(["pmset", "-g", "therm"])
    low_power_match = re.search(r"lowpowermode\s+(\d+)", settings)
    no_thermal_warning = "no thermal warning level has been recorded" in thermal.lower()
    return {
        "load_average_1m": load,
        "cpu_percent": cpu_percent,
        "approx_free_memory_gb": approximate_free_gb,
        "swap_used_mb": swap_used_mb,
        "storage_free_gb": storage_free_gb,
        "power_source": ("ac" if "AC Power" in power else
                         "battery" if "Battery Power" in power else "unknown"),
        "low_power_mode": (low_power_match.group(1) == "1"
                           if low_power_match else None),
        "thermal_warning": (False if no_thermal_warning else
                            True if "thermal" in thermal.lower() and
                            "warning" in thermal.lower() else None),
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def validate_conditions(conditions: dict, host: dict | None = None) -> dict:
    """Return a machine-readable preflight decision before expensive setup."""
    blockers: list[str] = []
    cautions: list[str] = []
    free_gb = conditions.get("approx_free_memory_gb")
    if free_gb is None or free_gb <= 0:
        blockers.append("available memory could not be read")
    elif free_gb < MIN_FREE_MEMORY_GB:
        blockers.append(
            f"only {free_gb:.2f} GB memory is free; {MIN_FREE_MEMORY_GB:.1f} GB is required")
    swap_mb = conditions.get("swap_used_mb")
    if swap_mb is not None and swap_mb > MAX_ACTIVE_SWAP_MB:
        blockers.append(
            f"{swap_mb:.0f} MB of swap is active; restart or close applications first")
    cpu = conditions.get("cpu_percent")
    if cpu is not None and cpu > MAX_BUSY_PERCENT:
        blockers.append(
            f"CPU is already {cpu:.0f}% busy; close other applications first")
    elif cpu is None:
        cautions.append("CPU utilisation could not be sampled; repeatability checks still apply")
    if conditions.get("low_power_mode") is True:
        blockers.append("low power mode is enabled and can cap performance")
    if conditions.get("thermal_warning") is True:
        blockers.append("macOS reports a thermal warning")
    if conditions.get("power_source") == "battery":
        cautions.append("machine is on battery; connect power for comparable throughput")
    if host is not None:
        if not host.get("chip"):
            blockers.append("Apple chip identity could not be read")
        if not host.get("gpu_cores"):
            blockers.append("GPU core count could not be read; scaling this result would be unsafe")
    return {
        "accepted": not blockers,
        "stage": "preflight",
        "blockers": blockers,
        "cautions": cautions,
        "thresholds": {
            "minimum_free_memory_gb": MIN_FREE_MEMORY_GB,
            "maximum_active_swap_mb": MAX_ACTIVE_SWAP_MB,
            "maximum_cpu_busy_percent": MAX_BUSY_PERCENT,
            "maximum_relative_spread": MAX_RELATIVE_SPREAD,
        },
    }


def wait_until_quiet(host: dict, max_minutes: float = MAX_WAIT_MINUTES) -> tuple[dict, dict]:
    """Read the starting conditions, waiting if a busy CPU is the only problem.

    macOS is often busy for a while after a restart, and unpacking the
    libraries makes it busy too. Both pass. Anything else, such as swap or low
    power mode, needs the user, so it is reported at once. The limits are the
    same as without waiting, and after a wait two looks in a row must pass.
    """
    deadline = time.monotonic() + max_minutes * 60
    waited = False
    passes = 0
    while True:
        conditions = host_conditions()
        preflight = validate_conditions(conditions, host)
        others = validate_conditions({**conditions, "cpu_percent": None}, host)
        if preflight["accepted"]:
            passes += 1
            if not waited or passes >= 2:
                return conditions, preflight
        else:
            passes = 0
            if not others["accepted"] or time.monotonic() >= deadline:
                return conditions, preflight
            if not waited:
                print(f"The Mac is {conditions['cpu_percent']:.0f}% busy. Waiting up to "
                      f"{max_minutes:g} minutes for it to settle...", flush=True)
                waited = True
        time.sleep(WAIT_STEP_SECONDS)


# --------------------------------------------------------------------------
# Bootstrap: put MLX somewhere harmless, then re-run inside it.
# --------------------------------------------------------------------------

def bootstrap_and_reexec() -> None:
    """Build a temporary environment in the user's home and re-run inside it.
    No `pip install --user` and no `sudo`, so the machine is left as it was."""
    if os.environ.get(VENV_MARKER):
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("This measures Apple-silicon Macs. This machine is "
                 f"{platform.system()} {platform.machine()}.")

    workspace = Path(tempfile.mkdtemp(prefix="apple-bench-"))
    print(f"Creating a temporary environment in {workspace}")
    print("Nothing is installed system-wide, and no password is needed.\n")
    subprocess.run([sys.executable, "-m", "venv", str(workspace / "venv")],
                   check=True)
    python = workspace / "venv" / "bin" / "python"
    print("Downloading MLX (about 150 MB, usually a minute or two)...")
    subprocess.run([str(python), "-m", "pip", "install", "--quiet",
                    "--disable-pip-version-check", "mlx==0.32.2", "psutil"],
                   check=True)

    environment = dict(os.environ, **{VENV_MARKER: str(workspace)})
    try:
        completed = subprocess.run(
            [str(python), os.path.abspath(__file__), *sys.argv[1:]],
            env=environment, check=False)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
        print(f"\nRemoved the temporary environment. Nothing left behind.")
    sys.exit(completed.returncode)


# --------------------------------------------------------------------------
# The measurements themselves.
# --------------------------------------------------------------------------

def _relative_spread(samples: list[float], median: float) -> float:
    if not samples or median <= 0:
        return 0.0
    deviations = [abs(value - median) for value in samples]
    return statistics.median(deviations) / median


def _time(operation, evaluate, iterations: int, warmup: int, *,
          min_sample_seconds: float = MIN_SAMPLE_SECONDS) -> list[float]:
    """Time an operation, forcing evaluation inside the timed region. MLX
    queues work and returns immediately.

    Each sample runs the operation enough times to last at least
    `min_sample_seconds`. On a fast chip one 2048 matrix multiply takes about
    1.5 ms, and samples that short swing with the GPU clock: an M1 Ultra
    showed 23% spread between repeats. The last warm-up is timed to choose
    how many to run per sample."""
    batch = 1
    for index in range(warmup):
        started = time.perf_counter()
        evaluate(operation())
        if index == warmup - 1 and min_sample_seconds > 0:
            elapsed = time.perf_counter() - started
            batch = max(1, min(MAX_BATCH, math.ceil(
                min_sample_seconds / max(elapsed, 1e-6))))
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        for _ in range(batch):
            evaluate(operation())
        samples.append((time.perf_counter() - started) / batch)
    return samples


def measure_gemm(mx, size: int, dtype_name: str) -> dict:
    """Dense square matrix multiply. Rate is GFLOP/s at 2*N^3 flops."""
    dtype = getattr(mx, dtype_name)
    left = mx.random.normal((size, size)).astype(dtype)
    right = mx.random.normal((size, size)).astype(dtype)
    mx.eval(left, right)
    samples = _time(lambda: left @ right, mx.eval,
                    MEASURED_ITERATIONS, WARMUP_ITERATIONS)
    median = statistics.median(samples)
    return {
        "name": "gemm", "dtype": dtype_name, "size": size,
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": 2.0 * size ** 3 / median / 1e9,
        "unit": "GFLOP/s",
    }


def measure_bandwidth(mx) -> dict:
    """Streaming read, from a full-array reduction touching every element once."""
    data = mx.random.normal((BANDWIDTH_ELEMENTS,)).astype(mx.float32)
    mx.eval(data)
    itemsize = data.dtype.size
    samples = _time(lambda: mx.sum(data), mx.eval,
                    MEASURED_ITERATIONS, WARMUP_ITERATIONS)
    median = statistics.median(samples)
    return {
        "name": "memory_bandwidth", "dtype": "float32",
        "size": BANDWIDTH_ELEMENTS,
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": BANDWIDTH_ELEMENTS * itemsize / median / 1e9,
        "unit": "GB/s read",
    }


def measure_gemv(mx, size: int, bits: int | None = None) -> dict:
    """Matrix times one vector: the shape of writing one token. Limited by
    memory bandwidth, so the rate is reported as bytes read per second."""
    vector = mx.random.normal((1, size)).astype(mx.float16)
    matrix = mx.random.normal((size, size)).astype(mx.float16)
    if bits:
        weights, scales, biases = mx.quantize(matrix, group_size=64, bits=bits)
        mx.eval(vector, weights, scales, biases)
        operation = lambda: mx.quantized_matmul(  # noqa: E731
            vector, weights, scales, biases, transpose=False,
            group_size=64, bits=bits)
        bytes_read = size * size * bits / 8
    else:
        mx.eval(vector, matrix)
        operation = lambda: vector @ matrix  # noqa: E731
        bytes_read = size * size * matrix.dtype.size
    samples = _time(operation, mx.eval, MEASURED_ITERATIONS, WARMUP_ITERATIONS)
    median = statistics.median(samples)
    return {
        "name": "quantized_gemv" if bits else "gemv",
        "dtype": f"int{bits}" if bits else "float16", "size": size,
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": bytes_read / median / 1e9,
        "unit": "GB/s effective",
    }


def warm_gpu(mx, seconds: float = GPU_WARMUP_SECONDS) -> None:
    """Keep the GPU busy so its clock is up before anything is timed."""
    size = max(GEMM_SIZES)
    left = mx.random.normal((size, size)).astype(mx.float16)
    mx.eval(left)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        mx.eval(left @ left)


def steady(measure, *args, **kwargs) -> dict:
    """Measure, and measure again if the readings inside the measurement
    wobble by more than the spread limit.

    A wobble inside one measurement means something else used the GPU while
    it was timed. On a shared M1 Ultra one fp32 reading came out 12% low this
    way and failed the whole run. The steadiest attempt is kept, not the
    fastest, so retrying does not favour high numbers."""
    best = measure(*args, **kwargs)
    attempts = 1
    while best["relative_spread"] > MAX_RELATIVE_SPREAD and attempts < MAX_ATTEMPTS:
        again = measure(*args, **kwargs)
        attempts += 1
        if again["relative_spread"] < best["relative_spread"]:
            best = again
    return {**best, "attempts": attempts}


def run_once(mx) -> list[dict]:
    warm_gpu(mx)
    results = []
    for size in GEMM_SIZES:
        for dtype_name in DTYPES:
            results.append(steady(measure_gemm, mx, size, dtype_name))
    results.append(steady(measure_bandwidth, mx))
    results.append(steady(measure_gemv, mx, 4096))
    try:
        results.append(steady(measure_gemv, mx, 4096, bits=4))
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass  # older MLX without quantized matmul
    return results


# --------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------

def headline(repeats: list[list[dict]]) -> dict:
    """The two anchor figures and their run-to-run spread.

    Uses the largest matrix size, because small ones do not saturate the GPU
    (372 GFLOP/s at 512 against 2,287 at 2048 on the same chip).
    """
    largest = max(GEMM_SIZES)

    def across(name: str, dtype: str | None = None, size: int | None = None):
        values = []
        for run in repeats:
            for entry in run:
                if entry["name"] != name:
                    continue
                if dtype and entry["dtype"] != dtype:
                    continue
                if size and entry["size"] != size:
                    continue
                values.append(entry["rate"])
        return values

    summary = {}
    for label, dtype in (("gemm_fp16_gflops", "float16"),
                         ("gemm_fp32_gflops", "float32")):
        values = across("gemm", dtype, largest)
        if values:
            median = statistics.median(values)
            summary[label] = median
            summary[f"{label}_spread"] = (
                (max(values) - min(values)) / median if median else 0.0)
    values = across("memory_bandwidth")
    if values:
        median = statistics.median(values)
        summary["memory_bandwidth_gbs"] = median
        summary["memory_bandwidth_gbs_spread"] = (
            (max(values) - min(values)) / median if median else 0.0)
    summary["gemm_size"] = largest
    return summary


def report(host: dict, conditions: dict, summary: dict,
           validation: dict) -> str:
    lines = [
        "=" * 66,
        "  APPLE SILICON GPU MEASUREMENT - copy this block",
        "=" * 66,
        f"  Result          {'ACCEPTED' if validation['accepted'] else 'REJECTED'}",
        f"  Chip            {host.get('chip') or 'unknown'}",
        f"  Model           {host.get('model') or '?'} "
        f"({host.get('model_identifier') or '?'})",
        f"  Memory          {host.get('memory') or '?'}",
        f"  CPU cores       {host.get('cpu_cores') or '?'}",
        f"  GPU cores       {host.get('gpu_cores') if host.get('gpu_cores') else '? - READ THIS OFF THE MACHINE'}",
        f"  macOS           {host.get('platform') or '?'}",
        "-" * 66,
    ]
    for label, key in (("GEMM fp16", "gemm_fp16_gflops"),
                       ("GEMM fp32", "gemm_fp32_gflops")):
        if key in summary:
            spread = summary.get(f"{key}_spread", 0.0)
            lines.append(f"  {label}       {summary[key]:>10,.1f} GFLOP/s "
                         f"(spread {spread:.1%} over {REPEATS} runs)")
    if "memory_bandwidth_gbs" in summary:
        spread = summary.get("memory_bandwidth_gbs_spread", 0.0)
        lines.append(f"  Bandwidth       {summary['memory_bandwidth_gbs']:>10,.1f} GB/s   "
                     f"(spread {spread:.1%} over {REPEATS} runs)")
    lines += [
        "-" * 66,
        f"  Measured at {summary.get('gemm_size')}x{summary.get('gemm_size')} square, "
        f"{MEASURED_ITERATIONS} iterations,",
        f"  {WARMUP_ITERATIONS} warm-up discarded, {REPEATS} repeats.",
        f"  Starting load average {conditions.get('load_average_1m')}, "
        f"~{conditions.get('approx_free_memory_gb')} GB free.",
        "  Scope: GPU only. The Neural Engine is not measured.",
        "=" * 66,
    ]
    if not validation["accepted"]:
        lines += [
            "  REJECTED: this run is saved for diagnosis but must not be used",
            "  as calibration data.",
            *(f"  - {reason}" for reason in validation["blockers"]),
            "=" * 66,
        ]
    return "\n".join(lines)


def validate_summary(summary: dict, preflight: dict) -> dict:
    """Reject a completed run if repeats disagree beyond the project rule."""
    blockers = list(preflight["blockers"])
    spreads = {key: value for key, value in summary.items()
               if key.endswith("_spread")}
    for key, value in spreads.items():
        if value > MAX_RELATIVE_SPREAD:
            blockers.append(
                f"{key} was {value:.1%}; maximum allowed spread is "
                f"{MAX_RELATIVE_SPREAD:.0%}")
    return {
        **preflight,
        "accepted": not blockers,
        "stage": "postflight",
        "blockers": blockers,
        "observed_relative_spread": spreads,
        "eligible_metrics": {
            "throughput": not blockers,
            "energy": False,
        },
    }


def _destination(output: str | None, label: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    filename = f"measurement-{label}-{stamp}.json"
    if output:
        requested = Path(output).expanduser()
        return requested if requested.suffix.lower() == ".json" else requested / filename
    for directory in (Path.home() / "Desktop", Path.home(), Path.cwd()):
        if directory.exists():
            return directory / filename
    return Path.cwd() / filename


def _save(payload: dict, output: str | None, label: str) -> Path:
    destination = _destination(output, label)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return destination


def _arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure an Apple-silicon Mac with validity checks.")
    parser.add_argument(
        "--check-only", action="store_true",
        help="check whether the machine is ready without downloading MLX")
    parser.add_argument(
        "--output", metavar="PATH",
        help="directory or exact .json path for the result (default: Desktop)")
    parser.add_argument(
        "--quick", action="store_true",
        help="speed tests only, one run, a few minutes")
    parser.add_argument(
        "--no-model", action="store_true",
        help="leave out the language-model test (no model download)")
    parser.add_argument(
        "--sustained-minutes", type=float, default=SUSTAINED_MINUTES,
        help="length of the long test that measures the rate once hot")
    parser.add_argument(
        "--result-path-file", metavar="PATH",
        help="write the path of the saved result to this file")
    parser.add_argument(
        "--attach-power", nargs=2, metavar=("POWER_LOG", "RESULT"),
        help="add a powermetrics log to a finished result")
    # Used by the full run to start each separate run in its own process.
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def baseline_measurements(summary: dict) -> list[dict]:
    """Translate the headline into the existing append-only baseline contract."""
    size = summary.get("gemm_size")
    rows = []
    for dtype, key in (("float16", "gemm_fp16_gflops"),
                       ("float32", "gemm_fp32_gflops")):
        if summary.get(key) is not None:
            rows.append({
                "name": "gemm", "dtype": dtype, "size": size,
                "rate": summary[key], "unit": "GFLOP/s",
            })
    if summary.get("memory_bandwidth_gbs") is not None:
        rows.append({
            "name": "memory_bandwidth", "dtype": "float32",
            "size": BANDWIDTH_ELEMENTS,
            "rate": summary["memory_bandwidth_gbs"], "unit": "GB/s read",
        })
    return rows


# --------------------------------------------------------------------------
# Language-model test: prompt reading (prefill) and answer writing (decode).
# Matches hardware/inference_bench.py.
# --------------------------------------------------------------------------

def _fixed_prompt(tokenizer, token_count: int) -> str:
    seed = "the quick brown fox jumps over the lazy dog "
    text = seed * max(1, token_count // 4)
    tokens = tokenizer.encode(text)
    while len(tokens) < token_count:
        text += seed
        tokens = tokenizer.encode(text)
    return tokenizer.decode(tokens[:token_count])


def measure_model() -> dict:
    """Prefill and decode rates at fixed prompt lengths. Never raises: a
    missing model leaves the speed results intact."""
    try:
        from mlx_lm import load, stream_generate
    except ImportError:
        return {"available": False, "reason": "mlx-lm is not installed"}
    try:
        model, tokenizer = load(MODEL_ID)
    except Exception as exc:  # offline, or the download failed
        return {"available": False, "reason": f"could not load {MODEL_ID}: {exc}"}

    def generate(prompt_tokens: int, max_tokens: int):
        final = None
        started = time.perf_counter()
        for response in stream_generate(model, tokenizer,
                                        _fixed_prompt(tokenizer, prompt_tokens),
                                        max_tokens=max_tokens):
            final = response
        return final, time.perf_counter() - started

    generate(32, 8)  # warm-up: the first call pays compilation
    runs = []
    for prompt_tokens in PROMPT_TOKENS:
        final, wall = generate(prompt_tokens, GENERATION_TOKENS)
        if final is None:
            continue
        runs.append({
            "prompt_tokens": int(final.prompt_tokens),
            "generation_tokens": int(final.generation_tokens),
            "prefill_tps": round(float(final.prompt_tps), 2),
            "decode_tps": round(float(final.generation_tps), 2),
            "peak_memory_gb": round(float(final.peak_memory), 3),
            "wall_seconds": round(wall, 3),
        })
    return {"available": bool(runs), "model_id": MODEL_ID,
            "precision": MODEL_PRECISION, "runs": runs}


def model_measurements(model: dict) -> list[dict]:
    rows = []
    for run in model.get("runs", []):
        rows.append({"name": "prefill", "dtype": MODEL_PRECISION,
                     "size": run["prompt_tokens"], "rate": run["prefill_tps"],
                     "unit": "tokens/s"})
        rows.append({"name": "decode", "dtype": MODEL_PRECISION,
                     "size": run["generation_tokens"], "rate": run["decode_tps"],
                     "unit": "tokens/s"})
    return rows


# --------------------------------------------------------------------------
# Long test: the rate the chip holds once it is hot.
# --------------------------------------------------------------------------

def measure_sustained(mx, minutes: float, sample_seconds: float = SAMPLE_SECONDS) -> dict:
    """Run fp16 GEMM continuously and sample the achieved rate. Matches
    hardware/campaign.py: peak is the best sample, steady state is the median
    of the last third."""
    size = max(GEMM_SIZES)
    left = mx.random.normal((size, size)).astype(mx.float16)
    right = mx.random.normal((size, size)).astype(mx.float16)
    mx.eval(left, right)
    for _ in range(WARMUP_ITERATIONS):
        mx.eval(left @ right)
    flops = 2.0 * size ** 3
    samples = []
    started = time.perf_counter()
    deadline = started + minutes * 60.0
    window_started, iterations = started, 0
    while time.perf_counter() < deadline:
        mx.eval(left @ right)
        iterations += 1
        now = time.perf_counter()
        if now - window_started >= sample_seconds:
            samples.append({
                "elapsed_seconds": round(now - started, 1),
                "gflops": round(flops * iterations / (now - window_started) / 1e9, 1),
            })
            window_started, iterations = now, 0
    return summarise_sustained(samples, size)


def summarise_sustained(samples: list[dict], size: int) -> dict:
    if not samples:
        return {"samples": []}
    rates = [s["gflops"] for s in samples]
    peak = max(rates)
    steady = statistics.median(rates[-max(1, len(rates) // 3):])
    below = None
    for index, sample in enumerate(samples):
        if all(s["gflops"] < peak * 0.9 for s in samples[index:index + 3]):
            below = sample["elapsed_seconds"]
            break
    return {
        "operation": "gemm", "dtype": "float16", "size": size,
        "duration_seconds": samples[-1]["elapsed_seconds"],
        "peak_gflops": round(peak, 1),
        "steady_gflops": round(steady, 1),
        "retention_percent": round(steady / peak * 100, 1) if peak else None,
        "time_to_90_percent_seconds": below,
        "samples": samples,
    }


# --------------------------------------------------------------------------
# Power. powermetrics needs an administrator password, so the launcher starts
# it and this file only reads its log. These are Apple's own estimates for the
# CPU, GPU and Neural Engine, not a wall-socket reading: good for comparing
# work on one Mac, not for comparing energy between machines.
# --------------------------------------------------------------------------

_SAMPLE_HEADER = re.compile(r"\*\*\* Sampled system activity \((.+?)\)")
_POWER_LINE = re.compile(
    r"^(CPU|GPU|ANE|Combined) Power[^:]*:\s*([0-9.]+)\s*(mW|W)", re.MULTILINE)


def parse_power_log(text: str) -> list[dict]:
    """One entry per sample: Unix time and watts for each part."""
    samples = []
    headers = list(_SAMPLE_HEADER.finditer(text))
    for index, header in enumerate(headers):
        stamp = " ".join(header.group(1).split())
        try:
            when = datetime.strptime(stamp, "%a %b %d %H:%M:%S %Y %z").timestamp()
        except ValueError:
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        sample = {"time": when}
        for part, value, unit in _POWER_LINE.findall(text[header.end():end]):
            sample[part.lower()] = float(value) / (1000.0 if unit == "mW" else 1.0)
        if "combined" not in sample and any(k in sample for k in ("cpu", "gpu", "ane")):
            sample["combined"] = sum(sample.get(k, 0.0) for k in ("cpu", "gpu", "ane"))
        if "combined" in sample:
            samples.append(sample)
    return samples


def power_by_phase(samples: list[dict], phases: list[dict]) -> list[dict]:
    """Average watts inside each timed phase."""
    results = []
    for phase in phases:
        inside = [s for s in samples if phase["start"] <= s["time"] <= phase["end"]]
        if not inside:
            continue
        entry = {"phase": phase["name"], "samples": len(inside)}
        for part in ("cpu", "gpu", "ane", "combined"):
            values = [s[part] for s in inside if part in s]
            if values:
                entry[f"{part}_watts"] = round(statistics.mean(values), 2)
        results.append(entry)
    return results


def attach_power(log_path: Path, result_path: Path) -> dict:
    bundle = json.loads(result_path.read_text(encoding="utf-8"))
    samples = parse_power_log(log_path.read_text(encoding="utf-8", errors="replace"))
    phases = power_by_phase(samples, bundle.get("phases", []))
    power = {
        "method": "apple_powermetrics",
        "scope": "CPU, GPU and Neural Engine estimate; excludes memory, "
                 "storage, display, fans and power-supply losses",
        "samples": len(samples),
        "phases": phases,
    }
    sustained = bundle.get("sustained") or {}
    for entry in phases:
        if entry["phase"] == "sustained" and sustained.get("steady_gflops"):
            watts = entry.get("combined_watts")
            if watts:
                power["sustained_gflops_per_watt"] = round(
                    sustained["steady_gflops"] / watts, 1)
    bundle["power"] = power
    result_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return power


# --------------------------------------------------------------------------
# One run: speed tests repeated, then the model test. The full measurement
# starts three of these as separate processes, because the baseline rule
# counts separate runs, not repeats inside one run.
# --------------------------------------------------------------------------

def _check_platform() -> int:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print("REJECTED: this collector only measures Apple-silicon Macs.")
        return 2
    try:
        macos_major = int(platform.mac_ver()[0].split(".", 1)[0])
    except (TypeError, ValueError):
        macos_major = 0
    if macos_major and macos_major < 14:
        print("REJECTED: macOS 14 or newer is required by MLX.")
        return 2
    return 0


def _rejected_payload(host: dict, conditions: dict, preflight: dict) -> dict:
    payload = {
        "schema": SCHEMA, "collector_version": COLLECTOR_VERSION,
        "measurement_id": str(uuid.uuid4()),
        "status": "rejected", "platform": "apple-mlx",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "host": host, "conditions": conditions, "validation": preflight,
        "summary": {}, "runs": [],
    }
    payload["validation"]["eligible_metrics"] = {"throughput": False, "energy": False}
    return payload


def single_run(mx, host: dict, conditions: dict, preflight: dict, *,
               with_model: bool, verbose: bool) -> dict:
    phases = []
    started = time.time()
    repeats = []
    for index in range(REPEATS):
        if verbose:
            print(f"  speed test {index + 1} of {REPEATS}...", flush=True)
        repeats.append(run_once(mx))
    phases.append({"name": "speed", "start": started, "end": time.time()})

    summary = headline(repeats)
    validation = validate_summary(summary, preflight)
    measurements = baseline_measurements(summary)
    model = None
    if with_model:
        if verbose:
            print("  model test...", flush=True)
        started = time.time()
        model = measure_model()
        phases.append({"name": "model", "start": started, "end": time.time()})
        measurements += model_measurements(model)
    try:
        mlx_version = importlib.metadata.version("mlx")
    except importlib.metadata.PackageNotFoundError:
        mlx_version = "unknown"
    return {
        "schema": SCHEMA,
        "collector_version": COLLECTOR_VERSION,
        "measurement_id": str(uuid.uuid4()),
        "status": "accepted" if validation["accepted"] else "rejected",
        "platform": "apple-mlx",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "device": host.get("chip") or "unknown Apple GPU",
        "stack": f"mlx-{mlx_version}_macos-{platform.mac_ver()[0]}",
        "observed_at": conditions["captured_at"],
        "context": conditions,
        "measurements": measurements,
        "host": host,
        "conditions": conditions,
        "validation": validation,
        "summary": summary,
        "model": model,
        "phases": phases,
        "runs": repeats,
        "methodology": {
            "gemm_sizes": list(GEMM_SIZES),
            "dtypes": list(DTYPES),
            "bandwidth_elements": BANDWIDTH_ELEMENTS,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "repeats": REPEATS,
            "model_id": MODEL_ID if with_model else None,
            "prompt_tokens": list(PROMPT_TOKENS),
            "generation_tokens": GENERATION_TOKENS,
            "matches": "hardware/microbench.py and hardware/inference_bench.py",
        },
    }


def _full_run(args, host: dict, label: str, mx) -> int:
    """Three separate runs, then the long test, saved as one file."""
    workspace = Path(tempfile.mkdtemp(prefix="measure-runs-"))
    runs = []
    for index in range(FULL_RUNS):
        print(f"\nRun {index + 1} of {FULL_RUNS}", flush=True)
        output = workspace / f"run-{index + 1}.json"
        command = [sys.executable, os.path.abspath(__file__), "--single",
                   "--output", str(output)]
        if args.no_model:
            command.append("--no-model")
        subprocess.run(command, check=False)
        if output.exists():
            runs.append(json.loads(output.read_text(encoding="utf-8")))
        if index + 1 < FULL_RUNS:
            print(f"  cooling for {COOLDOWN_SECONDS} s", flush=True)
            time.sleep(COOLDOWN_SECONDS)
    shutil.rmtree(workspace, ignore_errors=True)

    sustained = None
    phases = [phase for run in runs for phase in run.get("phases", [])]
    if args.sustained_minutes > 0:
        print(f"\nLong test: {args.sustained_minutes:g} minutes at full load", flush=True)
        started = time.time()
        sustained = measure_sustained(mx, args.sustained_minutes)
        phases.append({"name": "sustained", "start": started, "end": time.time()})

    accepted = [run for run in runs if run.get("status") == "accepted"]
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "collector_version": COLLECTOR_VERSION,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "device": host.get("chip") or "unknown Apple GPU",
        "host": host,
        "accepted_runs": len(accepted),
        "required_runs": FULL_RUNS,
        "runs": runs,
        "sustained": sustained,
        "phases": phases,
        "power": None,
    }
    destination = _save(bundle, args.output, label)
    if args.result_path_file:
        Path(args.result_path_file).write_text(str(destination), encoding="utf-8")
    print("\n" + bundle_report(bundle))
    print(f"\nResult saved to: {destination}")
    return 0 if len(accepted) == FULL_RUNS else 2


def bundle_report(bundle: dict) -> str:
    host = bundle.get("host") or {}
    lines = [
        "=" * 66,
        f"  {host.get('chip') or 'This Mac'}  ·  {host.get('gpu_cores') or '?'} GPU cores"
        f"  ·  {host.get('memory') or '?'}",
        "=" * 66,
        f"  Runs accepted   {bundle['accepted_runs']} of {bundle['required_runs']}",
    ]
    accepted = [run for run in bundle["runs"] if run.get("status") == "accepted"]

    def median_of(key):
        values = [run["summary"][key] for run in accepted if key in run.get("summary", {})]
        return statistics.median(values) if values else None

    for label, key, unit in (("GEMM fp16", "gemm_fp16_gflops", "GFLOP/s"),
                             ("GEMM fp32", "gemm_fp32_gflops", "GFLOP/s"),
                             ("Bandwidth", "memory_bandwidth_gbs", "GB/s")):
        value = median_of(key)
        if value is not None:
            lines.append(f"  {label:<15} {value:>10,.1f} {unit}")
    decode = [r["decode_tps"] for run in accepted
              for r in (run.get("model") or {}).get("runs", [])]
    prefill = [r["prefill_tps"] for run in accepted
               for r in (run.get("model") or {}).get("runs", [])]
    if decode:
        lines.append(f"  Prefill (best)  {max(prefill):>10,.1f} tokens/s")
        lines.append(f"  Decode (median) {statistics.median(decode):>10,.1f} tokens/s")
    sustained = bundle.get("sustained") or {}
    if sustained.get("peak_gflops"):
        lines.append(
            f"  Once hot        {sustained['steady_gflops']:>10,.1f} GFLOP/s "
            f"({sustained['retention_percent']}% of peak)")
    for run in bundle["runs"]:
        if run.get("status") != "accepted":
            for reason in (run.get("validation") or {}).get("blockers", []):
                lines.append(f"  Not accepted:   {reason}")
    lines.append("=" * 66)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if args.attach_power:
        power = attach_power(Path(args.attach_power[0]), Path(args.attach_power[1]))
        if power["samples"]:
            print(f"Power readings added ({power['samples']} samples).")
            if power.get("sustained_gflops_per_watt"):
                print(f"  Once hot: {power['sustained_gflops_per_watt']} GFLOP/s per watt")
        else:
            print("No power readings were found in the log.")
        return 0
    status = _check_platform()
    if status:
        return status

    host = describe_host()
    conditions, preflight = wait_until_quiet(host)
    label = re.sub(r"[^a-z0-9]+", "-", (host.get("chip") or "apple").lower()).strip("-")
    if not preflight["accepted"]:
        destination = _save(_rejected_payload(host, conditions, preflight),
                            args.output, label)
        print("REJECTED - the machine is not quiet enough for valid data:")
        for reason in preflight["blockers"]:
            print(f"  - {reason}")
        print(f"\nDiagnostic result saved to: {destination}")
        return 2
    if args.check_only:
        print("READY - the Mac passed the preflight checks.")
        for caution in preflight["cautions"]:
            print(f"  Note: {caution}")
        return 0

    bootstrap_and_reexec()
    try:
        import mlx.core as mx
    except ImportError:
        print("MLX is not available, so no measurement can be made.")
        return 1

    if not args.single and not args.quick:
        return _full_run(args, host, label, mx)

    if not args.single:
        print(f"Measuring {host.get('chip') or 'this Mac'} - "
              f"{REPEATS} repeats, a few minutes.\n")
    payload = single_run(mx, host, conditions, preflight,
                         with_model=not (args.no_model or args.quick),
                         verbose=True)
    if not args.single:
        print("\n" + report(host, conditions, payload["summary"], payload["validation"]))
    destination = _save(payload, args.output, label)
    if args.result_path_file:
        Path(args.result_path_file).write_text(str(destination), encoding="utf-8")
    if not args.single:
        print(f"\nFull result saved to: {destination}")
    if payload["status"] == "accepted":
        return 0
    if not args.single:
        print("Do not import this file. Close applications, cool the Mac, and run again.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
