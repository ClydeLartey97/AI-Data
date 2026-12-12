#!/usr/bin/env python3
"""Measure a PC with an NVIDIA GPU for the hardware library. One file, no setup.

A full measurement, about 35 minutes:

1. Three separate runs. Each one times dense matrix multiply (GEMM), memory
   bandwidth and one-token matrix-vector work three times, records board
   power during a short full-load burst, times the CPU on one matrix
   multiply, then times a small language model reading a prompt (prefill)
   and writing an answer (decode).
2. A 15-minute test at full load, to find the rate the card holds once hot.
3. Board power, temperature and clock for the whole measurement, read from
   `nvidia-smi` once a second. This needs no administrator rights.

The PowerShell launcher is the usual entry point. It brings its own Python,
installs PyTorch for the installed driver in a temporary folder, saves one
JSON file to the Desktop and deletes the rest:

    irm <raw URL of measure_pc.ps1> | iex

It runs on Linux too, from an environment with torch, transformers and
psutil installed.

It is a separate script from `measure_this_mac.py` because NVIDIA and Apple
results must never be scaled into each other: an SM is not an Apple GPU core,
and `hardware/derive.py` refuses cross-vendor scaling. The method is the
same, so the two can be compared as methods.

Board power is the card's own draw. It leaves out the CPU, RAM, fans and
power-supply losses, so a wall meter reads higher and the two must not be
compared directly (see `docs/discovery.md`).

CUDA is asynchronous, so every timed region synchronises the device. Without
that the timing measures the launch queue.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Larger matrices than the Mac script because a discrete card has its own
# memory and a modern card finishes a 2048 multiply in well under 1 ms.
GEMM_SIZES = (2048, 4096, 8192)
DTYPES = ("float32", "float16")
#: The bandwidth buffer is sized to the card: large enough that the L2 cache
#: (up to about 100 MB on recent cards) cannot hold it.
BANDWIDTH_MAX_BYTES = 1 << 30          # 1 GiB
BANDWIDTH_MIN_BYTES = 256 << 20        # 256 MiB
GEMV_SIZE = 8192                       # 128 MiB of fp16 weights
CPU_GEMM_SIZE = 2048
WARMUP_ITERATIONS = 3
MEASURED_ITERATIONS = 10
#: Each timed sample lasts at least this long. Very short samples swing with
#: the GPU clock: an M1 Ultra showed 23% spread between repeats until this
#: was added to the Mac script.
MIN_SAMPLE_SECONDS = 0.05
MAX_BATCH = 1000
GPU_WARMUP_SECONDS = 2.0
#: A measurement whose own readings wobble is retried up to this many times.
MAX_ATTEMPTS = 3
REPEATS = 3
SCHEMA = "ai-energy-hardware-measurement-v1"
BUNDLE_SCHEMA = "ai-energy-hardware-bundle-v1"
COLLECTOR_VERSION = "3.0"
#: Three separate runs, because the baseline rule counts separate runs.
FULL_RUNS = 3
COOLDOWN_SECONDS = 60
SUSTAINED_MINUTES = 15.0
SAMPLE_SECONDS = 10.0
MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_PRECISION = "float16"
MIN_MODEL_MEMORY_GB = 6.0
PROMPT_TOKENS = (128, 512, 2048)
GENERATION_TOKENS = 128
MAX_RELATIVE_SPREAD = 0.05
MIN_FREE_MEMORY_GB = 3.0
MIN_FREE_STORAGE_GB = 10.0
MAX_ACTIVE_SWAP_GB = 1.0
MAX_BUSY_PERCENT = 25.0
MAX_GPU_TEMPERATURE_C = 80.0
#: Power is sampled while the card is under sustained load. An idle reading
#: is meaningless for joules per unit of work.
POWER_SAMPLE_INTERVAL = 0.1
POWER_LOAD_SECONDS = 5.0
LOG_SAMPLE_INTERVAL = 1.0

VENV_MARKER = "AI_ENERGY_BENCH_VENV"
#: Only for checking this file on a machine without an NVIDIA card.
DEVICE = os.environ.get("AI_ENERGY_TORCH_DEVICE", "cuda")
WINDOWS = platform.system() == "Windows"


def _run(command: list[str], timeout: float = 15.0) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              timeout=timeout, check=False)
        return done.stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _number(raw: str) -> float | None:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Host description, from nvidia-smi. Needs nothing installed.
# --------------------------------------------------------------------------

def describe_host() -> dict:
    """Card identity and limits, read before the large download so a machine
    with no usable GPU fails fast."""
    query = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,power.limit,driver_version,compute_cap,"
        "clocks.max.sm,pcie.link.gen.max,pcie.link.width.max",
        "--format=csv,noheader,nounits",
    ])
    cards = []
    for line in query.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 5:
            continue
        fields += [""] * (8 - len(fields))
        cards.append({
            "name": fields[0],
            "memory_total_mib": _number(fields[1]),
            "power_limit_w": _number(fields[2]),
            "driver": fields[3],
            "compute_capability": fields[4],
            "max_sm_clock_mhz": _number(fields[5]),
            "pcie_generation": _number(fields[6]),
            "pcie_width": _number(fields[7]),
        })
    return {
        "cards": cards,
        "card_count": len(cards),
        "cpu": describe_cpu(),
        "memory_total_gb": _system_memory_gb(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
    }


def _system_memory_gb() -> float | None:
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        return None


def describe_cpu() -> dict:
    """Host CPU identity and core count. CPU power needs admin rights on
    Windows, so it is not read."""
    name = platform.processor() or ""
    if WINDOWS:
        registry = _run(["reg", "query",
                         r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                         "/v", "ProcessorNameString"])
        match = re.search(r"ProcessorNameString\s+REG_SZ\s+(.+)", registry)
        name = match.group(1) if match else os.environ.get("PROCESSOR_IDENTIFIER", name)
    elif platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    physical = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    return {
        "name": name.strip() or "unknown",
        "logical_cores": os.cpu_count(),
        "physical_cores": physical,
        "architecture": platform.machine(),
        "power_scope_note": "CPU draw is not included in the board power "
                            "figures and is not measured here.",
    }


def host_conditions() -> dict:
    """Capture contention and headroom before downloading PyTorch."""
    conditions = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "cpu_percent": None,
        "memory_available_gb": None,
        "swap_used_gb": None,
        "storage_free_gb": None,
        "on_battery": None,
        "gpu_percent": None,
        "gpu_memory_used_mib": None,
        "gpu_memory_total_mib": None,
        "gpu_temperature_c": None,
        "compute_process_count": 0,
    }
    try:
        import psutil
        conditions.update({
            "cpu_percent": psutil.cpu_percent(interval=1.0),
            "memory_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
            "swap_used_gb": round(psutil.swap_memory().used / 1e9, 2),
            "storage_free_gb": round(
                shutil.disk_usage(tempfile.gettempdir()).free / 1e9, 2),
        })
        battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
        if battery is not None:
            conditions["on_battery"] = not battery.power_plugged
    except ImportError:
        pass

    query = _run([
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ])
    if query.strip():
        fields = [field.strip() for field in query.splitlines()[0].split(",")]
        if len(fields) >= 4:
            conditions.update({
                "gpu_percent": _number(fields[0]),
                "gpu_memory_used_mib": _number(fields[1]),
                "gpu_memory_total_mib": _number(fields[2]),
                "gpu_temperature_c": _number(fields[3]),
            })
    processes = _run([
        "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    process_rows = [
        line.strip() for line in processes.splitlines()
        if line.strip() and "no running processes" not in line.lower()
    ]
    conditions["compute_process_count"] = len(process_rows)
    return conditions


def validate_conditions(conditions: dict, *, windows: bool = WINDOWS,
                        inside_full_run: bool = False) -> dict:
    """Refuse a machine that is too busy or hot for valid data.

    Inside a full run the CPU check is only a note: the full run logs board
    power once a second through nvidia-smi, and on Windows each call uses
    enough CPU to fail the check by itself. The CPU was already checked
    once, before the full run started."""
    blockers: list[str] = []
    cautions: list[str] = []
    memory = conditions.get("memory_available_gb")
    if memory is None:
        blockers.append("available system memory could not be read")
    elif memory < MIN_FREE_MEMORY_GB:
        blockers.append(
            f"only {memory:.2f} GB system memory is free; {MIN_FREE_MEMORY_GB:.1f} GB is required")
    storage = conditions.get("storage_free_gb")
    if storage is not None and storage < MIN_FREE_STORAGE_GB:
        blockers.append(
            f"only {storage:.1f} GB of disk is free; the temporary download "
            f"needs about {MIN_FREE_STORAGE_GB:.0f} GB")
    swap = conditions.get("swap_used_gb")
    if swap is not None and swap > MAX_ACTIVE_SWAP_GB:
        # Windows keeps pages in the page file on an idle machine, so a large
        # figure there does not mean the machine is short of memory.
        message = f"{swap:.2f} GB of swap is in use"
        if windows:
            cautions.append(message)
        else:
            blockers.append(f"{message}; restart or close applications first")
    if conditions.get("on_battery"):
        blockers.append("the computer is on battery; plug it in, because "
                        "laptop GPUs run slower on battery")
    cpu = conditions.get("cpu_percent")
    if cpu is not None and cpu > MAX_BUSY_PERCENT:
        if inside_full_run:
            cautions.append(f"CPU was {cpu:.0f}% busy at the start of this run")
        else:
            blockers.append(f"CPU is already {cpu:.0f}% busy; close other applications first")
    gpu = conditions.get("gpu_percent")
    if gpu is None:
        blockers.append("NVIDIA GPU utilisation could not be read")
    elif gpu > MAX_BUSY_PERCENT:
        blockers.append(f"GPU is already {gpu:.0f}% busy; close GPU applications first")
    temperature = conditions.get("gpu_temperature_c")
    if temperature is not None and temperature > MAX_GPU_TEMPERATURE_C:
        blockers.append(
            f"GPU is already {temperature:.0f} C; let it cool below {MAX_GPU_TEMPERATURE_C:.0f} C")
    if conditions.get("compute_process_count"):
        # On Windows the desktop and browsers can appear in this list while
        # idle, so it is only a note there.
        message = "another program is using the GPU for compute"
        if windows:
            cautions.append(message)
        else:
            blockers.append(message)
    used = conditions.get("gpu_memory_used_mib")
    total = conditions.get("gpu_memory_total_mib")
    if used is not None and total and used / total > 0.10:
        cautions.append(f"{used:.0f} MiB of {total:.0f} MiB GPU memory is already allocated")
    return {
        "accepted": not blockers,
        "stage": "preflight",
        "blockers": blockers,
        "cautions": cautions,
        "thresholds": {
            "minimum_free_memory_gb": MIN_FREE_MEMORY_GB,
            "minimum_free_storage_gb": MIN_FREE_STORAGE_GB,
            "maximum_active_swap_gb": MAX_ACTIVE_SWAP_GB,
            "maximum_cpu_busy_percent": MAX_BUSY_PERCENT,
            "maximum_gpu_busy_percent": MAX_BUSY_PERCENT,
            "maximum_gpu_temperature_c": MAX_GPU_TEMPERATURE_C,
            "maximum_relative_spread": MAX_RELATIVE_SPREAD,
        },
    }


# --------------------------------------------------------------------------
# Power, temperature and clock, from nvidia-smi.
# --------------------------------------------------------------------------

def read_gpu_state(index: int = 0) -> dict | None:
    raw = _run([
        "nvidia-smi", f"--id={index}",
        "--query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], timeout=5.0)
    if not raw.strip():
        return None
    fields = [_number(f.strip()) for f in raw.strip().splitlines()[0].split(",")]
    fields += [None] * (4 - len(fields))
    watts, temperature, clock, utilisation = fields[:4]
    if watts is None or watts <= 0:
        return None
    return {"time": time.time(), "watts": watts, "temperature_c": temperature,
            "sm_clock_mhz": clock, "gpu_percent": utilisation}


class PowerSampler:
    """Poll the card in the background while work runs. Board scope only,
    and the scope is recorded with every figure."""

    def __init__(self, index: int = 0,
                 interval: float = POWER_SAMPLE_INTERVAL) -> None:
        self.index = index
        self.interval = interval
        self.readings: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def samples(self) -> list[float]:
        return [reading["watts"] for reading in self.readings]

    def _poll(self) -> None:
        while not self._stop.is_set():
            reading = read_gpu_state(self.index)
            if reading:
                self.readings.append(reading)
            self._stop.wait(self.interval)

    def __enter__(self) -> "PowerSampler":
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10.0)

    def result(self) -> dict:
        if not self.samples:
            return {"available": False,
                    "note": "nvidia-smi reported no usable power reading; "
                            "some cards and virtual GPUs do not expose it"}
        return {
            "available": True,
            "median_watts": statistics.median(self.samples),
            "peak_watts": max(self.samples),
            "samples": len(self.samples),
            "scope": "board",
            "method": "nvidia-smi power.draw",
            "note": "Board scope: the card only. Excludes CPU, RAM, fans and "
                    "PSU losses, so it is not comparable to a wall meter.",
        }


def power_by_phase(readings: list[dict], phases: list[dict]) -> list[dict]:
    """Average board watts, peak temperature and clock inside each phase."""
    results = []
    for phase in phases:
        inside = [r for r in readings if phase["start"] <= r["time"] <= phase["end"]]
        if not inside:
            continue
        entry = {"phase": phase["name"], "samples": len(inside),
                 "board_watts": round(statistics.mean(r["watts"] for r in inside), 2),
                 "peak_board_watts": round(max(r["watts"] for r in inside), 2)}
        temperatures = [r["temperature_c"] for r in inside if r.get("temperature_c") is not None]
        clocks = [r["sm_clock_mhz"] for r in inside if r.get("sm_clock_mhz") is not None]
        if temperatures:
            entry["peak_temperature_c"] = max(temperatures)
        if clocks:
            entry["median_sm_clock_mhz"] = statistics.median(clocks)
        results.append(entry)
    return results


def sustained_power(readings: list[dict], phase: dict, sustained: dict) -> dict:
    """Watts over the last third of the long test, the same window as the
    steady rate, so the two are paired."""
    if not sustained or not sustained.get("steady_gflops"):
        return {}
    length = phase["end"] - phase["start"]
    window = {"name": "sustained_steady", "start": phase["end"] - length / 3,
              "end": phase["end"]}
    entries = power_by_phase(readings, [window])
    if not entries:
        return {}
    steady = entries[0]
    result = {"steady_board_watts": steady["board_watts"],
              "steady_samples": steady["samples"],
              "sustained_gflops_per_watt": round(
                  sustained["steady_gflops"] / steady["board_watts"], 1)}
    first = [r for r in readings if phase["start"] <= r["time"] <= phase["start"] + 60]
    clocks_first = [r["sm_clock_mhz"] for r in first if r.get("sm_clock_mhz")]
    if clocks_first and steady.get("median_sm_clock_mhz"):
        result["first_minute_sm_clock_mhz"] = statistics.median(clocks_first)
        result["steady_sm_clock_mhz"] = steady["median_sm_clock_mhz"]
    if steady.get("peak_temperature_c") is not None:
        result["steady_peak_temperature_c"] = steady["peak_temperature_c"]
    return result


# --------------------------------------------------------------------------
# Bootstrap, for running this file directly without the launcher.
# --------------------------------------------------------------------------

def bootstrap_and_reexec() -> None:
    if os.environ.get(VENV_MARKER):
        return
    workspace = Path(tempfile.mkdtemp(prefix="gpu-bench-"))
    print(f"Creating a temporary environment in {workspace}")
    subprocess.run([sys.executable, "-m", "venv", str(workspace / "venv")],
                   check=True)
    binary = "Scripts" if WINDOWS else "bin"
    python = workspace / "venv" / binary / ("python.exe" if WINDOWS else "python")
    print("Downloading PyTorch with its bundled CUDA runtime (about 2.5 GB).")
    subprocess.run([str(python), "-m", "pip", "install", "--quiet",
                    "--disable-pip-version-check",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                    "torch", "psutil", "transformers"], check=True)
    environment = dict(os.environ, **{VENV_MARKER: str(workspace)})
    try:
        completed = subprocess.run(
            [str(python), os.path.abspath(__file__), *sys.argv[1:]],
            env=environment, check=False)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
        print("\nRemoved the temporary environment.")
    sys.exit(completed.returncode)


# --------------------------------------------------------------------------
# Measurement.
# --------------------------------------------------------------------------

def _sync(torch) -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()


def _relative_spread(samples: list[float], median: float) -> float:
    if not samples or median <= 0:
        return 0.0
    return statistics.median([abs(v - median) for v in samples]) / median


def _time(torch, operation, iterations: int, warmup: int, *,
          min_sample_seconds: float = MIN_SAMPLE_SECONDS,
          sync=None) -> list[float]:
    """Time an operation, synchronising inside the timed region.

    Each sample runs the operation enough times to last at least
    `min_sample_seconds`. The last warm-up is timed to choose how many."""
    sync = sync or (lambda: _sync(torch))
    batch = 1
    for index in range(warmup):
        started = time.perf_counter()
        operation()
        sync()
        if index == warmup - 1 and min_sample_seconds > 0:
            elapsed = time.perf_counter() - started
            batch = max(1, min(MAX_BATCH, math.ceil(
                min_sample_seconds / max(elapsed, 1e-6))))
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        for _ in range(batch):
            operation()
        sync()
        samples.append((time.perf_counter() - started) / batch)
    return samples


def _free_memory(torch) -> None:
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def measure_gemm(torch, size: int, dtype_name: str) -> dict:
    """Dense square matrix multiply. Rate is GFLOP/s at 2*N^3 flops."""
    dtype = getattr(torch, dtype_name)
    left = torch.randn((size, size), device=DEVICE, dtype=dtype)
    right = torch.randn((size, size), device=DEVICE, dtype=dtype)
    samples = _time(torch, lambda: left @ right,
                    MEASURED_ITERATIONS, WARMUP_ITERATIONS)
    median = statistics.median(samples)
    del left, right
    _free_memory(torch)
    return {
        "name": "gemm", "dtype": dtype_name, "size": size,
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": 2.0 * size ** 3 / median / 1e9,
        "unit": "GFLOP/s",
    }


def bandwidth_bytes(torch) -> int:
    """A quarter of the free card memory, between 256 MiB and 1 GiB."""
    free = None
    if DEVICE == "cuda":
        try:
            free = torch.cuda.mem_get_info()[0]
        except (RuntimeError, AttributeError):
            free = None
    if free is None:
        return BANDWIDTH_MIN_BYTES
    return int(max(BANDWIDTH_MIN_BYTES, min(BANDWIDTH_MAX_BYTES, free // 4)))


def measure_bandwidth(torch, size_bytes: int | None = None) -> dict:
    """Streaming read, from a full reduction touching every element once."""
    size_bytes = size_bytes or bandwidth_bytes(torch)
    elements = size_bytes // 4
    data = torch.randn(elements, device=DEVICE, dtype=torch.float32)
    samples = _time(torch, lambda: data.sum(),
                    MEASURED_ITERATIONS, WARMUP_ITERATIONS)
    median = statistics.median(samples)
    del data
    _free_memory(torch)
    return {
        "name": "memory_bandwidth", "dtype": "float32",
        "size": elements, "bytes": elements * 4,
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": elements * 4 / median / 1e9,
        "unit": "GB/s read",
    }


def measure_gemv(torch, size: int = GEMV_SIZE) -> dict:
    """Matrix times one vector: the shape of writing one token. Limited by
    memory bandwidth, so the rate is reported as bytes read per second."""
    vector = torch.randn((1, size), device=DEVICE, dtype=torch.float16)
    matrix = torch.randn((size, size), device=DEVICE, dtype=torch.float16)
    samples = _time(torch, lambda: vector @ matrix,
                    MEASURED_ITERATIONS, WARMUP_ITERATIONS)
    median = statistics.median(samples)
    del vector, matrix
    _free_memory(torch)
    return {
        "name": "gemv", "dtype": "float16", "size": size,
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": size * size * 2 / median / 1e9,
        "unit": "GB/s effective",
    }


def measure_cpu(torch) -> dict:
    """One fp32 matrix multiply on the CPU, for the record. It is not part
    of the acceptance rule: the estimates are about GPU work."""
    left = torch.randn((CPU_GEMM_SIZE, CPU_GEMM_SIZE), dtype=torch.float32)
    right = torch.randn((CPU_GEMM_SIZE, CPU_GEMM_SIZE), dtype=torch.float32)
    samples = _time(torch, lambda: left @ right, 5, 2, sync=lambda: None)
    median = statistics.median(samples)
    return {
        "name": "cpu_gemm", "dtype": "float32", "size": CPU_GEMM_SIZE,
        "threads": torch.get_num_threads(),
        "seconds_median": median,
        "relative_spread": _relative_spread(samples, median),
        "rate": 2.0 * CPU_GEMM_SIZE ** 3 / median / 1e9,
        "unit": "GFLOP/s",
    }


def warm_gpu(torch, seconds: float = GPU_WARMUP_SECONDS) -> None:
    """Keep the GPU busy so its clock is up before anything is timed."""
    size = max(GEMM_SIZES)
    left = torch.randn((size, size), device=DEVICE, dtype=torch.float16)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        left @ left
        _sync(torch)
    del left
    _free_memory(torch)


def steady(measure, *args, **kwargs) -> dict:
    """Measure, and measure again if the readings inside the measurement
    wobble by more than the spread limit. The steadiest attempt is kept, not
    the fastest, so retrying does not favour high numbers."""
    best = measure(*args, **kwargs)
    attempts = 1
    while best["relative_spread"] > MAX_RELATIVE_SPREAD and attempts < MAX_ATTEMPTS:
        again = measure(*args, **kwargs)
        attempts += 1
        if again["relative_spread"] < best["relative_spread"]:
            best = again
    return {**best, "attempts": attempts}


def run_once(torch) -> list[dict]:
    warm_gpu(torch)
    results = []
    for size in GEMM_SIZES:
        for dtype_name in DTYPES:
            results.append(steady(measure_gemm, torch, size, dtype_name))
    results.append(steady(measure_bandwidth, torch))
    results.append(steady(measure_gemv, torch))
    return results


def measure_matched_power(torch) -> dict:
    """Board watts and completed fp16 work in one sustained interval."""
    size = max(GEMM_SIZES)
    left = torch.randn((size, size), device=DEVICE, dtype=torch.float16)
    right = torch.randn((size, size), device=DEVICE, dtype=torch.float16)
    warm_until = time.perf_counter() + 1.0
    while time.perf_counter() < warm_until:
        left @ right
        _sync(torch)

    operations = 0
    started = time.perf_counter()
    with PowerSampler() as sampler:
        while time.perf_counter() - started < POWER_LOAD_SECONDS:
            for _ in range(5):
                left @ right
            _sync(torch)
            operations += 5
    elapsed = time.perf_counter() - started
    result = sampler.result()
    result.update({
        "workload": "dense_gemm",
        "dtype": "float16",
        "gemm_size": size,
        "matched_elapsed_seconds": elapsed,
        "matched_operations": operations,
        "matched_gflops": (operations * 2.0 * size ** 3 / elapsed / 1e9
                           if elapsed > 0 else None),
    })
    del left, right
    _free_memory(torch)
    return result


def device_units(torch) -> dict:
    """SM count and memory. The SM count is the per-unit divisor, like GPU
    cores on Apple Silicon."""
    if DEVICE != "cuda":
        return {"name": f"test device ({DEVICE})", "streaming_multiprocessors": None,
                "total_memory_gb": None, "compute_capability": None}
    properties = torch.cuda.get_device_properties(0)
    return {
        "name": properties.name,
        "streaming_multiprocessors": properties.multi_processor_count,
        "total_memory_gb": round(properties.total_memory / 1e9, 2),
        "compute_capability": f"{properties.major}.{properties.minor}",
    }


# --------------------------------------------------------------------------
# Language-model test: prompt reading (prefill) and answer writing (decode).
# --------------------------------------------------------------------------

def _prompt_ids(tokenizer, token_count: int) -> list[int]:
    seed = "the quick brown fox jumps over the lazy dog "
    text = seed * max(1, token_count // 4)
    ids = tokenizer(text)["input_ids"]
    while len(ids) < token_count:
        text += seed * 16
        ids = tokenizer(text)["input_ids"]
    return ids[:token_count]


def measure_model(torch, total_memory_gb: float | None) -> dict:
    """Prefill and decode rates at fixed prompt lengths, in fp16 through
    Hugging Face transformers. Never raises: a missing model leaves the
    speed results intact."""
    if total_memory_gb is not None and total_memory_gb < MIN_MODEL_MEMORY_GB:
        return {"available": False,
                "reason": f"the card has {total_memory_gb:.1f} GB; the model "
                          f"test needs {MIN_MODEL_MEMORY_GB:.0f} GB"}
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return {"available": False, "reason": "transformers is not installed"}
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
        model = model.to(device=DEVICE, dtype=torch.float16).eval()
    except Exception as exc:  # offline, or the download failed
        return {"available": False, "reason": f"could not load {MODEL_ID}: {exc}"}

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def generate(ids: list[int], new_tokens: int):
        tokens = torch.tensor([ids], device=DEVICE)
        mask = torch.ones_like(tokens)
        _sync(torch)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                tokens, attention_mask=mask, max_new_tokens=new_tokens,
                min_new_tokens=new_tokens, do_sample=False, temperature=None,
                top_p=None, top_k=None, pad_token_id=pad)
        _sync(torch)
        return output.shape[1] - len(ids), time.perf_counter() - started

    try:
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        generate(_prompt_ids(tokenizer, 32), 8)  # warm-up
        runs = []
        for prompt_tokens in PROMPT_TOKENS:
            ids = _prompt_ids(tokenizer, prompt_tokens)
            first = min(generate(ids, 1)[1] for _ in range(3))
            generated, total = generate(ids, GENERATION_TOKENS)
            decode_seconds = total - first
            runs.append({
                "prompt_tokens": len(ids),
                "generation_tokens": generated,
                "prefill_tps": round(len(ids) / first, 2),
                "decode_tps": (round((generated - 1) / decode_seconds, 2)
                               if generated > 1 and decode_seconds > 0 else None),
                "peak_memory_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                                   if DEVICE == "cuda" else None),
                "wall_seconds": round(total, 3),
            })
    except Exception as exc:  # out of memory, or a library change
        return {"available": False, "reason": f"model test failed: {exc}"}
    finally:
        del model
        _free_memory(torch)
    try:
        library = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        library = "unknown"
    return {"available": bool(runs), "model_id": MODEL_ID,
            "precision": MODEL_PRECISION, "library": f"transformers-{library}",
            "method": "prefill is the time to the first token; decode is the "
                      "remaining tokens over the remaining time",
            "runs": runs}


def model_measurements(model: dict) -> list[dict]:
    rows = []
    for run in (model or {}).get("runs", []):
        rows.append({"name": "prefill", "dtype": MODEL_PRECISION,
                     "size": run["prompt_tokens"], "rate": run["prefill_tps"],
                     "unit": "tokens/s"})
        if run.get("decode_tps"):
            rows.append({"name": "decode", "dtype": MODEL_PRECISION,
                         "size": run["generation_tokens"], "rate": run["decode_tps"],
                         "unit": "tokens/s"})
    return rows


# --------------------------------------------------------------------------
# Long test: the rate the card holds once it is hot.
# --------------------------------------------------------------------------

def measure_sustained(torch, minutes: float,
                      sample_seconds: float = SAMPLE_SECONDS) -> dict:
    """Run fp16 GEMM continuously and sample the achieved rate. Peak is the
    best sample, steady state is the median of the last third."""
    size = max(GEMM_SIZES)
    left = torch.randn((size, size), device=DEVICE, dtype=torch.float16)
    right = torch.randn((size, size), device=DEVICE, dtype=torch.float16)
    for _ in range(WARMUP_ITERATIONS):
        left @ right
    _sync(torch)
    flops = 2.0 * size ** 3
    samples = []
    started = time.perf_counter()
    deadline = started + minutes * 60.0
    window_started, iterations = started, 0
    while time.perf_counter() < deadline:
        for _ in range(5):
            left @ right
        _sync(torch)
        iterations += 5
        now = time.perf_counter()
        if now - window_started >= sample_seconds:
            samples.append({
                "elapsed_seconds": round(now - started, 1),
                "gflops": round(flops * iterations / (now - window_started) / 1e9, 1),
            })
            window_started, iterations = now, 0
    del left, right
    _free_memory(torch)
    return summarise_sustained(samples, size)


def summarise_sustained(samples: list[dict], size: int) -> dict:
    if not samples:
        return {"samples": []}
    rates = [s["gflops"] for s in samples]
    peak = max(rates)
    steady_rate = statistics.median(rates[-max(1, len(rates) // 3):])
    below = None
    for index, sample in enumerate(samples):
        if all(s["gflops"] < peak * 0.9 for s in samples[index:index + 3]):
            below = sample["elapsed_seconds"]
            break
    return {
        "operation": "gemm", "dtype": "float16", "size": size,
        "duration_seconds": samples[-1]["elapsed_seconds"],
        "peak_gflops": round(peak, 1),
        "steady_gflops": round(steady_rate, 1),
        "retention_percent": round(steady_rate / peak * 100, 1) if peak else None,
        "time_to_90_percent_seconds": below,
        "samples": samples,
    }


# --------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------

def headline(repeats: list[list[dict]], power: dict) -> dict:
    """The anchor figures and their run-to-run spread, at the largest size."""
    largest = max(GEMM_SIZES)

    def across(name, dtype=None, size=None):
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

    summary: dict = {"gemm_size": largest}
    for label, name, dtype, size in (
            ("gemm_fp16_gflops", "gemm", "float16", largest),
            ("gemm_fp32_gflops", "gemm", "float32", largest),
            ("memory_bandwidth_gbs", "memory_bandwidth", None, None)):
        values = across(name, dtype, size)
        if values:
            median = statistics.median(values)
            summary[label] = median
            summary[f"{label}_spread"] = (
                (max(values) - min(values)) / median if median else 0.0)
    for run in repeats:
        for entry in run:
            if entry["name"] == "memory_bandwidth":
                summary["bandwidth_bytes"] = entry.get("bytes")
    gemv = across("gemv")
    if gemv:
        summary["gemv_gbs"] = statistics.median(gemv)

    if power.get("available") and power.get("matched_gflops"):
        watts = power["median_watts"]
        if watts > 0:
            summary["gflops_per_watt"] = power["matched_gflops"] / watts
            summary["power_scope"] = "board"
            summary["power_workload"] = "matched sustained fp16 dense_gemm"
    return summary


def validate_summary(summary: dict, preflight: dict, power: dict) -> dict:
    blockers = list(preflight["blockers"])
    cautions = list(preflight["cautions"])
    spreads = {key: value for key, value in summary.items()
               if key.endswith("_spread")}
    for key, value in spreads.items():
        if value > MAX_RELATIVE_SPREAD:
            blockers.append(
                f"{key} was {value:.1%}; maximum allowed spread is "
                f"{MAX_RELATIVE_SPREAD:.0%}")
    if not power.get("available"):
        cautions.append("board power was unavailable; throughput remains usable but energy does not")
    elif power.get("samples", 0) < 5:
        cautions.append("fewer than five board-power samples were captured; energy is not eligible")
    throughput_eligible = not blockers
    energy_eligible = (throughput_eligible and power.get("available", False)
                       and power.get("samples", 0) >= 5)
    return {
        **preflight,
        "accepted": not blockers,
        "stage": "postflight",
        "blockers": blockers,
        "cautions": cautions,
        "observed_relative_spread": spreads,
        "eligible_metrics": {
            "throughput": throughput_eligible,
            "energy": energy_eligible,
        },
    }


def baseline_measurements(summary: dict, power: dict) -> list[dict]:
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
            "size": (summary.get("bandwidth_bytes") or 0) // 4,
            "rate": summary["memory_bandwidth_gbs"], "unit": "GB/s read",
        })
    if power.get("available"):
        rows.append({
            "name": "board_power", "dtype": "float16",
            "size": power.get("gemm_size"),
            "rate": power["median_watts"], "unit": "W",
            "scope": "board", "matched_workload": power.get("workload"),
        })
    return rows


def bundle_report(bundle: dict) -> str:
    host = bundle.get("host") or {}
    units = bundle.get("device_units") or {}
    cpu = host.get("cpu") or {}
    lines = [
        "=" * 66,
        f"  {units.get('name') or bundle.get('device') or 'This PC'}"
        f"  |  {units.get('streaming_multiprocessors') or '?'} SMs"
        f"  |  {units.get('total_memory_gb') or '?'} GB",
        f"  {cpu.get('name', '?')[:62]}",
        "=" * 66,
        f"  Runs accepted   {bundle['accepted_runs']} of {bundle['required_runs']}",
    ]
    accepted = [run for run in bundle["runs"] if run.get("status") == "accepted"]

    def median_of(key):
        values = [run["summary"][key] for run in accepted if key in run.get("summary", {})]
        return statistics.median(values) if values else None

    for label, key, unit in (("GEMM fp16", "gemm_fp16_gflops", "GFLOP/s"),
                             ("GEMM fp32", "gemm_fp32_gflops", "GFLOP/s"),
                             ("Bandwidth", "memory_bandwidth_gbs", "GB/s"),
                             ("Board power", None, None)):
        if key is None:
            watts = [run["power"]["median_watts"] for run in accepted
                     if (run.get("power") or {}).get("available")]
            if watts:
                lines.append(f"  {label:<15} {statistics.median(watts):>10,.1f} W at full load")
            continue
        value = median_of(key)
        if value is not None:
            lines.append(f"  {label:<15} {value:>10,.1f} {unit}")
    cpu_rates = [run["cpu"]["rate"] for run in accepted if run.get("cpu")]
    if cpu_rates:
        lines.append(f"  CPU fp32        {statistics.median(cpu_rates):>10,.1f} GFLOP/s")
    decode = [r["decode_tps"] for run in accepted
              for r in (run.get("model") or {}).get("runs", []) if r.get("decode_tps")]
    prefill = [r["prefill_tps"] for run in accepted
               for r in (run.get("model") or {}).get("runs", [])]
    if decode:
        lines.append(f"  Prefill (best)  {max(prefill):>10,.1f} tokens/s")
        lines.append(f"  Decode (median) {statistics.median(decode):>10,.1f} tokens/s")
    for run in accepted[:1]:
        model = run.get("model") or {}
        if model and not model.get("available"):
            lines.append(f"  Model test      skipped: {model.get('reason', '')[:46]}")
    sustained = bundle.get("sustained") or {}
    if sustained.get("peak_gflops"):
        lines.append(
            f"  Once hot        {sustained['steady_gflops']:>10,.1f} GFLOP/s "
            f"({sustained['retention_percent']}% of peak)")
    power = bundle.get("power") or {}
    if power.get("sustained_gflops_per_watt"):
        lines.append(
            f"  Once hot        {power['steady_board_watts']:>10,.1f} W, "
            f"{power['sustained_gflops_per_watt']} GFLOP/s per watt")
    for run in bundle["runs"]:
        if run.get("status") != "accepted":
            for reason in (run.get("validation") or {}).get("blockers", []):
                lines.append(f"  Not accepted:   {reason}")
    lines.append("=" * 66)
    return "\n".join(lines)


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
        description="Measure an NVIDIA GPU with validity and power checks.")
    parser.add_argument(
        "--check-only", action="store_true",
        help="check whether the machine is ready without downloading PyTorch")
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
    # Used by the full run to start each separate run in its own process.
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def keep_awake() -> None:
    """Stop Windows sleeping during the long test. Lasts until this process
    ends."""
    if not WINDOWS:
        return
    try:
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | es_system_required)
    except (AttributeError, OSError):
        pass


def _rejected_payload(host: dict, conditions: dict, preflight: dict) -> dict:
    payload = {
        "schema": SCHEMA, "collector_version": COLLECTOR_VERSION,
        "measurement_id": str(uuid.uuid4()),
        "status": "rejected", "platform": "nvidia-cuda",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "host": host, "conditions": conditions, "validation": preflight,
        "summary": {}, "power": {"available": False}, "runs": [],
    }
    payload["validation"]["eligible_metrics"] = {"throughput": False, "energy": False}
    return payload


def single_run(torch, host: dict, units: dict, conditions: dict, preflight: dict,
               *, with_model: bool, verbose: bool) -> dict:
    phases = []
    started = time.time()
    repeats = []
    for index in range(REPEATS):
        if verbose:
            print(f"  speed test {index + 1} of {REPEATS}...", flush=True)
        repeats.append(run_once(torch))
    phases.append({"name": "speed", "start": started, "end": time.time()})
    if verbose:
        print("  power at full load...", flush=True)
    started = time.time()
    power = measure_matched_power(torch)
    phases.append({"name": "matched_power", "start": started, "end": time.time()})
    cpu = measure_cpu(torch)

    summary = headline(repeats, power)
    validation = validate_summary(summary, preflight, power)
    measurements = baseline_measurements(summary, power)
    model = None
    if with_model:
        if verbose:
            print("  model test...", flush=True)
        started = time.time()
        model = measure_model(torch, units.get("total_memory_gb"))
        phases.append({"name": "model", "start": started, "end": time.time()})
        measurements += model_measurements(model)
    driver = host["cards"][0].get("driver", "unknown") if host.get("cards") else "unknown"
    return {
        "schema": SCHEMA,
        "collector_version": COLLECTOR_VERSION,
        "measurement_id": str(uuid.uuid4()),
        "status": "accepted" if validation["accepted"] else "rejected",
        "platform": "nvidia-cuda",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "device": units["name"],
        "stack": (f"torch-{torch.__version__}_cuda-{torch.version.cuda or 'none'}_"
                  f"driver-{driver}"),
        "observed_at": conditions["captured_at"],
        "context": conditions,
        "measurements": measurements,
        "host": host,
        "device_units": units,
        "conditions": conditions,
        "validation": validation,
        "summary": summary,
        "power": power,
        "cpu": cpu,
        "model": model,
        "phases": phases,
        "runs": repeats,
        "methodology": {
            "gemm_sizes": list(GEMM_SIZES), "dtypes": list(DTYPES),
            "bandwidth_bytes": summary.get("bandwidth_bytes"),
            "gemv_size": GEMV_SIZE,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "min_sample_seconds": MIN_SAMPLE_SECONDS,
            "repeats": REPEATS,
            "power_load_seconds": POWER_LOAD_SECONDS,
            "power_pairing": "work and nvidia-smi board power captured during "
                             "the same sustained fp16 dense GEMM interval",
            "model_id": MODEL_ID if with_model else None,
            "prompt_tokens": list(PROMPT_TOKENS),
            "generation_tokens": GENERATION_TOKENS,
            "sibling": "measure_this_mac.py - same method, never comparable "
                       "numbers: an SM is not an Apple GPU core.",
        },
    }


def _full_run(args, host: dict, label: str) -> int:
    """Three separate runs, then the long test, saved as one file. Board
    power is logged once a second for the whole time.

    This process does not touch the GPU until the three runs are done, so it
    never shows up as another program using the card in their checks."""
    keep_awake()
    workspace = Path(tempfile.mkdtemp(prefix="measure-runs-"))
    runs = []
    with PowerSampler(interval=LOG_SAMPLE_INTERVAL) as log:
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
        import torch
        units = next((run["device_units"] for run in runs if run.get("device_units")),
                     None) or device_units(torch)
        if args.sustained_minutes > 0:
            print(f"\nLong test: {args.sustained_minutes:g} minutes at full load", flush=True)
            started = time.time()
            sustained = measure_sustained(torch, args.sustained_minutes)
            phases.append({"name": "sustained", "start": started, "end": time.time()})

    power = {"available": bool(log.readings), "method": "nvidia-smi",
             "scope": "board: the card only; excludes CPU, RAM, fans and "
                      "power-supply losses",
             "interval_seconds": LOG_SAMPLE_INTERVAL,
             "samples": len(log.readings),
             "phases": power_by_phase(log.readings, phases),
             "readings": [{k: (round(v, 2) if isinstance(v, float) else v)
                           for k, v in reading.items()} for reading in log.readings]}
    sustained_phase = next((p for p in phases if p["name"] == "sustained"), None)
    if sustained_phase:
        power.update(sustained_power(log.readings, sustained_phase, sustained))

    accepted = [run for run in runs if run.get("status") == "accepted"]
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "collector_version": COLLECTOR_VERSION,
        "platform": "nvidia-cuda",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "device": units["name"],
        "host": host,
        "device_units": units,
        "accepted_runs": len(accepted),
        "required_runs": FULL_RUNS,
        "runs": runs,
        "sustained": sustained,
        "phases": phases,
        "power": power,
    }
    destination = _save(bundle, args.output, label)
    if args.result_path_file:
        Path(args.result_path_file).write_text(str(destination), encoding="utf-8")
    print("\n" + bundle_report(bundle))
    print(f"\nResult saved to: {destination}")
    return 0 if len(accepted) == FULL_RUNS else 2


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if DEVICE == "cuda" and not shutil.which("nvidia-smi"):
        print("REJECTED: nvidia-smi was not found. This collector needs an "
              "NVIDIA GPU and its normal display driver.")
        return 2

    host = describe_host()
    if DEVICE == "cuda" and not host["cards"]:
        print("REJECTED: nvidia-smi ran but reported no NVIDIA cards.")
        return 2
    conditions = host_conditions()
    preflight = validate_conditions(conditions, inside_full_run=args.single)
    card = host["cards"][0]["name"] if host["cards"] else "test-device"
    label = re.sub(r"[^a-z0-9]+", "-", card.lower()).strip("-")
    if not preflight["accepted"]:
        destination = _save(_rejected_payload(host, conditions, preflight),
                            args.output, label)
        print("REJECTED - the machine is not quiet enough for valid data:")
        for reason in preflight["blockers"]:
            print(f"  - {reason}")
        print(f"\nDiagnostic result saved to: {destination}")
        return 2
    if args.check_only:
        print(f"READY - found {card}, and the PC passed the preflight checks.")
        for caution in preflight["cautions"]:
            print(f"  Note: {caution}")
        return 0

    bootstrap_and_reexec()
    try:
        import torch
    except ImportError:
        print("PyTorch is not available, so no measurement can be made.")
        return 1
    if not args.single and not args.quick:
        print(f"Measuring {card}.")
        return _full_run(args, host, label)
    if DEVICE == "cuda" and not torch.cuda.is_available():
        print("PyTorch cannot see a CUDA device. The NVIDIA driver may be too "
              "old for the downloaded runtime; update it and run again.")
        return 1

    units = device_units(torch)

    if not args.single:
        print(f"Measuring {units['name']} - {REPEATS} repeats, a few minutes.\n")
    payload = single_run(torch, host, units, conditions, preflight,
                         with_model=not (args.no_model or args.quick),
                         verbose=True)
    destination = _save(payload, args.output, label)
    if args.result_path_file:
        Path(args.result_path_file).write_text(str(destination), encoding="utf-8")
    if not args.single:
        bundle = {"runs": [payload], "accepted_runs": int(payload["status"] == "accepted"),
                  "required_runs": 1, "host": host, "device_units": units}
        print("\n" + bundle_report(bundle))
        print(f"\nFull result saved to: {destination}")
    if payload["status"] == "accepted":
        return 0
    if not args.single:
        print("Do not import this file. Close applications, cool the GPU, and run again.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
