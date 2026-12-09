"""Machine constants: achievable compute throughput and memory bandwidth.

These are the two numbers a roofline model needs, and they need no model
download. They are kept separate from workload measurement: a GEMM rate
belongs to the hardware and framework, tokens per second to a model running
on them.

Results are comparable across architectures because the work is the same
(arithmetic, shapes, precision), reported in operations per second.

MLX is lazy, so the timing loop forces evaluation. The first call pays
compilation and allocation costs, so warm-up iterations are discarded.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from hardware import preflight

#: Square matrix sizes. 4096 fp32 needs three 64 MiB buffers, which is the
#: practical ceiling on an 8 GB part that must not be pushed into swap.
DEFAULT_GEMM_SIZES = (512, 1024, 2048)
DEFAULT_DTYPES = ("float32", "float16")
#: Elements in the bandwidth probe: 32 Mi float32 = 128 MiB per buffer.
DEFAULT_BANDWIDTH_ELEMENTS = 32 << 20
WARMUP_ITERATIONS = 3
MEASURED_ITERATIONS = 10
#: Each timed sample lasts at least this long; see the timing function.
MIN_SAMPLE_SECONDS = 0.05
MAX_BATCH = 1000
#: Seconds of full load before each repeat, so the GPU clock is already up.
GPU_WARMUP_SECONDS = 2.0


class MLXUnavailable(RuntimeError):
    """MLX is not installed, so no Apple-silicon measurement can be made."""


@dataclass(frozen=True)
class Measurement:
    name: str
    dtype: str
    size: int
    iterations: int
    seconds_median: float
    seconds_relative_mad: float
    rate: float
    rate_unit: str
    notes: tuple[str, ...] = ()


@dataclass
class MicrobenchReport:
    device: str
    observed_at: str
    stack: str
    measurements: list[Measurement] = field(default_factory=list)
    context: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["measurements"] = [asdict(m) for m in self.measurements]
        return payload

    def peak(self, name: str) -> Measurement | None:
        candidates = [m for m in self.measurements if m.name == name]
        return max(candidates, key=lambda m: m.rate) if candidates else None


def _import_mlx():
    try:
        import mlx.core as mx
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MLXUnavailable(
            "MLX is not installed; install requirements-apple.txt to measure "
            "Apple silicon") from exc
    return mx


def _relative_mad(values: list[float], centre: float) -> float:
    if centre <= 0 or len(values) < 2:
        return 0.0
    return 1.4826 * statistics.median(abs(v - centre) for v in values) / centre


def _time_iterations(operation, evaluate, iterations: int, warmup: int, *,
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


def gemm(size: int, dtype_name: str, *, iterations: int = MEASURED_ITERATIONS,
         warmup: int = WARMUP_ITERATIONS) -> Measurement:
    """Dense square matrix multiply. Rate is GFLOP/s at 2*N^3 flops."""
    mx = _import_mlx()
    dtype = getattr(mx, dtype_name)
    left = mx.random.normal((size, size)).astype(dtype)
    right = mx.random.normal((size, size)).astype(dtype)
    mx.eval(left, right)

    samples = _time_iterations(lambda: left @ right, mx.eval, iterations, warmup)
    median = statistics.median(samples)
    flops = 2.0 * size ** 3
    return Measurement(
        name="gemm",
        dtype=dtype_name,
        size=size,
        iterations=iterations,
        seconds_median=median,
        seconds_relative_mad=_relative_mad(samples, median),
        rate=flops / median / 1e9,
        rate_unit="GFLOP/s",
        notes=(f"{warmup} warm-up iterations discarded",),
    )


def gemv(size: int, dtype_name: str, *, iterations: int = MEASURED_ITERATIONS,
         warmup: int = WARMUP_ITERATIONS) -> Measurement:
    """Matrix-vector product, the shape of token decoding.

    Decode at batch size one reads each whole weight matrix to do 2N^2 flops,
    so it is limited by bandwidth. On this hardware it runs about sixty times
    slower than square GEMM, so the rate is reported as effective bandwidth
    with the arithmetic rate alongside.
    """
    mx = _import_mlx()
    dtype = getattr(mx, dtype_name)
    vector = mx.random.normal((1, size)).astype(dtype)
    matrix = mx.random.normal((size, size)).astype(dtype)
    mx.eval(vector, matrix)

    samples = _time_iterations(lambda: vector @ matrix, mx.eval, iterations, warmup)
    median = statistics.median(samples)
    bytes_read = size * size * matrix.dtype.size
    return Measurement(
        name="gemv",
        dtype=dtype_name,
        size=size,
        iterations=iterations,
        seconds_median=median,
        seconds_relative_mad=_relative_mad(samples, median),
        rate=bytes_read / median / 1e9,
        rate_unit="GB/s effective",
        notes=(f"{2.0 * size ** 2 / median / 1e9:.0f} GFLOP/s arithmetic; "
               "bandwidth-bound, and the predictor for decode",),
    )


def quantized_gemv(size: int, bits: int = 4, group_size: int = 64, *,
                   iterations: int = MEASURED_ITERATIONS,
                   warmup: int = WARMUP_ITERATIONS) -> Measurement:
    """GEMV against 4-bit weights, the precision served models use."""
    mx = _import_mlx()
    vector = mx.random.normal((1, size)).astype(mx.float16)
    matrix = mx.random.normal((size, size)).astype(mx.float16)
    weights, scales, biases = mx.quantize(matrix, group_size=group_size, bits=bits)
    mx.eval(vector, weights, scales, biases)

    def operation():
        return mx.quantized_matmul(vector, weights, scales, biases,
                                   transpose=False, group_size=group_size,
                                   bits=bits)

    samples = _time_iterations(operation, mx.eval, iterations, warmup)
    median = statistics.median(samples)
    bytes_read = size * size * bits / 8
    return Measurement(
        name="quantized_gemv",
        dtype=f"int{bits}",
        size=size,
        iterations=iterations,
        seconds_median=median,
        seconds_relative_mad=_relative_mad(samples, median),
        rate=bytes_read / median / 1e9,
        rate_unit="GB/s effective",
        notes=(f"{bits}-bit weights, group size {group_size}. Effective GB/s "
               "reads lower than fp16 because dequantisation costs compute, "
               "yet the operation is faster in wall clock since it moves a "
               "quarter of the bytes - compare elapsed time, never GB/s, "
               "across precisions",),
    )


def memory_bandwidth(elements: int = DEFAULT_BANDWIDTH_ELEMENTS,
                     dtype_name: str = "float32", *,
                     iterations: int = MEASURED_ITERATIONS,
                     warmup: int = WARMUP_ITERATIONS) -> Measurement:
    """Streaming read bandwidth from a full-array reduction.

    A sum reads each element once, so bytes moved is elements x itemsize.
    This is lower than a read+write copy figure and is reported as sustained
    streaming read.
    """
    mx = _import_mlx()
    dtype = getattr(mx, dtype_name)
    data = mx.random.normal((elements,)).astype(dtype)
    mx.eval(data)
    itemsize = data.dtype.size
    samples = _time_iterations(lambda: mx.sum(data), mx.eval, iterations, warmup)
    median = statistics.median(samples)
    return Measurement(
        name="memory_bandwidth",
        dtype=dtype_name,
        size=elements,
        iterations=iterations,
        seconds_median=median,
        seconds_relative_mad=_relative_mad(samples, median),
        rate=elements * itemsize / median / 1e9,
        rate_unit="GB/s read",
        notes=("Streaming read only; a read+write copy would report higher",),
    )


def run(*, sizes=DEFAULT_GEMM_SIZES, dtypes=DEFAULT_DTYPES,
        bandwidth_elements: int = DEFAULT_BANDWIDTH_ELEMENTS,
        iterations: int = MEASURED_ITERATIONS,
        skip_preflight: bool = False,
        min_free_memory_gb: float = 2.0) -> MicrobenchReport:
    """Full sweep. Microbenchmarks need far less memory than a model, so the
    preflight floor is lower here than for workload measurement."""
    from hardware.apple_benchmark import stack_fingerprint

    warnings: list[str] = []
    context: dict = {}
    if not skip_preflight:
        gate = preflight.check(min_free_memory_gb=min_free_memory_gb)
        context = gate.context
        warnings.extend(gate.cautions)
        gate.raise_if_invalid()

    report = MicrobenchReport(
        device=context.get("device") or platform.machine(),
        observed_at=datetime.now(timezone.utc).isoformat(),
        stack=stack_fingerprint(),
        context=context,
        warnings=warnings,
    )
    try:
        mx = _import_mlx()
        warm = mx.random.normal((2048, 2048)).astype(mx.float16)
        mx.eval(warm)
        deadline = time.perf_counter() + GPU_WARMUP_SECONDS
        while time.perf_counter() < deadline:
            mx.eval(warm @ warm)
    except MLXUnavailable:
        pass
    for dtype_name in dtypes:
        for size in sizes:
            try:
                report.measurements.append(
                    gemm(size, dtype_name, iterations=iterations))
            except (MLXUnavailable, ValueError, RuntimeError) as exc:
                report.warnings.append(f"gemm {dtype_name} {size}: {exc}")

    # Decode-shaped work. Larger matrices than the GEMM sweep, because a
    # matrix-vector product allocates one matrix rather than three.
    for dtype_name in ("float16", "bfloat16"):
        for size in (2048, 4096):
            try:
                report.measurements.append(
                    gemv(size, dtype_name, iterations=iterations))
            except (MLXUnavailable, ValueError, RuntimeError) as exc:
                report.warnings.append(f"gemv {dtype_name} {size}: {exc}")
    for size in (2048, 4096):
        try:
            report.measurements.append(
                quantized_gemv(size, iterations=iterations))
        except (MLXUnavailable, ValueError, RuntimeError, TypeError) as exc:
            report.warnings.append(f"quantized gemv {size}: {exc}")
    try:
        report.measurements.append(
            memory_bandwidth(bandwidth_elements, iterations=iterations))
    except (MLXUnavailable, ValueError, RuntimeError) as exc:
        report.warnings.append(f"memory bandwidth: {exc}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure achievable arithmetic throughput and memory bandwidth.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--iterations", type=int, default=MEASURED_ITERATIONS)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_GEMM_SIZES))
    parser.add_argument("--skip-preflight", action="store_true",
                        help="record the run as unvalidated; use only for diagnosis")
    parser.add_argument("--store", action="store_true",
                        help="append this run to the local baseline history")
    args = parser.parse_args()

    report = run(sizes=tuple(args.sizes), iterations=args.iterations,
                 skip_preflight=args.skip_preflight)
    for measurement in report.measurements:
        print(f"{measurement.name:>17} {measurement.dtype:>9} "
              f"{measurement.size:>9} : {measurement.rate:9.1f} "
              f"{measurement.rate_unit:<16} "
              f"{measurement.seconds_median * 1e6:9.0f} us "
              f"(+/-{measurement.seconds_relative_mad * 100:.1f}%)")
    for warning in report.warnings:
        print(f"  warning: {warning}")

    if args.store:
        from hardware import baseline_store
        run_id = baseline_store.record_run(report.as_dict())
        state = baseline_store.baseline(report.device)
        print(f"\nStored run {run_id}"
              + ("" if args.skip_preflight else " (preflight validated)"))
        if state["established"]:
            for label, values in state["metrics"].items():
                print(f"  baseline {label}: {values['median']} "
                      f"(spread {values['spread_percent']}% over {values['samples']} runs)")
        else:
            print(f"  no baseline yet: {state['reason']}")
    if args.output:
        args.output.write_text(json.dumps(report.as_dict(), indent=2) + "\n",
                               encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
