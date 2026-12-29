"""A one-minute scan of this Mac: matrix speed, memory speed, and the speed and
power of a short burst of real training.

    python -m hardware.quick_scan

The training burst uses a model the shape of Qwen2.5 0.5B filled with random
numbers, so nothing has to be downloaded. It matters because a chip draws much
less in real training than in a flat-out test.
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import time

from hardware import known
from hardware.known import Hardware, ScanError
from hardware.mac_power import EnergyMeter
from hardware.providers import LocalDetector

BATCH, LENGTH = 8, 128
WARM_STEPS, TRAIN_SECONDS = 5, 25.0
LEAST_FREE_GB = 4.0
#: Readings that swing more than this mean something else was using the Mac.
MOST_SPREAD = 0.10
#: Watts the GPU can already be drawing before a scan starts.
MOST_IDLE_WATTS = 4.0
KEEP_BYTES = 500_000_000
SHAPE = {"model_type": "qwen2", "hidden_size": 896, "num_hidden_layers": 24,
         "intermediate_size": 4864, "num_attention_heads": 14,
         "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "vocab_size": 151936,
         "rope_theta": 1_000_000.0, "tie_word_embeddings": True}


def this_hardware() -> Hardware | None:
    """The exact hardware of this computer, or None if it is not recognised."""
    found = LocalDetector().detect().devices
    if not found or not found[0].memory_gb:
        return None
    device = found[0]
    return Hardware(device.name, float(round(device.memory_gb)), device.cores,
                    device.power_limit_watts, device.count)


def problem() -> str | None:
    """Why this computer cannot be scanned right now, or None."""
    import importlib.util

    import psutil

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return ("This computer can't be scanned from the app yet. Only Macs with "
                "an Apple chip can.")
    if not importlib.util.find_spec("mlx") or not importlib.util.find_spec("mlx_lm"):
        return ('The training library is not installed. Run: '
                'pip install -e ".[apple]"')
    battery = psutil.sensors_battery()
    if battery is not None and not battery.power_plugged:
        return "Plug the Mac in first. It can run slower on battery."
    free = psutil.virtual_memory().available / 1e9
    if free < LEAST_FREE_GB:
        return (f"A scan needs {LEAST_FREE_GB:g} GB of free memory and this Mac has "
                f"{free:.1f} GB. Close some apps first.")
    return None


def _watts(before: dict, after: dict, seconds: float) -> float:
    return sum(after[part] - before[part] for part in after) / seconds


def _train(mx, meter) -> dict:
    """Tokens a second and watts while fine-tuning."""
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from mlx_lm.models import qwen2
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs.from_dict(SHAPE))
    model.update(tree_map(lambda value: value.astype(mx.bfloat16), model.parameters()))
    model.freeze()
    linear_to_lora_layers(model, len(model.layers),
                          {"rank": 8, "scale": 20.0, "dropout": 0.0})
    grad_checkpoint(model.layers[0])
    model.train()
    optimiser = optim.Adam(learning_rate=1e-4)
    tokens = mx.random.randint(0, SHAPE["vocab_size"], (BATCH, LENGTH))
    mx.eval(model.parameters(), tokens)

    def loss(network):
        return nn.losses.cross_entropy(
            network(tokens[:, :-1]), tokens[:, 1:]).astype(mx.float32).mean()

    gradient = nn.value_and_grad(model, loss)

    def step() -> float:
        began = time.perf_counter()
        value, change = gradient(model)
        optimiser.update(model, change)
        mx.eval(model.trainable_parameters(), optimiser.state, value)
        return time.perf_counter() - began

    for _ in range(WARM_STEPS):
        step()
    times, energy, began = [], meter.read(), time.perf_counter()
    while time.perf_counter() - began < TRAIN_SECONDS:
        times.append(step())
    seconds = time.perf_counter() - began
    middle = statistics.median(times)
    spread = statistics.median(abs(value - middle) for value in times) / middle
    if spread > MOST_SPREAD:
        raise ScanError("Something else was using the Mac, so the scan was not "
                        "steady enough to keep. Close other apps and try again.")
    return {"training_tokens_per_second": BATCH * LENGTH / middle,
            "training_watts": _watts(energy, meter.read(), seconds)}


def scan() -> tuple[dict, str]:
    """The figures for this Mac, and the software they were made with."""
    import mlx.core as mx

    from scripts import measure_this_mac as bench

    mx.set_cache_limit(KEEP_BYTES)
    meter = EnergyMeter()
    before = meter.read()["gpu"]
    time.sleep(2)
    if (meter.read()["gpu"] - before) / 2 > MOST_IDLE_WATTS:
        raise ScanError("Something else is using the GPU. Close it and try again.")
    bench.warm_gpu(mx)
    speed = bench.steady(bench.measure_gemm, mx, max(bench.GEMM_SIZES), "float16")
    memory = bench.steady(bench.measure_bandwidth, mx)
    mx.clear_cache()
    found = {"fp16_gflops": speed["rate"], "bandwidth_gbs": memory["rate"],
             **_train(mx, meter)}
    return found, f"MLX {mx.__version__}, macOS {platform.mac_ver()[0]}"


def main() -> int:
    """Scan, keep the result and print it. Errors go out as JSON too, for the app."""
    try:
        reason, hardware = problem(), this_hardware()
        if reason or hardware is None:
            raise ScanError(reason or "This computer's hardware was not recognised.")
        figures, software = scan()
        print(json.dumps({"scan": known.add(hardware, figures, software)}))
        return 0
    except ScanError as exc:
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
