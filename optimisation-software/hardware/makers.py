"""What differs between chip makers, with one place for each.

How long a job takes is worked out the same way for every chip: the work, divided
by how fast the chip is. This holds the rest, which has to be measured or written
for each maker: the figures that put an estimate right, the program that trains on
the chip, the scan and the reading of its power.

Only Apple's is filled in. An empty place means the estimate uses the maker's
published figures as they are, and that training and scanning are not offered.
Apple's figures are never used for another maker, because the chips are built
differently. `docs/adding-a-chip-maker.md` says how to fill in a place.
"""
from __future__ import annotations

import importlib
import importlib.util
import platform
import shutil
from dataclasses import dataclass, field

from hardware import catalogue


@dataclass(frozen=True)
class Training:
    """How real training differs from the published figures, measured by
    training models of several sizes on one of the maker's chips."""

    #: Each layer takes as long as this many more parameters would, however
    #: small the layer is. Without it, small models with many layers look too
    #: fast and larger ones too slow.
    layer_params: float
    #: For a chip that has not been scanned: its speed against the catalogue's,
    #: once layers are counted, and its power against the chip's flat out.
    speed: float
    power: float
    #: How much more power the chip draws for each 1,000 values wider a model is.
    #: Wider models keep more of the chip busy.
    width_power: float
    #: How fast power falls as batches get bigger: the tokens in a batch to this
    #: power, upside down. Small batches keep the CPU busier.
    batch_power: float
    #: Seconds to start up, and to load each GB of a model.
    load_start: float
    load_per_gb: float
    #: Every batch takes as long as this many more tokens would, so small
    #: batches are slower.
    batch_tokens: float
    #: How much longer a token takes for each token in its row.
    length_work: float
    #: Memory for one batch, in GB, from the thousands of tokens in it: the first
    #: times their square root, and the second, for each 1,000 words the model
    #: knows, times the tokens to the power 0.8.
    batch_memory: float
    vocabulary_memory: float
    #: How long each model tested took against the rest of the rule. A model that
    #: is not here is taken as 1.
    model_time: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Maker:
    name: str
    training: Training | None = None
    #: Where the code is, as "module:name". None until it is written.
    trainer: str | None = None
    scan: str | None = None
    meter: str | None = None
    #: What the meter reads, in the app's words.
    meter_reads: str | None = None
    #: The Python packages the trainer and the scan need, and how to get them.
    packages: tuple[str, ...] = ()
    install: str = ""


MAKERS = {maker.name: maker for maker in (
    Maker(
        "Apple",
        # From 54 runs of five models of 0.36 to 1.7 billion parameters on one M5
        # on 29 and 30 Dec 2026, so it is a starting point for other Apple chips.
        # Power was 11.7 W at 900 to 1,000 wide and 15 W at 2,048.
        training=Training(layer_params=0.012e9, speed=1.77, power=0.45,
                          width_power=0.19, batch_power=0.085,
                          load_start=1.5, load_per_gb=0.7,
                          batch_tokens=64, length_work=0.0002,
                          batch_memory=0.47, vocabulary_memory=0.005,
                          model_time={
                              "qwen25-0.5b": 1.11, "qwen3-0.6b": 1.03,
                              "smollm2-360m": 1.05, "smollm2-1.7b": 0.98,
                              "tinyllama-1.1b": 0.95}),
        trainer="training.mlx_trainer:Trainer", scan="hardware.quick_scan:scan",
        meter="hardware.mac_power:EnergyMeter",
        meter_reads="GPU of the whole Mac and CPU of the training program",
        packages=("mlx", "mlx_lm"), install='pip install -e ".[apple]"'),
    # Measure first: scripts/measure_power_limits.py, then five or more models.
    Maker("NVIDIA"),
    Maker("AMD"),
    Maker("Intel"),  # Arc, Gaudi and Data Center GPU Max
    Maker("Google"),
    Maker("AWS"),
)}


def of(chip: catalogue.Device) -> Maker:
    """The chip's maker. One that is not listed has nothing filled in."""
    return MAKERS.get(chip.vendor) or Maker(chip.vendor)


def here() -> Maker | None:
    """The maker of this computer's accelerator, or None if it is not known."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return MAKERS["Apple"]
    if shutil.which("nvidia-smi"):
        return MAKERS["NVIDIA"]
    return None


def not_installed(maker: Maker) -> str | None:
    """What to do about packages the maker's trainer and scan need, or None."""
    if all(importlib.util.find_spec(name) for name in maker.packages):
        return None
    return f"The training library is not installed. Run: {maker.install}"


def load(place: str):
    """What a "module:name" place points to."""
    module, _, name = place.partition(":")
    return getattr(importlib.import_module(module), name)


def open_meter():
    """A reader of this computer's energy use, or None if there is not one."""
    maker = here()
    if maker is None or not maker.meter:
        return None
    try:
        return load(maker.meter)()
    except OSError:
        return None
