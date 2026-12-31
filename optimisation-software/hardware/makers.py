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
from dataclasses import dataclass, field, replace

from hardware import catalogue


@dataclass(frozen=True)
class Work:
    """The time and power of going through a batch."""

    #: The time against the rule for LoRA, the parameters each layer counts as, and
    #: how much longer a token takes for each token in its row.
    time: float
    layer_params: float
    length_work: float
    #: Every batch ends with work on all the weights, such as updating them, which
    #: takes as long as this many tokens. Small batches spend most of their time on it.
    batch_tokens: float
    #: Power against the scan's, for each of those two parts.
    power: float
    batch_power: float


@dataclass(frozen=True)
class Examples:
    """Models that read images or sound, measured with random data. An example is
    read as a fixed number of pieces, which stand where tokens do for text."""

    training: Work
    running: Work
    #: Memory to train and to run: copies of the weights, how many times over a
    #: layer's values are held for each piece, and GB that are always needed.
    training_memory: tuple[float, float, float]
    running_memory: tuple[float, float, float]


@dataclass(frozen=True)
class Training:
    """How real training differs from the published figures, measured by
    training models of several sizes on one of the maker's chips."""

    #: Each layer takes as long as this many more parameters would, for each
    #: value of the model's width. Without it, small models with many layers look
    #: too fast and larger ones too slow.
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
    #: times that to the power 0.4, and the second, for each 1,000 words the model
    #: knows, times it to the power 0.9.
    batch_memory: float
    vocabulary_memory: float
    #: Full fine-tuning, in copies of the model's weights: the most it holds while
    #: it updates them, and what it holds while it works through a batch.
    update_copies: float
    step_copies: float
    #: Full training, which changes every weight.
    full: Work
    #: Testing a token against training one from scratch, and its power against
    #: training with LoRA.
    test_part: float
    test_power: float
    #: The same after full training, against testing with LoRA's extra weights.
    full_test_part: float
    full_test_power: float
    #: How long each model tested took against the rest of the rule. A model that
    #: is not here is taken as 1.
    model_time: dict[str, float] = field(default_factory=dict)
    #: The chips built like the one these were measured on, by the start of their
    #: key in the catalogue. Empty if every chip counts as alike.
    alike: tuple[str, ...] = ()
    #: For the maker's other chips: how much faster training is than their
    #: catalogue speed suggests, and how much of `length_work` they need.
    other_speed: float = 1.0
    other_length: float = 1.0


@dataclass(frozen=True)
class Inference:
    """How long a trained model takes to read and to write text, measured with
    models of several sizes on one of the maker's chips. The powers are shares of
    what the chip draws flat out, while it does that part of the work."""

    #: The arithmetic: its speed against the catalogue's speed in training.
    speed: float
    #: Writing reads all the model's weights for every step, and the text so far
    #: of every answer. These are the shares of the published memory speed reached.
    weights_speed: float
    history_speed: float
    #: Seconds each layer adds, to a step of writing and to a batch being read.
    layer_step: float
    layer_batch: float
    #: Reading a token takes as long as this many more parameters would, for each
    #: word the model knows.
    word_params: float
    #: Power while writing: moving weights, starting layers, arithmetic, history.
    writing_power: tuple[float, float, float, float]
    #: Power while reading: arithmetic, starting layers, scoring every word.
    reading_power: tuple[float, float, float]
    #: Memory over the weights, in GB: a fixed part, times the size of the text so
    #: far, and bytes for each word the model knows and each token read.
    spare_memory: float
    history_memory: float
    word_memory: float
    #: Models kept in 8 or 4 bits also store this many bytes for each parameter.
    small_format: float
    #: Answering a dataset, against the figures above: writing, reading a prompt, and
    #: copying the text of every answer under way once for each one that ends, all as
    #: multiples of the time alone. Then seconds for each example and layer, and the
    #: tokens' worth of time a place stays empty before the next answer starts in it.
    answers_writing: float = 1.0
    answers_reading: float = 1.0
    answers_copying: float = 0.0
    answers_layer: float = 0.0
    answers_starting: float = 0.0
    #: GB over the weights: a fixed part, and times the size of the longest text.
    answers_memory: float = 0.5
    answers_history: float = 1.0
    #: Power while writing and reading, against the figures above, and while copying,
    #: as a share of the most the chip draws.
    answers_power: tuple[float, float, float] = (1.0, 1.0, 0.5)
    #: Power on top of that, as a share of the most the chip draws, for how many answers
    #: are written at once: for a model at full size, then for one in 4 or 8 bits.
    #: Sizes in between are read off a line, and larger ones count as the last.
    answers_together: tuple[tuple[tuple[int, float], ...], ...] = (
        ((1, 0.0),), ((1, 0.0),))
    #: Tokens scored together when a model is tested, which limits the memory.
    scored_at_once: int | None = None


@dataclass(frozen=True)
class Maker:
    name: str
    training: Training | None = None
    inference: Inference | None = None
    examples: Examples | None = None
    #: Where the code is, as "module:name". None until it is written.
    trainer: str | None = None
    #: Runs a trained model over a dataset, or tests it on one.
    runner: str | None = None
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
        # From 225 short tests of eight models of 0.135 to 1.7 billion parameters on
        # one M5 on 31 Dec 2026, so it is a starting point for other Apple chips.
        # With each model left out in turn, the time was 10% out on average and 25%
        # at worst.
        training=Training(layer_params=16000, speed=2.80, power=0.585,
                          width_power=0.2, batch_power=-0.02,
                          load_start=1.5, load_per_gb=0.7,
                          batch_tokens=87, length_work=0.0004,
                          batch_memory=0.507, vocabulary_memory=0.0048,
                          # From 81 short tests of three models of 0.135 to 0.5
                          # billion parameters on 31 Dec 2026. With each left out
                          # in turn, time was 4% out.
                          update_copies=4.85, step_copies=3.5,
                          full=Work(time=0.928, layer_params=2500,
                                    length_work=0.0005, batch_tokens=355,
                                    power=1.45, batch_power=0.37),
                          # From the testing in 90 of the runs.
                          test_part=0.2, test_power=1.19,
                          # From the testing in four real runs on 31 Dec 2026.
                          full_test_part=0.65, full_test_power=1.3,
                          model_time={
                              "qwen25-0.5b": 1.18, "qwen25-1.5b": 1.02,
                              "qwen3-0.6b": 1.09, "qwen3-1.7b": 0.91,
                              "smollm2-135m": 0.96, "smollm2-360m": 1.03,
                              "smollm2-1.7b": 0.98, "tinyllama-1.1b": 0.86},
                          # The M5 and M6 have AI hardware in their GPU cores. It speeds up
                          # the main arithmetic and not the rest of training, so
                          # older chips are less far behind in training than in
                          # reading, most of all with long text. From the same four
                          # tests on the M5 and an M2 iPad Air on 30 Dec 2026
                          # (benchmarks/ipad/results): 4.0 times as fast for the
                          # main work and 2.3 times for the part that grows with
                          # the length. No M1, M3 or M4 has been tested.
                          alike=("m5", "m6"), other_speed=1.09, other_length=0.57),
        # From 405 short tests of eight models in three formats on one M5 on 31 Dec
        # 2026, with 1 to 64 answers at once and up to 2,048 tokens. With each
        # model left out in turn, writing was 6% out on average and reading 12%.
        # Power was 24% out for writing and 15% for reading. On a public table
        # of a 7B model on 33 Apple chips, writing was 12% out: Ultra chips are
        # up to a third slower than this says, and the rest mostly a little faster.
        inference=Inference(speed=3.3, weights_speed=0.845, history_speed=0.67,
                            layer_step=5.1e-5, layer_batch=1.64e-4,
                            word_params=1100,
                            writing_power=(0.047, 0.87, 1.41, 0.35),
                            reading_power=(0.88, 0.41, 0.69),
                            spare_memory=0.12, history_memory=1.6,
                            word_memory=14, small_format=0.0625,
                            # From 48 short jobs of eight models on 31 Dec 2026. The
                            # time was 6% out on average, and 9% with each model left
                            # out in turn. Memory was 12% out. Power is from 104 jobs,
                            # 12% out with each model left out. On 19 longer jobs that
                            # were not used to set it, power was 15% out.
                            answers_writing=0.96, answers_reading=1.0,
                            answers_copying=2.1, answers_layer=0.00027,
                            answers_starting=10.0,
                            answers_memory=0.57, answers_history=1.44,
                            answers_power=(0.56, 0.63, 0.18),
                            answers_together=(
                                ((1, 0.04), (2, 0.10), (4, 0.15), (8, 0.29),
                                 (16, 0.36), (24, 0.22)),
                                ((1, 0.18), (2, 0.33))),
                            scored_at_once=1024),
        # From 59 sizes of transformer from 0.9 to 87 million parameters on one M5 on
        # 31 Dec 2026, on 64 to 1,500 pieces of made-up data. With each width left out
        # in turn, training was 5% out on average and 15% at worst, and running 7%
        # and 18%. Power was 10% and 3% out, and memory 14% and 3%. Networks built
        # from convolutions took three to five times as long, so they are not here.
        examples=Examples(
            training=Work(time=0.308, layer_params=20000, length_work=0.0007,
                          batch_tokens=997, power=0.895, batch_power=2.16),
            running=Work(time=0.127, layer_params=8000, length_work=0.0003,
                         batch_tokens=494, power=1.54, batch_power=1.90),
            training_memory=(3.67, 42.6, 0.31),
            running_memory=(1.09, 11.5, 0.02)),
        trainer="training.mlx_trainer:Trainer",
        runner="training.mlx_answers:Answerer", scan="hardware.quick_scan:scan",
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


def training_for(chip: catalogue.Device) -> Training | None:
    """The maker's training figures, put right for this chip, or None."""
    found = of(chip).training
    if found is None or not found.alike or chip.key.startswith(found.alike):
        return found
    return replace(found, speed=found.speed * found.other_speed,
                   length_work=found.length_work * found.other_length)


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
