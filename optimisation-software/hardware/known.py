"""What is known about each kind of hardware, and when to scan it.

A scan belongs to one exact kind of hardware: the chip, its cores, its memory
and its power limit. The rules are:

- New hardware is scanned at once, and once more a day or so later.
- Hardware another computer has scanned gets one check here. If the check
  agrees, this computer never scans again.
- If it does not agree, this computer scans once more. Its scans then count
  towards the shared figure.

Each computer counts once, by the middle of its own scans, so one computer that
is scanned often cannot outvote the rest. Scans are kept on this computer in
the form a shared collection would use. Nothing is sent anywhere.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import threading
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from core import models
from core.estimator import WorkloadSpec
from hardware import catalogue, makers
from hardware.providers import catalogue_key

DATA = Path(__file__).resolve().parents[1] / "data"
SCHEMA = "hardware-scan-v1"
#: How far a scan can be from the known figure and still agree. Power moves
#: more than speed, because it follows temperature.
MARGINS = {"fp16_gflops": 0.05, "bandwidth_gbs": 0.05,
           "training_tokens_per_second": 0.10, "training_watts": 0.15}
UNITS = {"fp16_gflops": "GFLOP/s", "bandwidth_gbs": "GB/s",
         "training_tokens_per_second": "tokens/s", "training_watts": "W"}
#: Between the first two scans, so they do not share one moment's conditions.
SECOND_SCAN_AFTER = 20 * 3600
#: Scans a computer makes to settle a disagreement, at most.
MOST_SCANS = 3
_LOCK = threading.Lock()


class ScanError(ValueError):
    """A scan could not be used. The message is shown to the user."""


@dataclass(frozen=True)
class Hardware:
    """One exact kind of hardware. Two of these are equal only if every part is."""

    chip: str
    memory_gb: float
    cores: int | None = None
    #: The limit set on the card, for hardware that has one.
    power_limit_watts: int | None = None
    count: int = 1

    @property
    def name(self) -> str:
        parts = [self.chip if self.count == 1 else f"{self.count} × {self.chip}"]
        if self.cores:
            parts.append(f"{self.cores} GPU cores")
        parts.append(f"{self.memory_gb:g} GB")
        if self.power_limit_watts:
            parts.append(f"{self.power_limit_watts} W limit")
        return ", ".join(parts)


def parse_hardware(raw) -> Hardware:
    def whole(key, most, least=1):
        value = raw.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
            raise ScanError(f"the scan's {key} could not be read")
        return value

    if not isinstance(raw, dict):
        raise ScanError("the scan does not say what hardware it is for")
    chip, memory = raw.get("chip"), raw.get("memory_gb")
    if not isinstance(chip, str) or not 0 < len(chip.strip()) <= 120:
        raise ScanError("the scan does not name a chip")
    if (isinstance(memory, bool) or not isinstance(memory, (int, float))
            or not math.isfinite(memory) or not 0 < memory <= 100_000):
        raise ScanError("the scan's memory could not be read")
    return Hardware(" ".join(chip.split()), float(memory), whole("cores", 100_000),
                    whole("power_limit_watts", 10_000), whole("count", 100_000) or 1)


def parse(raw) -> dict:
    """One scan, checked, with only the parts that are kept."""
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ScanError("this is not a hardware scan")
    machine, taken = raw.get("machine"), raw.get("taken")
    if not isinstance(machine, str) or not re.fullmatch(r"[0-9a-f]{32}", machine):
        raise ScanError("the scan does not say which computer it came from")
    if isinstance(taken, bool) or not isinstance(taken, (int, float)) or not taken > 0:
        raise ScanError("the scan has no date")
    figures = raw.get("figures")
    if not isinstance(figures, dict):
        raise ScanError("the scan has no figures")
    kept = {}
    for name in MARGINS:
        value = figures.get(name)
        if value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ScanError(f"the scan's {name} could not be read")
        kept[name] = float(value)
    if not kept:
        raise ScanError("the scan has no figures")
    software = raw.get("software")
    return {"schema": SCHEMA, "machine": machine, "taken": float(taken),
            "hardware": asdict(parse_hardware(raw.get("hardware"))),
            "software": str(software)[:200] if software else "", "figures": kept}


# ---- where scans are kept

def _place(variable: str, name: str) -> Path:
    return Path(os.environ.get(variable) or DATA / name)


def _read(path: Path) -> dict:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _own() -> dict:
    """This computer's file: its random name, its scans and whether to scan
    without asking."""
    found = _read(_place("HARDWARE_SCANS", "scans.json"))
    machine = found.get("machine")
    if not isinstance(machine, str) or not re.fullmatch(r"[0-9a-f]{32}", machine):
        machine = uuid.uuid4().hex
    return {"machine": machine, "allowed": found.get("allowed") is True,
            "scans": found.get("scans") if isinstance(found.get("scans"), list) else []}


def _keep(own: dict) -> None:
    path = _place("HARDWARE_SCANS", "scans.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(own, indent=1) + "\n", encoding="utf-8")
    os.replace(draft, path)


def load() -> list[dict]:
    """Every usable scan, from this computer and from the shared file if there
    is one, oldest first."""
    shared = _read(_place("SHARED_HARDWARE_SCANS", "shared-scans.json")).get("scans")
    found = {}
    for raw in [*(shared if isinstance(shared, list) else []), *_own()["scans"]]:
        try:
            scan = parse(raw)
        except ScanError:
            continue  # one bad scan must not hide the rest
        found[scan["machine"], scan["taken"]] = scan
    return sorted(found.values(), key=lambda scan: scan["taken"])


def machine() -> str:
    return _own()["machine"]


def allowed() -> bool:
    return _own()["allowed"]


def allow(value: bool) -> None:
    with _LOCK:
        _keep({**_own(), "allowed": bool(value)})


def add(hardware: Hardware, figures: dict, software: str, taken: float | None = None) -> dict:
    """Keep a scan made on this computer."""
    with _LOCK:
        own = _own()
        scan = parse({"schema": SCHEMA, "machine": own["machine"],
                      "taken": time.time() if taken is None else taken,
                      "hardware": asdict(hardware), "software": software,
                      "figures": figures})
        own["scans"].append(scan)
        _keep(own)
    return scan


# ---- comparing them

def _of(scans: list[dict], hardware: Hardware) -> list[dict]:
    return [scan for scan in scans if scan["hardware"] == asdict(hardware)]


def _middle(rows: list[dict]) -> dict:
    return {name: statistics.median(values) for name in MARGINS
            if (values := [row[name] for row in rows if name in row])}


def figures(scans: list[dict], hardware: Hardware) -> dict:
    """The known figures for this hardware, counting each computer once."""
    computers: dict[str, list[dict]] = {}
    for scan in _of(scans, hardware):
        computers.setdefault(scan["machine"], []).append(scan["figures"])
    return _middle([_middle(rows) for rows in computers.values()])


def differences(found: dict, known: dict) -> dict:
    """How far each figure is from the known one, where it is outside the margin."""
    return {name: found[name] / known[name] - 1 for name, margin in MARGINS.items()
            if name in found and name in known
            and abs(found[name] / known[name] - 1) > margin}


def decide(scans: list[dict], hardware: Hardware, computer: str,
           now: float | None = None) -> dict:
    """Whether this computer should scan now, and why."""
    now = time.time() if now is None else now
    same = sorted(_of(scans, hardware), key=lambda scan: scan["taken"])
    mine = [scan for scan in same if scan["machine"] == computer]
    others = [scan for scan in same if scan["machine"] != computer]

    def answer(state: str, scan: bool, **more) -> dict:
        return {"state": state, "scan": scan, "computers": len(
            {scan["machine"] for scan in same}), "scans": len(same), **more}

    if not mine:
        return answer("check" if others else "new", True)
    if others:
        if not differences(mine[-1]["figures"], figures(others, hardware)):
            return answer("agrees", False)
        return (answer("differs", True) if len(mine) < 2 else answer("updated", False))
    if len(mine) == 1:
        due = mine[0]["taken"] + SECOND_SCAN_AFTER
        return answer("second", True) if now >= due else answer("waiting", False, due=due)
    unsettled = any(differences(mine[-1]["figures"], scan["figures"]) for scan in mine[:-1])
    if unsettled and len(mine) < MOST_SCANS:
        return answer("differs", True)
    return answer("repeated", False)


# ---- using them in estimates

#: The scan's training burst: the model's parameters and layers, and the part of
#: full training that LoRA does (hardware/saved.py, METHODS).
SCAN_PARAMS, SCAN_LAYERS, SCAN_PART = 0.49e9, 24, 4 / 6
#: A real job's speed against the scan's, once padding, batch size and the length
#: of the text are counted (`batch_work`). The scan works every step out afresh and
#: the trainer does not. From 225 short tests of eight models on one M5 on 31 Dec 2026.
REAL_SHARE = 1.709
#: The same for power, once the model's width and the batch are counted.
REAL_POWER = 1.428
#: The scan's batches: this many examples of this many tokens, with no padding.
SCAN_BATCH, SCAN_LENGTH = 8, 128
#: The width of the scan's model.
SCAN_HIDDEN = 896


def layer_work(maker: makers.Training, params: float, layers: int,
               hidden: int) -> float:
    """How much longer a model takes than its parameters alone suggest."""
    return layer_factor(maker.layer_params, params, layers, hidden)


def layer_factor(each: float, params: float, layers: int, hidden: int) -> float:
    return 1 + each * layers * hidden / params


def batch_work(maker: makers.Training, tokens: float, padded: float,
               squared: float, batch: int) -> float:
    """How much longer a token takes in these batches than in the scan's. The
    figures are for one example: its tokens, the tokens in its row once the
    batch is padded, and the square of those."""
    def work(tokens: float, padded: float, squared: float, batch: int) -> float:
        return (padded + maker.batch_tokens / batch
                + maker.length_work * squared) / tokens

    scan = work(SCAN_LENGTH, SCAN_LENGTH, SCAN_LENGTH ** 2, SCAN_BATCH)
    return work(tokens, padded, squared, batch) / scan


def width_power(maker: makers.Training, hidden: int) -> float:
    """The power a model draws against the scan's model."""
    return 1 + maker.width_power * (hidden - SCAN_HIDDEN) / 1000


def batch_power(maker: makers.Training, tokens: float) -> float:
    """The power drawn with this many tokens in a batch against the scan's."""
    return (SCAN_BATCH * SCAN_LENGTH / max(tokens, 1.0)) ** maker.batch_power


def full_work(rule: makers.Work, params: float, layers: int, hidden: int,
              tokens: float, padded: float, squared: float,
              batch: int) -> tuple[float, float]:
    """The work of going through a batch for each token, against the scan's rule, and its
    power against the scan's. The tokens are counted as in `batch_work`."""
    passing = (layer_factor(rule.layer_params, params, layers, hidden)
               * (padded + rule.length_work * squared))
    updating = rule.batch_tokens / batch
    power = ((rule.power * passing + rule.batch_power * updating)
             / (passing + updating))
    return rule.time * (passing + updating) / tokens, power


def inference(maker: makers.Inference, chip: catalogue.Device, model: str,
              precision: str, batch: int, row: float, squared: float,
              writes: bool, scores: bool = True) -> tuple[float, float, float]:
    """The seconds and watts of one batch on one chip, and the GB it needs, to
    write answers of `row` tokens or to read that many. `squared` is the average
    of the length times itself. Without `scores`, only the last word of what is read
    is scored, as it is before an answer."""
    known_model = models.CATALOGUE[model]
    params = known_model.compute_params_b * 1e9
    shape = models.architecture_for(model, known_model.compute_params_b)
    words = models.VOCABULARY.get(model, models.USUAL_VOCABULARY) * 1000
    weights = known_model.weight_bytes(precision)
    if models.BYTES_PER_PARAM[precision] < 2:
        weights += known_model.params_b * 1e9 * maker.small_format
    arithmetic = chip.peak_tflops_bf16 * chip.mfu * maker.speed * 1e12 / 2
    # The published figure, because the shares were measured against it.
    memory = catalogue.CATALOGUE[chip.key].memory_bandwidth_gbs * 1e9
    history = shape.kv_bytes_per_token("bf16")
    needed = weights / 1e9 + maker.spare_memory
    if writes:
        needed += maker.history_memory * batch * history * row / 1e9
        parts = (row * weights / (memory * maker.weights_speed),
                 row * shape.layers * maker.layer_step,
                 row * batch * params / arithmetic,
                 # On average, half the answer has been written.
                 batch * history * squared / 2 / (memory * maker.history_speed))
        powers = maker.writing_power
    else:
        scored = min(batch * row, maker.scored_at_once or math.inf)
        needed += maker.word_memory * words * scored / 1e9
        parts = (batch * row * params / arithmetic,
                 shape.layers * maker.layer_batch,
                 (batch * row if scores else batch)
                 * words * maker.word_params / arithmetic)
        powers = maker.reading_power
    seconds = sum(parts)
    share = sum(part * power for part, power in zip(parts, powers)) / seconds
    return seconds, chip.tdp_watts * min(1.0, share), needed


def answering(maker: makers.Inference, chip: catalogue.Device, model: str,
              precision: str, batch: int, prompt: float, longest: int,
              answer: float | None = None, examples: float = math.inf
              ) -> tuple[float, float, float]:
    """The seconds each example takes on one chip, the watts, and the GB needed, to
    read a prompt and write an answer to it of at most `longest` tokens. Up to `batch`
    answers are written at once. `answer` is how long they are, if that is known.
    Otherwise every answer is taken to be as long as allowed."""
    same = answer is None or answer >= 0.97 * longest
    answer = longest if answer is None else answer
    # The text so far is the prompt and, on average, half the answer.
    writing, watts, _ = inference(
        maker, chip, model, precision, batch, answer,
        answer * (2 * prompt + answer), True)
    # New examples start in groups, when half the places are free. So some are empty
    # on average, unless all the answers are as long as each other. The last few answers
    # are written with more and more places empty.
    group = min(8, max(1, batch // 2))
    used, last = float(batch), 0.0
    if not same:
        if batch >= 4:
            used = (2 * batch - batch // 2 + 1) / 2
        used *= answer / (answer + maker.answers_starting)
        slowest = min(longest, answer * sum(1 / count for count in range(1, batch + 1)))
        last = max(0.0, slowest - batch * answer / used) / examples
    reading, reading_watts, _ = inference(
        maker, chip, model, precision, group, prompt, prompt ** 2, False, scores=False)
    shape = models.architecture_for(model, models.CATALOGUE[model].compute_params_b)
    history = shape.kv_bytes_per_token("bf16")
    copying = (0.0 if batch == 1 else batch * history * (prompt + answer)
               / (catalogue.CATALOGUE[chip.key].memory_bandwidth_gbs * 1e9))
    parts = (writing / answer * (answer / used + last) * maker.answers_writing,
             reading / group * maker.answers_reading,
             copying * maker.answers_copying + shape.layers * maker.answers_layer)
    weights = models.CATALOGUE[model].weight_bytes(precision) / 1e9
    needed = (weights + maker.answers_memory
              + maker.answers_history * batch * history * (prompt + longest) / 1e9)
    drawn = sum(share * part * power for share, part, power in zip(
        maker.answers_power, parts, (watts, reading_watts, chip.tdp_watts)))
    drawn = drawn / sum(parts) + chip.tdp_watts * _between(
        maker.answers_together[precision in ("int4", "int8")], batch)
    return sum(parts), min(chip.tdp_watts, drawn), needed


def _between(points: tuple[tuple[int, float], ...], size: int) -> float:
    """The figure for this size, read off a line between the two nearest points. Each
    doubling is one step along. Sizes past either end take the figure there."""
    low, high = points[0], points[-1]
    for point in points:
        if point[0] <= size:
            low = point
        if point[0] >= size:
            high = point
            break
    if low[0] >= high[0] or size >= high[0]:
        return high[1]
    share = math.log2(size / low[0]) / math.log2(high[0] / low[0])
    return low[1] + share * (high[1] - low[1])


def for_training(chip: catalogue.Device) -> tuple[catalogue.Device, str | None]:
    """The chip with its speed and power in training put right, and where they
    came from: "scan", "similar" or None for the catalogue's own."""
    measured = makers.training_for(chip)
    scans = [scan for scan in load()
             if {"training_tokens_per_second", "training_watts"} <= set(scan["figures"])
             and catalogue_key(scan["hardware"]["chip"],
                               scan["hardware"].get("cores")) == chip.key]
    if scans:
        # The same memory if it has been scanned, otherwise the latest kind.
        kinds = [parse_hardware(scan["hardware"]) for scan in scans]
        kind = next((item for item in reversed(kinds)
                     if item.memory_gb == chip.memory_gb), kinds[-1])
        found = figures(scans, kind)
        teraflops = (6 * SCAN_PARAMS * SCAN_PART
                     * found["training_tokens_per_second"] / 1e12)
        watts = found["training_watts"]
        if measured:
            teraflops *= REAL_SHARE * layer_work(
                measured, SCAN_PARAMS, SCAN_LAYERS, SCAN_HIDDEN)
            watts *= REAL_POWER
        # The estimate takes its own allowance off for losses, and a scan has them in.
        teraflops /= WorkloadSpec.system_efficiency
        return replace(chip, mfu=teraflops / kind.count / chip.peak_tflops_bf16,
                       tdp_watts=watts / kind.count), "scan"
    if measured:
        return replace(chip, mfu=chip.mfu * measured.speed,
                       tdp_watts=chip.tdp_watts * measured.power), "similar"
    return chip, None
