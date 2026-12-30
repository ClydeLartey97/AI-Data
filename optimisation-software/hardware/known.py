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

from core.estimator import WorkloadSpec
from hardware import catalogue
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
#: On an Apple chip each layer takes as long as this many more parameters would,
#: however small the layer is. Without it, small models with many layers look
#: too fast and larger ones too slow. From five models of 0.36 to 1.7 billion
#: parameters trained on one M5 on 29 Dec 2026, so it is a starting point
#: for other Apple chips and is not used for other hardware.
LAYER_PARAMS = 0.012e9
#: A real job's speed against the scan's. Real text has uneven lengths, so some
#: of each batch is padding. From the same five models.
REAL_SHARE = 0.91
#: For Apple chips with no scan: speed against the catalogue's, once layers are
#: counted, and power against the chip's flat out. From the same runs.
APPLE_SPEED, APPLE_POWER = 1.44, 0.45


def layer_work(params: float, layers: int) -> float:
    """How much longer a model takes on an Apple chip than its parameters alone
    suggest."""
    return 1 + LAYER_PARAMS * layers / params


#: The width of the scan's model, and how much more power an Apple chip draws for
#: each 1,000 values wider. From the same five models: 11.7 W at 900 to 1,000 wide
#: and 15 W at 2,048. Wider models keep more of the GPU busy.
SCAN_HIDDEN, WIDTH_POWER = 896, 0.24


def width_power(hidden: int) -> float:
    """The power a model draws on an Apple chip against the scan's model."""
    return 1 + WIDTH_POWER * (hidden - SCAN_HIDDEN) / 1000


def for_training(chip: catalogue.Device) -> tuple[catalogue.Device, str | None]:
    """The chip with its speed and power in training put right, and where they
    came from: "scan", "similar" or None for the catalogue's own."""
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
        teraflops = (6 * SCAN_PARAMS * SCAN_PART * REAL_SHARE
                     * found["training_tokens_per_second"] / 1e12)
        if is_apple(chip):
            teraflops *= layer_work(SCAN_PARAMS, SCAN_LAYERS)
        # The estimate takes its own allowance off for losses, and a scan has them in.
        teraflops /= WorkloadSpec.system_efficiency
        return replace(chip, mfu=teraflops / kind.count / chip.peak_tflops_bf16,
                       tdp_watts=found["training_watts"] / kind.count), "scan"
    if is_apple(chip):
        return replace(chip, mfu=chip.mfu * APPLE_SPEED,
                       tdp_watts=chip.tdp_watts * APPLE_POWER), "similar"
    return chip, None


def is_apple(chip: catalogue.Device) -> bool:
    return chip.vendor == catalogue._APPLE
