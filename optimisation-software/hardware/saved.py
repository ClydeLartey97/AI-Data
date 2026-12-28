"""Devices and model setups the user has saved, and what a job takes when one
of each is paired.

A device is an accelerator from the catalogue, how many there are, and the CPU
beside them. Chips such as the M5 Max have the CPU built in, so it cannot be
chosen separately and its power is already counted.

A model setup is what to run: the model, the task, the token budget, the
precision, and how many of the device's accelerators to use.
"""
from __future__ import annotations

import json
import math
import os
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from core import models
from core.estimator import WorkloadSpec, estimate_device
from hardware import catalogue

DATA = Path(__file__).resolve().parents[1] / "data"
MOST_SAVED = 100
MOST_CHIPS = 100_000
#: Kinds of chip with the CPU built in.
BUILT_IN = ("SoC", "APU")
#: Kinds whose power limit the owner can set. Apple chips have no such
#: setting, and TPUs and AWS chips are rented without one.
POWER_LIMITED = ("GPU", "APU", "CPU")
#: Share of its working range a CPU uses while it feeds accelerators.
HOST_CPU_LOAD = 0.3
_LOCK = threading.Lock()


class DeviceError(ValueError):
    pass


@dataclass(frozen=True)
class SavedDevice:
    id: str
    name: str
    accelerator: str
    count: int
    cpu: str | None = None
    cpu_count: int = 0
    #: Memory fitted, for built-in chips sold in several sizes. None uses the
    #: catalogue figure.
    memory_gb: float | None = None
    #: "saved", "detected" or "example".
    source: str = "saved"

    @property
    def chip(self) -> catalogue.Device:
        chip = catalogue.CATALOGUE[self.accelerator]
        return chip if self.memory_gb is None else replace(
            chip, memory_gb=self.memory_gb)

    @property
    def cpu_power_kw(self) -> float:
        if self.cpu is None:
            return 0.0
        cpu = catalogue.CATALOGUE[self.cpu]
        watts = cpu.idle_watts + HOST_CPU_LOAD * (cpu.tdp_watts - cpu.idle_watts)
        return watts * self.cpu_count / 1000

    @property
    def description(self) -> str:
        text = f"{self.count} × {self.chip.name}"
        if self.chip.kind in BUILT_IN:
            text += ", CPU built in"
        elif self.cpu:
            text += f", {self.cpu_count} × {catalogue.CATALOGUE[self.cpu].name}"
        return text

    def stored(self) -> dict:
        return {"id": self.id, "name": self.name, "accelerator": self.accelerator,
                "count": self.count, "cpu": self.cpu, "cpu_count": self.cpu_count,
                "memory_gb": self.memory_gb}

    def public(self) -> dict:
        return {**self.stored(), "source": self.source,
                "description": self.description,
                "cpu_built_in": self.chip.kind in BUILT_IN,
                "power_limit_supported": self.chip.kind in POWER_LIMITED}


#: What a job's run mode means for the estimate.
TASKS = {"training": "training", "fine_tuning": "training",
         "inference": "inference", "evaluation": "inference"}
TASK_NAMES = {"training": "training", "fine_tuning": "fine-tuning",
              "inference": "inference", "evaluation": "evaluation"}


@dataclass(frozen=True)
class ModelSetup:
    id: str
    name: str
    model: str
    task: str
    tokens: float
    precision: str = "bf16"
    #: Accelerators the job uses. None uses every one the device has.
    accelerators: int | None = None
    #: "saved" or "example".
    source: str = "saved"

    @property
    def description(self) -> str:
        used = ("all accelerators" if self.accelerators is None else
                f"{self.accelerators:,} accelerator"
                + ("" if self.accelerators == 1 else "s"))
        return (f"{models.CATALOGUE[self.model].name}, {TASK_NAMES[self.task]}, "
                f"{self.tokens / 1e6:,.6g} million tokens, {self.precision}, {used}")

    def stored(self) -> dict:
        return {"id": self.id, "name": self.name, "model": self.model,
                "task": self.task, "tokens": self.tokens,
                "precision": self.precision, "accelerators": self.accelerators}

    def public(self) -> dict:
        return {**self.stored(), "source": self.source,
                "description": self.description}


EXAMPLE_SETUPS = (
    ModelSetup("example", "Example training run", "llama31-8b", "training",
               15e9, source="example"),
    ModelSetup("example-small", "Small training run", "qwen25-0.5b", "training",
               50e6, source="example"),
)
#: Used by the example job until a device is chosen.
EXAMPLE = SavedDevice("example", "Example GPU cluster", "h100-sxm", 64,
                      "epyc-9754", 16, source="example")


def _whole(raw: dict, key: str, label: str, default: int) -> int:
    value = raw.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, int)
            or not 1 <= value <= MOST_CHIPS):
        raise DeviceError(f"{label} must be a whole number from 1 to {MOST_CHIPS:,}")
    return value


def _name(raw: dict, noun: str) -> str:
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise DeviceError(f"the {noun} needs a name of up to 80 characters")
    return name.strip()


def parse_setup(raw: dict, setup_id: str) -> ModelSetup:
    if not isinstance(raw, dict):
        raise DeviceError("a model setup must be an object")
    name = _name(raw, "model setup")
    model, task, precision = (raw.get(key) for key in ("model", "task", "precision"))
    if not isinstance(model, str) or model not in models.CATALOGUE:
        raise DeviceError("choose the model from the list")
    if not isinstance(task, str) or task not in TASKS:
        raise DeviceError("choose the task from the list")
    if not isinstance(precision, str) or precision not in models.BYTES_PER_PARAM:
        raise DeviceError("choose the precision from the list")
    tokens = raw.get("tokens")
    if (isinstance(tokens, bool) or not isinstance(tokens, (int, float))
            or not math.isfinite(tokens) or not 0 < tokens <= 1e18):
        raise DeviceError("the token budget must be above 0")
    used = raw.get("accelerators")
    if used is not None:
        used = _whole(raw, "accelerators", "the number of accelerators", 1)
    return ModelSetup(setup_id, name, model, task, tokens, precision, used)


def parse(raw: dict, device_id: str) -> SavedDevice:
    if not isinstance(raw, dict):
        raise DeviceError("a device must be an object")
    name = _name(raw, "device")
    key = raw.get("accelerator")
    chip = catalogue.CATALOGUE.get(key) if isinstance(key, str) else None
    if chip is None:
        raise DeviceError("choose the chip from the list")
    count = _whole(raw, "count", "the number of chips", 1)
    cpu, cpu_count = raw.get("cpu") or None, 0
    if chip.kind in BUILT_IN or chip.kind == "CPU":
        cpu = None
    elif cpu is not None:
        found = catalogue.CATALOGUE.get(cpu) if isinstance(cpu, str) else None
        if found is None or found.kind != "CPU":
            raise DeviceError("choose the CPU from the list")
        cpu_count = _whole(raw, "cpu_count", "the number of CPUs", 1)
    memory = raw.get("memory_gb")
    if chip.kind != "SoC":
        memory = None
    elif memory is not None and (
            isinstance(memory, bool) or not isinstance(memory, (int, float))
            or not math.isfinite(memory) or not 1 <= memory <= 4096):
        raise DeviceError("memory must be from 1 to 4,096 GB")
    return SavedDevice(device_id, name, key, count, cpu, cpu_count, memory)


class Shelf:
    """One file of saved things, each with an ID and a name of its own."""

    def __init__(self, noun: str, key: str, variable: str, parser) -> None:
        self.noun, self.key, self.variable = noun, key, variable
        self.parser = parser

    def path(self) -> Path:
        return Path(os.environ.get(self.variable) or DATA / f"{self.key}.json")

    def load(self) -> list:
        target = self.path()
        if not target.exists():
            return []
        try:
            rows = json.loads(target.read_text(encoding="utf-8"))[self.key]
            return [self.parser(row, str(row["id"])) for row in rows]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DeviceError(f"the file {target} cannot be read: {exc}") from exc

    def _write(self, items: list) -> None:
        target = self.path()
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = target.with_suffix(".tmp")
        draft.write_text(json.dumps({self.key: [item.stored() for item in items]},
                                    indent=2), encoding="utf-8")
        os.replace(draft, target)

    def save(self, raw: dict):
        """Add one, or change the saved one with the same `id`."""
        if not isinstance(raw, dict):
            raise DeviceError(f"a {self.noun} must be an object")
        with _LOCK:
            items = self.load()
            wanted, known = raw.get("id"), [item.id for item in items]
            if wanted is not None and wanted not in known:
                raise DeviceError(f"that {self.noun} is no longer saved")
            new = self.parser(raw, wanted or f"saved-{uuid.uuid4().hex[:8]}")
            if any(other.name.casefold() == new.name.casefold()
                   and other.id != new.id for other in items):
                raise DeviceError(f"another {self.noun} is already called {new.name}")
            if wanted is None:
                if len(items) >= MOST_SAVED:
                    raise DeviceError(f"at most {MOST_SAVED} can be saved")
                items.append(new)
            else:
                items[known.index(wanted)] = new
            self._write(items)
        return new

    def delete(self, item_id: str) -> None:
        with _LOCK:
            items = self.load()
            left = [item for item in items if item.id != item_id]
            if len(left) == len(items):
                raise DeviceError(f"that {self.noun} is no longer saved")
            self._write(left)


DEVICES = Shelf("device", "devices", "SAVED_DEVICES", parse)
SETUPS = Shelf("model setup", "model-setups", "SAVED_MODEL_SETUPS", parse_setup)


def available_setups() -> list[ModelSetup]:
    """Saved model setups, then the examples."""
    return [*SETUPS.load(), *EXAMPLE_SETUPS]


def available(detected: list[dict] = ()) -> list[SavedDevice]:
    """Saved devices, then this computer, then the example."""
    devices = DEVICES.load()
    for number, row in enumerate(detected):
        key, count = row.get("catalog_key"), row.get("count") or 1
        if key not in catalogue.CATALOGUE or any(
                device.accelerator == key and device.count == count
                for device in devices):
            continue
        chip = catalogue.CATALOGUE[key]
        devices.append(SavedDevice(
            f"detected-{number + 1}", f"This computer ({chip.name})", key, count,
            memory_gb=row.get("memory_gb") if chip.kind == "SoC" else None,
            source="detected"))
    return [*devices, EXAMPLE]


def _used(device: SavedDevice, setup: ModelSetup) -> int:
    used = setup.accelerators or device.count
    if used > device.count:
        raise DeviceError(f"{setup.name} uses {used:,} accelerators and "
                          f"{device.name} has {device.count:,}")
    return used


def estimate(device: SavedDevice, setup: ModelSetup) -> dict:
    """How long a model setup takes on this device and the power it draws.
    Accelerators the setup leaves free, and their share of the CPU, are not
    counted."""
    used = _used(device, setup)
    result = estimate_device(
        WorkloadSpec(model_key=setup.model, task=TASKS[setup.task],
                     precision=setup.precision, tokens=setup.tokens,
                     accelerator_count=used), device.chip)
    cpu_power = device.cpu_power_kw * used / device.count
    notes = list(result.assumptions)
    if device.cpu:
        notes.append(f"CPU at {HOST_CPU_LOAD:.0%} of its working range")
    return {
        "device_id": device.id,
        "setup": setup.stored(),
        "accelerators_used": used,
        "hardware": device.description + (
            "" if used == device.count else f", using {used:,}"),
        "compute_unit": "cpu" if device.chip.kind == "CPU" else "gpu",
        "runtime_hours": result.runtime_hours,
        "it_power_kw": result.it_power_kw + cpu_power,
        "cpu_power_kw": cpu_power,
        "memory_required_gb": result.memory_required_gb,
        "memory_available_gb": result.memory_available_gb,
        "fits": result.memory_ok,
        "power_limit_supported": device.chip.kind in POWER_LIMITED,
        "provenance": result.provenance,
        "assumptions": notes,
    }


def pairings(device: SavedDevice, devices: list[SavedDevice],
             setup: ModelSetup, setups: list[ModelSetup]) -> dict:
    """The setups that fit this device, and the devices that fit this setup."""
    def fits(on: SavedDevice, run: ModelSetup) -> bool:
        try:
            return estimate(on, run)["fits"]
        except DeviceError:
            return False

    return {"setups": [run.id for run in setups if fits(device, run)],
            "devices": [on.id for on in devices if fits(on, setup)]}
