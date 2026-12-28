"""Devices the user has saved, and what a job takes on each one.

A device is an accelerator from the catalogue, how many there are, and the CPU
beside them. Chips such as the M5 Max have the CPU built in, so it cannot be
chosen separately and its power is already counted.
"""
from __future__ import annotations

import json
import math
import os
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from core.estimator import WorkloadSpec, estimate_device
from hardware import catalogue

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "devices.json"
MOST_DEVICES = 100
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


def path() -> Path:
    return Path(os.environ.get("SAVED_DEVICES") or DEFAULT_PATH)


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


#: Used by the example job until a device is chosen.
EXAMPLE = SavedDevice("example", "Example GPU cluster", "h100-sxm", 64,
                      "epyc-9754", 16, source="example")


def _whole(raw: dict, key: str, label: str, default: int) -> int:
    value = raw.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, int)
            or not 1 <= value <= MOST_CHIPS):
        raise DeviceError(f"{label} must be a whole number from 1 to {MOST_CHIPS:,}")
    return value


def parse(raw: dict, device_id: str) -> SavedDevice:
    if not isinstance(raw, dict):
        raise DeviceError("a device must be an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise DeviceError("the device needs a name of up to 80 characters")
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
    return SavedDevice(device_id, name.strip(), key, count, cpu, cpu_count, memory)


def load() -> list[SavedDevice]:
    target = path()
    if not target.exists():
        return []
    try:
        rows = json.loads(target.read_text(encoding="utf-8"))["devices"]
        return [parse(row, str(row["id"])) for row in rows]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DeviceError(f"the saved devices in {target} cannot be read: "
                          f"{exc}") from exc


def _write(devices: list[SavedDevice]) -> None:
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    draft = target.with_suffix(".tmp")
    draft.write_text(json.dumps({"devices": [d.stored() for d in devices]},
                                indent=2), encoding="utf-8")
    os.replace(draft, target)


def save(raw: dict) -> SavedDevice:
    """Add a device, or change the saved one with the same `id`."""
    if not isinstance(raw, dict):
        raise DeviceError("a device must be an object")
    with _LOCK:
        devices = load()
        wanted = raw.get("id")
        known = [device.id for device in devices]
        if wanted is not None and wanted not in known:
            raise DeviceError("that device is no longer saved")
        device = parse(raw, wanted or f"device-{uuid.uuid4().hex[:8]}")
        if any(other.name.casefold() == device.name.casefold()
               and other.id != device.id for other in devices):
            raise DeviceError(f"another device is already called {device.name}")
        if wanted is None:
            if len(devices) >= MOST_DEVICES:
                raise DeviceError(f"at most {MOST_DEVICES} devices can be saved")
            devices.append(device)
        else:
            devices[known.index(wanted)] = device
        _write(devices)
    return device


def delete(device_id: str) -> None:
    with _LOCK:
        devices = load()
        left = [device for device in devices if device.id != device_id]
        if len(left) == len(devices):
            raise DeviceError("that device is no longer saved")
        _write(left)


def available(detected: list[dict] = ()) -> list[SavedDevice]:
    """Saved devices, then this computer, then the example."""
    devices = load()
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


def estimate(device: SavedDevice, model_key: str, task: str, tokens: float,
             precision: str = "bf16") -> dict:
    """How long a job takes on this device and the power it draws."""
    result = estimate_device(
        WorkloadSpec(model_key=model_key, task=task, precision=precision,
                     tokens=tokens, accelerator_count=device.count), device.chip)
    notes = list(result.assumptions)
    if device.cpu:
        notes.append(f"CPU at {HOST_CPU_LOAD:.0%} of its working range")
    return {
        "device_id": device.id,
        "hardware": device.description,
        "compute_unit": "cpu" if device.chip.kind == "CPU" else "gpu",
        "runtime_hours": result.runtime_hours,
        "it_power_kw": result.it_power_kw + device.cpu_power_kw,
        "cpu_power_kw": device.cpu_power_kw,
        "memory_required_gb": result.memory_required_gb,
        "memory_available_gb": result.memory_available_gb,
        "fits": result.memory_ok,
        "power_limit_supported": device.chip.kind in POWER_LIMITED,
        "provenance": result.provenance,
        "assumptions": notes,
    }
