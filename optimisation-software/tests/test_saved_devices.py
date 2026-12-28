"""Devices saved on the Hardware page and used by Overview's jobs."""
from __future__ import annotations

import pytest

from core.estimator import WorkloadSpec, estimate_device
from hardware import catalogue, saved
from tests.test_section_power import _request, _respond


@pytest.fixture(autouse=True)
def own_file(monkeypatch, tmp_path):
    monkeypatch.setenv("SAVED_DEVICES", str(tmp_path / "devices.json"))


def _raw(**changes):
    return {"name": "Rack A", "accelerator": "h100-sxm", "count": 8,
            "cpu": "xeon-8592", "cpu_count": 2, **changes}


def test_a_device_survives_a_restart_and_keeps_its_id_when_changed():
    first = saved.save(_raw())
    assert saved.load() == [first]
    changed = saved.save({**_raw(count=4), "id": first.id})
    assert changed.id == first.id and saved.load() == [changed]
    saved.delete(first.id)
    assert saved.load() == []


@pytest.mark.parametrize("key", [k for k, d in catalogue.CATALOGUE.items()
                                 if d.kind in saved.BUILT_IN])
def test_a_built_in_cpu_cannot_be_chosen_separately(key):
    device = saved.save(_raw(accelerator=key))
    assert (device.cpu, device.cpu_count, device.cpu_power_kw) == (None, 0, 0)
    assert "CPU built in" in device.description


@pytest.mark.parametrize("changes", [
    {"name": " "}, {"name": "x" * 81}, {"accelerator": None}, {"count": 0},
    {"count": 1.5}, {"count": True}, {"cpu": "h100-sxm"}, {"cpu_count": 0},
    {"accelerator": "m5-max", "memory_gb": 0},
    {"accelerator": "m5-max", "memory_gb": float("nan")}, {"id": "gone"},
])
def test_bad_devices_are_refused_and_nothing_is_written(changes):
    with pytest.raises(saved.DeviceError):
        saved.save(_raw(**changes))
    assert not saved.path().exists()


def test_two_devices_cannot_share_a_name():
    saved.save(_raw())
    with pytest.raises(saved.DeviceError, match="already"):
        saved.save(_raw(name="rack a"))


def test_a_damaged_file_is_reported_and_not_overwritten():
    saved.path().write_text("{broken")
    with pytest.raises(saved.DeviceError, match="cannot be read"):
        saved.save(_raw())
    assert saved.path().read_text() == "{broken"


def test_this_computer_is_listed_until_it_is_saved():
    found = [{"catalog_key": "m5", "count": 1, "memory_gb": 16.0},
             {"catalog_key": None, "count": 1}]
    assert [d.source for d in saved.available(found)] == ["detected", "example"]
    assert saved.available(found)[0].chip.memory_gb == 16
    saved.save(_raw(accelerator="m5", count=1))
    assert [d.source for d in saved.available(found)] == ["saved", "example"]


def test_the_estimate_is_the_planner_estimate_plus_the_cpu():
    device = saved.save(_raw())
    spec = WorkloadSpec("llama31-8b", "training", "bf16", 1e9, 8)
    direct = estimate_device(spec, catalogue.get("h100-sxm"))
    result = saved.estimate(device, "llama31-8b", "training", 1e9)
    assert result["runtime_hours"] == direct.runtime_hours
    cpu = catalogue.get("xeon-8592")
    each = cpu.idle_watts + 0.3 * (cpu.tdp_watts - cpu.idle_watts)
    assert result["it_power_kw"] == pytest.approx(direct.it_power_kw + 2 * each / 1000)


def test_fitted_memory_decides_whether_a_model_fits():
    small, large = (saved.save(_raw(name=str(gb), accelerator="m5-max", count=1,
                                    memory_gb=gb)) for gb in (36, 128))
    fits = [saved.estimate(d, "llama32-3b", "training", 1e6)["fits"]
            for d in (small, large)]
    assert fits == [False, True]


def test_hardware_without_a_power_limit_only_changes_its_timing():
    def plan(supported):
        payload = _request(section_power_levels=[0.7])
        for job in payload["jobs"]:
            job["power_limit_supported"] = supported
        return _respond(payload)["sections"]["jobs"]

    def levels(jobs):
        return {part["power_level"] for job in jobs for part in job["sections"]}

    assert 0.7 in levels(plan(True))
    assert levels(plan(False)) == {1.0}
    with pytest.raises(ValueError, match="power_limit_supported"):
        plan("no")
