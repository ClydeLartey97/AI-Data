"""Devices, model setups and datasets saved on the Components page and put
together as a job on Overview."""
from __future__ import annotations

from dataclasses import replace

import pytest

from core.estimator import WorkloadSpec, estimate_device
from hardware import catalogue, saved
from tests.test_section_power import _request, _respond


@pytest.fixture(autouse=True)
def own_file(monkeypatch, tmp_path):
    monkeypatch.setenv("SAVED_DEVICES", str(tmp_path / "devices.json"))
    monkeypatch.setenv("SAVED_MODEL_SETUPS", str(tmp_path / "setups.json"))
    monkeypatch.setenv("SAVED_DATASETS", str(tmp_path / "datasets.json"))


def _raw(**changes):
    return {"name": "Rack A", "accelerator": "h100-sxm", "count": 8,
            "cpu": "xeon-8592", "cpu_count": 2, **changes}


def _setup(**changes):
    return saved.parse_setup({"name": "Run", "model": "llama31-8b",
                              "method": "training", "precision": "bf16",
                              **changes}, "one")


def _data(**changes):
    return saved.parse_dataset({"name": "Notes", "examples": 1_000_000,
                                "tokens_each": 1000, "test_share": 0,
                                **changes}, "one")


def test_a_device_survives_a_restart_and_keeps_its_id_when_changed():
    first = saved.DEVICES.save(_raw())
    assert saved.DEVICES.load() == [first]
    changed = saved.DEVICES.save({**_raw(count=4), "id": first.id})
    assert changed.id == first.id and saved.DEVICES.load() == [changed]
    saved.DEVICES.delete(first.id)
    assert saved.DEVICES.load() == []


@pytest.mark.parametrize("key", [k for k, d in catalogue.CATALOGUE.items()
                                 if d.kind in saved.BUILT_IN])
def test_a_built_in_cpu_cannot_be_chosen_separately(key):
    device = saved.DEVICES.save(_raw(accelerator=key))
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
        saved.DEVICES.save(_raw(**changes))
    assert not saved.DEVICES.path().exists()


def test_two_devices_cannot_share_a_name():
    saved.DEVICES.save(_raw())
    with pytest.raises(saved.DeviceError, match="already"):
        saved.DEVICES.save(_raw(name="rack a"))


def test_a_damaged_file_is_reported_and_not_overwritten():
    saved.DEVICES.path().write_text("{broken")
    with pytest.raises(saved.DeviceError, match="cannot be read"):
        saved.DEVICES.save(_raw())
    assert saved.DEVICES.path().read_text() == "{broken"


def test_this_computer_is_listed_until_it_is_saved():
    found = [{"catalog_key": "m5", "count": 1, "memory_gb": 16.0},
             {"catalog_key": None, "count": 1}]
    assert [d.source for d in saved.available(found)] == ["detected", "example"]
    assert saved.available(found)[0].chip.memory_gb == 16
    saved.DEVICES.save(_raw(accelerator="m5", count=1))
    assert [d.source for d in saved.available(found)] == ["saved", "example"]


def test_the_estimate_is_the_planner_estimate_plus_the_cpu():
    device = saved.DEVICES.save(_raw())
    spec = WorkloadSpec("llama31-8b", "training", "bf16", 1e9, 8)
    direct = estimate_device(spec, catalogue.get("h100-sxm"))
    result = saved.estimate(device, _setup(), _data())
    assert result["runtime_hours"] == direct.runtime_hours
    cpu = catalogue.get("xeon-8592")
    each = cpu.idle_watts + 0.3 * (cpu.tdp_watts - cpu.idle_watts)
    assert result["it_power_kw"] == pytest.approx(direct.it_power_kw + 2 * each / 1000)


def test_fitted_memory_decides_whether_a_model_fits():
    small, large = (saved.DEVICES.save(_raw(name=str(gb), accelerator="m5-max", count=1,
                                    memory_gb=gb)) for gb in (36, 128))
    fits = [saved.estimate(d, _setup(model="llama31-8b"), _data())["fits"]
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


def test_pairings_agree_with_the_estimate():
    mac = saved.DEVICES.save(_raw(name="Mac", accelerator="m5", count=1,
                                  memory_gb=16))
    saved.SETUPS.save({**_setup(accelerators=8).stored(), "id": None})
    devices, setups = saved.available(), saved.available_setups()
    by_name = {setup.name: setup for setup in setups}
    fits = saved.pairings(mac, devices, by_name["Run"], setups, _data())
    assert fits == {"setups": ["example-small", "example-answer"], "devices": ["example"]}
    small = by_name["Music fine-tune"]
    assert saved.pairings(mac, devices, small, setups, _data())["devices"] == [
        mac.id, "example"]


def _dolly():
    return next(item for item in saved.EXAMPLE_DATASETS if item.id == "example-dolly")


def test_cutting_long_examples_shortens_the_average():
    """The real averages of 600 rows of Dolly, whose average is 182 tokens."""
    data = replace(_dolly(), tokens_each=182)
    for limit, real in ((256, 130), (512, 158), (1024, 173), (2048, 177)):
        assert data.cut_length(limit) == pytest.approx(real, rel=0.03)
    assert data.cut_length(1e7) == pytest.approx(182)
    even = replace(data, spread=0.0)
    assert (even.cut_length(100), even.cut_length(512)) == (100, 182)


def test_a_dataset_keeps_how_uneven_it_is_with_a_run():
    data = _dolly()
    assert saved.Dataset(**data.stored()).cut_length(512) == data.cut_length(512)
    assert "spread" not in replace(data, spread=0.0).stored()


def test_known_datasets_run_from_minutes_to_months():
    known = [item for item in saved.EXAMPLE_DATASETS if item.page]
    assert len({item.id for item in saved.EXAMPLE_DATASETS}) == len(
        saved.EXAMPLE_DATASETS)
    for item in known:
        assert item.licence and item.page.startswith(
            ("https://huggingface.co/datasets/", "https://research.google.com/"))
        copy = saved.parse_dataset(item.stored(), "saved-1")  # can be edited
        assert copy.stored() == {**item.stored(), "id": "saved-1"}
        # Shuffling the order of a web-sized dataset would fill the memory.
        assert item.link is None or item.examples < 20_000_000
    mac = saved.SavedDevice("mac", "Mac", "m5", 1, memory_gb=16)
    setups = {setup.id: setup for setup in saved.EXAMPLE_SETUPS}
    hours = [saved.estimate(mac, setups["example-small"], item)["runtime_hours"]
             for item in known if item.link]
    assert min(hours) < 1 and max(hours) > 24 * 30
    hours = [saved.estimate(saved.EXAMPLE, setups["example-1b"], item)["runtime_hours"]
             for item in known if item.kind == "text"]
    assert min(hours) < 1 and any(24 < each < 24 * 7 for each in hours)
    assert any(24 * 7 < each < 24 * 30 for each in hours)


def test_a_setup_can_use_part_of_a_device():
    device = saved.DEVICES.save(_raw())
    half = saved.estimate(device, _setup(accelerators=4), _data())
    alone = saved.estimate(saved.DEVICES.save(_raw(
        name="Half", count=4, cpu_count=1)), _setup(), _data())
    assert half["runtime_hours"] == alone["runtime_hours"]
    assert half["it_power_kw"] == pytest.approx(alone["it_power_kw"])
    assert half["hardware"].endswith("using 4")
    with pytest.raises(saved.DeviceError, match="uses 9 accelerators"):
        saved.estimate(device, _setup(accelerators=9), _data())


def test_saving_a_setup_leaves_devices_alone():
    device = saved.DEVICES.save(_raw())
    setup = saved.SETUPS.save({**_setup().stored(), "id": None})
    assert saved.DEVICES.load() == [device] and saved.SETUPS.load() == [setup]
    saved.SETUPS.delete(setup.id)
    assert saved.DEVICES.load() == [device] and saved.SETUPS.load() == []


@pytest.mark.parametrize("changes", [
    {"name": ""}, {"model": "nothing"}, {"model": None}, {"method": "sleep"},
    {"method": []}, {"passes": 0}, {"passes": 1.5}, {"batch_size": 0},
    {"sequence_length": "1"}, {"goal": 5}, {"goal": "x" * 201},
    {"precision": "bf3"}, {"accelerators": 0}, {"accelerators": 1.5},
])
def test_bad_setups_are_refused(changes):
    with pytest.raises(saved.DeviceError):
        _setup(**changes)


@pytest.mark.parametrize("changes", [
    {"examples": 0}, {"examples": 1.5}, {"tokens_each": 0},
    {"tokens_each": float("nan")}, {"test_share": 0.6}, {"test_share": -0.1},
    {"test_share": True}, {"note": []}, {"name": ""}, {"file": 3},
])
def test_bad_datasets_are_refused(changes):
    with pytest.raises(saved.DeviceError):
        _data(**changes)


@pytest.mark.parametrize("method", saved.METHODS)
def test_every_method_gives_an_estimate(method):
    result = saved.estimate(saved.EXAMPLE, _setup(method=method), _data())
    assert result["runtime_hours"] > 0
    assert (result["section_profile"] is None) == (
        method in {"inference", "evaluation"})


def test_time_follows_the_data_and_the_passes():
    def hours(setup=None, **data):
        return saved.estimate(saved.EXAMPLE, setup or _setup(),
                              _data(**data))["runtime_hours"]

    once = hours()
    assert hours(_setup(passes=3)) == pytest.approx(3 * once)
    assert hours(examples=2_000_000) == pytest.approx(2 * once)
    # Examples are cut to the sequence length.
    assert hours(_setup(sequence_length=500)) == pytest.approx(once / 2)
    # Testing only goes forward, a third of the work of training.
    assert hours(test_share=0.1) == pytest.approx(once * (0.9 + 0.1 / 3))


def test_lora_takes_less_time_and_much_less_memory():
    full, lora = (saved.estimate(saved.EXAMPLE, _setup(method=method), _data())
                  for method in ("fine_tuning", "lora"))
    assert lora["runtime_hours"] == pytest.approx(full["runtime_hours"] * 2 / 3)
    assert lora["memory_required_gb"] < full["memory_required_gb"] / 5
    assert lora["run_mode"] == "fine_tuning"


def test_a_large_batch_needs_more_memory():
    small, large = (saved.estimate(saved.EXAMPLE, _setup(batch_size=size), _data())
                    for size in (8, 4096))
    assert large["memory_required_gb"] > 2 * small["memory_required_gb"]


@pytest.mark.parametrize("passes, rounds", [(1, 1), (3, 3), (20, 20), (500, 20)])
def test_stages_come_from_the_passes_and_suit_the_planner(passes, rounds):
    stages = saved.estimate(saved.EXAMPLE, _setup(passes=passes),
                            _data(test_share=0.05))["section_profile"]
    assert len(stages) == 1 + 2 * rounds <= 48
    assert sum(stage["share"] for stage in stages) == pytest.approx(1)
    payload = _request()
    payload["jobs"][0]["section_profile"] = stages
    assert _respond(payload)["sections"]["jobs"]
