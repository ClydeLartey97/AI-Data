"""Each chip maker has its own place, and only Apple's is filled in."""
from __future__ import annotations

from dataclasses import replace

import pytest

from hardware import catalogue, known, makers, saved

SETUP = saved.ModelSetup(id="saved-1", name="Setup", model="smollm2-360m", method="lora",
                         precision="fp16", batch_size=8, sequence_length=512, passes=2)
DATA = saved.Dataset(id="saved-2", name="Data", examples=1000, tokens_each=200,
                     test_share=0.1)


def _device(chip):
    return saved.SavedDevice("saved-3", "Device", chip.key, 1)


def _chip(vendor):
    return next(chip for chip in catalogue.CATALOGUE.values()
                if chip.vendor == vendor and chip.kind != "CPU")


@pytest.fixture(autouse=True)
def no_scans(monkeypatch):
    monkeypatch.setattr(known, "load", lambda: [])


def test_every_maker_in_the_catalogue_has_a_place():
    assert {chip.vendor for chip in catalogue.CATALOGUE.values()
            if chip.kind != "CPU"} <= set(makers.MAKERS)


def test_every_place_that_is_filled_in_can_be_loaded():
    for maker in makers.MAKERS.values():
        for place in (maker.trainer, maker.scan, maker.meter):
            assert place is None or callable(makers.load(place))
        assert bool(maker.meter) == bool(maker.meter_reads)


def test_other_makers_use_their_published_figures_and_never_apples():
    for vendor, maker in makers.MAKERS.items():
        changed, basis = known.for_training(_chip(vendor))
        if maker.training is None:
            assert (changed, basis) == (_chip(vendor), None)
        else:
            assert basis == "similar"


def test_filling_in_a_place_changes_only_that_makers_estimates(monkeypatch):
    nvidia, amd = _device(_chip("NVIDIA")), _device(_chip("AMD"))
    before = [saved.estimate(device, SETUP, DATA) for device in (nvidia, amd)]
    figures = replace(makers.MAKERS["Apple"].training, layer_params=0.0, speed=2.0,
                      width_power=0.0, batch_power=0.0, power=0.5, batch_tokens=0.0,
                      length_work=0.0, model_time={}, alike=(),
                      test_part=saved.TEST_PART)
    monkeypatch.setitem(makers.MAKERS, "NVIDIA",
                        makers.Maker("NVIDIA", training=figures))
    after = [saved.estimate(device, SETUP, DATA) for device in (nvidia, amd)]
    assert after[0]["runtime_hours"] == pytest.approx(before[0]["runtime_hours"] / 2)
    assert after[0]["it_power_kw"] < before[0]["it_power_kw"]
    assert after[0]["basis"] == "similar" and after[1] == before[1]


def _hours(key, batch, length, **more):
    setup = replace(SETUP, batch_size=batch, sequence_length=length, **more)
    data = replace(DATA, tokens_each=length, test_share=0.0)
    return saved.estimate(_device(catalogue.get(key)), setup, data)["runtime_hours"]


@pytest.mark.parametrize("batch, length, slower", [
    (4, 256, 3.90), (1, 256, 4.38), (2, 512, 3.68)])
def test_an_m2_ipad_is_as_far_behind_the_m5_as_it_was_when_tested(batch, length, slower):
    """The times are in benchmarks/ipad/results."""
    found = _hours("m2-9", batch, length) / _hours("m5", batch, length)
    assert found == pytest.approx(slower, rel=0.11)


def test_older_apple_chips_are_less_far_behind_with_long_text():
    for key in ("m1", "m2-ultra", "m3-max", "m4-pro-16"):
        assert (_hours(key, 1, 2048) / _hours("m5", 1, 2048)
                < 0.95 * _hours(key, 1, 256) / _hours("m5", 1, 256))


def test_only_chips_built_differently_from_the_measured_one_are_changed():
    apple = makers.MAKERS["Apple"].training
    for key in ("m5", "m5-pro-16", "m5-max", "m5-max-32", "m5-ultra", "m6"):
        assert makers.training_for(catalogue.get(key)) is apple
    older = makers.training_for(catalogue.get("m4"))
    assert older.speed == pytest.approx(apple.speed * 1.09)
    assert older.length_work < apple.length_work
    assert makers.training_for(_chip("NVIDIA")) is None


def test_this_computers_maker_is_found_from_the_system(monkeypatch):
    monkeypatch.setattr(makers.platform, "system", lambda: "Linux")
    monkeypatch.setattr(makers.shutil, "which", lambda name: None)
    assert makers.here() is None and makers.open_meter() is None
    monkeypatch.setattr(makers.shutil, "which", lambda name: "/usr/bin/" + name)
    assert makers.here().name == "NVIDIA" and makers.open_meter() is None
    monkeypatch.setattr(makers.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(makers.platform, "machine", lambda: "arm64")
    assert makers.here().name == "Apple"
