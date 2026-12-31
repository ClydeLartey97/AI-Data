"""How long running or testing a trained model takes, and the power and memory it needs."""
from __future__ import annotations

from dataclasses import replace

import pytest

from hardware import catalogue, known, makers, saved

WRITE = saved.ModelSetup(id="saved-1", name="Setup", model="qwen25-1.5b", method="inference",
                         precision="bf16", batch_size=1, sequence_length=512)
READ = replace(WRITE, method="evaluation")
DATA = saved.Dataset(id="saved-2", name="Data", examples=1024, tokens_each=256)
APPLE = makers.MAKERS["Apple"].inference


def _estimate(setup, data=DATA, chip="m5", count=1):
    return saved.estimate(saved.SavedDevice("saved-3", "Device", chip, count), setup, data)


# One M5 on 31 Dec 2026: tokens a second, watts and GB.
@pytest.mark.parametrize("model, precision, batch, length, writes, speed", [
    ("qwen25-1.5b", "int8", 1, 128, True, 68),
    ("qwen25-1.5b", "int8", 16, 32, True, 905),
    ("smollm2-360m", "bf16", 4, 512, True, 470),
    ("tinyllama-1.1b", "bf16", 4, 2048, False, 5751),
    ("tinyllama-1.1b", "bf16", 8, 128, False, 6402),
])
def test_speeds_are_close_to_the_ones_measured(model, precision, batch, length, writes, speed):
    seconds, _, _ = known.inference(APPLE, catalogue.CATALOGUE["m5"], model, precision,
                                    batch, length, length ** 2, writes)
    assert batch * length / seconds == pytest.approx(speed, rel=0.2)


def test_reading_is_far_quicker_than_writing_the_same_text():
    write, read = _estimate(WRITE), _estimate(READ)
    assert write["tokens"] == read["tokens"]
    assert write["runtime_hours"] > 20 * read["runtime_hours"]
    assert write["it_power_kw"] < read["it_power_kw"]


def test_writing_many_answers_at_once_saves_time_and_needs_more_memory():
    one, many = _estimate(WRITE), _estimate(replace(WRITE, batch_size=16))
    assert one["runtime_hours"] > 6 * many["runtime_hours"]
    assert one["runtime_hours"] < 16 * many["runtime_hours"]
    assert one["memory_required_gb"] < many["memory_required_gb"]
    assert one["it_power_kw"] < many["it_power_kw"]


def test_a_smaller_format_writes_quicker_and_needs_less_memory():
    full, small = _estimate(WRITE), _estimate(replace(WRITE, precision="int4"))
    # Never the full four times, because starting each layer takes as long.
    assert 2 < full["runtime_hours"] / small["runtime_hours"] < 4
    assert small["memory_required_gb"] < full["memory_required_gb"] / 2


def test_long_answers_take_longer_for_each_token():
    long = replace(DATA, examples=128, tokens_each=2048)
    setup = replace(WRITE, batch_size=16, sequence_length=2048)
    short, slow = _estimate(setup), _estimate(setup, long)
    assert short["tokens"] == slow["tokens"]
    assert slow["runtime_hours"] > 1.1 * short["runtime_hours"]


@pytest.mark.parametrize("setup", [WRITE, READ, replace(READ, batch_size=64),
                                   replace(WRITE, batch_size=64, precision="int4")])
def test_power_is_never_more_than_the_chip_can_draw(setup):
    for chip in ("m1", "m5", "m3-ultra"):
        power = _estimate(setup, chip=chip)["it_power_kw"] * 1000
        assert 0 < power <= catalogue.CATALOGUE[chip].tdp_watts


def test_time_follows_the_examples_the_passes_and_the_chips():
    once = _estimate(WRITE)
    assert _estimate(replace(WRITE, passes=3))["runtime_hours"] == pytest.approx(
        3 * once["runtime_hours"])
    pair = _estimate(WRITE, chip="m5", count=2)
    assert pair["runtime_hours"] == pytest.approx(once["runtime_hours"] / 2)
    assert pair["memory_required_gb"] == pytest.approx(2 * once["memory_required_gb"])


def test_the_summary_says_what_was_counted():
    assert "counted as written by the model" in _estimate(WRITE)["summary"]
    assert "all read by the model" in _estimate(READ)["summary"]


def test_other_makers_keep_their_published_figures():
    chip = next(key for key, device in catalogue.CATALOGUE.items()
                if device.vendor == "NVIDIA")
    write, read = _estimate(WRITE, chip=chip), _estimate(READ, chip=chip)
    assert write["runtime_hours"] == pytest.approx(read["runtime_hours"])
    assert "counted as written" not in write["summary"]
