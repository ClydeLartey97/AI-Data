"""How batch size and the length of the text change the time and memory of a run."""
from __future__ import annotations

from dataclasses import replace

import pytest

from core import models
from hardware import catalogue, known, makers, saved
from training import files

SETUP = saved.ModelSetup(id="saved-1", name="Setup", model="smollm2-360m", method="lora",
                         batch_size=8, sequence_length=512)
DATA = saved.Dataset(id="saved-2", name="Data", examples=5000, tokens_each=200, spread=0.5)
APPLE = makers.MAKERS["Apple"].training


@pytest.fixture(autouse=True)
def no_scans(monkeypatch):
    monkeypatch.setattr(known, "load", lambda: [])


def _estimate(setup=SETUP, data=DATA, chip="m5"):
    return saved.estimate(saved.SavedDevice("saved-3", "Device", chip, 1),
                          setup, data, learn=False)


def test_a_small_batch_takes_longer_and_a_large_one_needs_more_memory():
    small, large = (_estimate(replace(SETUP, batch_size=size)) for size in (1, 16))
    assert small["tokens"] == large["tokens"]
    assert small["runtime_hours"] > 1.05 * large["runtime_hours"]
    assert small["memory_required_gb"] < large["memory_required_gb"]


def test_uneven_text_takes_longer_because_of_padding():
    even = replace(DATA, spread=0.0)
    assert even.rows(512, 8) == (200, 200 * 200)
    # Sorted 96 at a time, so rows in a batch differ more than over all of it.
    link = replace(DATA, link={"id": "somewhere/data"})
    padded = [data.rows(4096, 8)[0] for data in (DATA, link)]
    assert 200 < padded[0] < padded[1]


def test_rows_are_never_longer_than_the_limit():
    for limit in (64, 256, 512):
        row, squared = DATA.rows(limit, 4)
        assert row <= limit and squared <= limit ** 2
        assert DATA.longest(limit) <= limit


def test_batches_like_the_scans_take_the_scans_time():
    length, size = known.SCAN_LENGTH, known.SCAN_BATCH
    assert known.batch_work(APPLE, length, length, length ** 2, size) == pytest.approx(1)


def test_batch_size_hardly_changes_power_and_it_is_never_more_than_the_chip_can_draw():
    assert known.batch_power(APPLE, known.SCAN_LENGTH * known.SCAN_BATCH) == 1
    small, large = (_estimate(replace(SETUP, batch_size=size)) for size in (2, 32))
    assert small["it_power_kw"] == pytest.approx(large["it_power_kw"], rel=0.1)
    tiny = _estimate(replace(SETUP, model="smollm2-1.7b", batch_size=1),
                     replace(DATA, tokens_each=1, spread=0.0))
    assert tiny["it_power_kw"] - tiny["cpu_power_kw"] <= catalogue.get("m5").tdp_watts / 1000


def test_a_model_that_has_not_been_tested_uses_the_shared_rule():
    assert set(APPLE.model_time) == set(files.MODELS)
    assert all(0.8 < time < 1.25 for time in APPLE.model_time.values())
    assert APPLE.model_time.get("llama32-1b", 1.0) == 1.0


@pytest.mark.parametrize("model, batch, tokens, limit, used", [
    # Measured on the M5, 29 and 30 Dec 2026.
    ("smollm2-360m", 8, 188, 512, 2.67), ("qwen3-0.6b", 2, 183, 512, 2.79),
    ("qwen25-0.5b", 2, 824, 512, 2.42), ("smollm2-1.7b", 4, 100, 288, 4.48)])
def test_memory_is_close_to_what_real_runs_used(model, batch, tokens, limit, used):
    setup = replace(SETUP, model=model, batch_size=batch, sequence_length=limit)
    data = replace(DATA, tokens_each=tokens, spread=1.0)
    assert _estimate(setup, data)["memory_required_gb"] == pytest.approx(used, rel=0.12)


@pytest.mark.parametrize("model, batch, tokens, used", [
    # Measured on the M5, 31 Dec 2026, with examples all of one length.
    ("smollm2-135m", 1, 128, 1.34), ("smollm2-135m", 1, 1024, 1.73),
    ("smollm2-135m", 4, 256, 1.58), ("smollm2-360m", 1, 64, 3.34),
    ("smollm2-360m", 2, 256, 3.36)])
def test_full_training_needs_the_memory_it_was_measured_to(model, batch, tokens, used):
    setup = replace(SETUP, model=model, method="fine_tuning", batch_size=batch,
                    sequence_length=tokens)
    data = replace(DATA, tokens_each=tokens, spread=0.0)
    assert _estimate(setup, data)["memory_required_gb"] == pytest.approx(used, rel=0.12)
    # Every value is trained, so a smaller format saves nothing.
    assert (_estimate(replace(setup, precision="int4"), data)["memory_required_gb"]
            == _estimate(setup, data)["memory_required_gb"])


@pytest.mark.parametrize("average", (60, 200, 480))
def test_the_length_a_run_counted_gives_that_length_back(average):
    before = DATA.counted(average, 512)
    assert replace(DATA, tokens_each=before).cut_length(512) == pytest.approx(average, rel=1e-3)
    assert before >= average


def test_tinyllama_makes_more_tokens_of_the_same_text():
    short = replace(DATA, tokens_each=50)
    others, tiny = (_estimate(replace(SETUP, model=model), short)["tokens"]
                    for model in ("smollm2-360m", "tinyllama-1.1b"))
    assert tiny == pytest.approx(1.09 * others, rel=0.01)


# One M5 on 31 Dec 2026: seconds and watts for one step of full training.
@pytest.mark.parametrize("model, batch, length, seconds, watts", [
    ("smollm2-360m", 1, 128, 0.102, 10.0), ("smollm2-360m", 4, 128, 0.209, 19.4),
    ("smollm2-360m", 4, 512, 0.724, 20.6), ("qwen25-0.5b", 1, 128, 0.147, 9.7),
    ("qwen25-0.5b", 2, 256, 0.272, 19.0), ("smollm2-135m", 8, 128, 0.132, 20.0),
    ("smollm2-135m", 6, 512, 0.450, 18.3)])
def test_full_training_is_close_to_what_was_measured(model, batch, length, seconds, watts):
    setup = replace(SETUP, model=model, method="fine_tuning", batch_size=batch,
                    sequence_length=length)
    data = replace(DATA, examples=batch * 100_000, spread=0.0, test_share=0.0,
                   tokens_each=length / models.TEXT_TOKENS.get(model, 1.0))
    found = _estimate(setup, data)
    assert found["runtime_hours"] * 3600 / 100_000 == pytest.approx(seconds, rel=0.12)
    assert found["it_power_kw"] * 1000 == pytest.approx(watts, rel=0.25)


def test_updating_every_weight_makes_small_batches_costly_in_full_training():
    def slower(method):
        one, many = (_estimate(replace(SETUP, method=method, batch_size=size))
                     for size in (1, 16))
        return one["runtime_hours"] / many["runtime_hours"]

    assert slower("fine_tuning") > 1.4 * slower("lora")


def test_testing_counts_as_measured_on_apple_chips():
    tested, untested = (_estimate(data=replace(DATA, test_share=share, spread=0.0))
                        for share in (0.5, 0.0))
    # Half the tokens at three tenths of the time each.
    assert tested["runtime_hours"] == pytest.approx(0.65 * untested["runtime_hours"])
    stages = {stage["label"].split(",")[0]: stage for stage in tested["section_profile"]}
    assert stages["testing"]["coefficient"] == APPLE.test_power


def test_testing_is_quicker_after_full_training_than_with_lora():
    def testing(method):
        found = _estimate(replace(SETUP, method=method), replace(DATA, test_share=0.2))
        return sum(stage["share"] for stage in found["section_profile"]
                   if stage["label"].startswith("testing")) * found["runtime_hours"]

    assert testing("fine_tuning") == pytest.approx(
        APPLE.full_test_part * testing("lora"), rel=0.01)


@pytest.mark.parametrize("chip, passes, warned", [
    ("m2-9", 9, True), ("m5", 9, True), ("m5", 1, False),
    ("m2-pro", 9, False), ("m4-max", 40, False), ("m6", 40, False)])
def test_long_jobs_on_chips_sold_without_a_fan_are_pointed_out(chip, passes, warned):
    data = replace(DATA, examples=5000 if passes > 1 else 100)
    found = _estimate(replace(SETUP, passes=passes), data, chip)
    assert found["may_have_no_fan"] is warned
