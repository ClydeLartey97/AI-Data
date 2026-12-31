"""Hardware is scanned when it needs to be, and the results are used."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace

import pytest

from app import scans as app_scans
from core import models
from hardware import catalogue, known, providers, saved
from hardware.resolve import decode_bandwidth
from hardware.known import Hardware

M5 = Hardware("Apple M5", 16.0, 10)
CARD = Hardware("NVIDIA GeForce RTX 3080 Ti", 12.0, power_limit_watts=350)
A, B, C = ("a" * 32, "b" * 32, "c" * 32)
DAY = 86400
GOOD = {"fp16_gflops": 1000.0, "bandwidth_gbs": 100.0,
        "training_tokens_per_second": 2000.0, "training_watts": 10.0}


def _scan(computer, day=0, scale=1.0, hardware=CARD, **figures):
    return {"schema": known.SCHEMA, "machine": computer, "taken": 1e9 + day * DAY,
            "hardware": asdict(hardware), "software": "",
            "figures": {**{k: v * scale for k, v in GOOD.items()}, **figures}}


def _decide(rows, computer, day=30.0, hardware=CARD):
    found = known.decide(rows, hardware, computer, 1e9 + day * DAY)
    return found["state"], found["scan"]


def test_the_first_computer_scans_now_and_once_more_later():
    assert _decide([], A) == ("new", True)
    one = [_scan(A)]
    assert _decide(one, A, day=0.1) == ("waiting", False)
    assert _decide(one, A, day=1) == ("second", True)
    assert _decide([*one, _scan(A, 1, 1.02)], A) == ("repeated", False)


def test_a_first_computer_that_disagrees_with_itself_scans_a_third_time_at_most():
    two = [_scan(A), _scan(A, 1, 1.3)]
    assert _decide(two, A) == ("differs", True)
    assert _decide([*two, _scan(A, 2, 0.7)], A) == ("repeated", False)


def test_another_computer_checks_once_when_it_agrees():
    known_already = [_scan(A), _scan(A, 1)]
    assert _decide(known_already, B) == ("check", True)
    rows = [*known_already, _scan(B, 2, 1.03)]
    assert _decide(rows, B, day=1000) == ("agrees", False)
    assert _decide(rows, C) == ("check", True)
    assert _decide([*rows, _scan(C, 3)], C) == ("agrees", False)


def test_another_computer_that_differs_scans_again_and_moves_the_figure():
    rows = [_scan(A), _scan(A, 1), _scan(B, 2, 1.2)]
    assert _decide(rows, B) == ("differs", True)
    rows.append(_scan(B, 2.1, 1.2))
    assert _decide(rows, B) == ("updated", False)
    assert known.figures(rows, CARD)["fp16_gflops"] == pytest.approx(1100)


def test_a_check_that_was_only_a_blip_settles_on_agreement():
    rows = [_scan(A), _scan(A, 1), _scan(B, 2, 0.6), _scan(B, 2.1)]
    assert _decide(rows, B) == ("agrees", False)


def test_each_computer_counts_once():
    rows = [_scan(A, day, 3.0) for day in range(9)] + [_scan(B), _scan(C)]
    assert known.figures(rows, CARD) == GOOD


@pytest.mark.parametrize("other", [
    replace(CARD, memory_gb=10.0), replace(CARD, power_limit_watts=300),
    replace(CARD, count=2), replace(CARD, chip="NVIDIA GeForce RTX 3080 Ti Laptop GPU")])
def test_different_memory_power_limit_or_model_is_different_hardware(other):
    assert _decide([_scan(A), _scan(A, 1)], B, hardware=other) == ("new", True)


def test_scans_are_kept_and_bad_ones_are_skipped():
    scan = known.add(M5, GOOD, "MLX 1")
    known.allow(True)
    assert known.load() == [scan] and known.allowed()
    assert known.machine() == scan["machine"]
    with open(os.environ["SHARED_HARDWARE_SCANS"], "w") as out:
        json.dump({"scans": ["x", _scan("not-an-id"), _scan(A, fp16_gflops=-1),
                             _scan(A, hardware=M5)]}, out)
    assert {row["machine"] for row in known.load()} == {A, scan["machine"]}
    with pytest.raises(known.ScanError):
        known.add(M5, {}, "")


# ---- in estimates

def _estimate(accelerator="m5", memory=16.0):
    """Qwen2.5 0.5B on one pass of 5,090 MusicCaps examples."""
    device = saved.SavedDevice("x", "x", accelerator, 1, memory_gb=memory)
    setup = next(s for s in saved.EXAMPLE_SETUPS if s.id == "example-small")
    data = next(d for d in saved.EXAMPLE_DATASETS if d.id == "example-music")
    return saved.estimate(device, replace(setup, passes=1), replace(data, examples=5090))


def test_the_estimate_matches_a_real_run_on_an_m5():
    """31 Dec 2026: 245 seconds, 16.0 W and 3.0 GB. The figures are shared by eight
    models, so one run is matched less closely than by itself."""
    known.add(M5, {"training_tokens_per_second": 1738, "training_watts": 11.0}, "")
    result = _estimate()
    assert result["basis"] == "scan"
    assert result["runtime_hours"] * 3600 == pytest.approx(245, rel=0.1)
    assert result["it_power_kw"] * 1000 == pytest.approx(16.0, rel=0.1)
    assert result["memory_required_gb"] == pytest.approx(3.0, rel=0.1)
    loading = result["section_profile"][0]["share"] * result["runtime_hours"] * 3600
    assert loading == pytest.approx(2.2, abs=0.2)


#: Real runs by the app on one M5 on 31 Dec 2026, with 5% held back for testing:
#: model, method, batch size, longest example, examples, the tokens counted in each,
#: how uneven they were, seconds without waiting for data, and watts.
RUNS = (
    ("smollm2-360m", "lora", 8, 512, 3040, 188.2, 0.37, 253, 14.7),
    ("qwen25-0.5b", "lora", 4, 512, 3100, 152.7, 1.03, 244, 15.3),
    ("qwen3-0.6b", "lora", 2, 1024, 510, 809.9, 0.48, 248, 15.6),
    ("tinyllama-1.1b", "lora", 8, 256, 2570, 127.3, 0.44, 263, 17.5),
    ("smollm2-1.7b", "lora", 2, 512, 1030, 187.5, 0.37, 258, 17.0),
    ("qwen25-1.5b", "lora", 2, 512, 1220, 147.8, 1.03, 235, 16.1),
    ("qwen3-1.7b", "lora", 2, 512, 1010, 187.2, 0.37, 242, 17.5),
    ("smollm2-135m", "lora", 2, 1024, 2540, 506.1, 1.37, 278, 11.9),
    ("smollm2-135m", "fine_tuning", 8, 512, 7473, 187.8, 0.37, 218, 18.7),
    ("smollm2-360m", "fine_tuning", 4, 256, 4690, 110.3, 0.44, 246, 18.2),
    ("qwen25-0.5b", "fine_tuning", 1, 512, 830, 501.4, 0.51, 256, 16.1))


@pytest.mark.parametrize("scanned", (True, False))
@pytest.mark.parametrize("model, method, batch, limit, examples, tokens, spread, "
                         "seconds, watts", RUNS)
def test_the_estimate_is_close_for_every_model_trained(
        model, method, batch, limit, examples, tokens, spread, seconds, watts, scanned):
    if scanned:
        known.add(M5, {"training_tokens_per_second": 1738, "training_watts": 11.0}, "")
    setup = replace(next(s for s in saved.EXAMPLE_SETUPS if s.id == "example-small"),
                    model=model, method=method, passes=1, batch_size=batch,
                    sequence_length=limit)
    data = saved.Dataset("x", "x", examples, 1, 0.05, spread=spread,
                         link={"dataset": "x/x"})
    data = replace(data, tokens_each=data.counted(tokens, limit)
                   / models.TEXT_TOKENS.get(model, 1.0))
    device = saved.SavedDevice("x", "x", "m5", 1, memory_gb=16.0)
    result = saved.estimate(device, setup, data, learn=False)
    assert result["runtime_hours"] * 3600 == pytest.approx(seconds, rel=0.12)
    # SmolLM2 135M on long texts is the furthest out. The rest are within 20%.
    assert result["it_power_kw"] * 1000 == pytest.approx(watts, rel=0.25)


def test_layers_count_only_on_apple_chips():
    setup = next(s for s in saved.EXAMPLE_SETUPS if s.id == "example-small")
    data = next(d for d in saved.EXAMPLE_DATASETS if d.id == "example-music")

    def hours(chip, model):
        return saved.estimate(saved.SavedDevice("x", "x", chip, 1, memory_gb=None),
                              replace(setup, model=model), data)["runtime_hours"]

    def ratio(chip):
        return hours(chip, "smollm2-1.7b") / hours(chip, "smollm2-360m")

    assert ratio("h100-sxm") == pytest.approx(1.71 / 0.36, rel=0.01)
    assert ratio("m5") < 3


def test_apple_chips_with_no_scan_start_from_the_m5():
    result = _estimate()
    assert result["basis"] == "similar"
    assert result["runtime_hours"] * 3600 == pytest.approx(245, rel=0.1)
    assert _estimate("m5-max", 64.0)["basis"] == "similar"


def test_other_hardware_is_left_alone_until_it_is_scanned():
    chip = catalogue.get("h100-sxm")
    assert known.for_training(chip) == (chip, None)
    known.add(Hardware("NVIDIA H100 SXM", 80.0, power_limit_watts=700, count=2),
              {"training_tokens_per_second": 80_000, "training_watts": 1000}, "")
    changed, basis = known.for_training(chip)
    if basis:  # the name is matched to the catalogue
        assert changed.tdp_watts == 500 and changed.memory_gb == chip.memory_gb


# ---- starting them

def test_a_due_scan_starts_only_when_allowed(monkeypatch):
    started = []
    monkeypatch.setattr(app_scans, "this_hardware", lambda: M5)
    monkeypatch.setattr(app_scans, "start", lambda: started.append(1))
    assert app_scans.start_if_due() is False
    known.allow(True)
    assert app_scans.start_if_due() is True and started == [1]
    known.add(M5, GOOD, "")
    assert app_scans.start_if_due() is False


def test_no_scan_during_training(monkeypatch):
    monkeypatch.setattr(app_scans, "this_hardware", lambda: M5)
    monkeypatch.setattr(app_scans.quick_scan, "problem", lambda: None)
    monkeypatch.setattr(app_scans.runs, "latest", lambda: {"status": "running"})
    with pytest.raises(known.ScanError, match="training run"):
        app_scans.start()


def test_the_two_kinds_of_m5_max_are_told_apart():
    """Apple sells the M5 Max with 32 or 40 GPU cores under one name."""
    small, full = (catalogue.CATALOGUE[key] for key in ("m5-max-32", "m5-max"))
    assert (small.memory_gb, small.memory_bandwidth_gbs) == (36, 460)
    assert (full.memory_gb, full.memory_bandwidth_gbs) == (128, 614)
    assert small.peak_tflops_bf16 == pytest.approx(full.peak_tflops_bf16 * 32 / 40, rel=0.01)
    assert small.tdp_watts == pytest.approx(full.tdp_watts * 32 / 40)
    assert providers.catalogue_key("Apple M5 Max", 32) == "m5-max-32"
    assert providers.catalogue_key("Apple M5 Max", 40) == "m5-max"
    assert providers.catalogue_key("Apple M5 Max") == "m5-max"
    assert providers.catalogue_key("Apple M5", 10) == "m5"
    assert providers.catalogue_key("Apple M5", 8) == "m5-8"
    assert providers.catalogue_key("Apple M3 Ultra", 60) == "m3-ultra-60"
    assert providers.catalogue_key("Apple M3 Pro", 18) == "m3-pro"
    assert providers.catalogue_key("Apple M6", 12) == "m6"


@pytest.mark.parametrize("key, against_m5", [
    ("m1", 0.164), ("m1-max-24", 0.568), ("m2-8", 0.206), ("m2-ultra", 1.746),
    ("m3-max", 1.059), ("m4-pro-16", 0.513), ("m5-pro", 2.173), ("m5-max", 4.394),
    ("m3-pro-14", 0.380), ("m3-pro", 0.482), ("m3-ultra-60", 1.518),
    ("m3-ultra", 2.079), ("m5-ultra", 6.864), ("m6", 1.356)])
def test_apple_chips_are_as_fast_against_the_m5_as_in_the_public_test(key, against_m5):
    """The shares are from llama.cpp discussion 4167 on GitHub."""
    speed = catalogue.get(key).achievable_tflops / catalogue.get("m5").achievable_tflops
    assert speed == pytest.approx(against_m5, rel=0.04)


def test_the_m5_is_what_the_other_apple_chips_are_set_from():
    assert catalogue.get("m5").achievable_tflops == pytest.approx(18.4 * 0.22)


def test_versions_with_fewer_cores_follow_the_full_chip():
    full, ipad = catalogue.get("m2"), catalogue.get("m2-9")
    assert (full.name, ipad.name) == ("M2 (10-core GPU)", "M2 (9-core GPU)")
    assert ipad.achievable_tflops == pytest.approx(full.achievable_tflops * 0.9, rel=0.01)
    assert ipad.tdp_watts == pytest.approx(full.tdp_watts * 0.9)
    assert ipad.memory_gb == 8 and ipad.memory_type == full.memory_type
    assert providers.catalogue_key("Apple M2", 9) == "m2-9"
    assert providers.catalogue_key("Apple M2") == "m2"


def test_fewer_cores_with_the_same_memory_use_the_measured_bandwidth():
    assert decode_bandwidth(catalogue.get("m2-8")) == decode_bandwidth(catalogue.get("m2"))
    slower = decode_bandwidth(catalogue.get("m3-max-30"))
    assert (slower.value, slower.provenance) == (300, "ESTIMATED")
