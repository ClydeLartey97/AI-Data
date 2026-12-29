"""Hardware is scanned when it needs to be, and the results are used."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace

import pytest

from app import scans as app_scans
from hardware import catalogue, known, saved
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
    device = saved.SavedDevice("x", "x", accelerator, 1, memory_gb=memory)
    setup = next(s for s in saved.EXAMPLE_SETUPS if s.id == "example-small")
    data = next(d for d in saved.EXAMPLE_DATASETS if d.id == "example-music")
    return saved.estimate(device, setup, data)


def test_the_estimate_matches_the_full_run_on_an_m5():
    """28 Dec 2026: 18.5 minutes, 11.6 W while training and 3.0 GB."""
    known.add(M5, {"training_tokens_per_second": 1649, "training_watts": 11.05}, "")
    result = _estimate()
    assert result["basis"] == "scan"
    assert result["runtime_hours"] * 60 == pytest.approx(18.5, rel=0.05)
    assert result["it_power_kw"] * 1000 == pytest.approx(11.6, rel=0.06)
    assert result["memory_required_gb"] == pytest.approx(3.0, rel=0.1)
    loading = result["section_profile"][0]["share"] * result["runtime_hours"] * 3600
    assert loading == pytest.approx(2.2, abs=0.2)


def test_apple_chips_with_no_scan_start_from_the_m5():
    result = _estimate()
    assert result["basis"] == "similar"
    assert result["runtime_hours"] * 60 == pytest.approx(18.5, rel=0.05)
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
