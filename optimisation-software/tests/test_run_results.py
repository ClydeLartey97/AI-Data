"""What finished runs cost, what waiting saved, and what they teach the next
estimate."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from core import store
from hardware import saved
from training import learned, results, runs

HOUR = 3600.0
NOON = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
START = NOON.timestamp()
MAC = saved.SavedDevice("mac", "Mac", "m5", 1, memory_gb=16.0, source="detected")
SETUP = next(item for item in saved.EXAMPLE_SETUPS if item.id == "example-small")
DATA = next(item for item in saved.EXAMPLE_DATASETS if item.id == "example-music")


def _run(prices, sections=2, **more):
    return {"created": START, "prices": prices, "currency": "GBP", "pue": 1.0,
            "market": "GB", "sections": [{}] * sections, **more}


@pytest.fixture(autouse=True)
def _own_prices(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "grid.sqlite")


def _segments(*starts, joules=3.6e6, seconds=1800.0):
    """Half an hour of 1 kWh at each start."""
    return [[START + at * HOUR, START + at * HOUR + seconds, joules] for at in starts]


DAY = [[START + n * HOUR, price] for n, price in enumerate([200, 100, 50, -20])]


def test_the_saving_is_against_the_same_work_done_at_once():
    found = results.money(_run(DAY), _segments(2, 3))
    assert found["cost"] == pytest.approx((50 - 20) / 1000)
    # Back to back from the start, both half hours are in the first hour.
    assert found["cost_now"] == pytest.approx(2 * 200 / 1000)
    assert found["saved"] == pytest.approx(0.37)
    assert found["average_price"] == pytest.approx(15)
    assert (found["waited"], found["estimated"], found["stored"]) == (True, False, False)


def test_waiting_can_cost_more():
    rising = [[START, 50], [START + HOUR, 100]]
    assert results.money(_run(rising), _segments(1))["saved"] == pytest.approx(-0.05)


def test_a_run_that_did_not_wait_saves_nothing():
    found = results.money(_run(DAY, sections=1), _segments(0, 1))
    assert not found["waited"] and found["saved"] == 0
    assert found["cost"] == found["cost_now"] == pytest.approx(0.3)


def test_sections_that_follow_on_from_each_other_are_not_a_wait():
    found = results.money(_run(DAY, sections=3), _segments(0, 0.5, 1))
    assert not found["waited"] and found["saved"] == 0


def test_a_pause_between_sections_is_a_wait():
    assert results.money(_run(DAY), _segments(0, 3))["waited"]


def test_loading_again_after_a_pause_is_only_counted_in_the_real_cost():
    found = results.money(_run(DAY), _segments(2, 3), restart_joules=0.72e6)
    assert found["cost"] == pytest.approx(0.03)
    assert found["cost_now"] == pytest.approx(0.4 * 0.9)


def test_a_missing_price_is_not_guessed():
    short = DAY[:2]
    found = results.money(_run(short), _segments(5))
    assert found["cost"] is None and found["saved"] is None
    assert found["cost_now"] == pytest.approx(0.2)
    assert results.money(_run(short), []) is None


def test_stored_prices_fill_hours_with_no_published_price():
    store.write_day("GB", NOON.date(), [store.Row(
        NOON + timedelta(minutes=30 * n), None, 40.0) for n in range(20)])
    found = results.money(_run(DAY[:2]), _segments(5))
    assert found["cost"] == pytest.approx(0.04) and found["stored"]
    assert not found["estimated"]
    # A published price is used first, and a forecast only when there is no other.
    forecast = [*DAY[:2], [START + 5 * HOUR, 999.0, True], [START + 30 * HOUR, 80.0, True]]
    assert results.money(_run(forecast), _segments(5))["cost"] == pytest.approx(0.04)
    late = results.money(_run(forecast), _segments(30))
    assert late["cost"] == pytest.approx(0.08) and late["estimated"]


def test_looking_for_stored_prices_does_not_make_a_file():
    results.money(_run(DAY[:1]), _segments(5))
    assert not store.DB_PATH.exists()


def test_totals_leave_out_what_is_not_known():
    whole = results.money(_run(DAY), _segments(2, 3))
    unpriced = results.money(_run(DAY), _segments(9))
    rows = [{"currency": "GBP", "money": money}
            for money in (whole, whole, unpriced, None)]
    total, = results.totals(rows)
    assert (total["runs"], total["no_price"], total["no_energy"]) == (2, 1, 1)
    assert total["saved"] == pytest.approx(0.74)
    assert total["cost_now"] - total["cost"] == pytest.approx(total["saved"])
    assert results.totals([]) == []


# ---- learning from them

def _finish(name, time=1.0, power=1.0, setup=SETUP, device=MAC, status="finished",
            when=0.0, trainer=learned.TRAINER):
    """A finished run that took this many times its estimate."""
    plain = saved.estimate(device, setup, DATA, learn=False)
    stages = runs._stages(plain)
    folder = learned.root() / name
    folder.mkdir(parents=True)
    runs._write(folder / "run.json", {
        "device": device.description, "setup": setup.stored(),
        "data": DATA.stored(), "stages": stages, "trainer": trainer})
    runs._write(folder / "state.json", {
        "status": status, "finished": START + when, "stages": {
            row["label"]: {"seconds": row["seconds"] * time, "joules":
                           None if power is None else row["joules"] * time * power}
            for row in stages}})


def _next(**changes):
    return saved.estimate(MAC, replace(SETUP, **changes), DATA)


def _ratio(found):
    plain = saved.estimate(MAC, SETUP, DATA, learn=False)
    return (found["runtime_hours"] / plain["runtime_hours"],
            found["it_power_kw"] / plain["it_power_kw"])


def test_finished_runs_correct_the_next_estimate():
    assert _next()["learned"] is None
    _finish("run-0", 1.2, 1.1)
    assert _ratio(_next()) == (1, 1) and not _next()["learned"]["applied"]
    for number in (1, 2):
        _finish(f"run-{number}", 1.2, 1.1)
    found = _next()
    # Three runs that agree move it most of the way.
    time, power = _ratio(found)
    assert 1.18 < time < 1.2 and 1.07 < power < 1.1
    assert found["learned"]["runs"] == found["learned"]["power_runs"] == 3
    assert found["learned"]["applied"]
    assert sum(row["share"] for row in found["section_profile"]) == pytest.approx(1)
    # Another dataset with the same model learns from them too.
    other = replace(DATA, id="other", examples=50_000)
    assert saved.estimate(MAC, SETUP, other)["learned"]["runs"] == 3


def test_runs_by_a_slower_trainer_teach_nothing():
    for number in range(4):
        _finish(f"run-{number}", time=1.5, trainer=learned.TRAINER - 1)
    assert _next()["learned"] is None


def test_what_is_learned_does_not_build_on_itself():
    """Runs are compared with the uncorrected estimate, so the correction
    settles and does not grow with each run."""
    for number in range(8):
        _finish(f"run-{number}", 1.2, when=number)
        assert _ratio(_next())[0] <= 1.2 + 1e-9
    assert _ratio(_next())[0] == pytest.approx(1.2, abs=0.005)


def test_runs_that_disagree_change_nothing():
    for number, ratio in enumerate((0.9, 1.12, 1.05, 0.96, 1.02)):
        _finish(f"run-{number}", ratio)
    found = _next()
    assert _ratio(found)[0] == 1 and found["learned"]["applied"]


def test_one_odd_run_cannot_move_it_far():
    _finish("odd", 30.0, 30.0)
    assert _ratio(_next()) == (1, 1)
    _finish("run", when=1)
    assert _ratio(_next()) == (1, 1)
    for number in range(4):
        _finish(f"run-{number}", 1.1, 1.0, when=number + 2)
    time, power = _ratio(_next())
    assert 1.07 < time < 1.1 and power == pytest.approx(1)


def test_only_the_latest_runs_count():
    for number in range(12):
        _finish(f"old-{number}", 1.5, when=number)
    for number in range(learned.MOST_RUNS):
        _finish(f"new-{number}", 0.9, when=100 + number)
    assert _ratio(_next())[0] == pytest.approx(0.9, abs=0.005)
    assert _next()["learned"]["runs"] == learned.MOST_RUNS


def test_runs_of_other_methods_and_devices_are_left_out():
    _finish("method", 1.5, setup=replace(SETUP, method="fine_tuning"))
    _finish("device", 1.5, device=replace(MAC, accelerator="m5-max"))
    _finish("stopped", 1.5, status="stopped")
    _finish("short", 0.01)
    (learned.root() / "broken").mkdir()
    (learned.root() / "broken" / "state.json").write_text("{")
    assert _next()["learned"] is None


def test_other_models_count_only_where_models_have_been_compared():
    gpu = replace(MAC, accelerator="h100-sxm")
    other = replace(SETUP, model="smollm2-360m", passes=100)  # over a minute on it
    for number in range(3):
        for device in (MAC, gpu):
            _finish(f"{device.accelerator}-{number}", 1.2, device=device, setup=other)
    found = _next()["learned"]
    assert found["every_model"] and found["runs"] == 3 and found["time"] > 1.18
    assert saved.estimate(gpu, SETUP, DATA)["learned"] is None
    same = saved.estimate(gpu, other, DATA)["learned"]
    assert not same["every_model"] and same["runs"] == 3


def test_longer_text_than_expected_is_not_taken_for_a_slow_device():
    longer = replace(DATA, tokens_each=DATA.tokens_each * 1.5)
    slower = (saved.estimate(MAC, SETUP, longer)["runtime_hours"]
              / saved.estimate(MAC, SETUP, DATA)["runtime_hours"])
    assert slower > 1.4
    for number in range(3):
        _finish(f"run-{number}", slower)
        path = learned.root() / f"run-{number}" / "state.json"
        runs._write(path, {**json.loads(path.read_text()), "tokens":
                           longer.tokens_each * longer.examples * SETUP.passes})
    assert _ratio(_next())[0] == pytest.approx(1, abs=0.02)


def test_waiting_for_data_is_not_taken_for_a_slow_device():
    for number in range(3):
        _finish(f"run-{number}")
        path = learned.root() / f"run-{number}" / "state.json"
        state = json.loads(path.read_text())
        state["stages"]["training, pass 1"]["seconds"] += 500
        runs._write(path, {**state, "data_seconds": 500.0})
    assert _ratio(_next())[0] == pytest.approx(1)


def test_a_run_with_no_energy_reading_only_corrects_the_time():
    for number in range(3):
        _finish(f"run-{number}", 1.2, None)
    assert _ratio(_next()) == pytest.approx((1.19, 1.0), abs=0.01)
    assert _next()["learned"]["power_runs"] == 0


def test_power_stays_within_what_the_chip_can_draw():
    for number in range(3):
        _finish(f"run-{number}", 1.0, 2.0)
    assert _next()["it_power_kw"] <= MAC.chip.tdp_watts / 1000 + 1e-12


def test_a_run_that_finishes_is_noticed(tmp_path):
    _finish("run", 1.2, status="running")
    assert _next()["learned"] is None
    path = learned.root() / "run" / "state.json"
    state = json.loads(path.read_text())
    runs._write(path, {**state, "status": "finished"})
    assert _next()["learned"]["runs"] == 1
