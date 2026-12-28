from __future__ import annotations

import json
from pathlib import Path

from scripts import measure_this_mac as mac
from scripts import measure_this_pc as pc
from scripts import import_hardware_measurement as measurement_import


MAC_HEALTHY = {
    "approx_free_memory_gb": 20.0,
    "swap_used_mb": 0.0,
    "cpu_percent": 4.0,
    "power_source": "ac",
    "low_power_mode": False,
    "thermal_warning": False,
}

PC_HEALTHY = {
    "memory_available_gb": 32.0,
    "swap_used_gb": 0.0,
    "cpu_percent": 3.0,
    "gpu_percent": 1.0,
    "gpu_memory_used_mib": 400.0,
    "gpu_memory_total_mib": 24_576.0,
    "gpu_temperature_c": 38.0,
    "compute_process_count": 0,
}


def test_mac_preflight_accepts_a_quiet_powered_machine():
    result = mac.validate_conditions(MAC_HEALTHY, {"chip": "Apple M1 Ultra", "gpu_cores": 64})
    assert result["accepted"]
    assert result["blockers"] == []
    assert result["thresholds"]["maximum_relative_spread"] == 0.05


def test_mac_preflight_rejects_pressure_contention_and_power_caps():
    result = mac.validate_conditions({
        **MAC_HEALTHY,
        "approx_free_memory_gb": 1.0,
        "swap_used_mb": 2_048.0,
        "cpu_percent": 70.0,
        "low_power_mode": True,
        "thermal_warning": True,
    })
    assert not result["accepted"]
    assert len(result["blockers"]) == 5


def test_mac_postflight_rejects_unstable_repeats():
    preflight = mac.validate_conditions(MAC_HEALTHY)
    result = mac.validate_summary({
        "gemm_fp16_gflops_spread": 0.051,
        "gemm_fp32_gflops_spread": 0.01,
    }, preflight)
    assert not result["accepted"]
    assert result["stage"] == "postflight"
    assert any("5.1%" in reason for reason in result["blockers"])


def test_mac_preflight_refuses_unknown_gpu_core_count():
    result = mac.validate_conditions(MAC_HEALTHY, {"chip": "Apple M1 Ultra", "gpu_cores": None})
    assert not result["accepted"]
    assert any("core count" in reason for reason in result["blockers"])


def test_pc_preflight_accepts_an_idle_cool_gpu():
    result = pc.validate_conditions(PC_HEALTHY)
    assert result["accepted"]
    assert result["blockers"] == []


def test_pc_preflight_rejects_busy_hot_or_shared_gpu():
    result = pc.validate_conditions({
        **PC_HEALTHY,
        "gpu_percent": 60.0,
        "gpu_temperature_c": 85.0,
        "compute_process_count": 1,
    })
    assert not result["accepted"]
    assert len(result["blockers"]) == 3


def test_pc_power_unavailable_is_disclosed_without_losing_throughput():
    preflight = pc.validate_conditions(PC_HEALTHY)
    result = pc.validate_summary({"gemm_fp16_gflops_spread": 0.01}, preflight,
                                 {"available": False})
    assert result["accepted"]
    assert any("power was unavailable" in note for note in result["cautions"])
    assert result["eligible_metrics"] == {"throughput": True, "energy": False}


def test_pc_energy_requires_enough_matched_power_samples():
    preflight = pc.validate_conditions(PC_HEALTHY)
    result = pc.validate_summary({"gemm_fp16_gflops_spread": 0.01}, preflight,
                                 {"available": True, "samples": 8})
    assert result["eligible_metrics"] == {"throughput": True, "energy": True}


def test_output_can_be_a_directory_or_an_exact_json_path(tmp_path: Path):
    directory_destination = mac._destination(str(tmp_path), "apple-m1-ultra")
    assert directory_destination.parent == tmp_path
    assert directory_destination.name.startswith("measurement-apple-m1-ultra-")

    exact = tmp_path / "result.json"
    assert pc._destination(str(exact), "nvidia") == exact


def test_launchers_are_self_contained_and_preflight_before_gpu_download():
    root = Path(__file__).parents[1]
    mac_launcher = (root / "scripts" / "measure_mac.command").read_text()
    pc_launcher = (root / "scripts" / "measure_pc.ps1").read_text()

    assert "UV_UNMANAGED_INSTALL" in mac_launcher
    assert "--check-only" in mac_launcher
    assert mac_launcher.index("--check-only") < mac_launcher.index("mlx==0.32.2")
    assert "UV_UNMANAGED_INSTALL" in pc_launcher
    assert "--check-only" in pc_launcher
    assert pc_launcher.index("--check-only") < pc_launcher.index("--torch-backend auto")
    # Pasted through `irm | iex`, an `exit` would close the user's window.
    assert "exit " not in pc_launcher
    assert "--result-path-file" in pc_launcher
    assert "Get-CimInstance Win32_VideoController" in pc_launcher
    assert "windows-inventory-only" in pc_launcher


def _accepted_payload() -> dict:
    return {
        "schema": "ai-energy-hardware-measurement-v1",
        "measurement_id": "11111111-1111-4111-8111-111111111111",
        "status": "accepted",
        "device": "Apple M1 Ultra",
        "stack": "mlx-0.32.2_macos-15.0",
        "observed_at": "2026-09-05T12:00:00+00:00",
        "context": {"captured_at": "2026-09-05T12:00:00+00:00"},
        "validation": {
            "accepted": True,
            "eligible_metrics": {"throughput": True, "energy": False},
        },
        "measurements": [
            {"name": "gemm", "dtype": "float16", "rate": 10_000.0},
        ],
    }


def test_accepted_standalone_result_imports_into_baseline_history(tmp_path: Path):
    source = tmp_path / "accepted.json"
    source.write_text(json.dumps(_accepted_payload()))
    database = tmp_path / "baselines.sqlite"

    run_id, state = measurement_import.import_one(source, database)

    assert run_id == 1
    assert state["device"] == "Apple M1 Ultra"
    assert state["run_count"] == 1
    assert not state["established"]


def test_rejected_standalone_result_cannot_be_imported(tmp_path: Path):
    payload = _accepted_payload()
    payload["status"] = "rejected"
    payload["validation"]["accepted"] = False
    payload["validation"]["blockers"] = ["machine was busy"]
    source = tmp_path / "rejected.json"
    source.write_text(json.dumps(payload))

    import pytest
    with pytest.raises(ValueError, match="machine was busy"):
        measurement_import.import_one(source, tmp_path / "baselines.sqlite")


def test_same_measurement_file_cannot_count_as_three_runs(tmp_path: Path):
    source = tmp_path / "accepted.json"
    source.write_text(json.dumps(_accepted_payload()))
    database = tmp_path / "baselines.sqlite"
    measurement_import.import_one(source, database)

    import pytest
    with pytest.raises(ValueError, match="already imported"):
        measurement_import.import_one(source, database)


POWER_LOG = """Machine model: Mac14,2

*** Sampled system activity (Wed Dec  9 10:00:00 2026 +0000) (1001.20ms elapsed) ***

**** Processor usage ****
CPU Power: 2000 mW
GPU Power: 8000 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 10000 mW

*** Sampled system activity (Wed Dec  9 10:00:01 2026 +0000) (1000.80ms elapsed) ***

CPU Power: 3000 mW
GPU Power: 9000 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 12000 mW

*** Sampled system activity (Wed Dec  9 10:05:00 2026 +0000) (1000.00ms elapsed) ***

CPU Power: 500 mW
GPU Power: 100 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 600 mW
"""


def test_power_log_is_parsed_and_averaged_per_phase():
    samples = mac.parse_power_log(POWER_LOG)
    assert [s["combined"] for s in samples] == [10.0, 12.0, 0.6]
    start = samples[0]["time"]
    phases = mac.power_by_phase(samples, [
        {"name": "sustained", "start": start, "end": start + 1},
        {"name": "idle", "start": start + 299, "end": start + 301},
        {"name": "empty", "start": start + 1000, "end": start + 1001},
    ])
    assert phases[0] == {"phase": "sustained", "samples": 2, "cpu_watts": 2.5,
                         "gpu_watts": 8.5, "ane_watts": 0.0, "combined_watts": 11.0}
    assert phases[1]["combined_watts"] == 0.6
    assert len(phases) == 2


def test_power_is_attached_to_a_finished_result(tmp_path: Path):
    samples = mac.parse_power_log(POWER_LOG)
    result = tmp_path / "result.json"
    result.write_text(json.dumps({
        "schema": "ai-energy-hardware-bundle-v1",
        "sustained": {"steady_gflops": 5500.0},
        "phases": [{"name": "sustained", "start": samples[0]["time"],
                    "end": samples[1]["time"]}],
    }))
    log = tmp_path / "power.txt"
    log.write_text(POWER_LOG)

    power = mac.attach_power(log, result)

    assert power["sustained_gflops_per_watt"] == 500.0
    assert json.loads(result.read_text())["power"]["samples"] == 3


def test_sustained_summary_finds_throttling():
    samples = [{"elapsed_seconds": 10.0 * i, "gflops": rate}
               for i, rate in enumerate([100, 100, 98, 85, 84, 83, 82, 82, 82], 1)]
    summary = mac.summarise_sustained(samples, 2048)
    assert summary["peak_gflops"] == 100
    assert summary["steady_gflops"] == 82
    assert summary["retention_percent"] == 82.0
    assert summary["time_to_90_percent_seconds"] == 40.0


def test_full_measurement_imports_three_runs_and_establishes_a_baseline(tmp_path: Path):
    runs = []
    for index in range(3):
        run = _accepted_payload()
        run["observed_at"] = f"2026-12-09T10:0{index}:00+00:00"
        run["measurements"] = [
            {"name": "gemm", "dtype": "float16", "rate": 10_000.0 + index},
            {"name": "decode", "dtype": "4bit", "rate": 40.0 + index},
        ]
        runs.append(run)
    rejected = _accepted_payload()
    rejected["status"] = "rejected"
    source = tmp_path / "bundle.json"
    source.write_text(json.dumps({
        "schema": "ai-energy-hardware-bundle-v1",
        "runs": [*runs, rejected],
        "sustained": {"steady_gflops": 9000.0},
        "power": None,
    }))
    database = tmp_path / "baselines.sqlite"

    run_id, state = measurement_import.import_one(source, database)

    assert run_id == 3
    assert state["established"]
    assert state["metrics"]["decode_tokens_per_second"]["median"] == 41.0
    from hardware import baseline_store
    latest = baseline_store.history("Apple M1 Ultra", path=database)[0]
    assert latest["sustained"]["steady_gflops"] == 9000.0


def test_an_interrupted_measurement_is_retried_and_the_steadiest_kept():
    results = iter([
        {"rate": 9200.0, "relative_spread": 0.127},
        {"rate": 10480.0, "relative_spread": 0.007},
        {"rate": 99999.0, "relative_spread": 0.001},
    ])
    kept = mac.steady(lambda: next(results))
    assert kept["rate"] == 10480.0
    assert kept["attempts"] == 2


def test_a_measurement_that_never_settles_stops_after_three_tries():
    calls = []

    def noisy():
        calls.append(1)
        return {"rate": 300.0 + len(calls), "relative_spread": 0.2 - len(calls) / 100}

    kept = mac.steady(noisy)
    assert len(calls) == mac.MAX_ATTEMPTS
    assert kept["relative_spread"] == 0.2 - 3 / 100


def test_pc_windows_page_file_and_desktop_gpu_use_are_only_notes():
    busy = {**PC_HEALTHY, "swap_used_gb": 6.0, "compute_process_count": 2}
    on_windows = pc.validate_conditions(busy, windows=True)
    assert on_windows["accepted"]
    assert len(on_windows["cautions"]) == 2
    assert not pc.validate_conditions(busy, windows=False)["accepted"]


def test_pc_rejects_a_laptop_on_battery_or_a_full_disk():
    result = pc.validate_conditions(
        {**PC_HEALTHY, "on_battery": True, "storage_free_gb": 4.0})
    assert not result["accepted"]
    assert len(result["blockers"]) == 2


def test_pc_power_is_split_by_phase_and_paired_with_the_steady_rate():
    readings = [{"time": float(t), "watts": 300.0 if t < 100 else 250.0,
                 "temperature_c": 60.0 + t / 10, "sm_clock_mhz": 2500.0 if t < 100 else 2200.0}
                for t in range(0, 300)]
    phases = [{"name": "speed", "start": 0.0, "end": 99.0},
              {"name": "sustained", "start": 100.0, "end": 299.0}]
    by_phase = pc.power_by_phase(readings, phases)
    assert [entry["phase"] for entry in by_phase] == ["speed", "sustained"]
    assert by_phase[0]["board_watts"] == 300.0
    paired = pc.sustained_power(readings, phases[1], {"steady_gflops": 50_000.0})
    assert paired["steady_board_watts"] == 250.0
    assert paired["sustained_gflops_per_watt"] == 200.0
    assert paired["steady_sm_clock_mhz"] == 2200.0


def test_pc_bundle_report_shows_the_card_model_and_long_test():
    run = {"status": "accepted", "summary": {"gemm_fp16_gflops": 80_000.0},
           "power": {"available": True, "median_watts": 280.0},
           "cpu": {"rate": 900.0},
           "model": {"available": True, "runs": [
               {"prefill_tps": 9000.0, "decode_tps": 120.0}]}}
    text = pc.bundle_report({
        "runs": [run], "accepted_runs": 1, "required_runs": 3,
        "device_units": {"name": "NVIDIA GeForce RTX 4070",
                         "streaming_multiprocessors": 46, "total_memory_gb": 12.9},
        "host": {"cpu": {"name": "Intel Core i7"}},
        "sustained": {"peak_gflops": 80_000.0, "steady_gflops": 76_000.0,
                      "retention_percent": 95.0},
        "power": {"steady_board_watts": 270.0, "sustained_gflops_per_watt": 281.5},
    })
    assert "RTX 4070" in text and "46 SMs" in text
    assert "Decode (median)" in text and "120.0" in text
    assert "95.0% of peak" in text
    assert "281.5 GFLOP/s per watt" in text


def test_pc_cpu_load_does_not_reject_a_run_inside_the_full_measurement():
    # The full run's own power logging keeps the CPU busy on Windows.
    busy = {**PC_HEALTHY, "cpu_percent": 39.0}
    assert not pc.validate_conditions(busy)["accepted"]
    inside = pc.validate_conditions(busy, inside_full_run=True)
    assert inside["accepted"]
    assert any("39%" in note for note in inside["cautions"])


def _quiet_check(monkeypatch, readings, **changes):
    """Run the wait against made-up CPU readings and a made-up clock."""
    clock = [0.0]
    looks = iter(readings)
    monkeypatch.setattr(mac.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mac.time, "sleep",
                        lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(mac, "host_conditions", lambda: {
        **MAC_HEALTHY, **changes, "cpu_percent": next(looks)})
    _, preflight = mac.wait_until_quiet({"chip": "Apple M5", "gpu_cores": 10}, 2)
    return preflight["accepted"], clock[0]


def test_mac_waits_for_a_busy_cpu_and_needs_two_quiet_looks(monkeypatch):
    assert _quiet_check(monkeypatch, [4.0]) == (True, 0.0)
    assert _quiet_check(monkeypatch, [33.0, 10.0, 40.0, 10.0, 9.0]) == (True, 80.0)


def test_mac_still_refuses_when_the_cpu_never_settles(monkeypatch):
    assert _quiet_check(monkeypatch, [33.0] * 50) == (False, 120.0)


def test_mac_does_not_wait_for_a_problem_only_the_user_can_fix(monkeypatch):
    assert _quiet_check(monkeypatch, [33.0] * 5, low_power_mode=True) == (False, 0.0)
