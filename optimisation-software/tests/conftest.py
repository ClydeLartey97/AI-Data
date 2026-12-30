"""Settings for every test."""
import pytest


@pytest.fixture(autouse=True)
def _own_scans(tmp_path, monkeypatch):
    """Scans of the computer running the tests must not change the results."""
    monkeypatch.setenv("HARDWARE_SCANS", str(tmp_path / "scans.json"))
    monkeypatch.setenv("SHARED_HARDWARE_SCANS", str(tmp_path / "shared-scans.json"))


@pytest.fixture(autouse=True)
def _own_prices(tmp_path, monkeypatch):
    """Nor may tests read or change the copy of published prices."""
    monkeypatch.setenv("GB_DAY_AHEAD_COPY", str(tmp_path / "day-ahead.json"))
    monkeypatch.setenv("GB_DEMAND_COPY", str(tmp_path / "demand.json"))


@pytest.fixture(autouse=True)
def _own_runs(tmp_path, monkeypatch):
    """Nor must training runs on it, which correct its estimates."""
    monkeypatch.setenv("TRAINING_RUNS", str(tmp_path / "runs"))


@pytest.fixture(autouse=True)
def _own_controller(tmp_path, monkeypatch):
    """Nor may a controller that is running on it."""
    monkeypatch.setenv("CONTROL_STORE", str(tmp_path / "control.sqlite"))
