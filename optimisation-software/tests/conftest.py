"""Settings for every test."""
from urllib.parse import urlsplit

import pytest
import requests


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
    monkeypatch.setenv("GB_WIND_COPY", str(tmp_path / "wind.json"))
    monkeypatch.setenv("GB_BIG_WIND_COPY", str(tmp_path / "big-wind.json"))
    monkeypatch.setenv("FORECAST_RECORD", str(tmp_path / "forecasts.sqlite"))


@pytest.fixture(autouse=True)
def _own_runs(tmp_path, monkeypatch):
    """Nor must training runs on it, which correct its estimates."""
    monkeypatch.setenv("TRAINING_RUNS", str(tmp_path / "runs"))


@pytest.fixture(autouse=True)
def _own_controller(tmp_path, monkeypatch):
    """Nor may a controller that is running on it."""
    monkeypatch.setenv("CONTROL_STORE", str(tmp_path / "control.sqlite"))


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    """Tests must pass when an outside service is down or slow."""
    ask = requests.Session.request

    def only_this_computer(self, method, url, *args, **kwargs):
        if urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
            raise requests.ConnectionError(f"tests do not use the internet: {url}")
        return ask(self, method, url, *args, **kwargs)
    monkeypatch.setattr(requests.Session, "request", only_this_computer)
