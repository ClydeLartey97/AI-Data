"""Settings for every test."""
import pytest


@pytest.fixture(autouse=True)
def _own_scans(tmp_path, monkeypatch):
    """Scans of the computer running the tests must not change the results."""
    monkeypatch.setenv("HARDWARE_SCANS", str(tmp_path / "scans.json"))
    monkeypatch.setenv("SHARED_HARDWARE_SCANS", str(tmp_path / "shared-scans.json"))
