"""The desktop button shows the current pages, not the ones from when it was first opened."""
import os

import pytest

from scripts import launch


@pytest.fixture
def running(tmp_path, monkeypatch):
    """A server on port 8767 that the launcher started at time 1000."""
    runtime = tmp_path / ".runtime"
    runtime.mkdir()
    (runtime / "server.pid").write_text("4321")
    (runtime / "server.port").write_text("8767")
    os.utime(runtime / "server.pid", (1000, 1000))
    page = tmp_path / "app" / "page.html"
    page.parent.mkdir()
    page.write_text("page")
    monkeypatch.setattr(launch, "PROJECT", tmp_path)
    monkeypatch.setattr(launch, "RUNTIME", runtime)
    seen = {"command": "python -m app.serve --port 8767 --no-open", "page": page}

    class Reply:
        @property
        def stdout(self):
            return seen["command"]

    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: Reply())
    return seen


def changed(path, when):
    os.utime(path, (when, when))


def test_a_server_older_than_the_pages_is_restarted(running):
    changed(running["page"], 2000)
    assert launch.outdated(8767) == 4321


def test_a_server_newer_than_the_pages_is_kept(running):
    changed(running["page"], 500)
    assert launch.outdated(8767) is None


def test_a_change_the_server_does_not_load_needs_no_restart(running, tmp_path):
    changed(running["page"], 500)
    for name in ("tests/test_x.py", "data/x.html", "app/build/x.html", "app/notes.md"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        changed(path, 2000)
    assert launch.outdated(8767) is None


def test_only_a_server_this_launcher_started_is_stopped(running):
    changed(running["page"], 2000)
    assert launch.outdated(8766) is None
    running["command"] = "some other program"
    assert launch.outdated(8767) is None
