"""Control page and its API. Changes must only come from this app's own page."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pytest

from app import control
from control.cluster import Power
from control.controller import Controller
from control.simulated import EXAMPLE_GPUS, SimulatedCluster, example_jobs
from control.store import Store
from tests.test_server import local_server  # noqa: F401


@pytest.fixture(autouse=True)
def store_path(monkeypatch, tmp_path):
    path = tmp_path / "control.sqlite"
    monkeypatch.setenv("CONTROL_STORE", str(path))
    return path


def _controller(path, mode="approve"):
    now = datetime.now(timezone.utc)
    cluster = SimulatedCluster(EXAMPLE_GPUS, example_jobs(now - timedelta(hours=1)))
    return now, Controller(cluster, Store(path), mode=mode, limit_kw=72.0,
                           idle_gpu_kw=Power(1.53, 0.3, 1.0).idle)


def _call(url, body=None, **headers):
    request = urllib.request.Request(
        url, None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_nothing_is_connected_until_a_controller_has_run(store_path):
    assert control.status() == {"connected": False}
    assert not store_path.exists()
    with pytest.raises(ValueError, match="no controller"):
        control.set_limit({"limit_kw": 10, "hours": 1})


def test_approving_and_limits_reach_the_controller(store_path, local_server):  # noqa: F811
    now, controller = _controller(store_path)
    controller.tick(now)
    base = f"{local_server}/api/v1/control"
    code, body = _call(base)
    assert code == 200 and body["connected"] and body["running"]
    ids = [row["id"] for row in body["waiting"]]
    assert ids and body["status"]["gpus_busy"] == 0

    assert _call(f"{base}/answer", {"ids": ids, "approve": True}) \
        == (201, {"answered": len(ids)})
    controller.tick(now + timedelta(seconds=30))
    status = controller.tick(now + timedelta(seconds=60))
    assert status["gpus_busy"] > 0

    code, made = _call(f"{base}/limit", {"limit_kw": 30, "hours": 1})
    assert code == 201
    later = datetime.now(timezone.utc) + timedelta(seconds=1)
    assert controller.limit(later) == 30
    assert _call(f"{base}/limit/cancel", {"id": made["id"]}) \
        == (201, {"cancelled": True})
    assert controller.limit(later) == 72


@pytest.mark.parametrize("headers", [
    {"Origin": "https://example.com"}, {"Origin": "null"},
    {"Host": "example.com"}, {"Host": "localhost.example.com:80"}])
def test_other_websites_cannot_send_changes(store_path, local_server, headers):  # noqa: F811
    now, controller = _controller(store_path)
    controller.tick(now)
    waiting = control.status()["waiting"]
    code, _ = _call(f"{local_server}/api/v1/control/answer",
                    {"ids": [waiting[0]["id"]], "approve": True}, **headers)
    assert code == 403
    assert control.status()["waiting"] == waiting


def test_the_app_can_send_changes_from_its_own_address():
    assert control.same_site("localhost:8765", "http://localhost:8765")
    assert control.same_site("[::1]:8765", None)
    assert not control.same_site("localhost:8765", "http://localhost:9999")
    assert not control.same_site(None, None)


@pytest.mark.parametrize("path, body", [
    ("answer", {"ids": "all", "approve": True}),
    ("answer", {"ids": [1], "approve": "yes"}),
    ("answer", {"ids": [True], "approve": True}),
    ("limit", {"limit_kw": -1, "hours": 1}),
    ("limit", {"limit_kw": 10}),
    ("limit", {"limit_kw": "10", "hours": 1}),
    ("limit/cancel", {"id": "1"}),
    ("limit", [])])
def test_bad_changes_are_refused(store_path, local_server, path, body):  # noqa: F811
    Store(store_path).close()
    code, answer = _call(f"{local_server}/api/v1/control/{path}", body)
    assert code == 400 and answer["error"]


def test_a_quiet_controller_is_shown_as_stopped(store_path, monkeypatch):
    now, controller = _controller(store_path, "watch")
    controller.tick(now)
    monkeypatch.setattr(control, "_now", lambda: now + timedelta(hours=1))
    assert control.status()["running"] is False


def test_the_example_day_adds_up():
    day = control.example({"cut": ["30"], "from": ["16"], "hours": ["3"]})
    for point in day["points"]:
        assert sum(point["groups"].values()) == pytest.approx(
            point["power_kw"], abs=0.05)
    assert day["summary"]["jobs_sent"] == 75
    for bad in ({"cut": ["x"]}, {"cut": ["nan"]}, {"from": ["99"]}):
        with pytest.raises(ValueError):
            control.example(bad)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_page_script_is_valid():
    page = control.render()
    assert "__" not in re.sub(r"__proto__", "", page.split("<main>")[1])
    for script in re.findall(r"<script>(.*?)</script>", page, re.S):
        done = subprocess.run(["node", "--check", "-"], input=script,
                              capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, done.stderr
