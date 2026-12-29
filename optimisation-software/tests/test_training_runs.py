"""Training runs follow their plan, record what they used and explain failures."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from hardware import saved
from tests.practice_trainer import Trainer
from training import files, runs
from training.worker import Stopped, Worker

# Picked by id, because devices saved on this computer are listed too.
MAC = next(item for item in saved.available(
    [{"catalog_key": "m5", "count": 1, "memory_gb": 16.0}])
    if item.id == "detected-1")
SETUP = next(item for item in saved.EXAMPLE_SETUPS if item.id == "example-small")
DATA = next(item for item in saved.EXAMPLE_DATASETS if item.id == "example-music")
LINK = {"dataset": "a/b", "config": "default", "split": "train", "columns": ["q", "a"]}
ESTIMATE = saved.estimate(MAC, SETUP, DATA)


@pytest.fixture(autouse=True)
def _own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINING_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("TRAINING_FILES", str(tmp_path / "files"))
    monkeypatch.setenv("TRAINING_TRAINER", "tests.practice_trainer:Trainer")


class Clock:
    """Time that moves only when the worker sleeps, or a step takes a while."""

    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Meter:
    """10 W of GPU and 2 W of CPU, all the time."""

    def __init__(self, clock):
        self.clock = clock

    def read(self):
        return {"cpu": 2 * self.clock(), "gpu": 10 * self.clock()}


def _worker(tmp_path, sections, prices=((0, 100.0),), step=1.0):
    clock, folder = Clock(), tmp_path / "runs" / "one"
    folder.mkdir(parents=True)
    runs._write(folder / "run.json", {
        "id": "one", "job_id": "music", "created": clock.now,
        "setup": SETUP.stored(), "data": DATA.stored(), "device": "M5",
        "sections": sections, "stages": runs._stages(ESTIMATE),
        "tokens": ESTIMATE["tokens"], "prices": [list(row) for row in prices],
        "currency": "GBP", "pue": 1.2})

    class Timed(Trainer):
        def train(self, number, index):
            clock.now += step
            return super().train(number, index)

        def test(self, number, index):
            clock.now += step
            return super().test(number, index)

    worker = Worker(folder, Timed(None, None), Meter(clock), clock, clock, clock.sleep)
    return worker, clock, folder


def test_stage_estimates_add_up_to_the_job():
    stages = runs._stages(ESTIMATE)
    assert sum(row["seconds"] for row in stages) == pytest.approx(
        ESTIMATE["runtime_hours"] * 3600)
    assert sum(row["joules"] for row in stages) == pytest.approx(
        ESTIMATE["runtime_hours"] * 3.6e6 * ESTIMATE["it_power_kw"])


def test_a_run_does_every_step_once_and_measures_it(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    worker.work()
    steps = [event for event in worker.trainer.events if isinstance(event, tuple)]
    assert len(steps) == len(set(steps)) == 3 * (20 + 4)
    done = runs.summary(folder)
    assert (done["status"], done["progress"], done["pauses"]) == ("finished", 1.0, 0)
    by_label = {row["label"]: row for row in done["stages"]}
    assert by_label["training, pass 2"]["seconds"] == pytest.approx(20)
    assert by_label["training, pass 2"]["joules"] == pytest.approx(240)
    assert by_label["testing, pass 3"]["joules"] == pytest.approx(48)
    assert done["test_losses"] == pytest.approx([3, 1.5, 1])
    assert done["memory_gb"] == 2.5
    assert set(done["samples"]) == {"before", "after"}


def test_it_waits_for_each_section_and_reloads_after_a_long_gap(tmp_path):
    start = 1_000_000.0
    worker, clock, folder = _worker(tmp_path, [
        {"start": start + 600, "until": 0.5}, {"start": start + 7200, "until": 1.0}],
        prices=((0, 200.0), (start + 500, 50.0), (start + 7000, 100.0)))
    worker.work()
    events = worker.trainer.events
    at = events.index("unload")
    assert events[at - 1:at + 2] == ["save", "unload", "resume"]
    done = runs.summary(folder)
    assert done["pauses"] == 1 and clock.now > start + 7200
    # Waiting is not counted as work.
    assert sum(row["seconds"] or 0 for row in done["stages"]) == pytest.approx(72)
    # Cheaper hours were used than the hour it was started in.
    assert 50 < done["money"]["average_price"] < 100
    assert done["money"]["start_price"] == 200
    assert done["money"]["cost"] == pytest.approx(
        72 * 12 * 1.2 / 3.6e9 * done["money"]["average_price"])


def test_sections_that_follow_on_do_not_cause_a_pause(tmp_path):
    start = 1_000_000.0
    worker, _, folder = _worker(tmp_path, [
        {"start": start, "until": 0.3}, {"start": start + 25, "until": 0.6},
        {"start": start + 50, "until": 1.0}])
    worker.work()
    assert runs.summary(folder)["pauses"] == 0


def test_stop_is_noticed_while_waiting(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_600.0, "until": 1.0}])
    runs.stop("one")
    with pytest.raises(Stopped):
        worker.work()


def _wait(status, seconds=15):
    until = time.time() + seconds
    while time.time() < until:
        found = runs.latest()
        if found["status"] == status:
            return found
        time.sleep(0.1)
    raise AssertionError(f"still {found['status']}: {found['message']}")


def _start(sections=None):
    return runs.start("music", MAC, SETUP, DATA, ESTIMATE, sections,
                      [[0, 90.0]], "GBP", 1.2)


def test_a_real_worker_runs_to_the_end():
    assert _start()["status"] == "starting"
    assert _wait("finished")["progress"] == 1.0


def test_one_run_at_a_time_and_stop_ends_it():
    later = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    run = _start([{"start": later, "hours": 0.25}])
    _wait("waiting")
    with pytest.raises(runs.RunError, match="still going"):
        _start()
    runs.stop(run["id"])
    assert _wait("stopped")["message"] == "You stopped it."
    for wrong in ("nothing", "../runs", "", None):
        with pytest.raises(runs.RunError):
            runs.stop(wrong)


def test_a_failed_run_says_why(monkeypatch):
    monkeypatch.setenv("PRACTICE_FAIL", "out of memory")
    _start()
    assert "out of memory" in _wait("failed")["message"]


def test_a_worker_that_vanished_is_not_shown_as_running(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    worker.write(status="running")
    assert runs.summary(folder)["status"] == "failed"


@pytest.mark.parametrize("sections", [
    [], "soon", [{"start": "2026-12-28T01:00:00", "hours": 1}],
    [{"start": "never", "hours": 1}],
    [{"start": "2026-12-28T01:00:00+00:00", "hours": 0}],
    [{"start": "2026-12-28T02:00:00+00:00", "hours": 1},
     {"start": "2026-12-28T01:00:00+00:00", "hours": 1}],
    [{"start": "2090-01-01T00:00:00+00:00", "hours": 1}],
])
def test_bad_plans_are_refused(sections):
    with pytest.raises(runs.RunError):
        _start(sections)


def test_reasons_a_job_cannot_run_here(monkeypatch):
    from dataclasses import replace
    assert runs.problem(MAC, SETUP, DATA) is None
    assert "this computer" in runs.problem(saved.EXAMPLE, SETUP, DATA)
    assert "not fit" in runs.problem(MAC, SETUP, DATA, fits=False)
    assert "fine-tuning" in runs.problem(MAC, replace(SETUP, method="training"), DATA)
    assert "Qwen2.5 0.5B" in runs.problem(MAC, replace(SETUP, model="llama31-8b"), DATA)
    assert "MusicCaps" in runs.problem(MAC, SETUP, replace(DATA, id="saved-1"))
    linked = replace(DATA, id="saved-1", link=LINK)
    assert runs.problem(MAC, SETUP, linked) is None
    assert "100 or fewer" in runs.problem(MAC, replace(SETUP, batch_size=128), linked)
    monkeypatch.delenv("TRAINING_TRAINER")
    monkeypatch.setattr(runs.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runs.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(runs.importlib.util, "find_spec", lambda name: None)
    assert "pip install" in runs.problem(MAC, SETUP, DATA)
    monkeypatch.setattr(runs.importlib.util, "find_spec", lambda name: name)
    assert "1,003 MB" in runs.problem(MAC, SETUP, DATA)


def test_a_run_is_refused_when_memory_is_short(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(runs, "problem", lambda *_: None)
    monkeypatch.delenv("TRAINING_TRAINER")
    monkeypatch.setattr(runs.psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=1e9))
    with pytest.raises(runs.RunError, match="Close some apps"):
        _start()


def test_downloads_are_checked(tmp_path, monkeypatch):
    import requests

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, _):
            return iter([b"abc", b"def"])

    monkeypatch.setattr(requests, "get", lambda *_, **__: Reply())
    source = {"folder": "x", "url": "https://example.com/", "files": ()}
    git = hashlib.sha1(b"blob 6\0abcdef").hexdigest()
    for check in (hashlib.sha256(b"abcdef").hexdigest(), git):
        files.download(source, "ok", 6, check, say=lambda *_: None)
        assert (tmp_path / "files/x/ok").read_bytes() == b"abcdef"
    with pytest.raises(ValueError, match="checksum"):
        files.download(source, "bad", 6, "0" * 64, say=lambda *_: None)
    assert [path.name for path in (tmp_path / "files/x").iterdir()] == ["ok"]


def test_music_rows_become_a_prompt_and_an_answer(tmp_path):
    path = tmp_path / "music.csv"
    path.write_text('ytid,aspect_list,caption\n'
                    'a,"[\'slow\', \'piano\']","A slow  piano\ntune."\n'
                    'b,not a list,Skipped\n', encoding="utf-8")
    assert files.music_examples(path) == [
        ("Music: slow, piano\nDescription:", " A slow piano tune.")]


def test_a_run_says_what_it_is_doing_as_it_goes(tmp_path, monkeypatch):
    """The page shows what is training, how fast and when it ends."""
    monkeypatch.setattr(runs, "_alive", lambda folder: True)
    worker, clock, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    seen, train = [], worker.trainer.train

    def watched(number, index):
        seen.append(runs.summary(folder))
        return train(number, index)

    worker.trainer.train = watched
    worker.work()
    middle = seen[30]
    assert middle["status"] == "running" and middle["stage"] == "training, pass 2"
    assert middle["model_name"] == "Qwen2.5 0.5B" and middle["data_name"] == DATA.name
    assert middle["passes"] == SETUP.passes and middle["reading"].startswith("Music")
    assert middle["watts"] == pytest.approx(12)
    # The energy is up to date, not a minute behind.
    assert sum(row["joules"] or 0 for row in middle["stages"]) > 25 * 12
    assert [row["progress"] for row in seen] == sorted(row["progress"] for row in seen)
    done = runs.summary(folder)
    assert done["watts"] is None and done["finishes"] is None
    shares, losses = zip(*done["losses"])
    assert list(shares) == sorted(shares) and losses[0] > losses[-1]


def test_long_runs_keep_few_points_and_one_cost_entry_a_minute(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}], step=5)
    worker.trainer.train_steps = 400
    worker.work()
    assert len(worker.state["losses"]) <= 151
    assert len(worker.state["segments"]) < 6100 / 50
    assert sum(row[2] for row in worker.state["segments"]) == pytest.approx(
        sum(row["joules"] for name, row in worker.state["stages"].items()
            if name != "sample"))


def test_the_end_time_follows_the_pace_and_the_plan():
    stages = [{"label": "loading", "share": 0.1, "seconds": 10},
              {"label": "training, pass 1", "share": 0.9, "seconds": 90}]
    now = 1000.0
    run = {"stages": stages, "sections": [{"start": 0.0, "until": 1.0}]}
    assert runs._finishes(run, {}, now) == pytest.approx(1100)
    # Half of the training took twice as long as expected.
    state = {"progress": 0.55, "stages": {"training, pass 1": {"seconds": 90}}}
    assert runs._finishes(run, state, now) == pytest.approx(1090)
    run["sections"] = [{"start": 0.0, "until": 0.55}, {"start": 5000.0, "until": 1.0}]
    assert runs._finishes(run, state, now) == pytest.approx(5090)
