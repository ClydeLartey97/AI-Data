"""Training runs follow their plan, record what they used and explain failures."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from core import models
from hardware import mac_power, makers, saved
from tests.practice_trainer import Trainer
from training import files, learned, mlx_trainer, runs
from training import worker as worker_module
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


def _worker(tmp_path, sections, prices=((999_000, 100.0),), step=1.0):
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


def test_finished_runs_can_be_compared(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    assert runs.history() == []  # not finished yet
    worker.work()
    row, = runs.history()
    assert row["model_name"] == "Qwen2.5 0.5B" and row["passes"] == 3
    assert row["batch_size"] == 8
    assert row["seconds"] == pytest.approx(72)
    assert row["joules"] == pytest.approx(72 * 12)
    assert row["estimated_seconds"] == pytest.approx(ESTIMATE["runtime_hours"] * 3600)
    # 60 of the 72 seconds were training, on 95% of the tokens.
    assert row["training_tokens_per_second"] == pytest.approx(
        worker.trainer.tokens * 0.95 / 60)


def test_waiting_for_data_is_kept_apart_from_the_speed(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    worker.trainer.data_seconds = 12.0
    worker.work()
    row, = runs.history()
    assert runs.summary(folder)["data_seconds"] == 12
    assert row["seconds"] == pytest.approx(72)  # what it really took
    assert row["training_tokens_per_second"] == pytest.approx(
        worker.trainer.tokens * 0.95 / 48)


def test_a_run_without_an_energy_meter_has_no_energy(tmp_path):
    worker, _, _ = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    worker.meter = None
    worker.work()
    assert runs.history()[0]["joules"] is None


def test_a_run_of_a_model_this_copy_lacks_is_still_shown(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    worker.work()
    run = runs._read(folder)
    run["setup"]["model"] = "newer-1b"
    runs._write(folder / "run.json", run)
    assert runs.latest()["model_name"] == "newer-1b"
    assert len(runs.history()) == 1


def test_only_the_models_asked_for_are_downloaded(monkeypatch, capsys):
    got = []
    monkeypatch.setattr(files, "download", lambda source, name, *_: got.append(source["name"]))
    monkeypatch.setattr("sys.argv", ["files", "smollm2-360m", "--yes"])
    assert files.main() == 0
    assert set(got) == {"SmolLM2 360M", "MusicCaps"}
    monkeypatch.setattr("sys.argv", ["files", "gpt-9"])
    assert files.main() == 2 and "gpt-9" in capsys.readouterr().out


@pytest.mark.parametrize("key", files.MODELS)
def test_every_model_that_can_be_trained_is_pinned_and_known(key):
    source = files.MODELS[key]
    assert models.CATALOGUE[key].name == source["name"]
    assert source["licence"] == "Apache 2.0"
    assert len(source["url"].rstrip("/").split("/")[-1]) == 40
    names = {name for name, _, _ in source["files"]}
    parts = sum(name.startswith("model-0") for name in names)  # larger models are split
    weights = ({f"model-{at:05}-of-{parts:05}.safetensors" for at in range(1, parts + 1)}
               | {"model.safetensors.index.json"}) if parts else {"model.safetensors"}
    assert {"config.json", "tokenizer.json"} | weights <= names
    assert all(size > 0 and len(check) in (40, 64) for _, size, check in source["files"])


def test_it_waits_for_each_section_and_reloads_after_a_long_gap(tmp_path):
    start = 1_000_000.0
    worker, clock, folder = _worker(tmp_path, [
        {"start": start + 600, "until": 0.5}, {"start": start + 7200, "until": 1.0}],
        prices=((start - 100, 200.0), (start + 500, 50.0), (start + 7000, 100.0)))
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
    assert done["money"]["cost_now"] == pytest.approx(72 * 12 * 1.2 / 3.6e9 * 200)
    assert done["money"]["saved"] > 0 and not done["money"]["estimated"]
    assert done["money"]["cost"] == pytest.approx(
        72 * 12 * 1.2 / 3.6e9 * done["money"]["average_price"])


def test_a_finished_run_keeps_the_model_and_not_what_was_needed_to_go_on(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    for name in ("weights", "optimiser"):
        (folder / f"{name}.safetensors").write_bytes(b"x")
    worker.work()
    assert (folder / "weights.safetensors").exists()
    assert not (folder / "optimiser.safetensors").exists()


def test_sections_that_follow_on_do_not_cause_a_pause(tmp_path):
    start = 1_000_000.0
    worker, _, folder = _worker(tmp_path, [
        {"start": start, "until": 0.3}, {"start": start + 25, "until": 0.6},
        {"start": start + 50, "until": 1.0}])
    worker.work()
    assert runs.summary(folder)["pauses"] == 0


def _at(seconds, share):
    when = datetime.fromtimestamp(1_000_000 + seconds, timezone.utc)
    return {"start": when.isoformat(), "hours": share}


def test_a_new_plan_is_followed_while_it_waits_and_while_it_trains(tmp_path, monkeypatch):
    monkeypatch.setattr(runs.time, "time", lambda: 1_000_000.0)
    worker, clock, folder = _worker(tmp_path, [{"start": 1_050_000.0, "until": 1.0}])
    waited, step = clock.sleep, worker.trainer.train

    def sleep(seconds):  # the start is brought forward while it waits
        if clock.now > 1_000_300 and not (folder / "plan.json").exists():
            runs.follow("one", [_at(1000, 1)], [[1_000_000.0, 70.0, True]])
        waited(seconds)

    def train(number, index):  # then the second half is put off
        if number == 1 and index == 3:
            runs.follow("one", [_at(1000, 0.5), _at(9000, 0.5)], [])
        return step(number, index)
    worker.sleep, worker.trainer.train = sleep, train
    worker.work()
    done = runs.summary(folder)
    assert done["status"] == "finished" and done["pauses"] == 1
    begun = done["money"] and json.loads((folder / "state.json").read_text())["segments"]
    assert begun[0][0] == pytest.approx(1_001_000, abs=2)
    assert 1_009_000 < clock.now < 1_010_000
    # Prices it was started with are kept, and new ones are added.
    assert runs._read(folder)["prices"] == [[999_000, 100.0], [1_000_000.0, 70.0, True]]
    assert worker.trainer.events.count("unload") == 1


def test_a_new_plan_can_carry_on_a_paused_run_sooner(tmp_path, monkeypatch):
    monkeypatch.setattr(runs.time, "time", lambda: 1_000_000.0)
    worker, clock, folder = _worker(tmp_path, [
        {"start": 1_000_000.0, "until": 0.5}, {"start": 1_900_000.0, "until": 1.0}])
    waited = clock.sleep

    def sleep(seconds):
        if clock.now > 1_002_000 and not (folder / "plan.json").exists():
            runs.follow("one", [_at(0, 0.5), _at(3000, 0.5)], [])
        waited(seconds)
    worker.sleep = sleep
    worker.work()
    assert clock.now < 1_004_000 and runs.summary(folder)["pauses"] == 1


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
    assert "from scratch" in runs.problem(MAC, replace(SETUP, method="training"), DATA)
    assert "Qwen2.5 0.5B" in runs.problem(MAC, replace(SETUP, model="llama31-8b"), DATA)
    assert "MusicCaps" in runs.problem(MAC, SETUP, replace(DATA, id="saved-1"))
    linked = replace(DATA, id="saved-1", link=LINK)
    assert runs.problem(MAC, SETUP, linked) is None
    assert "100 or fewer" in runs.problem(MAC, replace(SETUP, batch_size=128), linked)
    monkeypatch.delenv("TRAINING_TRAINER")
    monkeypatch.setattr(makers.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(makers.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(makers.importlib.util, "find_spec", lambda name: None)
    assert "pip install" in runs.problem(MAC, SETUP, DATA)
    monkeypatch.setattr(makers.importlib.util, "find_spec", lambda name: name)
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


def test_checking_for_the_energy_counters_gives_them_back(monkeypatch):
    """The page asks every few seconds. Left open, they run out for the whole Mac."""
    opened = []

    class Meter:
        def __init__(self):
            opened.append(self)

        def close(self):
            opened.remove(self)

    monkeypatch.setattr(mac_power, "EnergyMeter", Meter)
    monkeypatch.setattr(makers, "here", lambda: makers.MAKERS["Apple"])
    assert mac_power.available() and runs.power_method()
    assert opened == []


@pytest.mark.skipif(not mac_power.available(), reason="needs a Mac's energy counters")
def test_a_closed_meter_holds_nothing():
    meter = mac_power.EnergyMeter()
    assert meter.read()
    meter.close()
    assert meter._source is None


def test_loading_a_model_again_after_a_pause_does_not_slow_it():
    """On an M5, three pauses took training from 1,537 to 858 tokens a second."""
    class Layer:
        pass

    class OtherLayer:
        pass

    changed = []
    for layer in (Layer(), Layer(), OtherLayer(), Layer()):
        mlx_trainer.checkpoint_once(layer, lambda item: changed.append(type(item)))
    assert changed == [Layer, OtherLayer]


def test_a_run_that_has_ended_is_read_once_until_its_files_change(tmp_path, monkeypatch):
    worker, _, _ = _worker(tmp_path, [{"start": 1_000_000, "until": 1.0}])
    worker.work()
    first, reads = runs.latest(), []
    whole = runs.summary
    monkeypatch.setattr(runs, "summary", lambda folder: reads.append(folder) or whole(folder))
    assert first["status"] == "finished"
    assert runs.latest() == first and runs.history() and not reads
    path = next(runs.root().glob("*/state.json"))
    path.write_text(json.dumps({**json.loads(path.read_text()), "loss": 0.5}))
    assert runs.latest()["loss"] == 0.5 and len(reads) == 1
    # A price that was missing may have been published since.
    monkeypatch.setattr(runs, "READ_AGAIN", -1)
    assert runs.latest() and len(reads) == 2


# ---- carrying on

def _steps(worker):
    return [event for event in worker.trainer.events if isinstance(event, tuple)]


def _stop_after(worker, folder, steps):
    """Press Stop once this many steps are done, as the program would handle it."""
    check = worker.check_stop

    def stop():
        if len(_steps(worker)) >= steps:
            raise Stopped
        check()

    worker.check_stop = stop
    with pytest.raises(Stopped):
        worker.work()
    worker.end()
    worker.keep()
    worker.write(status="stopped")


@pytest.mark.parametrize("steps", [1, 19, 20, 22, 24, 31, 67, 70])
def test_a_stopped_training_run_does_every_step_once(tmp_path, monkeypatch, steps):
    now = [{"start": 1_000_000.0, "until": 1.0}]
    worker, _, folder = _worker(tmp_path, now)
    run = {**runs._read(folder), "seconds_range": [80.0, 120.0], "memory_gb": 1.0,
           "uses": None}
    runs._write(folder / "run.json", run)
    _stop_after(worker, folder, steps)
    assert runs.summary(folder)["can_carry_on"]
    started = {}
    monkeypatch.setattr(runs, "_launch", lambda run, now: started.update(run))
    runs.carry_on("one", [[999_000, 100.0]], "GBP")
    second = tmp_path / "runs" / "two"
    second.mkdir()
    runs._write(second / "run.json", {
        **started, "id": "two", "created": 1_000_000.0, "sections": now})
    clock = Clock()
    rest = Worker(second, Trainer(None, None), Meter(clock), clock, clock, clock.sleep)
    rest.work()
    did = _steps(worker) + _steps(rest)
    # A test that was cut off is done again in full, because it is one average.
    assert len(set(did)) == 3 * (20 + 4)
    assert [event for event in did if event[0] == "train"] == [
        ("train", number, index) for number in (1, 2, 3) for index in range(20)]
    assert rest.trainer.events[:2] == ["load", "take over"]
    done = runs.summary(second)
    assert done["status"] == "finished" and done["progress"] == 1
    assert done["test_losses"] == pytest.approx([3, 1.5, 1])
    assert set(done["samples"]) == {"before", "after"}
    assert 0 < done["before"] < 1 and done["tests_before"] == steps // 24
    trained = sum(event[0] == "train" for event in _steps(rest))
    left = sum(stage["seconds"] for stage in started["stages"]
               if stage["label"].startswith("training"))
    whole = sum(stage["seconds"] for stage in run["stages"]
                if stage["label"].startswith("training"))
    assert left / whole == pytest.approx(trained / 60)
    # Nothing large is left behind, and it is not taken for the speed of a whole run.
    assert not (folder / runs.SAVED).exists() and not (second / runs.SAVED).exists()
    assert learned._read(str(second), 0) is None


def test_training_is_saved_while_it_is_going(tmp_path, monkeypatch):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}], step=50)
    monkeypatch.setattr(worker_module, "SAVE_EVERY", dict.fromkeys(
        worker_module.SAVE_EVERY, 120.0))
    worker.trainer.fail = None
    train, places = worker.trainer.train, []

    def cut_off(number, index):
        if (number, index) == (2, 10):
            raise KeyboardInterrupt  # it ends with no chance to save
        place = folder / runs.SAVED / "place.json"
        places.append(json.loads(place.read_text())["step"] if place.exists() else 0)
        return train(number, index)

    worker.trainer.train = cut_off
    with pytest.raises(KeyboardInterrupt):
        worker.work()
    assert places[:8] == [0, 0, 0, 3, 3, 3, 6, 6]
    place = json.loads((runs.left_off(folder) / "place.json").read_text())
    assert place["pass"] == 2 and 7 <= place["step"] <= 10
    # Cut off while it was changing one save for the next, the old one is used.
    (folder / runs.SAVED).rename(folder / (runs.SAVED + ".old"))
    assert runs.left_off(folder).name == runs.SAVED + ".old"


def test_a_save_that_fails_does_not_end_the_training(tmp_path, capsys):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}], step=50)
    save = worker.trainer.save

    def full(place=None):
        if place:
            raise OSError("No space left on device")
        save()

    worker.trainer.save = full
    worker.work()
    assert runs.summary(folder)["status"] == "finished"
    assert "No space left" in capsys.readouterr().err


def test_data_that_changed_is_not_carried_on_with(tmp_path):
    worker, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    worker.run["place"] = {"pass": 1, "step": 4, "steps": 21, "test_losses": [],
                           "samples": {"before": {}}}
    with pytest.raises(RuntimeError, match="data has changed"):
        worker.work()


def test_a_run_from_before_saves_were_kept_cannot_be_carried_on(tmp_path):
    _, _, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}])
    runs._write(folder / "state.json", {"status": "stopped", "progress": 0.4})
    assert not runs.summary(folder)["can_carry_on"]
