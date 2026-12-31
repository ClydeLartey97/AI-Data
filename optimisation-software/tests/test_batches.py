"""Several trainings that run one after another."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from hardware import saved
from tests.test_training_runs import DATA, ESTIMATE, MAC, SETUP, _own_folders  # noqa: F401
from training import batches, own, runs


def _at(seconds: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _items(*names):
    return [{"what": name, "device": MAC, "setup": SETUP, "data": DATA,
             "estimate": ESTIMATE, "pue": 1.0} for name in names]


def _start(names=("a", "b", "c"), order=(2, 0, 1), waits=None):
    waits = waits or [0] * len(names)
    return batches.start("Mine", _items(*names), list(order),
                         [[{"start": _at(wait), "hours": 1.0}] for wait in waits],
                         [], "GBP", "GB")


def _until(batch_id, ready, seconds=25):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = batches.find(batch_id)
        if ready(found):
            return found
        time.sleep(0.05)
    raise AssertionError(found)


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    monkeypatch.setenv("BATCH_LOOK_EVERY", "0.05")


def _over(found):
    return found["status"] not in runs.ACTIVE


def test_every_training_runs_once_in_the_planned_order():
    batch_id = _start()
    found = _until(batch_id, _over)
    assert found["status"] == "finished" and found["progress"] == pytest.approx(1)
    created = [runs.find(item["run_id"])["created"] for item in found["items"]]
    assert sorted(range(3), key=created.__getitem__) == [2, 0, 1]
    names = [json.loads((runs.root() / item["run_id"] / "run.json").read_text())["job_id"]
             for item in found["items"]]
    assert names == ["Mine, 2 of 3", "Mine, 3 of 3", "Mine, 1 of 3"]
    assert len(runs.history()) == 3 and not batches.busy()


def test_nothing_else_can_start_while_a_batch_is_going():
    batch_id = _start(waits=[60, 60, 60])
    with pytest.raises(runs.RunError, match="lined up"):
        runs.start("other", MAC, SETUP, DATA, ESTIMATE, None, [], "GBP")
    with pytest.raises(runs.RunError, match="still going"):
        _start()
    assert batches.find(batch_id)["next_start"] > time.time() + 30
    batches.stop(batch_id)
    found = _until(batch_id, _over)
    assert found["status"] == "stopped" and "3 of the jobs" in found["message"]


def test_the_order_can_change_while_it_waits():
    batch_id = _start(waits=[60, 60, 60])
    batches.follow(batch_id, [1, 2, 0], [[{"start": _at(0), "hours": 1.0}]] * 3, [])
    found = _until(batch_id, _over)
    created = [runs.find(item["run_id"])["created"] for item in found["items"]]
    assert sorted(range(3), key=created.__getitem__) == [1, 2, 0]


def test_stopping_one_training_stops_the_batch(monkeypatch):
    monkeypatch.setenv("PRACTICE_STEP", "0.1")
    batch_id = _start()
    found = _until(batch_id, lambda found: found["status"] == "running"
                   and found["items"][2]["run_id"])
    runs.stop(found["items"][2]["run_id"])
    found = _until(batch_id, _over)
    assert found["status"] == "stopped" and "2 of the jobs" in found["message"]
    assert [item["status"] for item in found["items"]] == ["waiting", "waiting", "stopped"]


def test_one_failure_does_not_stop_the_rest(monkeypatch):
    monkeypatch.setenv("PRACTICE_FAIL", "no good")
    found = _until(_start(), _over)
    assert found["status"] == "failed" and found["message"].endswith("a, b, c.")
    assert all("no good" in item["message"] for item in found["items"])


def test_a_training_that_cannot_run_here_is_refused_by_name(monkeypatch):
    items = _items("a", "b")
    items[1]["device"] = saved.SavedDevice("x", "x", "m5", 1)
    with pytest.raises(runs.RunError, match="^b: Only jobs on this computer"):
        batches.start("Mine", items, [0, 1], [[], []], [], "GBP")


def test_a_training_with_too_little_memory_is_tried_again_then_left(tmp_path, monkeypatch):
    now, tries = [time.time()], []

    def start(*given, **more):
        tries.append(now[0])
        raise runs.RunError("too little memory")
    folder = tmp_path / "one"
    folder.mkdir()
    runs._write(folder / "batch.json", {
        "id": "one", "name": "Mine", "currency": "GBP", "market": None, "items": [
            {"what": "a", "pue": 1.0, "device": MAC.stored(), "setup": SETUP.stored(),
             "data": DATA.stored(), "estimate": ESTIMATE}]})
    batches._plan(folder, [0], [[{"start": _at(-5), "hours": 1}]], [])
    monkeypatch.setattr(runs, "start", start)
    batches.Runner(folder, lambda: now[0],
                   lambda seconds: now.__setitem__(0, now[0] + seconds)).work()
    assert len(tries) == batches.TRIES and tries[1] - tries[0] >= batches.TRY_EVERY
    state = batches._load(folder / "state.json")
    assert state["status"] == "failed"
    assert state["items"][0]["message"] == "too little memory"


def _joined():
    items = _items("train", "use")
    items[1].update(setup=saved.ModelSetup(
        "use", "Use", SETUP.model, "inference", answer_tokens=20), after=0)
    items[1]["estimate"] = {**ESTIMATE, "section_profile": [
        {"label": "loading", "share": 0.1, "coefficient": 0.5},
        {"label": "answering", "share": 0.9, "coefficient": 1.0}]}
    return batches.start("Both", items, [0, 1],
                         [[{"start": _at(0), "hours": 1.0}]] * 2, [], "GBP", "GB")


def test_a_job_uses_the_model_that_the_one_before_it_trained():
    found = _until(_joined(), _over)
    assert found["status"] == "finished"
    first, second = (runs.find(item["run_id"]) for item in found["items"])
    assert second["uses"] == first["id"] and first["uses"] is None
    assert second["results"]["examples"] == 20


def test_a_job_is_left_out_when_the_training_it_needs_fails(monkeypatch):
    monkeypatch.setenv("PRACTICE_FAIL", "no good")
    found = _until(_joined(), _over)
    assert found["message"].endswith("train, use.")
    assert found["items"][1]["run_id"] is None
    assert "did not finish" in found["items"][1]["message"]


def _fed(method="inference", setup=None):
    """A job that writes answers, and one that has them as its data."""
    writes = saved.ModelSetup("write", "Write", SETUP.model, "inference", answer_tokens=20)
    then = setup or saved.ModelSetup(
        "then", "Then", SETUP.model, method,
        answer_tokens=20 if method == "inference" else None)
    items = _items("write", "then")
    items[0].update(setup=writes, estimate={**ESTIMATE, "section_profile": [
        {"label": "loading", "share": 0.1, "coefficient": 0.5},
        {"label": "answering", "share": 0.9, "coefficient": 1.0}]})
    data = runs.as_data(writes, DATA, then.trains)
    items[1].update(setup=then, data=data, reads=0, estimate=saved.estimate(MAC, then, data))
    return items


@pytest.mark.parametrize("method", ["inference", "evaluation", "lora"])
def test_a_job_reads_what_the_one_before_it_wrote(method):
    found = _until(batches.start("Both", _fed(method), [0, 1],
                                 [[{"start": _at(0), "hours": 1.0}]] * 2, [], "GBP", "GB"),
                   _over)
    assert found["status"] == "finished", found["message"]
    first, second = (item["run_id"] for item in found["items"])
    data = json.loads((runs.root() / second / "run.json").read_text())["data"]
    assert data["own"] == {"files": [first], "columns": (
        ["text", "answer"] if method == "lora" else ["answer"])}
    wrote = runs.find(first)["results"]
    assert data["examples"] == wrote["examples"]


def test_answers_can_be_read_as_data_and_stay_with_their_run(tmp_path):
    name = "20261231-120000-abcdef"
    folder = runs.root() / name
    folder.mkdir(parents=True)
    lines = [{"row": at, "text": f"Question {at}?", "answer": answer}
             for at, answer in enumerate(["One.", "", "Two."])]
    (folder / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines))
    kept = {"files": [name], "columns": ["answer"]}
    assert own.here(kept)
    assert ["".join(parts) for parts in own.examples(kept)] == ["One.", "Two."]
    both = own.examples({**kept, "columns": ["text", "answer"]})
    assert "".join(both[0]) == "Question 0?\n\nOne."
    own.delete(kept)
    own.tidy(set(), now=time.time() + 10 * own.UNUSED_FOR)
    assert own.here(kept)
    assert saved.parse_dataset({"name": "Mine", "examples": 2, "tokens_each": 3,
                                "own": kept}, "saved-1").own == kept


def test_what_a_run_wrote_is_counted_like_a_file():
    found = _until(batches.start("Both", _fed(), [0, 1],
                                 [[{"start": _at(0), "hours": 1.0}]] * 2, [], "GBP", "GB"),
                   _over)
    name = found["items"][0]["run_id"]
    counted = runs.measured_answers(name)
    assert counted["copy"] == name and counted["examples"] == 20
    assert [row["name"] for row in counted["columns"]] == ["text", "answer"]
    assert all(row["tokens"] > 0 for row in counted["columns"])
    assert runs.measured_answers("nothing") is None
