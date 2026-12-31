"""A copy of someone's own file can be kept, trained on and deleted again."""
from __future__ import annotations

import io
import json
import os
from dataclasses import replace

import pytest

from app import serve
from hardware import dataset_file, saved
from tests.test_training_runs import MAC, SETUP
from training import mlx_trainer, own, runs

ROWS = [{"id": 1, "q": "What is two plus two?", "a": "It is four, as always."},
        {"id": 2, "q": "", "a": ""},
        {"id": 3, "q": "Name a café in Zürich", "a": "I do not know\nof any."}]
JSONL = "\n".join(json.dumps(row) for row in ROWS).encode()


@pytest.fixture(autouse=True)
def _own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINING_FILES", str(tmp_path / "files"))
    monkeypatch.setenv("SAVED_DATASETS", str(tmp_path / "datasets.json"))
    monkeypatch.setenv("TRAINING_TRAINER", "tests.practice_trainer:Trainer")


def keep(data: bytes = JSONL, name: str = "mine.jsonl") -> str:
    copy = own.Copy()
    dataset_file.measure(io.BytesIO(data), name, len(data), copy.row)
    return copy.finish()


def dataset(copy: str, **changes) -> dict:
    return {"name": "Mine", "examples": 3, "tokens_each": 10, "file": "mine.jsonl",
            "own": {"files": [copy], "columns": ["q", "a"]}, **changes}


def _csv() -> bytes:
    return ("id,q,a\n" + "".join(f'{row["id"]},"{row["q"]}","{row["a"]}"\n'
                                 for row in ROWS)).encode()


def _parquet() -> bytes:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    file = io.BytesIO()
    pq.write_table(pa.table({**{key: [row[key] for row in ROWS] for key in ROWS[0]},
                             "photo": [b"\x00"] * 3}), file)
    return file.getvalue()


@pytest.mark.parametrize("name, data", [
    ("a.jsonl", lambda: JSONL), ("a.json", lambda: json.dumps(ROWS).encode()),
    ("a.csv", _csv), ("a.parquet", _parquet)])
def test_every_format_gives_the_same_text(name, data):
    found = own.examples({"files": [keep(data(), name)], "columns": ["q", "a"]})
    assert ["".join(example) for example in found] == [
        "What is two plus two?\n\nIt is four, as always.",
        "Name a café in Zürich\n\nI do not know\nof any."]


def test_half_an_emoji_becomes_a_question_mark():
    cut = json.dumps({"q": "Nice \ud83d", "a": ["\ude00 and \U0001f600"]}).encode()
    copy = keep(cut)
    assert ["".join(row) for row in own.examples(dataset(copy)["own"])] == [
        "Nice ?\n\n? and \U0001f600"]
    # A copy made before this was put right.
    own._path(copy).write_text(json.dumps({"q": "Nice \ud83d", "a": ""}) + "\n")
    assert own.examples(dataset(copy)["own"])[0][0].strip() == "Nice"
    assert "".join(own.examples(dataset(copy)["own"])[0]) == "Nice ?"


def test_only_the_chosen_columns_are_read_from_every_file():
    kept = {"files": [keep(), keep(b"just a line of text\n", "b.txt")], "columns": ["a"]}
    assert ["".join(row) for row in own.examples(kept)] == [
        ROWS[0]["a"], ROWS[2]["a"]]


def test_the_model_is_never_shown_the_whole_example():
    long = " ".join(map(str, range(100)))
    start, rest = own.split(long)
    assert start + rest == long and len(start.split()) == own.PROMPT_WORDS
    assert own.split("one two three four") == ("one two", " three four")
    assert own.split("word") == ("word", "")


def test_too_much_text_is_counted_but_not_kept(monkeypatch):
    monkeypatch.setattr(own, "MOST_BYTES", 60)
    copy = own.Copy()
    assert dataset_file.measure(io.BytesIO(JSONL), "a.jsonl", len(JSONL),
                                copy.row)["examples"] == 3
    assert copy.finish() is None and not list(own.folder().iterdir())


def test_a_saved_file_can_be_trained_on_until_its_copy_is_gone():
    name = keep()
    data = saved.DATASETS.save(dataset(name))
    assert saved.DATASETS.load()[0].own == data.own == data.public()["own"]
    assert runs.problem(MAC, SETUP, data) is None
    assert "keep a copy" in runs.problem(MAC, SETUP, replace(data, own=None))
    serve._change_saved("/api/v1/datasets/delete", {"id": data.id})
    assert not own.here(data.own)
    assert "no longer on this computer" in runs.problem(MAC, SETUP, data)


def test_a_new_file_replaces_the_old_copy_and_other_changes_keep_it():
    first, second = keep(), keep()
    made = serve._change_saved("/api/v1/datasets", dataset(first))[0]["dataset"]
    serve._change_saved("/api/v1/datasets", dataset(first, id=made["id"], name="Renamed"))
    assert own.here({"files": [first]})
    serve._change_saved("/api/v1/datasets", dataset(second, id=made["id"]))
    assert not own.here({"files": [first]}) and own.here({"files": [second]})


def test_data_in_use_by_a_run_is_not_deleted(monkeypatch):
    data = saved.DATASETS.save(dataset(keep()))
    monkeypatch.setattr(runs, "using", lambda copies: copies == data.own)
    with pytest.raises(ValueError, match="training run is using this data"):
        serve._change_saved("/api/v1/datasets/delete", {"id": data.id})
    assert own.here(data.own) and saved.DATASETS.load()


def test_a_run_says_which_copies_it_uses(monkeypatch):
    monkeypatch.setenv("PRACTICE_STEP", "0.05")
    name = keep()
    data = saved.DATASETS.save(dataset(name))
    run = runs.start("job", MAC, SETUP, data, saved.estimate(MAC, SETUP, data),
                     None, [], "GBP")
    try:
        assert runs.using(data.own) and not runs.using({"files": ["0" * 32]})
    finally:
        runs.stop(run["id"])


@pytest.mark.parametrize("bad", [
    {"files": ["../../secrets"], "columns": ["q"]}, {"files": [], "columns": ["q"]},
    {"files": ["0" * 32], "columns": []}, {"files": "0" * 32, "columns": ["q"]}, "x"])
def test_names_that_are_not_copies_are_refused(bad):
    with pytest.raises(saved.DeviceError):
        saved.parse_dataset(dataset("0" * 32, own=bad), "saved-1")


def test_copies_nobody_saved_are_deleted_after_a_day():
    used, left, new = keep(), keep(), keep()
    day_old = os.stat(own.folder()).st_mtime - 2 * own.UNUSED_FOR
    for name in (used, left):
        os.utime(own._path(name), (day_old, day_old))
    own.tidy({used})
    assert own.here({"files": [used, new]}) and not own.here({"files": [left]})


def test_the_trainer_reads_the_copy(monkeypatch, tmp_path):
    class Letters:
        eos_token_id = 0

        def encode(self, text):
            return list(map(ord, text))

    rows = "\n".join(json.dumps({"text": f"line {at} of the text"}) for at in range(40))
    kept = {"files": [keep(rows.encode())], "columns": ["text"]}
    trainer = mlx_trainer.Trainer({"setup": {**SETUP.stored(), "batch_size": 4, "passes": 1},
                                   "data": {"id": "saved-1", "examples": 20,
                                            "test_share": 0.1, "own": kept}}, tmp_path)
    monkeypatch.setattr(trainer, "_load_model",
                        lambda: setattr(trainer, "tokenizer", Letters()))
    trainer.load()
    assert (trainer.train_steps, trainer.test_steps) == (5, 1)
    assert trainer.tokens == sum(len(f"line {at} of the text") + 1
                                 for at in range(0, 40, 2))
