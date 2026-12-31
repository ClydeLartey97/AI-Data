"""Datasets can be counted, and trained on, from a link without being kept."""
from __future__ import annotations

import io
import json
import time
from types import SimpleNamespace

import pytest
import requests

from hardware import dataset_link, saved
from hardware.dataset_file import DatasetFileError
from training import stream
from training.mlx_trainer import Trainer

LINK = {"dataset": "me/chat", "config": "default", "split": "train",
        "columns": ["question", "answer"]}


class Reply:
    def __init__(self, body=b"", status=200, headers=None):
        self.content = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.status_code, self.headers = status, headers or {}
        self.is_redirect = "Location" in self.headers

    def json(self):
        return json.loads(self.content)

    def iter_content(self, _):
        return iter([self.content[:5], self.content[5:]])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


@pytest.fixture
def web(monkeypatch):
    """Answers requests from a dictionary, and notes what was asked for."""
    pages, asked = {}, []

    def get(url, params=None, **options):
        assert options["allow_redirects"] is False and options["timeout"]
        asked.append((url, params))
        return pages[url.removeprefix(dataset_link.HUB)]

    monkeypatch.setattr(requests, "get", get)
    return SimpleNamespace(pages=pages, asked=asked)


def _split(name, rows, config="default", estimated=None):
    return {"config": config, "split": name, "num_rows": rows,
            "estimated_num_rows": estimated}


def _hub(web, splits):
    web.pages["size"] = Reply({"size": {"splits": splits}})
    web.pages["first-rows"] = Reply({
        "features": [{"name": "question", "type": {"_type": "Value"}},
                     {"name": "chat", "type": [{}]},
                     {"name": "sound", "type": {"_type": "Audio"}}],
        "rows": [{"row": {"question": "a short one", "sound": [{"src": "x" * 900}],
                          "chat": [{"role": "user", "content": "x " * 40}]}}]})
    web.pages["statistics"] = Reply({"statistics": [
        {"column_name": "question", "column_type": "string_text",
         "column_statistics": {"mean": 400.0, "std": 200.0}}]})


def test_a_hugging_face_dataset_is_sized_from_its_published_figures(web):
    _hub(web, [_split("test", 900), _split("train", 200), _split("train", 5000, "other")])
    found = dataset_link.measure("https://huggingface.co/datasets/me/chat")
    assert (found["name"], found["examples"]) == ("chat", 200)
    columns = {row["name"]: row for row in found["columns"]}
    assert set(columns) == {"question", "chat"}
    assert columns["question"]["tokens"] == 200 * 100
    # Half as much deviation as the average, over the whole dataset.
    assert columns["question"]["squares"] == pytest.approx(200 * 100 ** 2 * 1.25)
    # One row was seen, so nothing is known about how the chats differ.
    assert columns["chat"]["squares"] == pytest.approx(columns["chat"]["tokens"] ** 2 / 200)
    assert columns["chat"]["tokens"] == pytest.approx(200 * 85 / 4, rel=0.05)
    assert found["link"] == {"dataset": "me/chat", "config": "default", "split": "train"}


def test_the_part_named_in_the_link_is_used(web):
    _hub(web, [_split("train", 200), _split("test", 30, "other", estimated=70)])
    found = dataset_link.measure("hf.co/datasets/me/chat/viewer/other/test")
    assert found["examples"] == 70 and found["link"]["config"] == "other"
    with pytest.raises(DatasetFileError, match="not found"):
        dataset_link.measure("hf.co/datasets/me/chat/viewer/nope")


def test_missing_figures_are_explained(web):
    web.pages["size"] = Reply({"error": "no"}, 404)
    with pytest.raises(DatasetFileError, match="no public dataset"):
        dataset_link.measure("huggingface.co/datasets/me/chat")
    web.pages["size"] = Reply({"error": "wait"}, 500)
    with pytest.raises(DatasetFileError, match="yet"):
        dataset_link.measure("huggingface.co/datasets/me/chat")


def test_a_github_file_is_counted_as_it_arrives(web):
    raw = "https://raw.githubusercontent.com/me/repo/main/data/a.jsonl"
    web.pages["https://github.com/me/repo/raw/main/data/a.jsonl"] = Reply(
        status=302, headers={"Location": raw})
    web.pages[raw] = Reply(b'{"text":"one two three four five"}\n{"text":"six"}\n')
    found = dataset_link.measure("https://github.com/me/repo/blob/main/data/a.jsonl")
    assert (found["name"], found["examples"]) == ("a", 2)
    assert "link" not in found


def test_github_cannot_send_the_reader_elsewhere(web):
    web.pages["https://github.com/me/repo/raw/main/a.csv"] = Reply(
        status=302, headers={"Location": "https://127.0.0.1/secret.csv"})
    with pytest.raises(DatasetFileError, match="unexpected"):
        dataset_link.measure("https://github.com/me/repo/blob/main/a.csv")
    assert len(web.asked) == 1


@pytest.mark.parametrize("link", [
    None, "", 5, "http://localhost:8766/x", "https://example.com/a.csv",
    "file:///etc/passwd", "https://huggingface.co/google/gemma",
    "https://user@huggingface.co/datasets/me/chat",
    "https://huggingface.co:8080/datasets/me/chat",
    "https://huggingface.co.example.com/datasets/me/chat",
    "https://github.com/me/repo"])
def test_other_links_are_refused_without_being_opened(web, link):
    with pytest.raises(DatasetFileError):
        dataset_link.measure(link)
    assert not web.asked


# ---- keeping the link with a saved dataset

def test_the_link_is_kept_with_the_dataset():
    raw = {"name": "Chat", "examples": 10, "tokens_each": 5, "link": LINK}
    data = saved.parse_dataset(raw, "x")
    assert data.link == LINK and saved.parse_dataset(data.stored(), "x") == data
    for wrong in ("text", {}, {**LINK, "columns": []}, {**LINK, "dataset": "../a b"},
                  {**LINK, "columns": [5]}):
        with pytest.raises(saved.DeviceError):
            saved.parse_dataset({**raw, "link": wrong}, "x")


# ---- reading it while training

def test_rows_are_joined_and_busy_replies_are_tried_again(monkeypatch):
    replies = [Reply(status=429), Reply(status=503), Reply({
        "rows": [{"row": {"question": "Why?", "answer": "So.", "id": 1}},
                 {"row": {"question": None, "answer": "Only."}}],
        "num_rows_total": 9})]
    monkeypatch.setattr(requests, "get", lambda *_, **__: replies.pop(0))
    waits = []
    assert stream.fetch(LINK, 0, 2, waits.append) == (["Why?\n\nSo.", "Only."], 9)
    assert waits == [1, 3]
    monkeypatch.setattr(requests, "get", lambda *_, **__: Reply(status=404))
    with pytest.raises(stream.StreamError, match="404"):
        stream.fetch(LINK, 0, 2, waits.append)
    monkeypatch.setattr(requests, "get", lambda *_, **__: Reply(status=500))
    with pytest.raises(stream.StreamError, match="reached"):
        stream.fetch(LINK, 0, 2, lambda _: None)


@pytest.mark.parametrize("total,size", [(1000, 8), (97, 8), (250, 100), (5, 3)])
def test_every_row_is_used_once_a_pass(monkeypatch, total, size):
    """Rows are numbers here, so each can be followed."""
    asked = []

    def fetch(_, start, count, sleep=None):
        assert 0 < count <= 100
        asked.append((start, count))
        return [str(n) for n in range(start, min(start + count, total))], total

    monkeypatch.setattr(stream, "fetch", fetch)
    monkeypatch.setattr("training.mlx_trainer.fetch", fetch)
    trainer = Trainer({"setup": {"batch_size": size}, "data": {
        "link": LINK, "examples": 10_000, "test_share": 0.2}}, None)
    trainer._order = {}
    trainer._encode = lambda text, _: [int(text)]
    trainer._load_stream()
    held = round(total * 0.2)
    seen = []
    for number in (1, 2):
        rows = [trainer._streamed("train", number, i) for i in range(trainer.train_steps)]
        assert all(0 < len(batch) <= size for batch in rows)
        seen.append([row[0] for batch in rows for row in batch])
        assert sorted(seen[-1]) == list(range(total - held))
        tests = [row[0] for i in range(trainer.test_steps)
                 for row in trainer._streamed("test", number, i)]
        assert sorted(tests) == list(range(total - held, total))
    if total == 1000:
        assert seen[0] != seen[1]
    assert trainer.tokens == 2 * total


@pytest.mark.parametrize("size, whole, used", [(8, 100_000, 1780), (3, 1001, 1000), (16, 50_000, 40)])
def test_part_of_a_dataset_is_taken_from_all_through_it(monkeypatch, size, whole, used):
    def fetch(link, start, count):
        assert start + count <= whole
        return [str(row) for row in range(start, start + count)], whole
    monkeypatch.setattr(stream, "fetch", fetch)
    monkeypatch.setattr("training.mlx_trainer.fetch", fetch)
    trainer = Trainer({"setup": {"batch_size": size}, "data": {
        "link": LINK, "examples": used, "test_share": 0.05}}, None)
    trainer._order = {}
    trainer._encode = lambda text, _: [int(text)]
    trainer._load_stream()
    learned = [row[0] for i in range(trainer.train_steps)
               for row in trainer._streamed("train", 1, i)]
    tested = [row[0] for i in range(trainer.test_steps)
              for row in trainer._streamed("test", 1, i)]
    # No row is used twice, or both learned from and tested on.
    assert len(set(learned + tested)) == len(learned + tested) == used
    if used > 1000:  # enough blocks to reach every fifth of it
        assert {row * 5 // whole for row in learned + tested} == {0, 1, 2, 3, 4}


# ---- ways out for a job that cannot run

def test_suggested_changes_fit_and_match_the_estimate():
    devices = saved.available([{"catalog_key": "m5", "count": 1, "memory_gb": 16.0}])
    mac = next(item for item in devices if item.id == "detected-1")
    setups, datasets = saved.EXAMPLE_SETUPS, saved.EXAMPLE_DATASETS
    found = saved.changes(mac, devices, setups[1], setups, datasets[0], datasets)
    assert {row["id"] for row in found["dataset_id"]} == {
        item.id for item in datasets[1:] if item.kind == "text"}
    music = next(row for row in found["dataset_id"] if row["id"] == "example-music")
    assert music["hours"] == pytest.approx(
        saved.estimate(mac, setups[1], datasets[1])["runtime_hours"])
    assert found["setup_id"] == []  # the 8B model does not fit 16 GB
    hours = [row["hours"] for row in found["device_id"]]
    assert "example" in [row["id"] for row in found["device_id"]]
    assert hours == sorted(hours)


COPY = "https://huggingface.co/datasets/me/chat/resolve/copy/0000.parquet"


@pytest.mark.parametrize("sent_to, listed, read", [
    ("https://us.aws.cdn.hf.co/a", None, True),
    ("https://example.com/a", None, False),
    ("http://us.aws.cdn.hf.co/a", None, False),
    ("https://hf.co.example.com/a", None, False),
    ("https://us.aws.cdn.hf.co/a", stream.WHOLE + 1, False),  # too large to hold
    ("https://us.aws.cdn.hf.co/a", 10, False)])  # larger than it was said to be
def test_a_small_dataset_is_read_whole(monkeypatch, sent_to, listed, read):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    out = io.BytesIO()
    pq.write_table(pa.table({"id": [1, 2], "question": ["Why?", None],
                             "answer": ["So.", "Only."]}), out)
    body = out.getvalue()
    asked = []

    class Answer:
        def __init__(self, status=200, where=None):
            self.is_redirect, self.headers = where is not None, {"Location": where}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        def json(self):
            return {"parquet_files": [
                {"config": "default", "split": split, "url": COPY,
                 "size": listed or len(body)} for split in ("train", "test")]}

        def iter_content(self, _):
            return [body]

    def get(address, **_):
        asked.append(address)
        return Answer(where=sent_to if address == COPY else None)
    monkeypatch.setattr(requests, "get", get)
    link = {"dataset": "me/chat", "config": "default", "split": "train",
            "columns": ["question", "answer"]}
    assert stream.whole(link) == (["Why?\n\nSo.", "Only."] if read else None)
    assert "example.com" not in "".join(asked)


def test_nothing_is_fetched_when_every_row_is_here(monkeypatch):
    monkeypatch.setattr(stream, "fetch", None)
    rows = stream.Stream(LINK, 2, ["a", "b", "c", "d"])
    assert rows.rows(2, 2, after=[(0, 2)]) == ["c", "d"] and rows.waited == 0


def test_rows_are_kept_for_the_next_pass_while_there_is_room(monkeypatch):
    asked = []

    def fetch(link, start, count):
        asked.append(start)
        return ["x" * 5] * count, 100
    monkeypatch.setattr(stream, "fetch", fetch)
    monkeypatch.setattr(stream, "KEPT", 120)  # two blocks of ten rows
    rows = stream.Stream(LINK, 10)
    for start in (0, 10, 20):
        rows.rows(start, 10)
    assert asked == [0, 10, 20]
    assert rows.rows(10, 10, after=[(0, 10), (20, 10)]) == ["x" * 5] * 10
    assert rows.rows(0, 10) == ["x" * 5] * 10
    rows.rows(20, 10)  # the third did not fit, so it is read again
    assert asked[:4] == [0, 10, 20, 20] and set(asked[4:]) <= {20}


def test_the_next_blocks_are_fetched_at_once_and_only_once(monkeypatch):
    asked = []

    def slow(link, start, count):
        asked.append(start)
        time.sleep(0.05)
        return ["text"] * count, 100
    monkeypatch.setattr(stream, "fetch", slow)
    rows = stream.Stream(LINK, 10)
    rows.rows(0, 10, after=[(at, 10) for at in range(10, 100, 10)])
    time.sleep(0.2)
    assert sorted(asked) == [0, 10, 20]  # and no further ahead than that
    first = rows.waited
    for at in (10, 20):
        rows.rows(at, 10, after=[(n, 10) for n in range(at + 10, 30, 10)])
    assert len(asked) == 3 and rows.waited - first < 0.04


def test_time_spent_waiting_for_rows_is_counted(monkeypatch):
    def slow(link, start, count):
        time.sleep(0.05)
        return ["text"] * count, 100
    monkeypatch.setattr(stream, "fetch", slow)
    rows = stream.Stream(LINK, 10)
    rows.rows(0, 10, after=[(10, 10)])
    first = rows.waited
    assert first >= 0.04
    time.sleep(0.2)  # the next block arrives while this one is used
    rows.rows(10, 10)
    assert rows.waited - first < 0.04
