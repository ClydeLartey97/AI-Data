"""Dataset files are counted correctly in every format, and bad ones explained."""
from __future__ import annotations

import io
import json

import pytest

from hardware import dataset_file

ROWS = [{"id": 7, "caption": "A slow piano tune, quiet and sad"},
        {"id": 8, "caption": "Fast drums with a loud guitar part"},
        {"id": 9, "caption": "Line one of text\nand a second line"}]
CAPTION_TOKENS = sum(len(row["caption"]) for row in ROWS) / 4
CAPTION_SQUARES = sum(len(row["caption"]) ** 2 for row in ROWS) / 16


def measure(data, name):
    data = data.encode() if isinstance(data, str) else data
    return dataset_file.measure(io.BytesIO(data), name, len(data))


def _csv(delimiter):
    return f"id{delimiter}caption\n" + "".join(
        f'{row["id"]}{delimiter}"{row["caption"]}"\n' for row in ROWS)


@pytest.mark.parametrize("name, data", [
    ("a.csv", _csv(",")),
    ("a.CSV", "\ufeff" + _csv(",").replace("\n", "\r\n", 1)),
    ("a.tsv", _csv("\t")),
    ("a.jsonl", "\n".join(map(json.dumps, ROWS)) + "\n\n"),
    ("a.json", json.dumps(ROWS, indent=1)),
    ("a.json", json.dumps({"version": 1, "data": ROWS})),
    ("a.json", "\n".join(map(json.dumps, ROWS))),
])
def test_each_format_gives_the_same_count(name, data):
    found = measure(data, name)
    assert found["examples"] == 3
    number, caption = found["columns"]
    assert (number["name"], number["use"]) == ("id", False)
    assert (caption["name"], caption["use"]) == ("caption", True)
    assert caption["tokens"] == pytest.approx(CAPTION_TOKENS)
    assert caption["squares"] == pytest.approx(CAPTION_SQUARES)


def test_parquet_matches_the_other_formats():
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    file = io.BytesIO()
    pq.write_table(pa.table({
        "id": [7, 8, 9], "caption": [row["caption"] for row in ROWS],
        "audio": [b"\x00\x01"] * 3}), file)
    found = measure(file.getvalue(), "a.parquet")
    columns = {column["name"]: column for column in found["columns"]}
    assert found["examples"] == 3 and "audio" not in columns
    assert columns["caption"] == {"name": "caption", "use": True,
                                  "tokens": pytest.approx(CAPTION_TOKENS),
                                  "squares": pytest.approx(CAPTION_SQUARES)}
    with pytest.raises(dataset_file.DatasetFileError, match="could not be read"):
        measure(b"not parquet at all", "a.parquet")


def test_text_files_have_one_example_on_each_line():
    found = measure("one line here\n\nanother line here\n", "a.txt")
    assert found["examples"] == 2
    assert found["columns"] == [{"name": "text", "use": True, "tokens": 30 / 4,
                                 "squares": (13 ** 2 + 17 ** 2) / 16}]


def test_chat_messages_are_counted_as_text():
    chat = {"messages": [{"role": "user", "content": "What key is this song in?"}]}
    found = measure(json.dumps(chat), "a.jsonl")
    assert found["columns"][0]["tokens"] == pytest.approx(
        len("user\nWhat key is this song in?") / 4)


def test_short_labels_are_used_when_there_is_nothing_else():
    found = measure("label\nrock\njazz\n", "a.csv")
    assert found["columns"][0]["use"]


@pytest.mark.parametrize("name, data, message", [
    ("a.mp3", "x", "cannot be read"), ("notes", "x", "cannot be read"),
    ("a.xlsx", "x", "cannot be read"), ("a.csv", "", "empty"),
    ("a.csv", "id,caption\n", "no examples"), ("a.csv", b"PK\0\0", "plain text"),
    ("a.jsonl", '{"a": "fine"}\n{oops}\n', "line 2"),
    ("a.jsonl", '{"a": null}', "no text"),
])
def test_problem_files_say_what_is_wrong(name, data, message):
    with pytest.raises(dataset_file.DatasetFileError, match=message):
        measure(data, name)


def test_huge_files_are_refused_before_reading():
    with pytest.raises(dataset_file.DatasetFileError, match="JSONL"):
        dataset_file.measure(None, "a.json", 600_000_000)
