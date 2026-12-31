"""Measures a dataset file: how many examples it has and how much text is in
each column. The file is read once. It is kept only if the caller takes a copy of
the text as it goes by.

Tokens are estimated at four bytes of text each, which is usual for English.
The true number depends on the model's own tokenizer.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
from pathlib import PurePath

BYTES_PER_TOKEN = 4
#: A whole .json file has to fit in memory. The other formats do not.
MOST_JSON_BYTES = 500_000_000
MOST_BYTES = 50_000_000_000
MOST_COLUMNS = 500
FORMATS = (".csv", ".tsv", ".jsonl", ".ndjson", ".json", ".txt", ".parquet")
#: Columns averaging less than this are more likely labels than text.
SHORT = 20

csv.field_size_limit(100_000_000)


class DatasetFileError(ValueError):
    """The file could not be measured. The message is shown to the user."""


class _Count:
    """Running totals for each column: bytes of text, how many rows have any, how
    many have spaces, and the squared bytes of each row. The squares show how
    uneven the lengths are."""

    def __init__(self, copy=None) -> None:
        self.examples = 0
        self.copy = copy  # called with the text in each column of each row
        self.columns: dict[str, list[int]] = {}

    def add(self, name: str, size: int, filled: int, spaced: int,
            squares: int) -> None:
        if name not in self.columns:
            if len(self.columns) >= MOST_COLUMNS:
                raise DatasetFileError(
                    f"this file has more than {MOST_COLUMNS} columns")
            self.columns[name] = [0, 0, 0, 0]
        total = self.columns[name]
        total[0] += size
        total[1] += filled
        total[2] += spaced
        total[3] += squares

    def text(self, name: str, value) -> None:
        text = words(value)
        size = len(text.encode("utf-8", "replace"))
        self.add(name, size, bool(text), " " in text.strip(), size * size)

    def row(self, row) -> None:
        self.examples += 1
        if not isinstance(row, dict):
            row = {"text": row}
        for name, value in row.items():
            self.text(str(name), value)
        if self.copy:
            self.copy({str(name): words(value) for name, value in row.items()})

    def result(self) -> dict:
        if not self.examples:
            raise DatasetFileError("there are no examples in this file")
        if not any(total[0] for total in self.columns.values()):
            raise DatasetFileError("no text was found in this file. Audio and "
                                   "images cannot be measured yet")
        used = {name for name, (size, filled, spaced, _) in self.columns.items()
                if filled and size / filled >= SHORT and spaced * 2 >= filled}
        if not used:
            used = {max(self.columns, key=lambda name: self.columns[name][0])}
        return {"examples": self.examples, "columns": [
            {"name": name, "tokens": size / BYTES_PER_TOKEN,
             "squares": squares / BYTES_PER_TOKEN ** 2, "use": name in used}
            for name, (size, _, _, squares) in self.columns.items()]}


def words(value) -> str:
    """The text in a value, including text inside lists such as chat messages."""
    if value is None or isinstance(value, (bytes, bytearray)):
        return ""
    if isinstance(value, str):
        # Text that was cut in the middle of an emoji holds half of one. Models and
        # files refuse those, so it becomes a question mark.
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return "\n".join(filter(None, map(words, value.values())))
    if isinstance(value, (list, tuple)):
        return "\n".join(filter(None, map(words, value)))
    return str(value)


def _table(lines, count: _Count, delimiter: str) -> None:
    rows = csv.reader(lines, delimiter=delimiter)
    header = next(rows, None)
    if header is None:
        return
    names: list[str] = []
    for index, name in enumerate(header, 1):
        name = name.strip() or f"column {index}"
        names.append(f"{name} ({index})" if name in names else name)
    for row in rows:
        if row:
            count.row(dict(zip(names, row)))


def _json_lines(lines, count: _Count) -> None:
    for number, line in enumerate(lines, 1):
        if line.strip():
            try:
                count.row(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetFileError(f"line {number} is not valid JSON") from exc


def _json(data: bytes, count: _Count) -> None:
    text = data.decode("utf-8-sig", "replace")
    try:
        found = json.loads(text)
    except json.JSONDecodeError:
        # Many .json datasets are really one object on each line.
        _json_lines(io.StringIO(text), count)
        return
    if isinstance(found, dict):
        lists = [value for value in found.values() if isinstance(value, list)]
        found = max(lists, key=len) if lists else [found]
    for row in found if isinstance(found, list) else [found]:
        count.row(row)


def _parquet(file, count: _Count) -> None:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DatasetFileError("Parquet files need the pyarrow package. "
                               "Install it, or use a CSV or JSONL file") from exc
    try:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=1000):
            count.examples += batch.num_rows
            if count.copy:
                texts = [name for name, column in zip(batch.schema.names, batch.columns)
                         if not (pa.types.is_binary(column.type)
                                 or pa.types.is_large_binary(column.type))]
                for row in batch.select(texts).to_pylist():
                    count.copy({name: words(value) for name, value in row.items()})
            for name, column in zip(batch.schema.names, batch.columns):
                if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
                    sizes = pc.cast(pc.binary_length(column), pa.int64())
                    count.add(name, pc.sum(sizes).as_py() or 0,
                              pc.sum(pc.greater(sizes, 0)).as_py() or 0,
                              pc.sum(pc.match_substring(column, " ")).as_py() or 0,
                              pc.sum(pc.multiply(sizes, sizes)).as_py() or 0)
                elif not (pa.types.is_binary(column.type)
                          or pa.types.is_large_binary(column.type)):
                    for value in column.to_pylist():
                        count.text(name, value)
    except pa.ArrowException as exc:
        raise DatasetFileError("this Parquet file could not be read") from exc


def measure(stream, name: str, size: int, copy=None) -> dict:
    """Examples and text per column in `stream`, a binary file of `size` bytes.
    `copy` is called with the text of each example, by column."""
    kind = PurePath(name).suffix.lower()
    if kind not in FORMATS:
        raise DatasetFileError(
            f"{kind or 'this kind of file'} cannot be read. Use CSV, TSV, JSONL, "
            "JSON, TXT or Parquet")
    if size <= 0:
        raise DatasetFileError("this file is empty")
    if size > MOST_BYTES:
        raise DatasetFileError("files can be up to 50 GB")
    count = _Count(copy)
    if kind == ".parquet":
        # Parquet keeps its index at the end, so it needs a file to look in.
        if shutil.disk_usage(tempfile.gettempdir()).free < size + 1_000_000_000:
            raise DatasetFileError("there is not enough free disk space to read this file")
        with tempfile.TemporaryFile() as whole:
            shutil.copyfileobj(stream, whole, 1 << 20)
            whole.seek(0)
            _parquet(whole, count)
        return count.result()
    if kind == ".json":
        if size > MOST_JSON_BYTES:
            raise DatasetFileError("a .json file can be up to 500 MB. Save it as "
                                   "JSONL, with one example on each line")
        _json(stream.read(), count)
        return count.result()
    buffered = stream if hasattr(stream, "peek") else io.BufferedReader(stream)
    if b"\0" in buffered.peek(4096)[:4096]:
        raise DatasetFileError("this is not a plain text file")
    lines = io.TextIOWrapper(buffered, encoding="utf-8-sig", errors="replace",
                             newline="" if kind in (".csv", ".tsv") else None)
    try:
        if kind in (".csv", ".tsv"):
            _table(lines, count, "\t" if kind == ".tsv" else ",")
        elif kind == ".txt":
            for line in lines:
                if line.strip():
                    count.row(line.strip())
        else:
            _json_lines(lines, count)
    except csv.Error as exc:
        raise DatasetFileError(f"this table could not be read: {exc}") from exc
    finally:
        lines.detach()
    return count.result()
