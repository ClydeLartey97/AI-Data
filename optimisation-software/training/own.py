"""Copies of people's own dataset files, kept so a model can be trained on them.

A copy is made only when asked for, while the file is being counted. It holds the
text of each example, one to a line, whatever format the file was in. It stays on
this computer and is deleted with the dataset it belongs to.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

from hardware import dataset_file
from training import files

#: The trainer holds the text in memory, so a copy cannot be very large.
MOST_BYTES = 1_000_000_000
#: Copies that no saved dataset uses are deleted after this long.
UNUSED_FOR = 86_400
_NAME = re.compile(r"[0-9a-f]{32}")
#: A run on this computer. What its model wrote can be used as data where it lies.
_RUN = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
#: How much of an example the model is shown before it writes the rest itself.
PROMPT_WORDS = 24


def folder() -> Path:
    return files.root() / "own"


def _path(name: str) -> Path:
    if _RUN.fullmatch(name):
        from training import runs  # it needs this file first

        return runs.root() / name / "answers.jsonl"
    if not _NAME.fullmatch(name):
        raise ValueError("that is not the name of a copy")
    return folder() / f"{name}.jsonl"


class Copy:
    """A copy being made. `row` is called with the text in each column of one
    example. A copy that gets too large is dropped, and the counting goes on."""

    def __init__(self) -> None:
        self.name = uuid.uuid4().hex
        self.size = 0
        self.full = False
        folder().mkdir(parents=True, exist_ok=True)
        self._part = _path(self.name).with_suffix(".part")
        self._out = self._part.open("w", encoding="utf-8")

    def row(self, texts: dict[str, str]) -> None:
        if self.full:
            return
        line = json.dumps(texts) + "\n"  # plain ASCII, so a letter is a byte
        self.size += len(line)
        if self.size > MOST_BYTES:
            self.full = True
            return
        self._out.write(line)

    def finish(self) -> str | None:
        """The copy's name, or None if the file was too large to copy."""
        self._out.close()
        if self.full:
            self._part.unlink(missing_ok=True)
            return None
        self._part.replace(_path(self.name))
        return self.name

    def drop(self) -> None:
        self._out.close()
        self._part.unlink(missing_ok=True)


def here(kept: dict) -> bool:
    """Whether every copy a dataset needs is still on this computer."""
    return all(_path(name).is_file() for name in kept["files"])


def delete(kept: dict | None) -> None:
    for name in (kept or {}).get("files", ()):
        if _NAME.fullmatch(name):  # answers stay with the run that wrote them
            _path(name).unlink(missing_ok=True)


def tidy(used: set[str], now: float | None = None) -> None:
    """Delete copies from forms that were never saved."""
    now = time.time() if now is None else now
    for path in folder().glob("*"):
        if (_NAME.fullmatch(path.stem) and path.stem not in used
                and now - path.stat().st_mtime > UNUSED_FOR):
            path.unlink(missing_ok=True)


def split(text: str) -> tuple[str, str]:
    """The start of an example and the rest of it. Put together they are the
    whole example. The start is at most half of it."""
    words = list(re.finditer(r"\S+", text))
    if len(words) < 2:
        return text, ""
    at = words[min(PROMPT_WORDS, len(words) // 2)].start()
    # The space goes with the rest, which is where tokenizers put it.
    at -= text[at - 1] == " "
    return text[:at], text[at:]


def answered(path: Path) -> list[dict]:
    """What a run wrote, each row once. The last line of a run that ended suddenly may
    be half written, and is left out."""
    found = {}
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                    found[row["row"]] = {key: row[key] for key in ("row", "text", "answer")}
                except (ValueError, KeyError, TypeError):
                    continue
    return list(found.values())


def examples(kept: dict) -> list[tuple[str, str]]:
    """The text of the chosen columns of every example that has any."""
    found = []
    for name in kept["files"]:
        with _path(name).open(encoding="utf-8") as lines:
            for line in lines:
                row = json.loads(line)
                text = "\n\n".join(filter(None, (
                    dataset_file.words(row.get(name)) for name in kept["columns"])))
                if text.strip():
                    found.append(split(text))
    return found
