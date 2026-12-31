"""Reads a Hugging Face dataset while a model trains.

A small dataset is read whole, in one request. A larger one is read a few rows at a
time: the rows about to be used are held in memory, and up to a limit so are the ones
already read, because every pass reads the same ones. Nothing is written to disk.
"""
from __future__ import annotations

import io
import time
from concurrent.futures import Future, ThreadPoolExecutor
from urllib.parse import urljoin, urlsplit

import requests

from hardware.dataset_file import words

ROWS = "https://datasets-server.huggingface.co/rows"
#: Where Hugging Face lists its own compact copy of each dataset, as Parquet files.
FILES = "https://datasets-server.huggingface.co/parquet"
#: The largest copy read whole, in bytes. Text takes two or three times this once read.
WHOLE = 40_000_000
#: The most rows Hugging Face gives in one reply.
MOST_ROWS = 100
#: Blocks fetched at once, before they are wanted. Three at once was no quicker. A
#: block arrives in a fifth of a second, but Hugging Face refuses requests for a
#: while after about 26 in a minute.
AHEAD = 2
#: Characters of text kept for the next pass, about 12 million tokens.
KEPT = 50_000_000
#: Waits between tries, in seconds, when Hugging Face is busy or the network drops.
WAITS = (1, 3, 10, 30, 60)


class StreamError(RuntimeError):
    """The data could not be read. The message is shown to the user."""


def fetch(link: dict, start: int, count: int, sleep=time.sleep) -> tuple[list[str], int]:
    """The text of `count` rows from `start`, and how many rows can be read."""
    query = {"dataset": link["dataset"], "config": link["config"],
             "split": link["split"], "offset": start, "length": count}
    for wait in (*WAITS, None):
        try:
            reply = requests.get(ROWS, params=query, timeout=30, allow_redirects=False)
            if reply.status_code == 200:
                body = reply.json()
                return ["\n\n".join(filter(None, (
                    words(item["row"].get(name)) for name in link["columns"])))
                    for item in body["rows"]], body["num_rows_total"]
            if reply.status_code != 429 and reply.status_code < 500:
                raise StreamError(f"Hugging Face would not give rows of "
                                  f"{link['dataset']} ({reply.status_code})")
        except (requests.RequestException, ValueError):
            pass
        if wait is not None:
            sleep(wait)
    raise StreamError("Hugging Face could not be reached for the training data")


def _file(address: str, size: int) -> bytes:
    """One file, followed only to Hugging Face's own servers."""
    for _ in range(4):
        place = urlsplit(address)
        host = place.hostname or ""
        if place.scheme != "https" or not (
                host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))):
            raise ValueError("sent somewhere unexpected")
        with requests.get(address, timeout=30, stream=True,
                          allow_redirects=False) as reply:
            if reply.is_redirect:
                address = urljoin(address, reply.headers["Location"])
                continue
            reply.raise_for_status()
            found = bytearray()
            for part in reply.iter_content(1 << 20):
                found += part
                if len(found) > size:
                    raise ValueError("larger than it was said to be")
            return bytes(found)
    raise ValueError("sent on too many times")


def whole(link: dict) -> list[str] | None:
    """The text of every row, or None if the dataset is too large to hold or cannot
    be read this way. It is then read in blocks, which gives the same rows."""
    try:
        import pyarrow.parquet as pq

        reply = requests.get(FILES, params={
            "dataset": link["dataset"], "config": link["config"]},
            timeout=30, allow_redirects=False)
        reply.raise_for_status()
        copies = [item for item in reply.json()["parquet_files"]
                  if item["split"] == link["split"] and item["config"] == link["config"]]
        if not copies or sum(item["size"] for item in copies) > WHOLE:
            return None
        rows: list[str] = []
        for item in copies:
            table = pq.read_table(io.BytesIO(_file(item["url"], item["size"])),
                                  columns=link["columns"])
            rows += ["\n\n".join(filter(None, (
                words(row.get(name)) for name in link["columns"])))
                for row in table.to_pylist()]
        return rows or None
    except Exception:  # whatever went wrong, blocks still work
        return None


class Stream:
    """Blocks of rows, with the next few fetched while this one is used. With the
    text of `every` row already here, nothing is fetched."""

    def __init__(self, link: dict, block: int, every: list[str] | None = None,
                 waited: float = 0.0) -> None:
        self.link, self.block, self._every = link, block, every
        self._held: dict[tuple[int, int], Future] = {}
        self._read: dict[tuple[int, int], list[str]] = {}
        self._room = KEPT
        self.waited = waited  # seconds the job stood still for data
        self._pool = ThreadPoolExecutor(AHEAD)

    def _ask(self, start: int, count: int) -> Future:
        if (start, count) not in self._held:
            self._held[start, count] = self._pool.submit(
                fetch, self.link, start, count)
        return self._held[start, count]

    def rows(self, start: int, count: int, after: list[tuple[int, int]] = ()
             ) -> list[str]:
        """`count` rows from `start`. `after` is the blocks wanted next, in order."""
        if self._every is not None:
            return self._every[start:start + count]
        after = [block for block in after if block not in self._read][:AHEAD]
        wanted = None if (start, count) in self._read else self._ask(start, count)
        for block in after:
            self._ask(*block)
        keep = {(start, count), *after}
        self._held = {key: value for key, value in self._held.items() if key in keep}
        if wanted is None:
            return self._read[start, count]
        began = time.monotonic()
        found, _ = wanted.result()
        self.waited += time.monotonic() - began
        if len(found) != count:
            raise StreamError("Hugging Face gave fewer rows than it said it had")
        size = sum(map(len, found))
        if size <= self._room:
            self._read[start, count] = found
            self._room -= size
        return found
