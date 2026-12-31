"""Reads a Hugging Face dataset a few rows at a time while a model trains.

The rows about to be used are held in memory, and up to a limit so are the ones
already read, because every pass reads the same ones. Nothing is written to disk.
"""
from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor

import requests

from hardware.dataset_file import words

ROWS = "https://datasets-server.huggingface.co/rows"
#: The most rows Hugging Face gives in one reply.
MOST_ROWS = 100
#: Blocks fetched at once, before they are wanted. A block takes two or three
#: seconds to arrive, and a small model can use one up in two. Three at once was
#: no quicker, and Hugging Face refuses requests for a while after too many.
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


class Stream:
    """Blocks of rows, with the next few fetched while this one is used."""

    def __init__(self, link: dict, block: int) -> None:
        self.link, self.block = link, block
        self._held: dict[tuple[int, int], Future] = {}
        self._read: dict[tuple[int, int], list[str]] = {}
        self._room = KEPT
        self.waited = 0.0  # seconds the training stood still for data
        self._pool = ThreadPoolExecutor(AHEAD)

    def _ask(self, start: int, count: int) -> Future:
        if (start, count) not in self._held:
            self._held[start, count] = self._pool.submit(
                fetch, self.link, start, count)
        return self._held[start, count]

    def rows(self, start: int, count: int, after: list[tuple[int, int]] = ()
             ) -> list[str]:
        """`count` rows from `start`. `after` is the blocks wanted next, in order."""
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
