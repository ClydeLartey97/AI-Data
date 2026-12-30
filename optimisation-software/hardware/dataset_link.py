"""Measures a dataset from its web page, so it does not have to be downloaded.

Hugging Face publishes how many rows a dataset has and how long its text is, so
only those figures are read. A GitHub file is read as it arrives and not kept.
"""
from __future__ import annotations

import io
import re
from urllib.parse import quote, unquote, urljoin, urlsplit

import requests

from hardware import dataset_file
from hardware.dataset_file import DatasetFileError

HUB = "https://datasets-server.huggingface.co/"
HUB_HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
GITHUB_HOSTS = ("github.com", "www.github.com", "raw.githubusercontent.com",
                "media.githubusercontent.com")
TIMEOUT = 20
#: GitHub files are read in full, so a very large one would take too long.
MOST_GITHUB_BYTES = 5_000_000_000
#: Column types with nothing to read.
MEDIA = ("Audio", "Image", "Video", "Pdf")
HELP = ("use a Hugging Face dataset link, such as "
        "huggingface.co/datasets/google/MusicCaps, or a link to one file on GitHub")


def _hub(path: str, **query) -> dict:
    try:
        reply = requests.get(HUB + path, params=query, timeout=TIMEOUT,
                             allow_redirects=False)
        body = reply.json()
    except (requests.RequestException, ValueError) as exc:
        raise DatasetFileError("Hugging Face could not be reached") from exc
    if reply.status_code in (401, 403, 404):
        raise DatasetFileError("Hugging Face has no public dataset at that link, "
                               "or it has no size figures for it")
    if reply.status_code != 200 or not isinstance(body, dict):
        raise DatasetFileError("Hugging Face has no size figures for this dataset "
                               "yet. Try again later, or add the file")
    return body


def _choose(splits: list[dict], config: str | None, split: str | None) -> dict:
    """The part the link names, or the training part of the main version."""
    if config:
        splits = [row for row in splits if row["config"] == config]
    else:
        names = [row["config"] for row in splits]
        main = "default" if "default" in names else names[0] if names else None
        splits = [row for row in splits if row["config"] == main]
    if split:
        splits = [row for row in splits if row["split"] == split]
    if not splits:
        raise DatasetFileError("that part of the dataset was not found")
    return max(splits, key=lambda row: (row["split"].startswith("train"),
                                        row["num_rows"] or 0))


def _hugging_face(name: str, config: str | None, split: str | None) -> dict:
    part = _choose(_hub("size", dataset=name)["size"]["splits"], config, split)
    where = {"dataset": name, "config": part["config"], "split": part["split"]}
    rows = part.get("estimated_num_rows") or part["num_rows"]
    if not rows:
        raise DatasetFileError("there are no examples in this dataset")
    first = _hub("first-rows", **where)
    media = {feature["name"] for feature in first["features"]
             if isinstance(feature["type"], dict)  # lists are text or numbers
             and feature["type"].get("_type") in MEDIA}
    count = dataset_file._Count()
    for item in first["rows"]:
        count.row({key: value for key, value in item["row"].items()
                   if key not in media})
    result = count.result()
    # The first rows give the columns and a rough length. Text columns also
    # have an average and a spread over the whole dataset, which is better.
    averages = {}
    try:
        for column in _hub("statistics", **where)["statistics"]:
            if column["column_type"] == "string_text":
                known = column["column_statistics"]
                averages[column["column_name"]] = (known["mean"], known.get("std"))
    except DatasetFileError:
        pass  # not worked out for every dataset
    for column in result["columns"]:
        first_each = column["tokens"] / result["examples"]
        uneven = (column["squares"] / result["examples"] / first_each ** 2
                  if first_each else 1.0)
        mean, deviation = averages.get(column["name"]) or (0, None)
        each = (mean or 0) / dataset_file.BYTES_PER_TOKEN or first_each
        if mean and deviation is not None:
            uneven = 1 + (deviation / mean) ** 2
        column["tokens"] = rows * each
        column["squares"] = rows * each ** 2 * uneven
    place = f"huggingface.co/datasets/{name}"
    return {"name": name.split("/")[-1][:80], "examples": rows,
            "columns": result["columns"], "link": where,
            "source": f"{place} ({part['config']}, {part['split']})"[:200]}


class _Limited(io.RawIOBase):
    """A web reply as a file that stops if it is too long."""

    def __init__(self, reply) -> None:
        self._parts = reply.iter_content(1 << 20)
        self._held = b""
        self._read = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not self._held:
            try:
                self._held = next(self._parts)
            except StopIteration:
                return 0
            except requests.RequestException as exc:
                raise DatasetFileError("the connection to GitHub was lost") from exc
            self._read += len(self._held)
            if self._read > MOST_GITHUB_BYTES:
                raise DatasetFileError("GitHub files can be up to 5 GB")
        size = min(len(buffer), len(self._held))
        buffer[:size], self._held = self._held[:size], self._held[size:]
        return size


def _github(address: str, name: str, source: str) -> dict:
    for _ in range(4):
        # GitHub sends the reader on to its file store, and nowhere else is followed.
        parts = urlsplit(address)
        if parts.scheme != "https" or parts.hostname not in GITHUB_HOSTS:
            raise DatasetFileError("GitHub sent this link somewhere unexpected")
        try:
            reply = requests.get(address, stream=True, timeout=TIMEOUT,
                                 allow_redirects=False)
        except requests.RequestException as exc:
            raise DatasetFileError("GitHub could not be reached") from exc
        with reply:
            if reply.is_redirect:
                address = urljoin(address, reply.headers["Location"])
                continue
            if reply.status_code != 200:
                raise DatasetFileError("GitHub has no public file at that link")
            size = int(reply.headers.get("Content-Length") or 1)
            if size > MOST_GITHUB_BYTES:
                raise DatasetFileError("GitHub files can be up to 5 GB")
            found = dataset_file.measure(
                io.BufferedReader(_Limited(reply), 1 << 20), name, size)
            return {"name": name.rsplit(".", 1)[0][:80], **found,
                    "source": source[:200]}
    raise DatasetFileError("GitHub sent this link round in circles")


def measure(link: object) -> dict:
    """Name, examples and text per column of the dataset at `link`."""
    if not isinstance(link, str) or not link.strip() or len(link) > 2000:
        raise DatasetFileError(HELP)
    link = link.strip()
    parts = urlsplit(link if "://" in link else "https://" + link)
    try:
        plain = parts.port in (None, 443) and not parts.username
    except ValueError:
        plain = False
    if parts.scheme not in ("http", "https") or not plain:
        raise DatasetFileError(HELP)
    host, path = (parts.hostname or "").lower(), unquote(parts.path).strip("/")
    if host in HUB_HOSTS:
        found = re.fullmatch(
            r"datasets/([\w.-]+(?:/[\w.-]+)?)"
            r"(?:/viewer(?:/([^/]+)(?:/([^/]+))?)?|/(?:tree|blob|resolve)/.*)?", path)
        if found:
            return _hugging_face(*found.groups())
    elif host in ("github.com", "www.github.com"):
        found = re.fullmatch(r"([\w.-]+/[\w.-]+)/(?:blob|raw)/(.+/([^/]+))", path)
        if found:
            repo, rest, name = found.groups()
            return _github(f"https://github.com/{repo}/raw/{quote(rest)}", name,
                           f"github.com/{repo}/blob/{rest}")
        raise DatasetFileError("open the data file itself on GitHub and use that link")
    elif host == "raw.githubusercontent.com" and path.count("/") >= 3:
        return _github(f"https://{host}/{quote(path)}", path.rsplit("/", 1)[1],
                       f"{host}/{path}")
    raise DatasetFileError(HELP)
