"""The model and dataset files a training run needs, and where they are kept.

Nothing is downloaded until someone runs `python -m training.files`. Each file
is pinned to one version and its checksum is checked.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import os
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "data" / "training"
_SITE = "https://huggingface.co"

#: Each file: name, size, and its SHA-256 or its git blob ID.
MODELS = {
    "qwen25-0.5b": {
        "name": "Qwen2.5 0.5B", "licence": "Apache 2.0",
        "folder": "qwen2.5-0.5b",
        # From LoRA runs on an M5: this much, and this much more for each
        # thousand tokens in the longest batch.
        "memory_gb": 1.0, "memory_gb_per_thousand": 1.0,
        "url": f"{_SITE}/Qwen/Qwen2.5-0.5B/resolve/"
               "060db6499f32faf8b98477b0a26969ef7d8b9987/",
        "files": (
            ("LICENSE", 11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
            ("config.json", 681, "141506237b9022c4ab3e01734cfafb9310b57d2d"),
            ("generation_config.json", 138,
             "cbbb3133034e192527e5321b4c679154e4819ab8"),
            ("merges.txt", 1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
            ("tokenizer.json", 7031645,
             "443909a61d429dff23010e5bddd28ff530edda00"),
            ("tokenizer_config.json", 7228,
             "ba7e4c5637b9732dadcd66286ce48334e8b31e9e"),
            ("vocab.json", 2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
            ("model.safetensors", 988097824,
             "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"),
        ),
    },
}
DATASETS = {
    "example-music": {
        "longest": 224,  # tokens in its longest example, once padded
        "name": "MusicCaps", "licence": "CC BY-SA 4.0, by Google",
        "folder": "musiccaps",
        "url": f"{_SITE}/datasets/google/MusicCaps/resolve/"
               "0a51889b340037bb75a9a0858af2e4ece21f7f89/",
        "files": (
            ("musiccaps-public.csv", 2939484,
             "8cc109ac507b5e5aed8ea73a5c8f897a9d0793f7397427e000adf4c05f6021c7"),
        ),
    },
}


def root() -> Path:
    return Path(os.environ.get("TRAINING_FILES") or FOLDER)


def folder(source: dict) -> Path:
    return root() / source["folder"]


def missing(*sources: dict) -> list[tuple[dict, str, int, str]]:
    """The files still to download. Sizes are checked here, checksums when
    downloading."""
    found = []
    for source in sources:
        for name, size, check in source["files"]:
            path = folder(source) / name
            if not path.is_file() or path.stat().st_size != size:
                found.append((source, name, size, check))
    return found


def _checksum(size: int, check: str):
    if len(check) == 64:
        return hashlib.sha256()
    return hashlib.sha1(f"blob {size}\0".encode())  # how git names a file


def download(source: dict, name: str, size: int, check: str, say=print) -> None:
    import requests

    target = folder(source) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(name + ".part")
    digest, done, shown = _checksum(size, check), 0, 0
    try:
        with requests.get(source["url"] + name, stream=True, timeout=60) as reply:
            reply.raise_for_status()
            with part.open("wb") as out:
                for block in reply.iter_content(1 << 20):
                    done += len(block)
                    if done > size:
                        break
                    out.write(block)
                    digest.update(block)
                    if done - shown >= 100_000_000:
                        shown = done
                        say(f"  {done / 1e6:,.0f} of {size / 1e6:,.0f} MB")
        if done != size or digest.hexdigest() != check:
            raise ValueError(f"{name} did not match its checksum, so it was deleted")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def music_examples(path: Path | None = None) -> list[tuple[str, str]]:
    """Each MusicCaps row as a prompt and the description to learn."""
    source = DATASETS["example-music"]
    path = path or folder(source) / source["files"][0][0]
    rows = []
    with path.open(encoding="utf-8", newline="") as lines:
        for row in csv.DictReader(lines):
            try:
                words = ", ".join(map(str, ast.literal_eval(row["aspect_list"])))
            except (ValueError, SyntaxError):
                continue
            caption = " ".join((row["caption"] or "").split())
            if words and caption:
                rows.append((f"Music: {words}\nDescription:", " " + caption))
    return rows


EXAMPLES = {"example-music": music_examples}


def main() -> int:
    todo = missing(*MODELS.values(), *DATASETS.values())
    if not todo:
        print("Everything is already here.")
        return 0
    print(f"This downloads {sum(row[2] for row in todo) / 1e6:,.0f} MB from "
          f"huggingface.co to {root()}:")
    for source in (*MODELS.values(), *DATASETS.values()):
        size = sum(row[2] for row in todo if row[0] is source)
        if size:
            print(f"  {source['name']}: {size / 1e6:,.0f} MB, {source['licence']}")
    if "--yes" not in sys.argv and input("Download them? [y/N] ").lower() != "y":
        print("Nothing was downloaded.")
        return 1
    for row in todo:
        print(row[1])
        download(*row)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
