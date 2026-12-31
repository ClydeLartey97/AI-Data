"""The model and dataset files a training run needs, and where they are kept.

Nothing is downloaded until someone runs `python -m training.files`, which gets
the example's model, or that with the names of other models or `all`. Each file is
pinned to one version and its checksum is checked.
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
    "smollm2-360m": {
        "name": "SmolLM2 360M", "licence": "Apache 2.0",
        "folder": "smollm2-360m",
        "url": f"{_SITE}/HuggingFaceTB/SmolLM2-360M/resolve/"
               "f8027fd0eaeea54caa13c31d31b9fdc459c38b49/",
        "files": (
            ("config.json", 689, "2c111af0f7d9845b3b9910d3d18f7cdd94bf16c4"),
            ("generation_config.json", 111,
             "0fce861c328ff24830f3037d91ce773254447bf7"),
            ("merges.txt", 466391, "69503b13f727ba3812b6803e97442a6de05ef5eb"),
            ("special_tokens_map.json", 831,
             "f6652f246cb895ca1edfb16d10b57917b266e335"),
            ("tokenizer.json", 2104556,
             "f922b1797f0c88e71addc8393787831f2477a4bd"),
            ("tokenizer_config.json", 3658,
             "d45192775d58298087a1fedf5967fe5b63b091ab"),
            ("vocab.json", 800662, "0ad5ecc2035b7031b88afb544ee95e2d49baa484"),
            ("model.safetensors", 723674912,
             "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"),
        ),
    },
    "qwen3-0.6b": {
        "name": "Qwen3 0.6B", "licence": "Apache 2.0", "chat": True,
        "folder": "qwen3-0.6b",
        "url": f"{_SITE}/Qwen/Qwen3-0.6B/resolve/"
               "c1899de289a04d12100db370d81485cdf75e47ca/",
        "files": (
            ("LICENSE", 11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
            ("config.json", 726, "f5c3703b78ae2a478ae15b247e9f855e0ce2107b"),
            ("generation_config.json", 239,
             "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
            ("merges.txt", 1671853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
            ("tokenizer.json", 11422654,
             "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            ("tokenizer_config.json", 9732,
             "417d038a63fa3de29cfde265caedae14d1a58d92"),
            ("vocab.json", 2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
            ("model.safetensors", 1503300328,
             "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
        ),
    },
    "tinyllama-1.1b": {
        "name": "TinyLlama 1.1B Chat", "licence": "Apache 2.0", "chat": True,
        "folder": "tinyllama-1.1b",
        "url": f"{_SITE}/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/"
               "fe8a4ea1ffedaf415f4da2f062534de366a451e6/",
        "files": (
            ("config.json", 608, "4ea05f1bc289d48ba9b92eea2f58ad8acd3dce5d"),
            ("generation_config.json", 124,
             "768e95e5b4dada726d7631277a4a87ecbb236f70"),
            ("special_tokens_map.json", 551,
             "492d4b2966a1763442d426d880dbc29f94906e4c"),
            ("tokenizer.json", 1842767,
             "a6e931b92caff4c79c5c56282f1e89569a0ae558"),
            ("tokenizer.model", 499723,
             "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"),
            ("tokenizer_config.json", 1289,
             "fa96b85858f4053b0142a18e2b09dbe94e3fae46"),
            ("model.safetensors", 2200119864,
             "6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933"),
        ),
    },
    "smollm2-1.7b": {
        "name": "SmolLM2 1.7B", "licence": "Apache 2.0",
        "folder": "smollm2-1.7b",
        "url": f"{_SITE}/HuggingFaceTB/SmolLM2-1.7B/resolve/"
               "effd688a12921b4cc83e3312b6feb579f70f9c71/",
        "files": (
            ("config.json", 635, "fdd9cb3110ec94e0f9652f54a0fc48fe21595e78"),
            ("generation_config.json", 111,
             "0fce861c328ff24830f3037d91ce773254447bf7"),
            ("merges.txt", 466391, "69503b13f727ba3812b6803e97442a6de05ef5eb"),
            ("special_tokens_map.json", 831,
             "f6652f246cb895ca1edfb16d10b57917b266e335"),
            ("tokenizer.json", 2104556,
             "f922b1797f0c88e71addc8393787831f2477a4bd"),
            ("tokenizer_config.json", 3658,
             "d45192775d58298087a1fedf5967fe5b63b091ab"),
            ("vocab.json", 800662, "0ad5ecc2035b7031b88afb544ee95e2d49baa484"),
            ("model.safetensors", 3422777952,
             "1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0"),
        ),
    },
    "smollm2-135m": {
        "name": "SmolLM2 135M", "licence": "Apache 2.0",
        "folder": "smollm2-135m",
        "url": f"{_SITE}/HuggingFaceTB/SmolLM2-135M/resolve/"
               "93efa2f097d58c2a74874c7e644dbc9b0cee75a2/",
        "files": (
            ("config.json", 704, "ccf3dac2f33905d152adbdf3886b5e38a4eb7579"),
            ("generation_config.json", 111,
             "0fce861c328ff24830f3037d91ce773254447bf7"),
            ("merges.txt", 466391, "69503b13f727ba3812b6803e97442a6de05ef5eb"),
            ("special_tokens_map.json", 831,
             "f6652f246cb895ca1edfb16d10b57917b266e335"),
            ("tokenizer.json", 2104556,
             "f922b1797f0c88e71addc8393787831f2477a4bd"),
            ("tokenizer_config.json", 3658,
             "d45192775d58298087a1fedf5967fe5b63b091ab"),
            ("vocab.json", 800662, "0ad5ecc2035b7031b88afb544ee95e2d49baa484"),
            ("model.safetensors", 269060552,
             "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
        ),
    },
    "qwen25-1.5b": {
        "name": "Qwen2.5 1.5B", "licence": "Apache 2.0",
        "folder": "qwen2.5-1.5b",
        "url": f"{_SITE}/Qwen/Qwen2.5-1.5B/resolve/"
               "8faed761d45a263340a0528343f099c05c9a4323/",
        "files": (
            ("LICENSE", 11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
            ("config.json", 684, "169d606d5cf502a5628a52381586679a6d0caaab"),
            ("generation_config.json", 138,
             "cbbb3133034e192527e5321b4c679154e4819ab8"),
            ("merges.txt", 1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
            ("tokenizer.json", 7031645,
             "443909a61d429dff23010e5bddd28ff530edda00"),
            ("tokenizer_config.json", 7228,
             "ba7e4c5637b9732dadcd66286ce48334e8b31e9e"),
            ("vocab.json", 2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
            ("model.safetensors", 3087467144,
             "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796"),
        ),
    },
    "qwen3-1.7b": {
        "name": "Qwen3 1.7B", "licence": "Apache 2.0", "chat": True,
        "folder": "qwen3-1.7b",
        "url": f"{_SITE}/Qwen/Qwen3-1.7B/resolve/"
               "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/",
        "files": (
            ("LICENSE", 11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
            ("config.json", 726, "044a86ecf7cb32238f3fae4184e55d354787edec"),
            ("generation_config.json", 239,
             "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
            ("merges.txt", 1671853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
            ("model.safetensors.index.json", 25605,
             "986d7db875b47d21f68530f6baac038f1b297b39"),
            ("tokenizer.json", 11422654,
             "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            ("tokenizer_config.json", 9732,
             "417d038a63fa3de29cfde265caedae14d1a58d92"),
            ("vocab.json", 2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
            ("model-00001-of-00002.safetensors", 3441185608,
             "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
            ("model-00002-of-00002.safetensors", 622329984,
             "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"),
        ),
    },
}
DATASETS = {
    "example-music": {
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
    names = [name for name in sys.argv[1:] if not name.startswith("-")]
    unknown = [name for name in names if name not in MODELS and name != "all"]
    if unknown:
        print(f"Unknown: {', '.join(unknown)}. Choose from {', '.join(MODELS)} or all.")
        return 2
    chosen = (list(MODELS) if "all" in names else names) or [next(iter(MODELS))]
    sources = [*(MODELS[name] for name in dict.fromkeys(chosen)), *DATASETS.values()]
    todo = missing(*sources)
    if not todo:
        print("Everything is already here.")
        return 0
    print(f"This downloads {sum(row[2] for row in todo) / 1e6:,.0f} MB from "
          f"huggingface.co to {root()}:")
    for source in sources:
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
