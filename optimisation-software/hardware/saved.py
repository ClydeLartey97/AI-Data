"""What a job is made of: a model setup, a dataset and a device, each saved on
the Components page. Together they give the job's time, power and stages.

A device is an accelerator from the catalogue, how many there are, and the CPU
beside them. Chips such as the M5 Max have the CPU built in, so it cannot be
chosen separately and its power is already counted.

A model setup holds the training parameters: the model, the method, the passes
over the data, the batch size and so on. A dataset is only described by its
size, because what is in it hardly changes the electricity used.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import NormalDist

from core import models
from core.estimator import WorkloadSpec, estimate_device
from hardware import catalogue, known, makers

DATA = Path(__file__).resolve().parents[1] / "data"
MOST_SAVED = 100
MOST_CHIPS = 100_000
#: Kinds of chip with the CPU built in.
BUILT_IN = ("SoC", "APU")
#: Kinds whose power limit the owner can set. Apple chips have no such
#: setting, and TPUs and AWS chips are rented without one.
POWER_LIMITED = ("GPU", "APU", "CPU")
#: Share of its working range a CPU uses while it feeds accelerators.
HOST_CPU_LOAD = 0.3
_LOCK = threading.Lock()


class DeviceError(ValueError):
    pass


@dataclass(frozen=True)
class SavedDevice:
    id: str
    name: str
    accelerator: str
    count: int
    cpu: str | None = None
    cpu_count: int = 0
    #: Memory fitted, for built-in chips sold in several sizes. None uses the
    #: catalogue figure.
    memory_gb: float | None = None
    #: "saved", "detected" or "example".
    source: str = "saved"
    #: What an hour of one chip is worth, electricity not included, in the
    #: currency of the market. None if it has not been given.
    hourly_cost: float | None = None

    @property
    def chip(self) -> catalogue.Device:
        chip = catalogue.CATALOGUE[self.accelerator]
        return chip if self.memory_gb is None else replace(
            chip, memory_gb=self.memory_gb)

    @property
    def cpu_power_kw(self) -> float:
        if self.cpu is None:
            return 0.0
        cpu = catalogue.CATALOGUE[self.cpu]
        watts = cpu.idle_watts + HOST_CPU_LOAD * (cpu.tdp_watts - cpu.idle_watts)
        return watts * self.cpu_count / 1000

    @property
    def description(self) -> str:
        text = f"{self.count} × {self.chip.name}"
        if self.chip.kind in BUILT_IN:
            text += ", CPU built in"
        elif self.cpu:
            text += f", {self.cpu_count} × {catalogue.CATALOGUE[self.cpu].name}"
        return text

    def stored(self) -> dict:
        return {"id": self.id, "name": self.name, "accelerator": self.accelerator,
                "count": self.count, "cpu": self.cpu, "cpu_count": self.cpu_count,
                "memory_gb": self.memory_gb, "hourly_cost": self.hourly_cost}

    def public(self) -> dict:
        return {**self.stored(), "source": self.source,
                "description": self.description,
                "cpu_built_in": self.chip.kind in BUILT_IN,
                "power_limit_supported": self.chip.kind in POWER_LIMITED}


#: The part of each parameter's arithmetic a method needs, against training
#: from scratch: 2 parts forward, 2 parts back through the layers and 2 parts
#: for the weights' own gradients. LoRA skips the last, because the model's
#: own weights are fixed. Testing only goes forward.
METHODS = {"training": 1.0, "fine_tuning": 1.0, "lora": 4 / 6,
           "inference": None, "evaluation": None}
METHOD_NAMES = {"training": "training from scratch",
                "fine_tuning": "full fine-tuning", "lora": "LoRA fine-tuning",
                "inference": "running it", "evaluation": "testing it"}
TEST_PART = 2 / 6
#: What datasets hold and models read, and what one example of each is called.
READS = {"text": "example", "images": "image", "sound": "clip"}
#: LoRA's added weights, as a share of the model's. ESTIMATED.
LORA_SHARE = 0.01
#: Bytes for each trained parameter: its weight, gradient and optimiser state.
TRAINED_BYTES = 16
#: Memory kept spare for a training step, unless the batch needs more.
SPARE = 0.2
#: Rounds of testing shown as stages of their own.
MOST_ROUNDS = 20
#: Loading before the first step, as a share of the run, and the power each
#: stage uses against training. ESTIMATED, as in core/sections.py.
LOADING_SHARE = 0.05
LOADING_POWER, TESTING_POWER = 0.35, 0.6
#: Seconds to fetch a small linked dataset before a job that runs a model starts. It
#: took 1 to 5 for 2 to 8 MB on 31 Dec 2026, and 15 when the connection was slow.
LINK_SECONDS = 3.0
#: The fewest and most examples in a short trial that shows how long a model's answers
#: are, and the share of the job it may be. On two real jobs, 64 answers gave the usual
#: length to within 5% or 6%, and 256 to within 2% or 3% (31 Dec 2026).
TRIAL, TRIAL_SHARE = (64, 256), 1 / 5


@dataclass(frozen=True)
class ModelSetup:
    id: str
    name: str
    model: str
    method: str
    passes: int = 1
    batch_size: int = 8
    sequence_length: int = 2048
    precision: str = "bf16"
    #: Accelerators the job uses. None uses every one the device has.
    accelerators: int | None = None
    #: What the model should learn, in the user's words, or for a job that runs the
    #: model, what it is asked to do with each example.
    goal: str = ""
    #: The longest answer to each example, for a job that runs the model. None
    #: counts the examples themselves as what it writes.
    answer_tokens: int | None = None
    #: The finished training on this computer whose model it runs or tests, or None for
    #: the model as it was published.
    trained: str | None = None
    #: "saved" or "example".
    source: str = "saved"

    @property
    def trains(self) -> bool:
        return METHODS[self.method] is not None

    @property
    def description(self) -> str:
        parts = [models.CATALOGUE[self.model].name
                 + (" trained here" if self.trained else ""), METHOD_NAMES[self.method]]
        if self.answer_tokens:
            parts.append(f"answers of up to {self.answer_tokens:,} tokens")
        if self.trains or self.passes > 1:
            parts.append(f"{self.passes:,} pass" + ("" if self.passes == 1 else "es"))
        if self.accelerators is not None:
            parts.append(f"{self.accelerators:,} accelerator"
                         + ("" if self.accelerators == 1 else "s"))
        return ", ".join(parts)

    def stored(self) -> dict:
        kept = {key: getattr(self, key) for key in (
            "id", "name", "model", "method", "passes", "batch_size",
            "sequence_length", "precision", "accelerators", "goal")}
        return {**kept, **{key: getattr(self, key) for key in (
            "answer_tokens", "trained") if getattr(self, key)}}

    @property
    def asked_tokens(self) -> float:
        """About how long what it is asked to do is, and the marks around a chat."""
        return CHAT_TOKENS + len(self.goal) / 4.5

    def public(self) -> dict:
        return {**self.stored(), "source": self.source,
                "description": self.description}


#: Tokens a chat model's own marks add to each example. Counted on Qwen and TinyLlama.
CHAT_TOKENS = 12

#: How the trainer makes batches (training/mlx_trainer.py and stream.py): this many
#: examples from a link are sorted at once, and rows are padded to a multiple of 32.
SORTED_AT_ONCE, ROW_STEP = 100, 32


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    examples: int
    #: Average length of one example.
    tokens_each: float
    #: Share held back from training to test the model after each pass.
    test_share: float = 0.05
    note: str = ""
    #: The file it was counted from, if there was one.
    file: str = ""
    #: Where training can read it on Hugging Face, and which columns to read.
    link: dict | None = None
    source: str = "saved"
    #: For the examples: the licence it is published under and its web page.
    licence: str = ""
    page: str = ""
    #: How uneven the lengths are: the standard deviation of their logarithm.
    #: 0 takes every example to be of average length.
    spread: float = 0.0
    #: The copies kept on this computer to train on, and which columns to read.
    own: dict | None = None
    #: One of READS. For images and sound the model sets the length of an example.
    kind: str = "text"

    def cut_length(self, limit: float) -> float:
        """The average length once examples over `limit` tokens are cut to it.
        Lengths are taken to be lognormal, which was within 3% of real text at
        limits from 256 to 4,096 tokens."""
        mean, spread = self.tokens_each, self.spread
        if not spread:
            return min(mean, limit)

        def below(z: float) -> float:
            return 0.5 * (1 + math.erf(z / math.sqrt(2)))

        edge = (math.log(limit / mean) + spread ** 2 / 2) / spread
        return mean * below(edge - spread) + limit * (1 - below(edge))

    def rows(self, limit: float, batch: int) -> tuple[float, float]:
        """The tokens in each example's row once its batch is padded, and their
        square, on average. The trainer sorts by length, all of a local file and
        about 100 examples at a time from a link, so rows in a batch are alike."""
        if not self.spread:
            row = min(limit, self.tokens_each)
            return row, row * row
        count = max(1, SORTED_AT_ONCE // batch) * batch
        if not self.link:
            count *= max(1, 1000 // count)
        lengths = [min(limit, self.tokens_each * math.exp(
            self.spread * NormalDist().inv_cdf((at + 0.5) / count)
            - self.spread ** 2 / 2)) for at in range(count)]
        rows = [min(limit, ROW_STEP * math.ceil(lengths[end - 1] / ROW_STEP))
                for end in range(batch, count + 1, batch)]
        return sum(rows) / len(rows), sum(row * row for row in rows) / len(rows)

    def counted(self, average: float, limit: float) -> float:
        """The average length before cutting, if it is `average` after examples
        over `limit` tokens are cut. Found by halving."""
        if not self.spread or average >= limit:
            return average
        low, high = average, 50 * average
        for _ in range(40):
            middle = (low + high) / 2
            if replace(self, tokens_each=middle).cut_length(limit) < average:
                low = middle
            else:
                high = middle
        return low

    def longest(self, limit: float) -> float:
        """About the longest example: 3 in 1,000 are longer."""
        times = math.exp(3 * self.spread - self.spread ** 2 / 2) if self.spread else 2
        return min(limit, times * self.tokens_each)

    @property
    def description(self) -> str:
        if self.kind != "text":
            return f"{self.examples:,} {READS[self.kind]}s"
        return (f"{self.examples:,} examples, about {self.tokens_each:,.6g} "
                "tokens each")

    def stored(self) -> dict:
        kept = {key: getattr(self, key) for key in (
            "id", "name", "examples", "tokens_each", "test_share", "note",
            "file", "link")}
        return {**kept, **({"spread": self.spread} if self.spread else {}),
                **({"own": self.own} if self.own else {}),
                **({"kind": self.kind} if self.kind != "text" else {})}

    def public(self) -> dict:
        return {**self.stored(), "source": self.source,
                "licence": self.licence, "page": self.page,
                "description": self.description}


EXAMPLE_SETUPS = (
    ModelSetup("example", "Example training run", "llama31-8b", "training",
               passes=1, batch_size=64, source="example"),
    ModelSetup("example-small", "Music fine-tune", "qwen25-0.5b", "lora",
               passes=3, sequence_length=512,
               goal="Describe a piece of music in words", source="example"),
    ModelSetup("example-answer", "Answer in one sentence", "qwen25-0.5b", "inference",
               batch_size=16, sequence_length=1024, goal="Answer this in one sentence.",
               answer_tokens=64, source="example"),
    ModelSetup("example-1b", "1B model from scratch", "llama32-1b", "training",
               passes=1, batch_size=64, source="example"),
    ModelSetup("example-8b-lora", "8B fine-tune", "llama31-8b", "lora",
               passes=1, batch_size=16, source="example"),
    ModelSetup("example-70b-lora", "70B fine-tune", "llama31-70b", "lora",
               passes=1, batch_size=16, source="example"),
    ModelSetup("example-vit", "Image model from scratch", "vit-s-16", "training",
               passes=90, batch_size=64, source="example"),
    ModelSetup("example-ast", "Sound fine-tune", "ast-base", "fine_tuning",
               passes=5, batch_size=8, source="example"),
)


def _known(key: str, name: str, examples: int, tokens_each: float, licence: str,
           page: str, note: str = "", test_share: float = 0.01,
           read: tuple[str, str, tuple[str, ...]] | None = None,
           spread: float = 0.0) -> Dataset:
    """A published dataset. Only these figures are kept, never the data. `read`
    is the config, split and columns training reads from Hugging Face."""
    link = read and {"dataset": page, "config": read[0], "split": read[1],
                     "columns": list(read[2])}
    return Dataset(f"example-{key}", name, examples, tokens_each, test_share,
                   note, link=link, source="example", licence=licence,
                   page=f"https://huggingface.co/datasets/{page}",
                   spread=spread)


#: Share of a web-sized dataset held back for testing.
WEB_TEST = 0.0001
EXAMPLE_DATASETS = (
    Dataset("example", "Example text collection", 15_000_000, 1000, 0.01,
            "Made up for the example job.", source="example"),
    # 5,521 is from the dataset's own page. The length was counted with Qwen2.5's
    # tokenizer. Finished runs of the five models counted 99 to 116.
    Dataset("example-music", "MusicCaps", 5521, 100, 0.05,
            "Music described in words, published by Google under CC BY-SA 4.0.",
            source="example", spread=0.33),
    # Checked on 30 December 2026. Unless a line says otherwise, the examples
    # are the row count in Hugging Face's size service and the licence is the
    # one on the dataset's page. The length is that service's average number of
    # characters for the columns read, divided by the characters in a token,
    # counted in 400 rows with SmolLM2's tokenizer: about 2.8 for maths and
    # reasoning, 3.8 to 4.7 for prose. A finished run on GSM8K counted 188.
    # The spread is from 400 to 600 rows counted the same way.
    # Those with columns to read gave their last rows when asked, so all of
    # each can be trained on from here.
    _known("gsm8k", "GSM8K maths questions", 7_473, 188, "MIT", "openai/gsm8k",
           test_share=0.05, read=("main", "train", ("question", "answer")),
           spread=0.37),
    _known("dolly", "Dolly 15k instructions", 15_011, 183, "CC BY-SA 3.0",
           "databricks/databricks-dolly-15k", test_share=0.05,
           read=("default", "train", ("instruction", "context", "response")),
           spread=1.03),
    # Without the answers they come with, for a model to answer itself.
    _known("gsm8k-asks", "GSM8K, questions only", 7_473, 60, "MIT", "openai/gsm8k",
           test_share=0.05, read=("main", "train", ("question",)), spread=0.33),
    _known("dolly-asks", "Dolly 15k, instructions only", 15_011, 124, "CC BY-SA 3.0",
           "databricks/databricks-dolly-15k", test_share=0.05,
           read=("default", "train", ("instruction", "context")), spread=1.54),
    _known("cnn-asks", "CNN and Daily Mail, articles only", 287_113, 874,
           "Apache 2.0", "abisee/cnn_dailymail",
           read=("3.0.0", "train", ("article",)), spread=0.52),
    _known("alpaca", "Alpaca instructions", 52_002, 110,
           "CC BY-NC 4.0, not for commercial use", "tatsu-lab/alpaca",
           test_share=0.05, read=("default", "train", ("text",)),
           spread=0.44),
    _known("ultrachat", "UltraChat 200k conversations", 207_865, 1267, "MIT",
           "HuggingFaceH4/ultrachat_200k",
           read=("default", "train_sft", ("messages",)),
           spread=0.51),
    _known("cnn", "CNN and Daily Mail articles", 287_113, 988, "Apache 2.0",
           "abisee/cnn_dailymail",
           read=("3.0.0", "train", ("article", "highlights")),
           spread=0.48),
    _known("openthoughts", "OpenThoughts 114k reasoning", 113_957, 5638,
           "Apache 2.0", "open-thoughts/OpenThoughts-114k",
           read=("default", "train", ("conversations",)),
           spread=0.75),
    _known("tinystories", "TinyStories", 2_119_719, 222, "CDLA Sharing 1.0",
           "roneneldan/TinyStories", read=("default", "train", ("text",)),
           spread=0.42),
    _known("openmath", "OpenMathInstruct-2", 13_972_791, 401, "CC BY 4.0",
           "nvidia/OpenMathInstruct-2",
           read=("default", "train", ("problem", "generated_solution")),
           spread=0.55),
    _known("wikipedia", "Wikipedia in English", 6_407_814, 824,
           "CC BY-SA 3.0 and GFDL", "wikimedia/wikipedia",
           "Every article on 1 November 2023.",
           read=("20231101.en", "train", ("text",)),
           spread=1.37),
    _known("openwebtext", "OpenWebText", 8_013_769, 1150, "CC0 for the collection",
           "Skylion007/openwebtext", read=("plain_text", "train", ("text",)), spread=0.88),
    # Length: the page gives 10 billion tokens.
    _known("fineweb-10b", "FineWeb sample, 10 billion tokens", 14_868_862, 673,
           "ODC-By 1.0", "HuggingFaceFW/fineweb",
           read=("sample-10BT", "train", ("text",)), spread=0.92),
    # Too big to train on from here, so these have no columns to read. For C4
    # the rows are the size service's estimate, close to the 364 million on
    # Dolma's page, and Hugging Face only gives out the first 2.2 million.
    _known("c4", "C4 in English", 364_680_038, 538, "ODC-By 1.0", "allenai/c4",
           "Common Crawl web pages.", WEB_TEST),
    # The page gives 825 GiB and no number of documents.
    _known("pile", "The Pile", 221_460_000, 1000, "Depends on the part",
           "EleutherAI/pile", "825 GiB of text, counted here in pieces of 1,000 "
           "tokens, because its page does not say how many documents there are.",
           WEB_TEST),
    # The page gives 500 to 650 billion tokens, which this agrees with.
    _known("refinedweb", "Falcon RefinedWeb", 968_000_015, 559, "ODC-By 1.0",
           "tiiuae/falcon-refinedweb", test_share=WEB_TEST),
    # The page gives 1.2 trillion tokens and no number of documents.
    _known("redpajama", "RedPajama 1T", 1_200_000_000, 1000, "Depends on the part",
           "togethercomputer/RedPajama-Data-1T",
           "1.2 trillion tokens, counted here in pieces of 1,000, because its "
           "page does not say how many documents there are.", WEB_TEST),
    # Length: the page gives 1.3 trillion tokens.
    _known("fineweb-edu", "FineWeb-Edu", 1_525_223_056, 852, "ODC-By 1.0",
           "HuggingFaceFW/fineweb-edu", test_share=WEB_TEST),
    # Both from the page: 4,367 million documents, 3,059 billion tokens.
    _known("dolma", "Dolma", 4_367_000_000, 700, "ODC-By 1.0", "allenai/dolma",
           test_share=WEB_TEST),
    # Both from the page: 3 billion documents, 4 trillion tokens.
    _known("dclm", "DCLM-Baseline", 3_000_000_000, 1333, "CC BY 4.0",
           "mlfoundations/dclm-baseline-1.0", test_share=WEB_TEST),
    # Length: the page gives 18.5 trillion tokens.
    _known("fineweb", "FineWeb", 25_886_364_489, 715, "ODC-By 1.0",
           "HuggingFaceFW/fineweb", test_share=WEB_TEST),
    # Images and sound, which can be planned with and not trained on from here. The
    # numbers of training examples are from each page.
    Dataset("example-food101", "Food-101 photos", 75_750, 1, 0.05, kind="images",
            source="example", licence="Research use only",
            page="https://huggingface.co/datasets/ethz/food101"),
    Dataset("example-imagenet", "ImageNet-1k photos", 1_281_167, 1, 0.04, kind="images",
            source="example", licence="Research and teaching only",
            page="https://huggingface.co/datasets/ILSVRC/imagenet-1k"),
    Dataset("example-audioset-small", "AudioSet, balanced set", 22_176, 1, 0.05,
            "10-second clips.", kind="sound", source="example", licence="CC BY 4.0",
            page="https://research.google.com/audioset/download.html"),
    Dataset("example-audioset", "AudioSet, everything else", 2_042_985, 1, 0.01,
            "10-second clips.", kind="sound", source="example", licence="CC BY 4.0",
            page="https://research.google.com/audioset/download.html"),
)
#: Used by the example job until a device is chosen.
EXAMPLE = SavedDevice("example", "Example GPU cluster", "h100-sxm", 64,
                      "epyc-9754", 16, source="example")


def _whole(raw: dict, key: str, label: str, default: int,
           most: int = MOST_CHIPS) -> int:
    value = raw.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, int)
            or not 1 <= value <= most):
        raise DeviceError(f"{label} must be a whole number from 1 to {most:,}")
    return value


def _text(raw: dict, key: str, label: str, most: int = 200) -> str:
    value = raw.get(key)
    value = "" if value is None else value
    if not isinstance(value, str) or len(value) > most:
        raise DeviceError(f"{label} must be up to {most:,} characters")
    return value.strip()


def _name(raw: dict, noun: str) -> str:
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise DeviceError(f"the {noun} needs a name of up to 80 characters")
    return name.strip()


def parse_setup(raw: dict, setup_id: str) -> ModelSetup:
    if not isinstance(raw, dict):
        raise DeviceError("a model setup must be an object")
    name = _name(raw, "model setup")
    model, method, precision = (raw.get(key) for key in
                                ("model", "method", "precision"))
    if not isinstance(model, str) or model not in models.CATALOGUE:
        raise DeviceError("choose the model from the list")
    if not isinstance(method, str) or method not in METHODS:
        raise DeviceError("choose the method from the list")
    if method == "lora" and models.CATALOGUE[model].reads != "text":
        raise DeviceError("LoRA is only for models that read text here, so choose "
                          "another method")
    if not isinstance(precision, str) or precision not in models.BYTES_PER_PARAM:
        raise DeviceError("choose the precision from the list")
    used = raw.get("accelerators")
    if used is not None:
        used = _whole(raw, "accelerators", "the number of accelerators", 1)
    runs = method == "inference"
    longest = None
    if runs and raw.get("answer_tokens") is not None:
        longest = _whole(raw, "answer_tokens", "the longest answer", 1, 100_000)
    trained = raw.get("trained") if METHODS[method] is None else None
    if trained is not None and not (isinstance(trained, str)
                                    and re.fullmatch(r"[\w-]{1,80}", trained)):
        raise DeviceError("choose the trained model from the list")
    return ModelSetup(
        setup_id, name, model, method,
        _whole(raw, "passes", "the number of passes", 1, 10_000),
        _whole(raw, "batch_size", "the batch size", 8, 1_000_000),
        _whole(raw, "sequence_length", "the longest example", 2048, 10_000_000),
        precision, used, _text(raw, "goal", "what it should do" if runs else
                               "what it should learn", 2000 if runs else 200),
        longest, trained)


def _columns(raw: dict) -> list[str]:
    columns = raw.get("columns")
    if (not isinstance(columns, list) or not 1 <= len(columns) <= 50
            or not all(isinstance(name, str) and 0 < len(name) <= 200
                       for name in columns)):
        raise DeviceError("choose at least one column for the model to read")
    return list(columns)


def _own(raw) -> dict | None:
    if raw is None:
        return None
    names = raw.get("files") if isinstance(raw, dict) else None
    if (not isinstance(names, list) or not 1 <= len(names) <= 100
            or not all(isinstance(name, str) and re.fullmatch(
                r"[0-9a-f]{32}|\d{8}-\d{6}-[0-9a-f]{6}", name) for name in names)):
        raise DeviceError("the copy of the file could not be read")
    return {"files": list(names), "columns": _columns(raw)}


def _link(raw) -> dict | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise DeviceError("the dataset link could not be read")
    found = {key: raw.get(key) for key in ("dataset", "config", "split")}
    if (not all(isinstance(value, str) and 0 < len(value) <= 200
                for value in found.values())
            or not re.fullmatch(r"[\w.-]+(/[\w.-]+)?", found["dataset"])):
        raise DeviceError("the dataset link could not be read")
    return {**found, "columns": _columns(raw)}


def parse_dataset(raw: dict, dataset_id: str) -> Dataset:
    if not isinstance(raw, dict):
        raise DeviceError("a dataset must be an object")

    def number(key: str, label: str, low: float, high: float, default=None):
        value = raw.get(key, default)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not low <= value <= high):
            raise DeviceError(f"{label} must be from {low:g} to {high:,.0f}"
                              if high >= 1 else
                              f"{label} must be from {low:.0%} to {high:.0%}")
        return value

    kind = raw.get("kind", "text")
    if not isinstance(kind, str) or kind not in READS:
        raise DeviceError("choose what the dataset holds from the list")
    if kind != "text":  # the model sets the length of an example
        raw = {key: raw.get(key) for key in ("name", "examples", "test_share", "note")
               if raw.get(key) is not None} | {"tokens_each": 1}
    return Dataset(
        dataset_id, _name(raw, "dataset"),
        _whole(raw, "examples", "the number of examples", 0, 10**12),
        number("tokens_each", "the average length", 1, 1e7),
        number("test_share", "the share held back", 0, 0.5, 0.05),
        _text(raw, "note", "the note"), _text(raw, "file", "the file name"),
        _link(raw.get("link")),
        spread=number("spread", "how uneven the lengths are", 0, 5, 0.0),
        own=_own(raw.get("own")), kind=kind)


def parse(raw: dict, device_id: str) -> SavedDevice:
    if not isinstance(raw, dict):
        raise DeviceError("a device must be an object")
    name = _name(raw, "device")
    key = raw.get("accelerator")
    chip = catalogue.CATALOGUE.get(key) if isinstance(key, str) else None
    if chip is None:
        raise DeviceError("choose the chip from the list")
    count = _whole(raw, "count", "the number of chips", 1)
    cpu, cpu_count = raw.get("cpu") or None, 0
    if chip.kind in BUILT_IN or chip.kind == "CPU":
        cpu = None
    elif cpu is not None:
        found = catalogue.CATALOGUE.get(cpu) if isinstance(cpu, str) else None
        if found is None or found.kind != "CPU":
            raise DeviceError("choose the CPU from the list")
        cpu_count = _whole(raw, "cpu_count", "the number of CPUs", 1)
    memory = raw.get("memory_gb")
    if chip.kind != "SoC":
        memory = None
    elif memory is not None and (
            isinstance(memory, bool) or not isinstance(memory, (int, float))
            or not math.isfinite(memory) or not 1 <= memory <= 4096):
        raise DeviceError("memory must be from 1 to 4,096 GB")
    hourly = raw.get("hourly_cost")
    if hourly is not None and (
            isinstance(hourly, bool) or not isinstance(hourly, (int, float))
            or not math.isfinite(hourly) or not 0 <= hourly <= 100_000):
        raise DeviceError("the cost per hour must be from 0 to 100,000")
    return SavedDevice(device_id, name, key, count, cpu, cpu_count, memory,
                       hourly_cost=hourly)


class Shelf:
    """One file of saved things, each with an ID and a name of its own."""

    def __init__(self, noun: str, key: str, variable: str, parser) -> None:
        self.noun, self.key, self.variable = noun, key, variable
        self.parser = parser

    def path(self) -> Path:
        return Path(os.environ.get(self.variable) or DATA / f"{self.key}.json")

    def load(self) -> list:
        target = self.path()
        if not target.exists():
            return []
        try:
            rows = json.loads(target.read_text(encoding="utf-8"))[self.key]
            return [self.parser(row, str(row["id"])) for row in rows]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DeviceError(f"the file {target} cannot be read: {exc}") from exc

    def _write(self, items: list) -> None:
        target = self.path()
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = target.with_suffix(".tmp")
        draft.write_text(json.dumps({self.key: [item.stored() for item in items]},
                                    indent=2), encoding="utf-8")
        os.replace(draft, target)

    def save(self, raw: dict):
        """Add one, or change the saved one with the same `id`."""
        if not isinstance(raw, dict):
            raise DeviceError(f"a {self.noun} must be an object")
        with _LOCK:
            items = self.load()
            wanted, known = raw.get("id"), [item.id for item in items]
            if wanted is not None and wanted not in known:
                raise DeviceError(f"that {self.noun} is no longer saved")
            new = self.parser(raw, wanted or f"saved-{uuid.uuid4().hex[:8]}")
            if any(other.name.casefold() == new.name.casefold()
                   and other.id != new.id for other in items):
                raise DeviceError(f"another {self.noun} is already called {new.name}")
            if wanted is None:
                if len(items) >= MOST_SAVED:
                    raise DeviceError(f"at most {MOST_SAVED} can be saved")
                items.append(new)
            else:
                items[known.index(wanted)] = new
            self._write(items)
        return new

    def delete(self, item_id: str) -> None:
        with _LOCK:
            items = self.load()
            left = [item for item in items if item.id != item_id]
            if len(left) == len(items):
                raise DeviceError(f"that {self.noun} is no longer saved")
            self._write(left)


DEVICES = Shelf("device", "devices", "SAVED_DEVICES", parse)
SETUPS = Shelf("model setup", "model-setups", "SAVED_MODEL_SETUPS", parse_setup)
DATASETS = Shelf("dataset", "datasets", "SAVED_DATASETS", parse_dataset)


def available_datasets() -> list[Dataset]:
    """Saved datasets, then the examples."""
    return [*DATASETS.load(), *EXAMPLE_DATASETS]


def available_setups() -> list[ModelSetup]:
    """Saved model setups, then the examples."""
    return [*SETUPS.load(), *EXAMPLE_SETUPS]


def available(detected: list[dict] = ()) -> list[SavedDevice]:
    """Saved devices, then this computer, then the example."""
    devices = DEVICES.load()
    for number, row in enumerate(detected):
        key, count = row.get("catalog_key"), row.get("count") or 1
        if key not in catalogue.CATALOGUE or any(
                device.accelerator == key and device.count == count
                for device in devices):
            continue
        chip = catalogue.CATALOGUE[key]
        devices.append(SavedDevice(
            f"detected-{number + 1}", f"This computer ({chip.name})", key, count,
            memory_gb=row.get("memory_gb") if chip.kind == "SoC" else None,
            source="detected"))
    return [*devices, EXAMPLE]


def _used(device: SavedDevice, setup: ModelSetup) -> int:
    used = setup.accelerators or device.count
    if used > device.count:
        raise DeviceError(f"{setup.name} uses {used:,} accelerators and "
                          f"{device.name} has {device.count:,}")
    return used


def _memory_gb(setup: ModelSetup, length: float, longest: float,
               maker: makers.Training | None) -> float:
    """Memory to train: the model, what is being trained, and one batch.
    `longest` is the longest example expected, on hardware where the memory for
    each token has been measured."""
    model = setup.model
    params = models.CATALOGUE[model].params_b
    if setup.method == "lora":
        held = params * (models.BYTES_PER_PARAM[setup.precision]
                         + LORA_SHARE * TRAINED_BYTES)
    else:
        held = params * TRAINED_BYTES
    most = 0.0
    if maker and setup.method != "lora":
        # Every value is trained, so none can be kept in fewer than two bytes.
        weights = params * max(2, models.BYTES_PER_PARAM[setup.precision])
        held, most = weights * maker.step_copies, weights * maker.update_copies
    # One saved layer input for each token in the batch, at two bytes a value.
    shape = models.architecture_for(model, params)
    each = shape.layers * shape.hidden * 2
    if maker:
        tokens = setup.batch_size * longest
        words = models.VOCABULARY.get(model, models.USUAL_VOCABULARY)
        return max(most, held + tokens * each / 1e9
                   + maker.batch_memory * (tokens / 1000) ** 0.4
                   + maker.vocabulary_memory * words * (tokens / 1000) ** 0.9)
    batch = setup.batch_size * length * each / 1e9
    return held + max(SPARE * held, batch)


def _stages(rounds: int, passes: int, train: float, test: float,
            loading: float = LOADING_SHARE,
            testing_power: float = TESTING_POWER) -> list[dict]:
    """Loading, then training and testing in turn, for the section planner."""
    curve = {"power_profile": "mixed"}
    stages = [{"label": "loading", "share": loading,
               "coefficient": LOADING_POWER, **curve}]
    whole = (1 - loading) / (train + test)
    for number in range(1, rounds + 1):
        name = (f"pass {number}" if rounds == passes else
                f"part {number} of {rounds}")
        stages.append({"label": f"training, {name}",
                       "share": whole * train / rounds, "coefficient": 1.0})
        if test:
            stages.append({"label": f"testing, {name}",
                           "share": whole * test / rounds,
                           "coefficient": testing_power, **curve})
    return stages


#: The Apple chips also sold in machines without a fan, the MacBook Air and iPad. Once
#: hot, an M2 iPad Air took 1.52 times as long here on 30 Dec 2026. A published test of
#: an M3 MacBook Air lost 27% of its speed. Estimates are for a cool chip.
_NO_FAN = re.compile(r"m[1-5](-\d+)?")
HOT_AFTER_MINUTES = 10

#: How far off an estimate is taken to be until enough runs have finished on the
#: device, by where its speed comes from: a scan, a similar chip, or the maker's
#: published figures. These are judgements, not measurements.
UNTESTED_MISS = {"scan": 0.25, "similar": 0.4, None: 0.6}


def _miss(device: SavedDevice, basis: str | None, corrected: float,
          trains: bool = True) -> tuple[float, int]:
    """How far off the estimated time usually is, as a share, and how many
    finished runs that is from."""
    from training import learned

    def hours(setup: dict, data: dict, answer: float | None) -> float:
        now = next((item for item in EXAMPLE_DATASETS if item.id == data.get("id")),
                   None)
        if now:  # what is known about the dataset today
            data = {**data, "tokens_each": now.tokens_each, "spread": now.spread}
        return estimate(device, ModelSetup(**setup), Dataset(**data),
                        learn=False, answer=answer)["runtime_hours"]

    return (learned.usual_miss(device.description, hours, corrected, trains)
            or (UNTESTED_MISS[basis], 0))


def _learned(device: SavedDevice, setup: ModelSetup) -> dict | None:
    """What finished runs on this device say about its estimates. Where the
    differences between models have been measured, runs of every model count.
    Elsewhere only those of the same model do."""
    from training import learned  # it needs nothing from here until now

    def plain(setup: dict, data: dict, answer: float | None) -> tuple[float, float]:
        found = estimate(device, ModelSetup(**setup), Dataset(**data), learn=False,
                         answer=answer)
        return found["runtime_hours"], found["it_power_kw"]

    return learned.correction(
        device.description, None if makers.of(device.chip).training else setup.model,
        setup.method, plain)


def _trial(examples: int) -> int | None:
    """How many examples to try before a job of this many, or None if it is short."""
    fewest, most = TRIAL
    count = min(most, int(examples * TRIAL_SHARE))
    return count if count >= fewest else None


def estimate(device: SavedDevice, setup: ModelSetup, data: Dataset,
             learn: bool = True, answer: float | None = None) -> dict:
    """How long this setup takes on this data and device, the power it draws
    and the stages it goes through. Accelerators the setup leaves free, and
    their share of the CPU, are not counted. Finished runs on the same device
    correct the time and power, unless `learn` is False. `answer` is how long the
    answers are, in tokens, if that is known."""
    used = _used(device, setup)
    model = models.CATALOGUE[setup.model]
    if model.reads != data.kind:
        raise DeviceError(f"{model.name} reads {model.reads}, but {data.name} "
                          f"holds {data.kind}, so change one of them")
    pieces = model.reads != "text"
    if pieces:
        data = replace(data, tokens_each=model.pieces, spread=0.0)
        setup = replace(setup, sequence_length=model.pieces)
    data = replace(data, tokens_each=data.tokens_each
                   * models.TEXT_TOKENS.get(setup.model, 1.0))
    # Longer examples are cut to the sequence length.
    length = data.cut_length(setup.sequence_length)
    tokens = data.examples * length * setup.passes
    part = METHODS[setup.method]
    train = test = 0.0
    work, stages, rounds = tokens, None, 0
    if setup.trains:
        rounds = min(setup.passes, MOST_ROUNDS)
        train = tokens * (1 - data.test_share) * part
        # Tested once a round, which is every pass unless there are many.
        test = data.examples * length * data.test_share * rounds * TEST_PART
        work = train + test
    # Measured on this maker's chips, or None.
    maker = makers.training_for(device.chip)
    testing_power = TESTING_POWER
    rule = makers.of(device.chip).examples if pieces else None
    chip, basis = known.for_training(device.chip)
    if not (setup.trains or rule):
        chip = device.chip
    if pieces and not setup.trains:
        test = tokens * TEST_PART
        work = test
    if rule:
        shape = models.architecture_for(setup.model, model.params_b)
        size = model.params_b * 1e9, shape.layers, shape.hidden
        row = length, length, length ** 2, setup.batch_size
        (each, power), (testing, running_power) = (
            known.full_work(part, *size, *row) for part in (rule.training, rule.running))
        train *= each
        test *= testing / TEST_PART
        work = train + test
        testing_power = running_power / power
        chip = replace(chip, tdp_watts=min(device.chip.tdp_watts, chip.tdp_watts * (
            train * power + test * running_power) / work))
    elif setup.trains and maker:
        params = models.CATALOGUE[setup.model].compute_params_b
        shape = models.architecture_for(setup.model, params)
        size = params * 1e9, shape.layers, shape.hidden
        rows = data.rows(setup.sequence_length, setup.batch_size)
        each = (known.layer_work(maker, *size)
                * known.batch_work(maker, length, *rows, setup.batch_size)
                * maker.model_time.get(setup.model, 1.0))
        power = (known.width_power(maker, shape.hidden)
                 * known.batch_power(maker, setup.batch_size * length))
        testing_power = maker.test_power
        test *= maker.test_part / TEST_PART * each
        if setup.method == "lora":
            train *= each
        else:
            full, full_power = known.full_work(maker.full, *size, length, *rows,
                                               setup.batch_size)
            train *= full
            test *= maker.full_test_part
            testing_power *= maker.full_test_power
            testing_power *= power / full_power
            power = ((train * full_power + test * testing_power * full_power)
                     / (train + test))
        work = train + test
        # Never more than the chip draws flat out.
        chip = replace(chip, tdp_watts=min(
            device.chip.tdp_watts, chip.tdp_watts * power))
    result = estimate_device(
        WorkloadSpec(model_key=setup.model,
                     task="training" if setup.trains or pieces else "inference",
                     precision=setup.precision, tokens=work,
                     accelerator_count=used, batch_size=setup.batch_size,
                     context_length=setup.sequence_length), chip)
    hours, power = result.runtime_hours, result.it_power_kw
    runs = None if setup.trains or pieces else makers.of(device.chip).inference
    # Runs of text say nothing about images or sound.
    told = setup.trains or setup.method == "evaluation" or setup.answer_tokens
    if runs:
        # Running a model is mostly reading memory, and testing one is arithmetic.
        writes = setup.method == "inference"
        seconds, watts, needed = known.inference(
            runs, device.chip, setup.model, setup.precision, setup.batch_size,
            *data.rows(setup.sequence_length, setup.batch_size), writes)
        batches = max(1.0, data.examples / setup.batch_size) * setup.passes
        if setup.answer_tokens:
            prompt = length + setup.asked_tokens
            if learn and answer is None:
                from training import learned  # it needs nothing from here until now

                answer = learned.answer_length(setup, data.id)
            batches = data.examples * setup.passes
            seconds, watts, needed = known.answering(
                runs, device.chip, setup.model, setup.precision, setup.batch_size,
                prompt, setup.answer_tokens, answer, batches)
            tokens = batches * (prompt + (answer or setup.answer_tokens))
        hours, power = seconds * batches / used / 3600, watts * used / 1000
        if maker and told:  # the model has to be read first, and linked data fetched
            starting = (maker.load_start + maker.load_per_gb
                        * models.CATALOGUE[setup.model].weight_gb("bf16")
                        + (LINK_SECONDS if data.link else 0.0)) / 3600
            power = (power * (hours + LOADING_POWER * starting)) / (hours + starting)
            hours += starting
    corrected = _learned(device, setup) if learn and told and not pieces else None
    if corrected:
        hours *= corrected["time"]
        # Never more than the chips draw flat out.
        power = min(power * corrected["power"],
                    max(power, device.chip.tdp_watts * used / 1000))
    miss, range_runs = 0.0, 0
    if learn and pieces:
        miss = UNTESTED_MISS[basis]
    elif learn and (setup.trains or runs and told):
        miss, range_runs = _miss(device, basis,
                                 corrected["time"] if corrected else 1.0, setup.trains)
    if setup.trains:
        loading = LOADING_SHARE
        if maker:
            weights = models.CATALOGUE[setup.model].weight_gb(setup.precision)
            loading = min(loading, (maker.load_start + maker.load_per_gb * weights)
                          / (hours * 3600))
        stages = _stages(rounds, setup.passes, train, test, loading, testing_power)
    elif runs and told and maker:
        loading = min(1.0, starting / hours)
        stages = [{"label": "loading", "share": loading, "coefficient": LOADING_POWER,
                   "power_profile": "mixed"},
                  {"label": "answering" if writes else "scoring",
                   "share": 1 - loading, "coefficient": 1.0}]
    if rule:
        copies, values, spare = (rule.training_memory if setup.trains
                                 else rule.running_memory)
        wide = max(2, models.BYTES_PER_PARAM[setup.precision])
        needed = used * (spare + wide / 1e9 * (
            copies * model.params_b * 1e9 + values * shape.layers * shape.hidden
            * setup.batch_size * length))
    elif pieces and not setup.trains:
        needed = model.weight_gb(setup.precision) * (1 + SPARE)
    elif setup.trains:
        needed = _memory_gb(setup, length, data.longest(setup.sequence_length), maker)
    elif runs and setup.answer_tokens:
        needed = used * known.answering(
            runs, device.chip, setup.model, setup.precision, setup.batch_size,
            data.longest(setup.sequence_length) + setup.asked_tokens,
            setup.answer_tokens)[2]
    elif runs:
        # Each chip holds its own copy of the model and its own batch.
        longest = data.longest(setup.sequence_length)
        needed = used * known.inference(
            runs, device.chip, setup.model, setup.precision, setup.batch_size,
            longest, longest ** 2, writes)[2]
    else:
        needed = result.memory_required_gb
    cpu_power = device.cpu_power_kw * used / device.count
    held = round(data.examples * data.test_share)
    summary = (f"{tokens / 1e6:,.3g} million tokens" if tokens < 1e9 else
               f"{tokens / 1e9:,.3g} billion tokens")
    each_one = READS[data.kind]
    summary = (f"{data.examples:,} {each_one}s" if pieces else
               f"{summary}: {data.examples:,} examples")
    if setup.passes > 1:
        summary += f", {setup.passes:,} passes"
    if setup.trains and held:
        summary += f", tested on {held:,} of them " + (
            "at the end" if rounds == 1 else
            "after each pass" if rounds == setup.passes else f"{rounds} times")
    if data.tokens_each > setup.sequence_length and not data.spread:
        summary += f", each cut to {setup.sequence_length:,} tokens"
    elif length < 0.99 * data.tokens_each:
        summary += f", with long ones cut to {setup.sequence_length:,} tokens"
    if runs and setup.answer_tokens:
        summary += (f". Its answers were {answer:,.0f} tokens long last time"
                    if answer else f". Each answer is taken to be as long as it can, "
                    f"{setup.answer_tokens:,} tokens")
    elif runs:
        summary += (", all counted as written by the model" if writes else
                    ", all read by the model")
    return {
        "device_id": device.id,
        "setup": setup.stored(),
        "data": data.stored(),
        "run_mode": "fine_tuning" if setup.method == "lora" else setup.method,
        "tokens": tokens,
        "summary": summary + ".",
        "section_profile": stages,
        "accelerators_used": used,
        "hourly_cost": device.hourly_cost,
        "hardware_cost_per_hour": (device.hourly_cost or 0.0) * used,
        "hardware": device.description + (
            "" if used == device.count else f", using {used:,}"),
        "compute_unit": "cpu" if device.chip.kind == "CPU" else "gpu",
        "runtime_hours": hours,
        "runtime_low_hours": hours / (1 + miss),
        "runtime_high_hours": hours * (1 + miss),
        "range_runs": range_runs,
        "it_power_kw": power + cpu_power,
        "cpu_power_kw": cpu_power,
        "memory_required_gb": needed,
        "memory_available_gb": result.memory_available_gb,
        "fits": needed <= result.memory_available_gb,
        "power_limit_supported": device.chip.kind in POWER_LIMITED,
        "provenance": result.provenance,
        "basis": basis,
        "may_have_no_fan": bool(_NO_FAN.fullmatch(device.accelerator)
                                and hours * 60 > HOT_AFTER_MINUTES),
        "learned": corrected,
        "trial": _trial(data.examples)
        if runs and setup.answer_tokens and not answer else None,
    }


def pairings(device: SavedDevice, devices: list[SavedDevice],
             setup: ModelSetup, setups: list[ModelSetup],
             data: Dataset) -> dict:
    """The setups that fit this device, and the devices that fit this setup."""
    def fits(on: SavedDevice, run: ModelSetup) -> bool:
        try:
            return estimate(on, run, data)["fits"]
        except DeviceError:
            return False

    return {"setups": [run.id for run in setups if fits(device, run)],
            "devices": [on.id for on in devices if fits(on, setup)]}


def changes(device: SavedDevice, devices: list[SavedDevice],
            setup: ModelSetup, setups: list[ModelSetup],
            data: Dataset, datasets: list[Dataset]) -> dict:
    """What the job would take with one part swapped for another that fits,
    quickest first. Used to suggest a way out when a job cannot run, so a job that
    trains a model is never swapped for one that runs it."""
    def hours(items, current, job) -> list[dict]:
        found = []
        for item in items:
            if item.id == current.id:
                continue
            try:
                result = estimate(*job(item))
            except DeviceError:
                continue
            if result["fits"]:
                found.append({"id": item.id, "name": item.name,
                              "hours": result["runtime_hours"]})
        return sorted(found, key=lambda row: row["hours"])

    def work(item: ModelSetup) -> str:
        return "training" if item.trains else item.method

    setups = [item for item in setups if work(item) == work(setup)]
    return {
        "device_id": hours(devices, device, lambda item: (item, setup, data)),
        "setup_id": hours(setups, setup, lambda item: (device, item, data)),
        "dataset_id": hours(datasets, data, lambda item: (device, setup, item)),
    }
