"""Runs a trained model over a dataset on an Apple chip with MLX. It either writes an
answer to every example, or reads them all to score how well it predicts them."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

from training import files, own
from training.mlx_trainer import KEEP_BYTES, LORA, PAD_TO
from training.stream import AHEAD, MOST_ROWS, Stream, fetch, whole

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the files are already here

#: Prompts worked through at once before an answer starts. More needs more memory.
MOST_PROMPTS = 8
#: New examples start once this share of the places is free, as one over it. Each
#: start copies the text of every answer under way, so a few start together. Half
#: was 7% to 64% quicker than one at a time in three tests on 31 Dec 2026.
START_TOGETHER = 2
#: Tokens scored together when a model is tested. `makers.py` has it too.
SCORED_AT_ONCE = 1024
#: Words that end a turn in a chat. Some models have them without saying so.
ENDS = ("<|im_end|>", "<|endoftext|>", "</s>")
#: Where the answers are kept, in the run's folder.
ANSWERS = "answers.jsonl"


class Rows:
    """The text of each example, a block at a time. A job that uses part of a dataset
    takes rows spread over all of it."""

    def __init__(self, data: dict) -> None:
        self.link, self._stream = data.get("link"), None
        if self.link:
            began = time.monotonic()
            every = whole(self.link)
            readable = len(every) if every else fetch(self.link, 0, 1)[1]
            self._stream = Stream(self.link, MOST_ROWS, every, time.monotonic() - began)
        else:
            kept = data.get("own")
            # An example's answer is for training on. What it asks is enough here.
            self._texts = (["".join(parts) for parts in own.examples(kept)] if kept else
                           [asks for asks, _ in files.EXAMPLES[data["id"]]()])
            readable = len(self._texts)
        self.count = min(data["examples"], readable)
        if not self.count:
            raise ValueError("there is no text in this data")
        self._readable = readable

    def _place(self, block: int) -> tuple[int, int] | None:
        at = block * MOST_ROWS
        if at >= self.count:
            return None
        return at * self._readable // self.count, min(MOST_ROWS, self.count - at)

    def numbers(self, block: int) -> range:
        """The rows of a block. Empty after the last."""
        start, count = self._place(block) or (0, 0)
        return range(start, start + count)

    def block(self, number: int) -> list[tuple[int, str]]:
        """Each row's number in the dataset and its text. Empty after the last."""
        here = self._place(number)
        if here is None:
            return []
        start, count = here
        if self._stream:
            after = [self._place(number + n) for n in range(1, AHEAD + 1)]
            texts = self._stream.rows(start, count, after=[row for row in after if row])
        else:
            texts = self._texts[start:start + count]
        return list(enumerate(texts, start))

    @property
    def waited(self) -> float:
        return self._stream.waited if self._stream else 0.0


class Answerer:
    def __init__(self, run: dict, folder: Path) -> None:
        self.setup, self.data, self.folder = run["setup"], run["data"], folder
        self.trained = folder.parent / run["uses"] if run.get("uses") else None
        self.earlier = folder.parent / run["carries_on"] if run.get("carries_on") else None
        self._have: set[int] = set()  # rows an earlier run answered
        self.writes = self.setup["method"] == "inference"
        self.model = self._batches = self._out = None
        self.done = self.read = self.written = self.cut = 0
        self._waiting: list[tuple[int, str, list[int]]] = []  # rows not begun
        self._begun: dict[int, list] = {}  # by the library's number for each
        self._block, self._last = 0, ""
        self._error, self._scored = 0.0, 0

    def load(self) -> None:
        self._load_model()
        self._rows = Rows(self.data)
        self.count = self._rows.count
        if self.writes:
            self._out = (self.folder / ANSWERS).open("w", encoding="utf-8")
            if self.earlier:
                for found in own.answered(self.earlier / ANSWERS):
                    self._have.add(found["row"])
                    self._out.write(json.dumps(found, ensure_ascii=False) + "\n")
                self._out.flush()
                self.count -= len(self._have)

    def _load_model(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load

        self.mx = mx
        mx.set_cache_limit(KEEP_BYTES)
        bits = {"int8": 8, "int4": 4}.get(self.setup.get("precision"))
        # A model to be stored in fewer bits is read a layer at a time, so the whole of
        # it is never in memory at full size.
        self.model, self.tokenizer = load(
            str(files.folder(files.MODELS[self.setup["model"]])), lazy=bool(bits))
        if self.trained:
            self._use_trained()
        if bits:
            nn.quantize(self.model, 64, bits)
            for layer in self.model.model.layers:
                mx.eval(layer.parameters())
        self.model.eval()
        mx.eval(self.model.parameters())
        mx.clear_cache()
        words = self.tokenizer.get_vocab()
        self._chats = files.MODELS[self.setup["model"]].get("chat", False)
        ends = {*self.tokenizer.eos_token_ids, *(words[end] for end in ENDS if end in words)}
        # A model that was never taught to chat does not say when it has finished. It
        # goes on to make up more questions, so its answer ends at the first empty line.
        self._breaks = {} if self._chats or not self.setup.get("goal", "").strip() else {
            number: text for number in words.values()
            if "\n\n" in (text := self.tokenizer.decode([number]))}
        self._ends = [[end] for end in {*ends, *self._breaks}]
        if self._breaks:
            line, = self.tokenizer.encode("\n", add_special_tokens=False)[-1:]
            self._ends.append([line, line])
        self._score = None

    def _use_trained(self) -> None:
        """Put in what the model learned in an earlier run on this computer."""
        from mlx.utils import tree_unflatten
        from mlx_lm.tuner.utils import linear_to_lora_layers

        setup = json.loads((self.trained / "run.json").read_text("utf-8"))["setup"]
        lora = setup["method"] == "lora"
        if lora:
            linear_to_lora_layers(self.model, len(self.model.layers), LORA)
        self.model.load_weights(str(self.trained / "weights.safetensors"), strict=False)
        if lora:  # added into the model, so it runs as quickly as before
            self.model.update_modules(tree_unflatten(
                [(name, layer.fuse()) for name, layer in self.model.named_modules()
                 if hasattr(layer, "fuse")]))

    def _prompt(self, text: str) -> list[int]:
        """What the model is shown: what to do, then the example, cut if it is long.
        A model trained here with nothing more to do carries on from the example, as
        it was trained to."""
        most, task = self.setup["sequence_length"], self.setup.get("goal", "").strip()
        tokens = self.tokenizer.encode(text)
        if len(tokens) > most:
            text = self.tokenizer.decode(tokens[:most], skip_special_tokens=True)
        asked = f"{task}\n\n{text}" if task else text
        if self.trained and not task:
            return self.tokenizer.encode(text)
        if self._chats:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": asked}], add_generation_prompt=True,
                enable_thinking=False)
        return self.tokenizer.encode(asked + "\n\nAnswer:" if task else asked)

    def _more(self) -> bool:
        """Read the next block. Rows of similar length go together. False at the end."""
        while (rows := self._rows.numbers(self._block)) and self._have.issuperset(rows):
            self._block += 1  # all of it was answered before
        found = self._rows.block(self._block)
        self._block += 1
        for row, text in found:
            if row in self._have:
                continue
            if not text.strip():
                self._keep(row, text, "")  # nothing to answer
                continue
            tokens = (self._prompt(text) if self.writes else
                      self.tokenizer.encode(text)[:self.setup["sequence_length"]])
            self._waiting.append((row, text, tokens))
        self._waiting.sort(key=lambda row: len(row[2]))
        return bool(found)

    def _keep(self, row: int, text: str, answer: str) -> None:
        self.done += 1
        if self.writes:
            self._out.write(json.dumps(
                {"row": row, "text": text, "answer": answer}, ensure_ascii=False) + "\n")

    def step(self) -> float:
        """Do a little more, and return the share that is done."""
        if self.writes:
            self._write()
        else:
            self._read()
        begun = sum(len(row[2]) for row in self._begun.values())
        part = begun / self.setup["answer_tokens"] if self.writes else 0.0
        return 1.0 if self.done >= self.count else min(
            0.9999, (self.done + part) / self.count)

    def _writer(self, size: int):
        from mlx_lm.generate import BatchGenerator

        return BatchGenerator(
            self.model, max_tokens=self.setup["answer_tokens"],
            stop_tokens=self._ends, completion_batch_size=size,
            prefill_batch_size=min(size, MOST_PROMPTS))

    def _write(self) -> None:
        """One more word of each answer under way. A new example starts as soon as an
        answer ends, so the chip is not kept waiting by the longest."""
        size = self.setup["batch_size"]
        self._batches = self._batches or self._writer(size)
        room = size - len(self._begun) >= max(1, size // START_TOGETHER)
        while (room or not self._begun) and len(self._begun) < size and (
                self._waiting or self._more()):
            if self._waiting:
                row, text, tokens = self._waiting.pop(0)
                number, = self._batches.insert([tokens])
                self._begun[number] = [row, text, [], tokens]
        if not self._begun:
            return
        for reply in self._batches.next_generated():
            row, text, answer, tokens = self._begun[reply.uid]
            if reply.finish_reason != "stop" or reply.token in self._breaks:
                answer.append(reply.token)
            if reply.finish_reason is None:
                continue
            del self._begun[reply.uid]
            self.read += len(tokens)
            self.written += len(answer)
            self.cut += reply.finish_reason == "length"
            words = self.tokenizer.decode(answer, skip_special_tokens=True).strip()
            self._last = words or self._last
            self._keep(row, text, words)

    def _read(self) -> None:
        """Score one batch: how surprised the model is by each next word."""
        import mlx.nn as nn

        mx, size = self.mx, self.setup["batch_size"]
        while not self._waiting and self._more():
            pass
        batch, self._waiting = self._waiting[:size], self._waiting[size:]
        rows = [tokens for _, _, tokens in batch if len(tokens) > 1]
        self.done += len(batch)
        self.read += sum(len(tokens) for _, _, tokens in batch)
        if not rows:
            return

        if not self._score:
            tied = getattr(self.model.args, "tie_word_embeddings", False)
            words = (self.model.model.embed_tokens.as_linear if tied
                     else self.model.lm_head)

            def score(thought, next_words, real):
                scores = words(thought).astype(mx.float32)
                return (nn.losses.cross_entropy(scores, next_words) * real).sum()

            self._score = mx.compile(self.model.model), mx.compile(score)
        think, score = self._score
        width = -(-max(map(len, rows)) // PAD_TO) * PAD_TO
        tokens = mx.array([row + [0] * (width - len(row)) for row in rows])
        real = mx.arange(1, width)[None, :] < mx.array([len(row) for row in rows])[:, None]
        thought, next_words = think(tokens[:, :-1]), tokens[:, 1:]
        # The scores for every word the model knows take most of the memory, so they
        # are worked out for a part of the text at a time.
        wide = max(1, SCORED_AT_ONCE // len(rows))
        for at in range(0, width - 1, wide):
            part = slice(None), slice(at, at + wide)
            self._error += score(thought[part], next_words[part], real[part]).item()
        self._scored += sum(len(row) - 1 for row in rows)

    # ---- what the page shows

    @property
    def data_seconds(self) -> float:
        return self._rows.waited

    @property
    def tokens(self) -> int:
        return self.read + self.written

    def reading(self) -> str | None:
        """The last answer it wrote."""
        return " ".join(self._last.split())[:400] or None

    def results(self) -> dict:
        found = {"examples": self.done, "read": self.read}
        if self.writes:
            return {**found, "written": self.written, "cut": self.cut}
        return {**found, "error": self._error / self._scored if self._scored else None}

    def peak_memory_gb(self) -> float:
        return self.mx.get_peak_memory() / 1e9

    # ---- pausing and finishing

    def save(self) -> None:
        if self.writes:
            self._out.flush()

    def unload(self) -> None:
        """Answers under way are written again from the start after the pause."""
        self._waiting = [(row, text, tokens) for row, text, _, tokens
                         in self._begun.values()] + self._waiting
        self._begun = {}
        if self._batches:
            self._batches.close()
        self.model = self.tokenizer = self._batches = self._score = None
        gc.collect()
        self.mx.clear_cache()

    def resume(self) -> None:
        self._load_model()

    def finish(self) -> None:
        """Put the answers in the order of the dataset."""
        if not self.writes or not self._out:
            return  # it only reads, or was stopped before it began
        self._out.close()
        path = self.folder / ANSWERS
        with path.open(encoding="utf-8") as out:
            # Not splitlines(), which also splits at marks an answer may hold.
            lines = sorted(out, key=lambda line: json.loads(line)["row"])
        draft = path.with_suffix(".tmp")
        draft.write_text("".join(lines), encoding="utf-8")
        os.replace(draft, path)
