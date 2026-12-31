"""Fine-tunes a language model on an Apple chip with MLX."""
from __future__ import annotations

import gc
import os
import random
import time
from pathlib import Path

from training import files, own
from training.stream import AHEAD, MOST_ROWS, Stream, fetch, whole

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the files are already here

#: Usual LoRA settings. A full fine-tune changes every weight, so it takes
#: smaller steps.
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
LORA_RATE, FULL_RATE = 1e-4, 1e-5
#: Batches are padded to a multiple of this, so few shapes are needed.
PAD_TO = 32
#: MLX keeps freed memory for reuse, without limit unless told. Batches of
#: many lengths made it grow until the Mac was swapping to disk.
KEEP_BYTES = 500_000_000

#: Layer classes already set to store less while training.
_CHECKPOINTED: set[type] = set()


def checkpoint_once(layer, checkpoint) -> None:
    """MLX changes the layer's class for good, so only the first load may do it.
    Done again after each pause, every value would be worked out once more."""
    if type(layer) not in _CHECKPOINTED:
        checkpoint(layer)
        _CHECKPOINTED.add(type(layer))


class Trainer:
    def __init__(self, run: dict, folder: Path) -> None:
        self.setup, self.data = run["setup"], run["data"]
        self.folder = folder
        self.model = None

    def load(self) -> None:
        self._load_model()
        self._order: dict[int, list[int]] = {}
        if self.data.get("link"):
            self._load_stream()
            return
        # A job that uses part of a dataset takes rows spread over all of it. The
        # first rows can be unlike the rest: Wikipedia's are far longer.
        kept = self.data.get("own")
        examples = own.examples(kept) if kept else files.EXAMPLES[self.data["id"]]()
        if not examples:
            raise ValueError("there is no text to train on in this data")
        used = min(self.data["examples"], len(examples))
        examples = [examples[at * len(examples) // used] for at in range(used)]
        random.Random(0).shuffle(examples)
        held = round(len(examples) * self.data["test_share"])
        self._prompt, self._answer = examples[0] if held else examples[-1]
        rows = [self._encode(*example) for example in examples]
        self._testing = self._batches(rows[:held])
        self._training = self._batches(rows[held:])
        self.train_steps, self.test_steps = len(self._training), len(self._testing)
        self.tokens = sum(map(len, rows)) * self.setup["passes"]

    def _load_stream(self) -> None:
        """Rows come from Hugging Face, in blocks of a few batches spread over the
        whole dataset. The last of them are held back for testing."""
        link, size = self.data["link"], self.setup["batch_size"]
        began = time.monotonic()
        every = whole(link)
        waited = time.monotonic() - began

        def one(at: int) -> tuple[list[str], int]:
            return (every[at:at + 1], len(every)) if every else fetch(link, at, 1)

        first, readable = one(0)
        total = min(self.data["examples"], readable)
        self._spread = (readable, total)
        held = round(total * self.data["test_share"])
        self._block = MOST_ROWS // size * size
        self._stream = Stream(link, self._block, every, waited)
        self._parts = {"train": (0, total - held), "test": (total - held, held)}
        self.train_steps, self.test_steps = (
            -(-count // size) for _, count in self._parts.values())
        text = one(self._row(total - held))[0][0] if held else first[0]
        self._prompt = " ".join(text.split()[:24])
        self._ready: tuple = (None, [])
        self.tokens = 0  # counted as they are read

    def _row(self, at: int) -> int:
        """Where a block that is `at` rows into the part used starts in the whole
        dataset. Blocks never overlap, because the whole is never the smaller."""
        whole, used = self._spread
        return at * whole // used

    def _streamed(self, part: str, number: int, index: int) -> list[list[int]]:
        """One batch. Blocks are in a new order each pass, except that a short
        last block stays last."""
        size, block = self.setup["batch_size"], self._block
        if part == "train" and number not in self._order:
            order = list(range(self._parts[part][1] // block))
            random.Random(number).shuffle(order)
            self._order = {number: order}

        def place(at: int, part: str = part) -> tuple[int, int] | None:
            begin, count = self._parts[part]
            if at * block >= count:
                return None
            full = part == "train" and at < count // block
            start = (self._order[number][at] if full else at) * block
            return self._row(begin + start), min(block, count - start)

        at, batch = divmod(index, block // size)
        here = place(at)
        if self._ready[0] != here:
            after = [place(at + n) for n in range(1, AHEAD + 1)]
            if part == "train":  # testing follows
                after += [place(n, "test") for n in range(AHEAD)]
            rows = [self._encode(text, "") for text in
                    self._stream.rows(*here, after=[row for row in after if row])]
            self._ready = (here, sorted(rows, key=len))
        rows = self._ready[1][batch * size:(batch + 1) * size]
        self.tokens += sum(map(len, rows))
        return rows

    @property
    def data_seconds(self) -> float:
        """How long the training stood still waiting for data."""
        return self._stream.waited if self.data.get("link") else 0.0

    _shown: list[int] | None = None

    def _load_model(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx_lm import load
        from mlx_lm.tuner.trainer import grad_checkpoint
        from mlx_lm.tuner.utils import linear_to_lora_layers

        self.mx, self.nn = mx, nn
        mx.random.seed(0)
        mx.set_cache_limit(KEEP_BYTES)
        self.model, self.tokenizer = load(
            str(files.folder(files.MODELS[self.setup["model"]])))
        lora = self.setup["method"] == "lora"
        if lora:
            self.model.freeze()
            linear_to_lora_layers(self.model, len(self.model.layers), LORA)
        # Works some values out twice instead of storing them, which halves
        # the memory for a little more time. It applies to every layer.
        checkpoint_once(self.model.layers[0], grad_checkpoint)
        self.model.train()
        self.optimiser = optim.Adam(learning_rate=LORA_RATE if lora else FULL_RATE)
        self._steps = None
        mx.eval(self.model.parameters())

    def _compiled(self) -> tuple:
        """One step of training and one of testing. MLX works out each once for
        every shape of batch and then repeats it, which took 17% to 29% less time
        than working it out at every step. Made after the weights are in place,
        because they keep hold of the ones they were made with."""
        mx, model, optimiser = self.mx, self.model, self.optimiser
        optimiser.init(model.trainable_parameters())
        gradient = self.nn.value_and_grad(model, self._loss)

        def train(tokens, lengths):
            found, change = gradient(model, tokens, lengths)
            optimiser.update(model, change)
            return found

        state = [model.state, optimiser.state]
        return (mx.compile(train, inputs=state, outputs=state),
                mx.compile(lambda *batch: self._loss(model, *batch),
                           inputs=[model.state]))

    def _encode(self, prompt: str, answer: str) -> list[int]:
        tokens = self.tokenizer.encode(prompt + answer)
        return [*tokens, self.tokenizer.eos_token_id][:self.setup["sequence_length"]]

    def _batches(self, rows: list[list[int]]) -> list[list[list[int]]]:
        """Rows of similar length together, so little is padding."""
        rows = sorted((row for row in rows if len(row) > 1), key=len)
        size = self.setup["batch_size"]
        return [rows[at:at + size] for at in range(0, len(rows), size)]

    def _arrays(self, rows: list[list[int]]):
        width = -(-max(map(len, rows)) // PAD_TO) * PAD_TO
        tokens = self.mx.array([row + [0] * (width - len(row)) for row in rows])
        return tokens, self.mx.array([len(row) for row in rows])

    def _loss(self, model, tokens, lengths):
        scores = model(tokens[:, :-1])
        places = self.mx.arange(1, tokens.shape[1])
        real = places[None, :] < lengths[:, None]
        losses = self.nn.losses.cross_entropy(scores, tokens[:, 1:]) * real
        count = self.mx.maximum(real.sum(), 1)  # a batch can be all empty rows
        return losses.astype(self.mx.float32).sum() / count, count

    def train(self, number: int, index: int) -> tuple[float, int]:
        if self.data.get("link"):
            rows = self._streamed("train", number, index)
        else:
            if number not in self._order:
                order = list(range(self.train_steps))
                random.Random(number).shuffle(order)
                self._order = {number: order}
            rows = self._training[self._order[number][index]]
        self._shown = rows[0]
        self._steps = self._steps or self._compiled()
        loss, count = self._steps[0](*self._arrays(rows))
        self.mx.eval(self.model.trainable_parameters(), self.optimiser.state, loss)
        return loss.item(), count.item()

    def test(self, number: int, index: int) -> tuple[float, int]:
        rows = (self._streamed("test", number, index) if self.data.get("link")
                else self._testing[index])
        self._steps = self._steps or self._compiled()
        loss, count = self._steps[1](*self._arrays(rows))
        self.mx.eval(loss, count)
        return loss.item(), count.item()

    def reading(self) -> str | None:
        """The start of an example it is learning from, for the page."""
        if not self._shown or self.tokenizer is None:
            return None
        return " ".join(self.tokenizer.decode(self._shown[:60]).split())

    def sample(self) -> dict:
        """What the model writes for one example it is not trained on."""
        from mlx_lm import generate

        self.model.eval()
        text = generate(self.model, self.tokenizer, prompt=self._prompt,
                        max_tokens=80)
        self.model.train()
        return {"prompt": self._prompt, "text": text.strip()}

    def peak_memory_gb(self) -> float:
        return self.mx.get_peak_memory() / 1e9

    # ---- saving, so the run can pause

    def _files(self, folder: Path | None) -> tuple[str, str]:
        folder = folder or self.folder
        return (str(folder / "weights.safetensors"),
                str(folder / "optimiser.safetensors"))

    def save(self, folder: Path | None = None) -> None:
        from mlx.utils import tree_flatten

        weights, optimiser = self._files(folder)
        self.mx.save_safetensors(
            weights, dict(tree_flatten(self.model.trainable_parameters())))
        self.mx.save_safetensors(
            optimiser, dict(tree_flatten(self.optimiser.state)))

    def unload(self) -> None:
        self.model = self.tokenizer = self.optimiser = self._steps = None
        gc.collect()
        self.mx.clear_cache()

    def resume(self, folder: Path | None = None) -> None:
        self._load_model()
        self.take_over(folder)

    def take_over(self, folder: Path | None = None) -> None:
        """Go on from what was saved, with the model as it was loaded."""
        from mlx.utils import tree_unflatten

        weights, optimiser = self._files(folder)
        self.model.load_weights(weights, strict=False)
        self.optimiser.state = tree_unflatten(list(self.mx.load(optimiser).items()))
        self.mx.eval(self.model.parameters(), self.optimiser.state)
