"""A trainer that only pretends, for testing runs without a model or a Mac."""
from __future__ import annotations

import json
import os
import time


class Trainer:
    train_steps, test_steps, tokens = 20, 4, 1234

    def __init__(self, run, folder) -> None:
        self.events, self.loaded, self.folder = [], False, folder
        self.pace = float(os.environ.get("PRACTICE_STEP", "0"))
        self.fail = os.environ.get("PRACTICE_FAIL")

    def load(self) -> None:
        self.loaded = True
        self.events.append("load")

    def train(self, number, index):
        assert self.loaded
        if self.fail:
            raise RuntimeError(self.fail)
        time.sleep(self.pace)
        self.events.append(("train", number, index))
        return 3.0 / (number + index / self.train_steps), 10

    def test(self, number, index):
        assert self.loaded
        time.sleep(self.pace)
        self.events.append(("test", number, index))
        return 3.0 / number, 10

    # Running a model over data, instead of training it.
    done, count = 0, 20
    data_seconds = 0.0

    def step(self) -> float:
        assert self.loaded
        time.sleep(self.pace)
        if self.folder:
            with (self.folder / "answers.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps({"row": self.done, "text": "What is this?",
                                      "answer": "A tune."}) + "\n")
        self.done += 1
        self.events.append(("answer", self.done))
        return self.done / self.count

    def results(self):
        return {"examples": self.done, "read": 50 * self.done,
                "written": 10 * self.done, "cut": 1}

    def finish(self) -> None:
        self.events.append("finish")

    def reading(self):
        return "Music: piano Description: A calm piano tune."

    def sample(self):
        return {"prompt": "Music: piano\nDescription:", "text": "A calm piano tune."}

    def peak_memory_gb(self) -> float:
        return 2.5

    def save(self, folder=None) -> None:
        self.events.append("save")

    def unload(self) -> None:
        self.loaded = False
        self.events.append("unload")

    def resume(self, folder=None) -> None:
        self.loaded = True
        self.events.append("resume")

    def take_over(self, folder) -> None:
        assert self.loaded and (folder / "place.json").is_file()
        self.events.append("take over")
