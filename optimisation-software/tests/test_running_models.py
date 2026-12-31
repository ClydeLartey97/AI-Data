"""Jobs that run a trained model over a dataset, or test it on one."""
from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import replace

import pytest

from hardware import catalogue, known, makers, saved
from tests.practice_trainer import Trainer
from tests.test_training_runs import MAC, Clock, Meter
from training import learned, mlx_answers, runs
from training.worker import Worker

DATA = next(item for item in saved.EXAMPLE_DATASETS if item.id == "example-gsm8k")
WRITE = saved.ModelSetup("saved-1", "Solve", "qwen25-0.5b", "inference", batch_size=2,
                         sequence_length=512, goal="Solve this.", answer_tokens=100)
READ = replace(WRITE, method="evaluation", answer_tokens=None, goal="")


@pytest.fixture(autouse=True)
def _own_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINING_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("TRAINING_FILES", str(tmp_path / "files"))
    monkeypatch.setenv("TRAINING_TRAINER", "tests.practice_trainer:Trainer")


# ---- starting one

def test_a_job_that_runs_or_tests_a_model_can_be_started_here():
    assert runs.problem(MAC, WRITE, DATA) is None
    assert runs.problem(MAC, READ, DATA) is None


@pytest.mark.parametrize("setup, said", [
    (replace(WRITE, answer_tokens=None), "how long an answer can be"),
    (replace(WRITE, passes=2), "one pass"),
    (replace(READ, passes=3), "one pass"),
    (replace(WRITE, model="llama31-8b"), "cannot be run from here yet"),
    (replace(WRITE, method="training", answer_tokens=None), "from scratch cannot"),
])
def test_what_cannot_be_started_is_explained(setup, said):
    assert said in runs.problem(MAC, setup, DATA)


def test_the_examples_that_can_be_started_here_are_known():
    assert [item.id for item in saved.EXAMPLE_SETUPS if not runs.setup_problem(item)] == [
        "example-small", "example-answer"]


def test_a_setup_keeps_its_longest_answer_only_when_it_writes():
    raw = {**WRITE.stored(), "answer_tokens": 64}
    kept = saved.parse_setup(raw, "saved-2")
    assert kept.answer_tokens == 64
    assert saved.ModelSetup(**kept.stored()).answer_tokens == 64
    assert "answer_tokens" not in saved.parse_setup(
        {**raw, "method": "lora"}, "saved-2").stored()
    for wrong in (0, -1, 1.5, "ten", True, 10**9):
        with pytest.raises(saved.DeviceError, match="longest answer"):
            saved.parse_setup({**raw, "answer_tokens": wrong}, "saved-2")
    long = "Do this. " * 150
    assert saved.parse_setup({**raw, "goal": long}, "saved-2").goal == long.strip()
    with pytest.raises(saved.DeviceError, match="200 characters"):
        saved.parse_setup({**raw, "method": "lora", "goal": long}, "saved-2")


# ---- how long it should take

def _hours(**changes):
    return saved.estimate(MAC, replace(WRITE, **changes), DATA)["runtime_hours"]


def test_longer_answers_take_longer_and_more_at_once_is_quicker():
    assert 1.5 < _hours(answer_tokens=200) / _hours() < 2.5
    assert _hours(batch_size=16) < _hours() / 3
    assert _hours(precision="int4") < _hours() / 1.5


@pytest.mark.parametrize("model,batch,prompt,longest,answer,watts", [
    ("qwen25-0.5b", 16, 68, 64, 19, 17.3), ("smollm2-360m", 16, 103, 96, 29, 15.6),
    ("qwen3-0.6b", 16, 82, 128, 32, 15.1), ("tinyllama-1.1b", 8, 125, 64, 51, 14.1)])
def test_power_is_close_to_what_long_jobs_drew_on_the_m5(
        model, batch, prompt, longest, answer, watts):
    _, guess, _ = known.answering(
        makers.MAKERS["Apple"].inference, catalogue.CATALOGUE["m5"], model, "bf16",
        batch, prompt, longest, answer, 1500)
    assert guess == pytest.approx(watts, rel=0.2)


def test_a_size_between_two_that_were_measured_is_read_off_a_line():
    points = ((2, 1.0), (4, 2.0), (16, 0.0))
    assert [known._between(points, size) for size in (1, 2, 4, 8, 16, 64)] == [
        1.0, 1.0, 2.0, 1.0, 0.0, 0.0]
    assert known._between(points[:1], 8) == 1.0


def test_the_estimate_has_the_stages_the_run_reports():
    for setup, main in ((WRITE, "answering"), (READ, "scoring")):
        found = saved.estimate(MAC, setup, DATA)
        assert [row["label"] for row in found["section_profile"]] == ["loading", main]
        assert sum(row["share"] for row in found["section_profile"]) == pytest.approx(1)
        assert found["runtime_low_hours"] < found["runtime_hours"] < found[
            "runtime_high_hours"]


def _finished(tmp_path, name, setup, written, cut=0, finished=1.0, data=DATA, examples=100,
              seconds=600.0):
    folder = tmp_path / "runs" / name
    folder.mkdir(parents=True)
    estimate = saved.estimate(MAC, setup, replace(data, examples=examples), learn=False)
    (folder / "run.json").write_text(json.dumps({
        "setup": setup.stored(), "data": replace(data, examples=examples).stored(),
        "device": MAC.description, "trainer": learned.TRAINER,
        "stages": runs._stages(estimate)}))
    (folder / "state.json").write_text(json.dumps({
        "status": "finished", "finished": finished,
        "stages": {"answering": {"seconds": seconds, "joules": 10 * seconds}},
        "tokens": 0, "results": {"examples": examples, "read": 200 * examples,
                                 "written": written * examples, "cut": cut}}))


def test_the_length_of_the_last_answers_is_used_for_the_same_job(tmp_path):
    full = _hours()
    _finished(tmp_path, "one", WRITE, 40)
    assert learned.answer_length(WRITE, DATA.id) == 40
    assert _hours() < 0.6 * full
    assert "40 tokens long last time" in saved.estimate(MAC, WRITE, DATA)["summary"]
    # Another task, model or dataset may be answered at any length.
    assert learned.answer_length(replace(WRITE, goal="Explain."), DATA.id) is None
    assert learned.answer_length(replace(WRITE, model="qwen3-0.6b"), DATA.id) is None
    assert learned.answer_length(WRITE, "example-dolly") is None
    assert learned.answer_length(replace(WRITE, answer_tokens=30), DATA.id) == 30


def test_a_short_trial_is_offered_until_the_length_of_the_answers_is_known(tmp_path):
    offered = lambda setup=WRITE, data=DATA: saved.estimate(MAC, setup, data)["trial"]
    fewest, most = saved.TRIAL
    assert offered(data=replace(DATA, examples=100_000)) == most
    assert offered(data=replace(DATA, examples=5 * fewest)) == fewest
    assert offered(data=replace(DATA, examples=5 * fewest - 1)) is None
    assert offered(READ) is None  # a test writes no answers
    _finished(tmp_path, "trial", WRITE, 40, examples=fewest)
    assert offered() is None
    # A later trial does not count for more than a run over all the data.
    _finished(tmp_path, "all", WRITE, 35, examples=5000, finished=2.0)
    _finished(tmp_path, "again", WRITE, 50, examples=fewest, finished=3.0)
    assert learned.answer_length(WRITE, DATA.id) == 35


def _trained(tmp_path, name="taught", model=WRITE.model, status="finished"):
    folder = tmp_path / "runs" / name
    folder.mkdir(parents=True)
    train = replace(WRITE, method="lora", answer_tokens=None, model=model)
    estimate = saved.estimate(MAC, train, DATA, learn=False)
    (folder / "run.json").write_text(json.dumps({
        "setup": train.stored(), "data": DATA.stored(), "stages": runs._stages(estimate)}))
    (folder / "weights.safetensors").touch()
    return replace(WRITE, trained=name)


def test_a_setup_can_use_a_model_that_was_trained_here(tmp_path, monkeypatch):
    monkeypatch.delenv("TRAINING_TRAINER", raising=False)
    setup = _trained(tmp_path)
    kept = saved.parse_setup(setup.stored(), "saved-3")
    assert kept.trained == "taught" and "trained here" in kept.description
    assert runs._cannot_use("taught", kept) is None
    assert "another model" in runs._cannot_use("taught", replace(kept, model="qwen3-0.6b"))
    (tmp_path / "runs" / "taught" / "weights.safetensors").unlink()
    assert "no longer on this computer" in runs._cannot_use("taught", kept)
    assert "not found" in runs.problem(MAC, replace(kept, trained="gone"), DATA)
    # A job that trains starts from the published model.
    assert "trained" not in saved.parse_setup(
        {**setup.stored(), "method": "lora"}, "saved-3").stored()
    for wrong in ("../other", "", 3, "a" * 90):
        with pytest.raises(saved.DeviceError, match="from the list"):
            saved.parse_setup({**setup.stored(), "trained": wrong}, "saved-3")


def test_a_trained_model_may_answer_at_another_length(tmp_path):
    _finished(tmp_path, "plain", WRITE, 40)
    assert learned.answer_length(replace(WRITE, trained="taught"), DATA.id) is None


def test_answers_cut_short_say_nothing_about_a_longer_limit(tmp_path):
    _finished(tmp_path, "one", WRITE, 95, cut=80)
    assert learned.answer_length(WRITE, DATA.id) == 95
    assert learned.answer_length(replace(WRITE, answer_tokens=400), DATA.id) is None


def test_finished_jobs_correct_the_next_one_but_not_training(tmp_path):
    train = next(item for item in saved.EXAMPLE_SETUPS if item.id == "example-small")
    before = saved.estimate(MAC, train, DATA)["runtime_hours"]
    plain = saved.estimate(MAC, replace(WRITE, answer_tokens=40),
                           replace(DATA, examples=100), learn=False)["runtime_hours"]
    # Prompts of 200 tokens are close to the 188 of the dataset and what is asked.
    for at in range(3):
        _finished(tmp_path, f"run-{at}", WRITE, 40, finished=at,
                  seconds=max(61.0, 1.5 * plain * 3600))
    told = saved.estimate(MAC, WRITE, DATA)
    assert told["learned"]["runs"] == 3 and told["learned"]["time"] > 1.2
    assert saved.estimate(MAC, train, DATA)["runtime_hours"] == before


# ---- following the plan

def _worker(tmp_path, sections, setup=WRITE):
    clock, folder = Clock(), tmp_path / "runs" / "one"
    folder.mkdir(parents=True)
    estimate = saved.estimate(MAC, setup, DATA)
    runs._write(folder / "run.json", {
        "id": "one", "job_id": "solve", "created": clock.now, "setup": setup.stored(),
        "data": DATA.stored(), "device": "M5", "sections": sections,
        "stages": runs._stages(estimate), "tokens": estimate["tokens"],
        "prices": [[999_000, 100.0]], "currency": "GBP", "pue": 1.0})

    class Timed(Trainer):
        def step(self):
            clock.now += 1
            return super().step()

    return Worker(folder, Timed(None, None), Meter(clock), clock, clock, clock.sleep), folder


def test_every_answer_is_written_once_through_a_pause(tmp_path):
    worker, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 0.5},
                                        {"start": 1_004_000.0, "until": 1.0}])
    worker.work()
    events = worker.trainer.events
    assert [row[1] for row in events if row[0] == "answer"] == list(range(1, 21))
    assert events.index("unload") < events.index("resume")
    assert events[-1] == "finish"
    found = runs.summary(folder)
    assert found["status"] == "finished" and found["pauses"] == 1
    assert found["results"]["examples"] == 20 and found["goal"] == "Solve this."
    row, = runs.history()
    assert row["results"]["written"] == 200 and row["training_tokens_per_second"] > 0


def test_it_does_not_try_the_model_before_and_after(tmp_path):
    worker, folder = _worker(tmp_path, [{"start": 1_000_000.0, "until": 1.0}], READ)
    worker.work()
    found = runs.summary(folder)
    assert found["samples"] == {} and found["test_losses"] == []
    assert [stage["label"] for stage in found["stages"]] == ["loading", "scoring"]


# ---- writing the answers

class Words:
    """A tokenizer whose tokens are letters."""

    def encode(self, text):
        return [ord(letter) for letter in text]

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(map(chr, tokens))


class Echo:
    """Writes back the first letters of each example, one a step."""

    def __init__(self, length):
        self.length, self.going, self.count = length, {}, 0

    def insert(self, prompts):
        self.count += 1
        self.going[self.count] = [prompts[0], 0]
        return [self.count]

    def next_generated(self):
        found = []
        for uid, row in list(self.going.items()):
            prompt, at = row
            row[1] += 1
            ends = at == len(prompt) - 1
            over = at == self.length - 1
            found.append(type("Reply", (), {
                "uid": uid, "token": prompt[at],
                "finish_reason": "stop" if ends else "length" if over else None}))
            if ends or over:
                del self.going[uid]
        return found

    def close(self):
        pass


@pytest.fixture
def answerer(tmp_path, monkeypatch):
    texts = ["seven", "at", "", "a longer one", "four", "nine lives", "x"]
    monkeypatch.setitem(mlx_answers.files.EXAMPLES, "example-music",
                        lambda: [(text, " the answer") for text in texts])

    class Practice(mlx_answers.Answerer):
        def _load_model(self):
            self.model, self.tokenizer = "model", Words()
            self._breaks, self._chats = {}, False
            self.mx = type("Library", (), {"clear_cache": staticmethod(lambda: None)})

        def _writer(self, size):
            assert self.model
            return Echo(self.setup["answer_tokens"])

    setup = {**WRITE.stored(), "goal": "", "answer_tokens": 6}
    made = Practice({"setup": setup, "data": {"id": "example-music", "examples": 7}},
                    tmp_path)
    made.texts = texts
    return made


def _kept(folder):
    with (folder / "answers.jsonl").open(encoding="utf-8") as lines:
        return list(map(json.loads, lines))


@pytest.mark.parametrize("pause_after", [None, 1, 4, 9])
def test_each_example_is_answered_once_in_order(answerer, tmp_path, pause_after):
    answerer.load()
    shares = []
    while not shares or shares[-1] < 1:
        shares.append(answerer.step())
        if len(shares) == pause_after:
            answerer.save()
            answerer.unload()
            answerer.resume()
        assert len(shares) < 200
    answerer.finish()
    rows = _kept(tmp_path)
    assert [row["row"] for row in rows] == list(range(7))
    assert [row["text"] for row in rows] == answerer.texts
    # The last letter is the end mark, and nothing is longer than allowed.
    assert [row["answer"] for row in rows] == [
        "seve", "a", "", "a long", "fou", "nine l", ""]
    assert answerer.results()["cut"] == 2 and answerer.results()["examples"] == 7


def test_an_answer_may_hold_marks_that_some_programs_take_for_a_new_line(
        answerer, tmp_path):
    odd = "a\u2028b\x85c"
    answerer.texts[3] = odd + "."
    answerer.load()
    while answerer.step() < 1:
        pass
    answerer.finish()
    rows = _kept(tmp_path)
    assert [row["row"] for row in rows] == list(range(7))
    assert rows[3]["answer"] == odd


def test_only_the_question_is_shown_not_its_known_answer(answerer):
    answerer.load()
    assert "the answer" not in "".join(text for _, text in answerer._rows.block(0))


def test_a_model_that_cannot_chat_stops_at_an_empty_line(answerer):
    answerer.load()
    blank = ord("|")  # stands for a token that ends a sentence and a paragraph
    answerer._breaks = {blank: "!\n\n"}
    begun = answerer._begun[1] = [0, "seven", [ord("a")], [1]]
    reply = type("Reply", (), {"uid": 1, "token": blank, "finish_reason": "stop"})
    answerer._batches = type("Batch", (), {"next_generated": lambda self: [reply]})()
    answerer.setup["batch_size"] = 1
    answerer._write()
    assert begun[2] == [ord("a"), blank]  # what came before the empty line is kept


def test_what_to_do_goes_before_each_example_and_long_ones_are_cut(answerer):
    answerer.load()
    answerer.setup.update(goal="Shorten this.", sequence_length=5)
    assert Words().decode(answerer._prompt("abcdefgh")) == (
        "Shorten this.\n\nabcde\n\nAnswer:")


def test_part_of_a_dataset_is_taken_from_all_through_it(monkeypatch):
    monkeypatch.setitem(mlx_answers.files.EXAMPLES, "example-music",
                        lambda: [(str(at), "") for at in range(1000)])
    rows = mlx_answers.Rows({"id": "example-music", "examples": 250})
    found = [row for at in range(4) for row in rows.block(at)]
    assert len(found) == len(set(found)) == 250
    assert found[0] == (0, "0") and found[-1][0] > 800
    assert all(str(number) == text for number, text in found)


def test_stopping_before_it_begins_is_not_an_error(answerer):
    answerer.finish()


# ---- carrying on

def _stopped(tmp_path, rows, status="failed", kept=0, setup=WRITE, tail=""):
    folder = tmp_path / "runs" / "20260101-000000-aaaaaa"
    folder.mkdir(parents=True)
    estimate = saved.estimate(MAC, setup, DATA)
    runs._write(folder / "run.json", {
        "id": folder.name, "job_id": "solve", "created": 1.0, "setup": setup.stored(),
        "data": DATA.stored(), "device": "M5", "sections": [{"start": 1.0, "until": 1.0}],
        "stages": runs._stages(estimate), "tokens": estimate["tokens"], "kept": kept,
        "seconds_range": [80.0, 120.0], "memory_gb": 1.0, "prices": [],
        "currency": "GBP", "pue": 1.2, "uses": None})
    runs._write(folder / "state.json", {"status": status, "progress": 0.5})
    (folder / "answers.jsonl").write_text("".join(json.dumps(
        {"row": row, "text": "q", "answer": "a"}) + "\n" for row in rows) + tail, "utf-8")
    return folder


def test_a_stopped_job_carries_on_with_the_answers_it_has(tmp_path):
    half = DATA.examples // 2
    before = _stopped(tmp_path, range(half), tail='{"row": 9999, "te')
    assert runs.summary(before)["can_carry_on"]
    old = json.loads((before / "run.json").read_text("utf-8"))
    found = runs.carry_on(before.name, [[1.0, 50.0]], "GBP", "GB")
    new = json.loads((tmp_path / "runs" / found["id"] / "run.json").read_text("utf-8"))
    assert found["id"] != before.name and found["kept"] == half
    assert new["carries_on"] == before.name and new["pue"] == 1.2
    # The model is loaded again in full, and only the rest is answered.
    load, write = zip(old["stages"], new["stages"])
    assert load[0]["seconds"] == load[1]["seconds"]
    assert write[1]["seconds"] == pytest.approx(
        write[0]["seconds"] * (1 - half / DATA.examples))
    assert sum(stage["share"] for stage in new["stages"]) == pytest.approx(1)
    assert new["seconds_range"][1] < 120


def test_stopping_again_before_it_has_begun_loses_nothing(tmp_path):
    before = _stopped(tmp_path, range(4))
    second = tmp_path / "runs" / "20260101-000001-bbbbbb"
    second.mkdir()
    run = json.loads((before / "run.json").read_text("utf-8"))
    runs._write(second / "run.json", {
        **run, "id": second.name, "carries_on": before.name, "kept": 4})
    runs._write(second / "state.json", {"status": "stopped", "progress": 0.0})
    for had in (None, '{"row": 0, "text": "q", "answer": "a"}\n'):  # none, or part
        if had:
            (second / "answers.jsonl").write_text(had, "utf-8")
        assert runs.summary(second)["can_carry_on"]
        found = runs.carry_on(second.name, [], "GBP")
        new = json.loads((tmp_path / "runs" / found["id"] / "run.json").read_text("utf-8"))
        assert new["carries_on"] == before.name and found["kept"] == 4
        until = time.time() + 15
        while runs.summary(tmp_path / "runs" / found["id"])["status"] in runs.ACTIVE:
            assert time.time() < until
            time.sleep(0.1)


def test_a_job_that_had_written_every_answer_can_still_be_finished(tmp_path):
    before = _stopped(tmp_path, range(DATA.examples))
    found = runs.carry_on(before.name, [], "GBP")
    assert found["kept"] == DATA.examples and found["finishes"]


def test_only_an_unfinished_job_that_writes_answers_can_be_carried_on(tmp_path):
    folder = _stopped(tmp_path, range(3), status="finished")
    assert not runs.summary(folder)["can_carry_on"]
    with pytest.raises(runs.RunError, match="did not finish"):
        runs.carry_on(folder.name, [], "GBP")
    for wrong in ("../elsewhere", "gone", None):
        with pytest.raises(runs.RunError, match="not found"):
            runs.carry_on(wrong, [], "GBP")
    runs._write(folder / "state.json", {"status": "stopped", "progress": 0.0})
    (folder / "answers.jsonl").write_text("")
    assert not runs.summary(folder)["can_carry_on"]  # nothing to carry on from


@pytest.mark.parametrize("had", [[0], [1, 3, 5], [2, 6, 0, 4], list(range(7))])
def test_the_rest_is_answered_and_nothing_twice(answerer, tmp_path, had):
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    (earlier / "answers.jsonl").write_text("".join(json.dumps(
        {"row": row, "text": answerer.texts[row], "answer": "kept"}) + "\n"
        for row in had) + '{"row": 5, "text": "nin', "utf-8")
    answerer.earlier = earlier
    answerer.load()
    shares = [answerer.step()]
    while shares[-1] < 1:
        shares.append(answerer.step())
        assert len(shares) < 200
    answerer.finish()
    rows = _kept(tmp_path)
    assert [row["row"] for row in rows] == list(range(7))
    assert [row["row"] for row in rows if row["answer"] == "kept"] == sorted(had)
    assert answerer.results()["examples"] == 7 - len(had)


def test_blocks_that_were_answered_before_are_not_fetched(answerer, monkeypatch):
    monkeypatch.setattr(mlx_answers, "MOST_ROWS", 2)
    answerer.load()
    answerer._have, fetched, block = {0, 1, 2, 3}, [], answerer._rows.block
    answerer._rows.block = lambda number: fetched.append(number) or block(number)
    while answerer._more():
        pass
    assert fetched == [2, 3, 4]


# ---- getting them out

def test_the_answers_come_as_a_spreadsheet(tmp_path):
    folder = tmp_path / "runs" / "one"
    folder.mkdir(parents=True)
    (folder / "answers.jsonl").write_text(
        json.dumps({"row": 0, "text": 'Say "hi", £5', "answer": "Hi\nthere"})
        + '\n{"row": 1, "te', encoding="utf-8")
    assert list(csv.reader(io.StringIO(runs.answers("one")))) == [
        ["row", "text", "answer"], ["1", 'Say "hi", £5', "Hi\nthere"]]
    assert runs.answers("two") is None and runs.answers("../one") is None


def test_testing_in_parts_needs_less_memory_than_scoring_every_word_at_once():
    small = saved.estimate(MAC, READ, DATA)["memory_required_gb"]
    large = saved.estimate(MAC, replace(READ, batch_size=16), DATA)["memory_required_gb"]
    assert large == pytest.approx(small, rel=0.05) and small < 5
