"""Saved long jobs: planning, replanning and the server."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from app import long_jobs as page
from core import long_jobs as rules
from core import price_forecast as pf
from core.outlook import Outlook
from hardware import saved

UTC = timezone.utc
START = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
SCORE = pf.load_model().scores


def _month(start: datetime, known: int, prices: np.ndarray, spread: float = 20.0) -> Outlook:
    first = (start + timedelta(minutes=30 * known)).date()
    count = (start + timedelta(minutes=30 * len(prices))).date() - first
    days = tuple(pf.DayBasis(first + timedelta(days=i), i, i < 5,
                             SCORE[pf.score_group(min(i, 30))]["with_demand" if i < 5 else "pattern"])
                 for i in range(count.days + 1))
    estimated = np.arange(len(prices)) >= known
    return Outlook(start, prices, prices - 20 * estimated, prices + 20 * estimated,
                   estimated, spread, days)


def _prices(slots: int = 1488) -> np.ndarray:
    hours = np.arange(slots) / 2 + 9
    return 90 - 40 * np.cos((hours % 24 - 15) / 24 * 2 * np.pi) + np.arange(slots) % 7


def _job(**change) -> rules.LongJob:
    given = {"name": "Test", "work_hours": 40, "power_kw": 100, "days": 7,
             "power_levels": [0.85, 0.7], **change}
    return rules.read_request(given, START + timedelta(minutes=10))


def _planned(**change) -> tuple[rules.LongJob, np.ndarray]:
    prices = _prices()
    return rules.make(_job(**change), _month(START, 30, prices), START), prices


def test_a_plan_starts_at_the_next_half_hour_and_does_all_the_work():
    job, _ = _planned()
    assert job.start == START + timedelta(minutes=30)
    assert job.slots == 336
    assert sum(job.work) == pytest.approx(40)
    assert job.finish <= job.deadline
    assert rules.electricity(job.kw, job.price) < rules.at_once(job)


def test_nothing_changes_while_prices_stay_the_same():
    job, prices = _planned()
    before = list(job.kw)
    later = START + timedelta(hours=5)
    month = _month(later, 30, prices[10:])
    published = {START + timedelta(minutes=30 * i): prices[i] for i in range(0, 40, 2)}
    assert rules.update(job, month, published, later) is None
    assert job.kw == before and job.unseen == 0 and not job.changes


@pytest.mark.parametrize("work, slots, spare", [
    (100, 672, 10),  # 5% of the work
    (4, 48, 1),      # at least half an hour
    (100, 208, 2),   # a quarter of the 4 hours there are to play with
    (24, 48, 0),     # no time at all
])
def test_time_is_kept_free_before_the_deadline(work, slots, spare):
    assert rules.spare_slots(work, slots) == spare


def test_a_plan_leaves_that_time_free_even_when_the_last_hours_are_cheapest():
    prices = np.resize(100.0, 1488)
    prices[270:340] = np.linspace(10, 1, 70)  # the last hours are cheapest
    job = rules.make(_job(work_hours=25, power_levels=[]), _month(START, 30, prices),
                     START)
    assert job.deadline - job.finish == timedelta(hours=1)


def test_a_plan_moves_to_new_cheap_hours_and_keeps_the_deadline():
    job, prices = _planned()
    now = START + timedelta(hours=24)
    fixed = int((rules.next_slot(now) - job.start) / rules.SLOT)
    done, deadline, before = job.kw[:fixed], job.deadline, job.finish
    fresh = prices[48:].copy()
    fresh[60:100] = 5.0
    fresh[:60] = 150.0
    change = rules.update(job, _month(now, 30, fresh), {}, now)
    assert change["saved"] > 0 and change["moved_hours"] > 0
    assert change["finish_before"] == before.isoformat()
    assert job.unseen == 1 and job.changes == [change]
    assert job.kw[:fixed] == done
    assert sum(job.work) == pytest.approx(40)
    assert job.deadline == deadline and job.finish <= deadline


def test_the_deadline_holds_through_a_week_of_surprises():
    rng = np.random.default_rng(4)
    for seed in range(4):
        job, prices = _planned(work_hours=[20, 80, 120, 160][seed], risk="saving")
        now = START
        while now < job.deadline + timedelta(hours=2) and job.status == "planned":
            now += timedelta(hours=6)
            offset = int((now - START) / rules.SLOT)
            fresh = prices[offset:] * rng.uniform(0.3, 2.0, len(prices) - offset)
            rules.update(job, _month(now, 30, np.resize(fresh, 1488)), {}, now)
            assert sum(job.work) == pytest.approx(job.work_hours, abs=1e-6)
            assert job.finish <= job.deadline
        assert job.status == "finished"


@pytest.mark.parametrize("share", [0.0, 0.4, 0.9, 1.3])
def test_the_rest_is_planned_again_from_what_is_really_done(share):
    job, prices = _planned()
    later = START + timedelta(hours=60, minutes=10)
    expected = rules.due(job, later)
    assert 1 < expected < 25
    before = job.finish
    month = _month(START + timedelta(hours=60), 30, prices[120:])
    change = rules.report(job, expected * share, month, {}, later)
    assert sum(job.work) == pytest.approx(40)
    assert rules.due(job, later) == pytest.approx(expected * share, abs=0.5)
    assert job.finish <= job.deadline and not job.short
    assert change["reported"] == pytest.approx(expected * share, abs=0.01)
    assert change["finish_before"] == before.isoformat()
    # It is right from then on, so the same report changes nothing.
    assert rules.report(job, rules.due(job, later), month, {}, later) is None


def test_work_done_before_the_plan_ran_it_is_counted():
    job, prices = _planned()
    first = job.stamp(int(np.flatnonzero(job.running)[0]))
    if first <= START + timedelta(hours=1):  # make it a plan that waits
        job.work[:4], job.running[:4], job.kw[:4] = [0.0] * 4, [0.0] * 4, [0.0] * 4
    later = START + timedelta(hours=2, minutes=20)
    rules.report(job, 1.5, _month(START + timedelta(hours=2), 30, prices[4:]), {}, later)
    assert sum(job.work) == pytest.approx(40)
    assert job.finish <= job.deadline


def test_a_job_too_far_behind_runs_without_pauses_and_says_what_is_left():
    job, prices = _planned(days=2, work_hours=40)
    later = START + timedelta(hours=20, minutes=10)
    month = _month(START + timedelta(hours=20), 30, prices[40:])
    change = rules.report(job, 0, month, {}, later)
    assert job.short == pytest.approx(40 - 28) and change["short"] == job.short
    assert all(job.running[40:]) and not any(job.running[:40])
    assert job.finish == job.deadline
    assert rules.update(job, month, {}, later) is None  # and it stays that way


def test_a_job_that_is_done_early_is_finished():
    job, prices = _planned()
    later = START + timedelta(hours=60)
    rules.report(job, 40, _month(later, 30, prices[120:]), {}, later)
    assert job.status == "finished" and job.finish <= later + timedelta(minutes=30)
    assert sum(job.work) == pytest.approx(40)


@pytest.mark.parametrize("done, hours, status, words", [
    (41, 5, "planned", "from 0 to 40"), (float("nan"), 5, "planned", "from 0 to 40"),
    (5, 24 * 8, "planned", "deadline has passed"),
    (5, 5, "stopped", "no longer kept"), (5, 0.1, "planned", "has not started")])
def test_reports_that_make_no_sense_are_refused(done, hours, status, words):
    job, prices = _planned()
    job.status = status
    with pytest.raises(ValueError, match=words):
        rules.report(job, done, _month(START, 30, prices), {},
                     START + timedelta(hours=hours))


def test_past_half_hours_take_the_published_price():
    job, prices = _planned(days=5)
    now = START + timedelta(hours=40)
    published = {START.replace(hour=0) + timedelta(hours=i): 33.0 for i in range(24 * 5)}
    rules.update(job, _month(now, 10, prices[80:]), published, now)
    assert job.price[5] == prices[6]  # was already published
    assert job.price[40] == 33.0 and not job.estimated[40]


def test_hardware_cost_stops_a_job_waiting():
    cheap, _ = _planned()
    dear, _ = _planned(hourly_cost=50)
    assert dear.finish < cheap.finish
    assert np.flatnonzero(np.array(dear.running) > 0)[0] == 0


def test_a_hardware_cost_nobody_gave_is_told_apart_from_none():
    unknown, idle = _job(hourly_cost=None), _job(hourly_cost=0)
    assert unknown.hourly_cost == idle.hourly_cost == 0
    assert not unknown.hourly_known and idle.hourly_known
    assert not _job().hourly_known


@pytest.mark.parametrize("change, words", [
    ({"work_hours": True}, "work_hours"), ({"work_hours": float("nan")}, "work_hours"),
    ({"power_kw": 0}, "power_kw"), ({"days": 31}, "days"), ({"risk": "wild"}, "risk"),
    ({"name": " "}, "name"), ({"power_levels": [0.2]}, "power_levels"),
    ({"restart_minutes": 30}, "restart_minutes"), ({"extra": 1}, "unknown")])
def test_bad_requests_are_refused(change, words):
    with pytest.raises(ValueError, match=words):
        _job(**change)


def test_a_job_that_cannot_fit_says_so():
    with pytest.raises(ValueError, match="does not fit"):
        _planned(work_hours=100, days=3)


@pytest.fixture()
def shelf(tmp_path, monkeypatch):
    prices, clock = _prices(), {"now": START, "prices": None}
    clock["prices"] = prices

    class Month:
        def get(self):
            offset = int((clock["now"] - START) / rules.SLOT)
            rest = np.resize(clock["prices"][offset:], 1488)
            return _month(clock["now"], 30, rest), {}, ""

    monkeypatch.setenv("LONG_JOBS_STORE", str(tmp_path / "jobs.sqlite"))
    monkeypatch.setattr(page, "MONTH", Month())
    monkeypatch.setattr(page, "_now", lambda: clock["now"])
    told = []
    monkeypatch.setattr(page, "notify", lambda job, change: told.append(job.name))
    return clock, told


GIVEN = {"name": "Week of work", "work_hours": 40, "power_kw": 100, "days": 7}


def test_a_saved_job_is_replanned_shown_and_marked_as_read(shelf):
    clock, told = shelf
    assert page.post("/api/v1/long-jobs/plan", GIVEN)["job"]["id"] == ""
    assert page.listing() == {"jobs": [], "note": ""} and page.check() == 0
    saved = page.post("/api/v1/long-jobs/save", GIVEN)["job"]
    assert page.check() == 0 and page.unseen() == {"unseen": 0}
    clock["now"] = START + timedelta(hours=24)
    clock["prices"] = clock["prices"].copy()
    clock["prices"][48:110], clock["prices"][110:150] = 150.0, 5.0
    assert page.check() == 1 and told == ["Week of work"]
    assert page.unseen() == {"unseen": 1, "id": saved["id"], "name": "Week of work"}
    shown = page.listing()["jobs"][0]
    assert shown["unseen"] == 1 and len(shown["changes"]) == 1
    page.post("/api/v1/long-jobs/seen", {"id": saved["id"]})
    assert page.unseen() == {"unseen": 0}
    assert page.check() == 0


def test_a_stopped_job_is_left_alone_and_a_removed_one_is_gone(shelf):
    clock, told = shelf
    saved = page.post("/api/v1/long-jobs/save", GIVEN)["job"]
    page.post("/api/v1/long-jobs/stop", {"id": saved["id"]})
    clock["now"] = START + timedelta(hours=24)
    clock["prices"] = clock["prices"][::-1].copy()
    assert page.check() == 0 and not told
    assert page.listing()["jobs"][0]["status"] == "stopped"
    page.post("/api/v1/long-jobs/remove", {"id": saved["id"]})
    assert page.listing()["jobs"] == []
    with pytest.raises(ValueError, match="no saved job"):
        page.post("/api/v1/long-jobs/seen", {"id": saved["id"]})


def test_a_job_that_has_fallen_behind_is_planned_again_and_told(shelf):
    clock, told = shelf
    saved = page.post("/api/v1/long-jobs/save", GIVEN)["job"]
    store = page.control.Store(page.control.store_path())
    clock["now"] = START + timedelta(hours=48, minutes=10)
    due = page.listing()["jobs"][0]["work_done"]
    assert due > 3
    # A count that is close, or old, changes nothing.
    store.save_progress("7", saved["id"], clock["now"], 40 - due + 0.4)
    assert page.check() == 0
    store.save_progress("7", saved["id"], clock["now"] - timedelta(hours=1), 39)
    assert page.check() == 0
    store.save_progress("7", saved["id"], clock["now"], 39)
    store.close()
    assert page.check() == 1 and told == ["Week of work"]
    job = page.listing()["jobs"][0]
    assert job["work_done"] == pytest.approx(1, abs=0.5) and job["unseen"] == 1
    assert job["changes"][0]["reported"] == 1 and job["finish"] <= job["deadline"]
    assert page.check() == 0


def test_real_progress_can_be_given_by_hand(shelf):
    clock, _ = shelf
    saved = page.post("/api/v1/long-jobs/save", GIVEN)["job"]
    clock["now"] = START + timedelta(hours=48, minutes=10)
    page.post("/api/v1/long-jobs/report", {"id": saved["id"], "done_hours": 0})
    job = page.listing()["jobs"][0]
    assert job["work_done"] == 0 and job["unseen"] == 0 and len(job["changes"]) == 1
    for wrong in (None, "2", True, -1, 41):
        with pytest.raises(ValueError):
            page.post("/api/v1/long-jobs/report", {"id": saved["id"], "done_hours": wrong})


def test_a_notice_says_what_happened(monkeypatch):
    sent = []
    monkeypatch.setattr(page.sys, "platform", "darwin")
    monkeypatch.setattr(page.subprocess, "run", lambda args, **_: sent.append(args[-2]))
    job, prices = _planned(days=2)
    later = START + timedelta(hours=20, minutes=10)
    month = _month(START + timedelta(hours=20), 30, prices[40:])
    page.notify(job, rules.report(job, 0, month, {}, later))
    assert "0 hours are done, not" in sent[0]
    assert sent[0].endswith("About 12 hours will be left at the deadline.")


def test_the_view_adds_up(shelf):
    job = page.post("/api/v1/long-jobs/plan", GIVEN)["job"]
    assert sum(row["hours"] for row in job["basis"]) == pytest.approx(job["running_hours"])
    assert sum(run["cost"] for run in job["runs"]) == pytest.approx(job["cost"])
    assert job["cost_low"] <= job["cost"] <= job["cost_high"]
    assert job["basis"][0]["confidence"] == "published"
    assert {row["confidence"] for row in job["basis"][1:]} <= {"good", "fair", "low"}
    assert len(job["price"]) == len(job["kw"]) == 336


@pytest.fixture()
def trained(shelf, monkeypatch):
    """A training job on this computer, with a stand-in for its run."""
    clock, told = shelf
    estimate = {"fits": True, "runtime_hours": 20.0, "runtime_high_hours": 22.0,
                "it_power_kw": 0.01}
    run = {"id": "", "status": "waiting", "progress": 0.0, "next_start": 0, "message": None}
    given = {"started": [], "followed": [], "run": run, "clock": clock, "told": told}

    def start(name, device, setup, data, estimate, sections, prices, *rest, **more):
        given["started"].append((name, sections, prices, rest, more))
        run.update(id=f"run-{len(given['started'])}", status="waiting", progress=0.0)
        return dict(run)
    monkeypatch.setattr(page.saved, "estimate", lambda *job: estimate)
    monkeypatch.setattr(page.training_runs, "problem", lambda *job: None)
    monkeypatch.setattr(page.training_runs, "start", start)
    monkeypatch.setattr(page.training_runs, "find",
                        lambda run_id: dict(run) if run_id and run_id == run["id"] else None)
    monkeypatch.setattr(page.training_runs, "follow",
                        lambda run_id, sections, prices: given["followed"].append(sections))
    named = SimpleNamespace(name="A model"), SimpleNamespace(name="A model"), \
        SimpleNamespace(name="some data")
    given["send"] = lambda action, body: page.post(
        f"/api/v1/long-jobs/{action}", body, lambda training: named)
    return given


TRAIN = {"name": "Mine", "work_hours": 1, "power_kw": 999, "days": 7, "power_levels": [0.7],
         "training": {"device_id": "a", "setup_id": "b", "dataset_id": "c", "pue": 1.5}}


def test_a_training_job_uses_the_estimate_and_starts_on_its_plan(trained):
    job = trained["send"]("save", TRAIN)["job"]
    assert job["work_hours"] == 20 and job["power_kw"] == pytest.approx(0.015)
    assert job["asked"]["power_levels"] == [] and job["run"] is None
    assert job["training"]["what"] == "A model on some data"
    trained["send"]("start", {"id": job["id"]})
    name, sections, prices, rest, more = trained["started"][0]
    assert name == "Mine" and rest == ("GBP", 1.5, "GB") and more == {"days": 31}
    assert sum(row["hours"] for row in sections) == pytest.approx(20)
    assert [row["start"] for row in sections] == [part["start"] for part in job["runs"]]
    assert len({row[0] for row in prices}) == len(prices) and prices[-1][2] is True
    assert page.listing()["jobs"][0]["run"]["status"] == "waiting"
    with pytest.raises(ValueError, match="already started"):
        trained["send"]("start", {"id": job["id"]})


@pytest.mark.parametrize("now, later, at_once", [(50, 50, True), (30, 50, True),
                                                 (50.5, 50, True), (90, 50, False)])
def test_a_job_not_worth_holding_back_starts_at_once(trained, now, later, at_once):
    """Unless the half-hour now under way costs more than the next one."""
    trained["clock"]["prices"] = np.array([float(now)] + [float(later)] * 1487)
    job = trained["send"]("save", TRAIN)["job"]
    slot = START + timedelta(minutes=30)
    assert job["runs"][0]["start"] == slot.isoformat() and len(job["runs"]) == 1
    assert job["starts_now"] is at_once
    trained["send"]("start", {"id": job["id"]})
    begins = datetime.fromisoformat(trained["started"][0][1][0]["start"])
    assert begins == (trained["clock"]["now"] if at_once else slot)
    # A check before the plan's first half-hour must not make it wait again.
    trained["run"].update(status="running", progress=0.01)
    trained["clock"]["now"] += timedelta(minutes=10)
    assert page.check() == 0
    assert all(rows[0]["start"] == begins.isoformat() for rows in trained["followed"])
    trained["clock"]["now"] = slot + timedelta(minutes=31)
    trained["run"].update(progress=0.05)
    page.check()
    assert trained["followed"][-1][0]["start"] == begins.isoformat()


def test_the_earlier_of_two_equal_times_is_picked():
    prices = np.full(1488, 80.0)
    prices[1:3] = 10.0
    job = rules.make(_job(work_hours=0.5, power_levels=[]), _month(START, 30, prices), START)
    assert np.flatnonzero(np.array(job.work) > 0).tolist() == [0]


def test_a_plan_saved_by_a_newer_version_can_still_be_read(shelf):
    job = page.post("/api/v1/long-jobs/save", GIVEN)["job"]
    with page._open() as kept:
        body = json.loads(kept.execute("SELECT body FROM job").fetchone()[0])
        kept.execute("UPDATE job SET body = ?", (json.dumps({**body, "new": 1}),))
        kept.commit()
    assert page.listing()["jobs"][0]["id"] == job["id"]


def test_a_run_that_falls_behind_gets_a_new_plan(trained):
    job = trained["send"]("save", TRAIN)["job"]
    trained["send"]("start", {"id": job["id"]})
    saved = lambda: page.listing()["jobs"][0]  # noqa: E731
    trained["clock"]["now"] = datetime.fromisoformat(job["runs"][0]["end"])
    trained["run"].update(status="running", progress=saved()["work_done"] / 20)
    assert page.check() == 0 and trained["followed"][-1] == trained["started"][0][1]
    trained["run"]["progress"] = 0.05
    assert page.check() == 1 and trained["told"] == ["Mine"]
    new = trained["followed"][-1]
    assert new != trained["started"][0][1]
    assert sum(row["hours"] for row in new) == pytest.approx(20)
    assert saved()["changes"][0]["reported"] == 1.0


def test_a_late_run_is_left_to_finish_and_then_the_plan_is_done(trained):
    job = trained["send"]("save", TRAIN)["job"]
    trained["send"]("start", {"id": job["id"]})
    trained["clock"]["now"] = datetime.fromisoformat(job["finish"]) + timedelta(minutes=5)
    trained["run"].update(status="running", progress=0.99)
    assert page.check() == 0 and page.listing()["jobs"][0]["status"] == "planned"
    trained["run"].update(status="finished", progress=1.0)
    assert page.listing()["jobs"][0]["status"] == "finished"  # before the next check
    page.check()
    assert page.listing()["jobs"][0]["status"] == "finished"


def test_a_stopped_run_can_be_started_again_from_the_beginning(trained):
    job = trained["send"]("save", TRAIN)["job"]
    trained["send"]("start", {"id": job["id"]})
    trained["clock"]["now"] = datetime.fromisoformat(job["runs"][0]["end"])
    trained["run"].update(status="stopped", progress=0.4)
    page.check()
    assert page.listing()["jobs"][0]["status"] == "stopped"
    trained["send"]("start", {"id": job["id"]})
    shown = page.listing()["jobs"][0]
    assert shown["status"] == "planned" and shown["run"]["id"] == "run-2"
    again = trained["started"][1][1]
    assert sum(row["hours"] for row in again) == pytest.approx(20)
    assert datetime.fromisoformat(again[0]["start"]) > trained["clock"]["now"]


def test_you_are_told_when_a_run_fails_but_not_when_you_stop_it(trained, monkeypatch):
    said = []
    monkeypatch.setattr(page, "tell", lambda title, text: said.append((title, text)))
    job = trained["send"]("save", TRAIN)["job"]
    trained["send"]("start", {"id": job["id"]})
    trained["run"].update(status="failed", message="The Mac restarted.")
    page.check()
    page.check()
    assert said == [("Mine", "The job stopped at 0%. The Mac restarted. "
                             "Open Long jobs to start it again.")]
    trained["send"]("start", {"id": job["id"]})
    trained["run"].update(status="stopped", message="You stopped it.")
    page.check()
    assert len(said) == 1


@pytest.fixture()
def lined_up(trained, monkeypatch):
    """Three training jobs sent off together, with a stand-in for the batch."""
    sizes = {"small": (4.0, 0.005), "large": (4.0, 0.02), "middle": (8.0, 0.01)}
    state = {"id": "", "status": "waiting", "progress": 0.0, "message": None,
             "next_start": 0, "items": [{"run_id": None, "status": "waiting",
                                         "progress": 0.0, "message": None}
                                        for _ in sizes]}
    given = {**trained, "batch": state, "sent": [], "moved": []}
    monkeypatch.setattr(page.saved, "estimate", lambda device, setup, data: {
        "fits": True, "runtime_hours": sizes[setup.name][0],
        "runtime_high_hours": sizes[setup.name][0] * 1.1,
        "it_power_kw": sizes[setup.name][1]})

    def start(*sent):
        given["sent"].append(sent)
        state["id"] = "batch-1"
        return "batch-1"
    monkeypatch.setattr(page.batches, "start", start)
    monkeypatch.setattr(page.batches, "find",
                        lambda found: state if found and found == state["id"] else None)
    monkeypatch.setattr(page.batches, "follow", lambda *sent: given["moved"].append(sent))
    given["send"] = lambda action, body: page.post(
        f"/api/v1/long-jobs/{action}", body, lambda training: (
            SimpleNamespace(name="Mac"), SimpleNamespace(name=training["setup_id"]),
            SimpleNamespace(name="data")))
    return given


def _several(*names, **more):
    return {"name": "Tonight", "days": 3, "training": {"pue": 1.0, "jobs": [
        {"device_id": "a", "setup_id": name, "dataset_id": "c"} for name in names], **more}}


THREE = _several("small", "large", "middle")


def test_several_jobs_share_one_plan_and_the_heaviest_gets_the_cheapest_hours(lined_up):
    job = lined_up["send"]("plan", THREE)["job"]
    assert job["work_hours"] == 16
    assert job["power_kw"] == pytest.approx((4 * 0.005 + 4 * 0.02 + 8 * 0.01) / 16)
    assert sum(row["cost"] for row in job["jobs"]) == pytest.approx(job["cost"])
    price = {row["what"].split()[0]: row["price"] for row in job["jobs"]}
    # They run back to back, so the heaviest may not get the lowest average.
    assert price["large"] < price["small"] == max(price.values())
    ends = [row["end"] for row in job["jobs"]]
    assert ends == sorted(ends) and ends[-1] == job["finish"]
    kept = lined_up["send"]("plan", _several("small", "large", "middle",
                                               keep_order=True))["job"]
    assert [row["place"] for row in kept["jobs"]] == [0, 1, 2]
    assert job["cost"] < kept["cost"] < kept["at_once"]


def test_a_batch_starts_with_the_times_of_every_job(lined_up):
    job = lined_up["send"]("save", THREE)["job"]
    lined_up["send"]("start", {"id": job["id"]})
    name, items, order, times, prices, *market = lined_up["sent"][0]
    assert name == "Tonight" and market == ["GBP", "GB"] and prices
    assert [item["what"].split()[0] for item in items] == ["small", "large", "middle"]
    assert order == [row["place"] for row in job["jobs"]]
    assert [sum(row["hours"] for row in rows) for rows in times] == pytest.approx([4, 4, 8])
    with pytest.raises(ValueError, match="already started"):
        lined_up["send"]("start", {"id": job["id"]})


def test_only_jobs_that_have_not_begun_change_places(lined_up):
    job = lined_up["send"]("save", THREE)["job"]
    lined_up["send"]("start", {"id": job["id"]})
    first = job["jobs"][0]["place"]
    lined_up["batch"]["status"] = "running"
    lined_up["batch"]["items"][first].update(run_id="run-1", status="running")
    lined_up["clock"]["now"] = datetime.fromisoformat(job["jobs"][0]["start"]) \
        + timedelta(hours=1)
    lined_up["batch"]["progress"] = 1 / 16
    lined_up["clock"]["prices"] = lined_up["clock"]["prices"][::-1].copy()
    page.check()
    batch_id, order, times, _ = lined_up["moved"][-1]
    assert batch_id == "batch-1" and order[0] == first and sorted(order) == [0, 1, 2]
    assert [sum(row["hours"] for row in rows) for rows in times] == pytest.approx([4, 4, 8])


def test_a_batch_that_is_over_ends_its_plan(lined_up, monkeypatch):
    said = []
    monkeypatch.setattr(page, "tell", lambda title, text: said.append((title, text)))
    job = lined_up["send"]("save", THREE)["job"]
    lined_up["send"]("start", {"id": job["id"]})
    lined_up["batch"].update(status="failed", message="These did not finish: small.")
    page.check()
    assert said == [("Tonight", "These did not finish: small.")]
    assert page.listing()["jobs"][0]["status"] == "stopped"
    with pytest.raises(ValueError, match="batch is over"):
        lined_up["send"]("start", {"id": job["id"]})


@pytest.mark.parametrize("training, words", [
    ({"jobs": [THREE["training"]["jobs"][0]]}, "from 2 to 12"),
    ({"jobs": THREE["training"]["jobs"] * 5}, "from 2 to 12"),
    ({"jobs": "all"}, "could not be read"),
    ({**THREE["training"], "keep_order": 1}, "true or false"),
    ({**THREE["training"], "extra": 1}, "could not be read")])
def test_bad_batches_are_refused(lined_up, training, words):
    with pytest.raises(ValueError, match=words):
        lined_up["send"]("plan", {**THREE, "training": training})


def test_only_training_jobs_can_be_started(trained):
    job = trained["send"]("save", GIVEN)["job"]
    with pytest.raises(ValueError, match="not for a job"):
        trained["send"]("start", {"id": job["id"]})
    for wrong in ({"setup_id": "b", "extra": 1}, "b", {"pue": 9}):
        with pytest.raises(ValueError):
            trained["send"]("plan", {**TRAIN, "training": wrong})


def test_page_has_every_id_its_script_uses():
    html = page.render()
    ids = re.findall(r'\sid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'\$\("([\w-]+)"\)', html)) <= set(ids)


def _chain(methods=("lora", "inference"), after=0, second="same"):
    setups = {"small": SimpleNamespace(name="small", model="same", trains=methods[0] == "lora"),
              "large": SimpleNamespace(name="large", model=second,
                                       trains=methods[1] == "lora")}
    given = _several("small", "large")
    given["training"]["jobs"][1]["after"] = after
    return page.post("/api/v1/long-jobs/plan", given, lambda training: (
        SimpleNamespace(name="Mac"), setups[training["setup_id"]],
        SimpleNamespace(name="data")))["job"]


def test_a_job_that_uses_a_trained_model_waits_for_it(lined_up):
    # Alone, the heavier second job would go first or last, wherever it is cheapest.
    job = _chain()
    assert [row["place"] for row in job["jobs"]] == [0, 1]
    assert job["jobs"][1]["what"].endswith("with the model from job 1")
    assert job["training"]["jobs"][1]["after"] == 0


@pytest.mark.parametrize("change, said", [
    ({"after": 1}, "above it"), ({"after": True}, "above it"), ({"after": "0"}, "above it"),
    ({"methods": ("lora", "lora")}, "has to train it"),
    ({"methods": ("inference", "inference")}, "has to train it"),
    ({"second": "other"}, "same model")])
def test_jobs_that_cannot_be_joined_say_why(lined_up, change, said):
    with pytest.raises(ValueError, match=said):
        _chain(**change)


def _fed(source=0, writes=True, third=None):
    setups = {"small": saved.ModelSetup("small", "small", "qwen25-0.5b", "inference",
                                        answer_tokens=50 if writes else None),
              "large": saved.ModelSetup("large", "large", "qwen25-0.5b", "lora")}
    given = _several("small", "large")
    given["training"]["jobs"][1].update(reads=source, **(third or {}))
    mac = saved.SavedDevice("this", "Mac", "apple-m5", 1, memory_gb=16, source="detected")
    data = saved.Dataset("mine", "Questions", 4000, 100)
    return page.post("/api/v1/long-jobs/plan", given, lambda training: (
        mac, setups[training["setup_id"]], data))["job"]


def test_a_job_that_reads_answers_waits_for_them(lined_up):
    job = _fed()
    assert [row["place"] for row in job["jobs"]] == [0, 1]
    assert job["jobs"][1]["what"] == "large on the answers from job 1"
    assert job["training"]["jobs"][1]["reads"] == 0


@pytest.mark.parametrize("change, said", [
    ({"source": 1}, "above it"), ({"source": True}, "above it"),
    ({"source": "0"}, "above it"), ({"writes": False}, "writes no answers"),
    ({"third": {"most_examples": 0}}, "whole number")])
def test_answers_that_cannot_be_read_say_why(lined_up, change, said):
    with pytest.raises(ValueError, match=said):
        _fed(**change)
