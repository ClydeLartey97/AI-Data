"""Saved long jobs: planning, replanning and the server."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app import long_jobs as page
from core import long_jobs as rules
from core import price_forecast as pf
from core.outlook import Outlook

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


def test_the_view_adds_up(shelf):
    job = page.post("/api/v1/long-jobs/plan", GIVEN)["job"]
    assert sum(row["hours"] for row in job["basis"]) == pytest.approx(job["running_hours"])
    assert sum(run["cost"] for run in job["runs"]) == pytest.approx(job["cost"])
    assert job["cost_low"] <= job["cost"] <= job["cost_high"]
    assert job["basis"][0]["confidence"] == "published"
    assert {row["confidence"] for row in job["basis"][1:]} <= {"good", "fair", "low"}
    assert len(job["price"]) == len(job["kw"]) == 336


def test_page_has_every_id_its_script_uses():
    html = page.render()
    ids = re.findall(r'\sid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'\$\("([\w-]+)"\)', html)) <= set(ids)
