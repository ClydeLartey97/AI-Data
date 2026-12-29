"""GB electricity prices go below zero when there is more wind and sun than
demand. Those hours used to be thrown away as missing."""
from __future__ import annotations

import json
import random
import re
import subprocess
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from adapters.base_adapter import GridDataPoint
from adapters.gb import _clean_price
from app import template
from app.dashboard import render
from app.template import money
from core import analytics, backfill, grid, store
from core import sections as s
from core.portfolio import optimise_portfolio
from core.workload_types import WorkloadType
from tests.test_page_server_match import NODE, needs_node
from tests.test_split_schedule import _job, _policy

START = datetime(2026, 6, 7, tzinfo=timezone.utc)


def _series(prices):
    return [GridDataPoint(timestamp=START + timedelta(minutes=30 * i),
                          carbon_intensity=100.0 + i % 7, price=price)
            for i, price in enumerate(prices)]


def test_traded_prices_of_zero_or_less_are_kept():
    rows = [(1, "APXMIDP", -12.5, 100.0), (2, "APXMIDP", 0.0, 80.0),
            (3, "APXMIDP", 0.0, 0.0), (4, "APXMIDP", 60.0, 5.0)]
    rows += [(period, "N2EXMIDP", 0.0, 0.0) for period in range(1, 5)]
    frame = pd.DataFrame(rows, columns=["settlement_period", "data_provider", "price", "volume"])
    frame["settlement_date"] = START.date()
    clean = _clean_price(frame, "APXMIDP")
    assert dict(zip(clean["settlement_period"], clean["price"])) == {1: -12.5, 2: 0.0, 4: 60.0}


def test_repair_fills_gaps_corrects_revisions_and_leaves_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "grid.sqlite")
    monkeypatch.setattr(backfill, "REVISED_DAYS", 1)
    stamp = [START + timedelta(minutes=30 * i) for i in range(48 * 3)]
    for day, prices in enumerate(([None, 40.0, None], [50.0, 51.0, 52.0], [60.0, 61.0, 62.0])):
        store.write_day("GB", (START + timedelta(days=day)).date(),
                        [store.Row(stamp[48 * day + i], 100.0 + i, price)
                         for i, price in enumerate(prices)])

    def source(first, last):
        # The third half-hour of the first day has no trades. The rest have.
        rows = [("APXMIDP", stamp[0], -30.0, 9.0), ("APXMIDP", stamp[1], 40.0, 9.0),
                ("APXMIDP", stamp[2], 0.0, 0.0), ("APXMIDP", stamp[48], 99.0, 9.0),
                ("APXMIDP", stamp[96], 65.0, 9.0)]
        return pd.DataFrame([row for row in rows if first <= row[1].date() <= last],
                            columns=["data_provider", "start_time", "price", "volume"])

    monkeypatch.setattr(backfill, "fetch_market_index_range", source)
    found = backfill.repair_prices(log=lambda message: None)
    assert found == {"days": 2, "filled": 1, "revised": 1, "failed": 0}
    rows = store.read("GB", stamp[0], stamp[-1])
    assert [row.price for row in rows] == [-30.0, 40.0, None, 50.0, 51.0, 52.0, 65.0, 61.0, 62.0]
    assert [row.carbon for row in rows] == [100.0, 101.0, 102.0] * 3


@pytest.mark.parametrize("seed", range(8))
def test_plans_on_prices_either_side_of_zero_never_cost_more(seed):
    rng = random.Random(seed)
    prices = [rng.uniform(-60, 90) for _ in range(20)]
    job, policy = _job("j", prices, 2.0, 50), _policy()
    whole = optimise_portfolio([job], policy)
    now = sum(prices[:4]) * 50 * 0.5 / 1000
    for keep_running in (False, True):
        plan = s.plan_sections([s.SectionedJob(job, s.settings_for(
            WorkloadType.AI_TRAINING, keep_running=keep_running))], policy,
            power_levels=(0.85, 0.7, 0.6),
            whole_schedule=[(item.job.job_id, item.option.candidate.key,
                             item.option.start_time) for item in whole.assignments])
        assert plan.total_cost <= (now if keep_running else whole.total_cost) + 1e-6


def test_a_job_goes_to_the_hours_that_pay():
    job = _job("j", [50.0] * 6 + [-20.0] * 4 + [50.0] * 6, 2.0, 50)
    plan = optimise_portfolio([job], _policy())
    assert plan.total_cost == pytest.approx(-20 * 100 / 1000)


def test_minus_signs_go_before_the_symbol():
    assert money("£", -102.916) == "-£102.92"
    assert money("£", 1234.5) == "£1,234.50"
    assert money("£", -0.001) == "£0.00"


def test_savings_stay_readable_next_to_a_tiny_or_negative_bill():
    assert grid._pct(5, -2) == 0.0
    rng = random.Random(1)
    curve = analytics.savings_vs_deadline(
        _series([rng.uniform(-50, 60) for _ in range(48 * 12)]), "price", 4.0)
    assert curve.best and max(curve.best) == 100.0


@pytest.mark.parametrize("prices", [[-20.0 + i % 9 for i in range(96)],
                                    [5.0] * 48 + [0.1] * 8 + [-40.0] * 40])
def test_the_energy_page_shows_negative_prices(prices):
    page = render(_series(prices), grid.Job("job", 100.0, 8, 48), "GB", "GBP", regions="")
    text = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    assert f"-£{abs(min(prices)):.2f}" in text
    assert not re.search(r"£-|nan|inf\b", text)


@needs_node
def test_page_scripts_handle_costs_below_zero():
    def function(page, name):
        source = template.load(page)
        return next(line for line in source.splitlines() if line.startswith(f"function {name}("))

    for page, script in (
            ("planner.html", "[cash(-1.5),cash(2),cash(-0.001)]"),
            ("simulator.html", "[cash(-1.5),cash(2),cash(-0.001)]")):
        source = f"var SYMBOL='£';{function(page, 'nf')}\n{function(page, 'cash')}\nconsole.log(JSON.stringify({script}))"
        done = subprocess.run([NODE, "-"], input=source, capture_output=True, text=True, timeout=30)
        assert json.loads(done.stdout) == ["-£1.50", "£2.00", "£0.00"], done.stderr
    source = (function("workloads.html", "percent") + "\n" + function("workloads.html", "share")
              + "\nconsole.log(JSON.stringify([share(1,4),share(5,.1),share(5,-2),share(4,4)]))")
    done = subprocess.run([NODE, "-"], input=source, capture_output=True, text=True, timeout=30)
    assert json.loads(done.stdout) == [" (25.0%)", "", "", " (100.0%)"], done.stderr
