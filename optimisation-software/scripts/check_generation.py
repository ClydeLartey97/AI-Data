"""Scores the solar and wind models against a year of real GB output.

    python scripts/check_generation.py            # the last whole year fetched
    python scripts/check_generation.py 2025-06-01 # the year from this day
    python scripts/check_generation.py --farms    # and each wind farm

Solar is national output from Sheffield Solar's PV_Live, as a share of what is
installed, against the average of the model at eleven places. Wind is 26 large
farms' own planned output from Elexon, which is before the grid tells any of them
to stop, against the model at each farm. The weather is Open-Meteo's record of the
past. All are free and need no account. The first run takes about a minute, and
what it fetches is kept in `data/cache/generation_check.sqlite`.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import requests  # noqa: E402

from adapters.open_meteo import fetch_archive  # noqa: E402
from core import store  # noqa: E402
from core.renewables import solar_capacity_factor, wind_capacity_factor  # noqa: E402

KEPT = store.DB_PATH.with_name("generation_check.sqlite")
PV_URL = "https://api.solar.sheffield.ac.uk/pvlive/api/v4/gsp/0"
PN_URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets/PN/stream"
YEAR, HOURS = 365, 365 * 24
SUN = ((50.4, -4.8), (51.1, -2.9), (51.1, -1.3), (51.2, 0.7), (51.8, -1.3), (52.2, 0.9),
       (53.0, -0.2), (52.6, -2.7), (51.7, -4.2), (53.9, -1.1), (56.0, -3.3))
FARMS = {
    "T_HOWAO-1": (53.885, 1.79), "T_HOWBO-1": (53.94, 1.69), "T_TKNEW-1": (53.48, 0.84),
    "T_SGRWO-3": (56.6, -1.75), "T_EAAO-1": (52.23, 2.49), "T_WLNYO-3": (54.09, -3.74),
    "T_WHILW-1": (55.69, -4.27), "T_MOWEO-1": (58.17, -2.7), "T_RCBKO-1": (53.27, 0.84),
    "T_BRBEO-1": (53.48, -3.27), "T_KLGLW-1": (55.07, -4.83), "T_PNYCW-1": (51.69, -3.57),
    "T_GRGBW-1": (51.88, 1.94), "T_WTMSO-1": (53.8, 0.15), "T_RMPNO-1": (50.67, -0.27),
    "T_CLDCW-1": (55.47, -3.65), "T_WDNSO-1": (53.98, -3.46), "T_LARYW-1": (51.63, 1.5),
    "T_BEATO-1": (58.1, -2.95), "T_SOKYW-1": (55.28, -4.27), "T_THNTO-1": (51.43, 1.63),
    "T_NNGAO-1": (56.27, -2.32), "T_GRIFW-1": (56.57, -3.75), "T_CRYRW-2": (57.55, -3.95),
    "T_BLLA-1": (56.08, -2.92), "T_STLGW-1": (57.75, -4.87)}
_LOCK = threading.Lock()


def _ask(url: str, params: dict):
    for wait in (2, 5, None):
        try:
            reply = requests.get(url, params=params, timeout=60)
            reply.raise_for_status()
            return reply.json()
        except requests.RequestException:
            if wait is None:
                raise
            time.sleep(wait)


def _kept(name: str, fetch):
    with _LOCK, sqlite3.connect(KEPT) as kept:
        kept.execute("CREATE TABLE IF NOT EXISTS part (name TEXT PRIMARY KEY, body TEXT)")
        row = kept.execute("SELECT body FROM part WHERE name = ?", (name,)).fetchone()
    if row:
        return json.loads(row[0])
    body = fetch()
    with _LOCK, sqlite3.connect(KEPT) as kept:
        kept.execute("INSERT OR REPLACE INTO part VALUES (?, ?)", (name, json.dumps(body)))
    return body


def _slot(stamp: str, first: date) -> int:
    at = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return int((at - datetime(first.year, first.month, first.day, tzinfo=timezone.utc))
               / timedelta(minutes=30))


def _hourly(rows, first: date) -> np.ndarray:
    halves = np.full(2 * HOURS, np.nan)
    for slot, value in rows:
        if 0 <= slot < len(halves):
            halves[slot] = value
    return halves.reshape(-1, 2).mean(1)


def real_solar(first: date) -> np.ndarray:
    def part(day: date) -> list:
        rows = _ask(PV_URL, {"start": f"{day}T00:30:00", "end": f"{day + timedelta(30)}T00:00:00",
                             "extra_fields": "installedcapacity_mwp"})["data"]
        # Each figure is for the half-hour that ends at its time.
        return [(_slot(at, first) - 1, power / most) for _, at, power, most in rows
                if power is not None]
    return _hourly([row for i in range(0, YEAR, 30) for row in _kept(
        f"solar {first + timedelta(i)}", lambda i=i: part(first + timedelta(i)))], first)


def real_wind(farm: str, first: date) -> np.ndarray:
    def part(day: date) -> list:
        return [(_slot(row["timeFrom"], first), (row["levelFrom"] + row["levelTo"]) / 2)
                for row in _ask(PN_URL, {"from": f"{day}T00:00Z", "bmUnit": farm,
                                         "to": f"{day + timedelta(7)}T00:00Z"})]
    made = _hourly([row for i in range(0, YEAR, 7) for row in _kept(
        f"{farm} {first + timedelta(i)}", lambda i=i: part(first + timedelta(i)))], first)
    return made / np.nanpercentile(made, 99.5)


def weather(place: tuple[float, float], first: date) -> list[list]:
    def ask() -> list[list]:
        # A day more, so the last hour's sunshine is in it.
        frame = fetch_archive(*place, first, first + timedelta(days=YEAR))[:HOURS]
        return [frame[name].tolist() for name in
                ("solar_radiation_wm2", "temperature_c", "wind_speed_100m_ms")]
    return _kept(f"weather {place} {first}", ask)


def window(guess: np.ndarray, real: np.ndarray, hours: int) -> float:
    """How much of the gain from the day's best stretch of hours the model's own
    pick got, where 0 is an average stretch."""
    got = []
    for a, b in zip(guess.reshape(-1, 24), real.reshape(-1, 24)):
        if np.isfinite(a + b).all() and b.max() > 0.02:
            a, b = (np.convolve(row, np.ones(hours), "valid") for row in (a, b))
            got.append((b[np.argmax(a)], b.max(), b.mean()))
    picked, best, usual = np.array(got).mean(0)
    return (picked - usual) / (best - usual)


def scores(guess: np.ndarray, real: np.ndarray) -> list[float]:
    both = np.isfinite(guess + real)
    return [guess[both].mean() / real[both].mean(), np.abs(guess - real)[both].mean(),
            np.corrcoef(guess[both], real[both])[0, 1], window(guess, real, 4),
            window(guess, real, 8)]


def say(name: str, row) -> None:
    print(f"{name:30} makes {row[0]:4.2f}x the real total, misses by {row[1]:.3f} of "
          f"capacity, follows {row[2]:.3f}, best 4 hours {row[3]:.0%}, best 8 {row[4]:.0%}")


def main() -> None:
    days = [word for word in sys.argv[1:] if not word.startswith("--")]
    first = (date.fromisoformat(days[0]) if days
             else date.today() - timedelta(days=YEAR + 10))
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as slow, ThreadPoolExecutor(8) as quick:
        skies = slow.map(lambda place: weather(place, first), [*SUN, *FARMS.values()])
        made = quick.map(lambda farm: real_wind(farm, first), FARMS)
        sun, skies, made = real_solar(first), list(skies), list(made)
    print(f"{first} to {first + timedelta(days=YEAR - 1)}")
    guess = np.mean([[solar_capacity_factor(light, warm) for light, warm in zip(*sky[:2])]
                     for sky in skies[:len(SUN)]], axis=0)
    say("Solar, all of GB", scores(guess, sun))
    rows = []
    for farm, sky, real in zip(FARMS, skies[len(SUN):], made):
        blowing = np.array([wind_capacity_factor(speed) for speed in sky[2]])
        # Stopped for some other reason than the wind.
        real = np.where((real < 0.01) & (np.array(sky[2], dtype=float) > 7), np.nan, real)
        rows.append(scores(blowing, real))
        if "--farms" in sys.argv:
            say(f"  {farm}", rows[-1])
    say(f"Wind, average of {len(rows)} farms", np.mean(rows, axis=0))
    levels = sorted(row[0] for row in rows)
    print(f"{'':30} from {levels[0]:.2f}x to {levels[-1]:.2f}x at a single farm")


if __name__ == "__main__":
    main()
