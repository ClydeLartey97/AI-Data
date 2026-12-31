"""
Local server for the app.

    ~/venvs/national-grid/bin/python -m app.serve

Then open http://localhost:8765. Pages rebuild from live market data on
reload.

Binds to 127.0.0.1 only, so other machines on the network cannot reach it.
Running as a local process also means it can read hardware power draw and
stay up long enough to start a deferred job later.

Data is cached briefly between requests, since the market signals only change
every half hour. A background thread fills any missing days in the local GB
history when the server starts and checks again every three hours.
"""
from __future__ import annotations

import argparse
import html
import io
import json
import os
import re
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import replace
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from app import (api, combinations, components, control, dashboard, decisions, long_jobs, planner, scans, simulator,
                 site, template, workloads)
from app.markets import load_market, summarise_market
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav
from core import backfill
from core import (audit_store, energy, evidence_store, objectives,
                  pilot_report, site_profile, workload_types)
from core.grid import Job
from hardware import dataset_file, dataset_link, known, saved as saved_devices
from hardware.providers import LocalDetector, RedfishFleetProvider
from hardware.calibration import load_profiles
from hardware import apple_benchmark, inventory_store, scan as hardware_scan, telemetry
from hardware.reference_language import catalogue_entry
from training import own, results
from training import runs as training_runs

#: Market signals move on a half-hour boundary, so anything fresher than this
#: is the same answer with extra network calls attached.
CACHE_SECONDS = 300
SITE_CACHE_SECONDS = 1800

#: Facility discovery configuration (docs/discovery.md). Local operator
#: config, never committed; overridable for tests and alternate deployments.
DISCOVERY_CONFIG_PATH = Path(__file__).resolve().parents[1] / "data" / "discovery.json"


def _discovery_config_path() -> Path:
    override = os.environ.get("DISCOVERY_CONFIG")
    return Path(override) if override else DISCOVERY_CONFIG_PATH


def _devices() -> list[saved_devices.SavedDevice]:
    return saved_devices.available(
        LocalDetector().detect().public_dict().get("devices", []))


def _picked(payload: dict) -> tuple:
    """The device, model setup and dataset a request names."""
    found = []
    for items, key, noun in (
            (_devices(), "device_id", "device"),
            (saved_devices.available_setups(), "setup_id", "model setup"),
            (saved_devices.available_datasets(), "dataset_id", "dataset")):
        item = next((item for item in items if item.id == payload.get(key)), None)
        if item is None:
            raise ValueError(f"that {noun} is no longer saved")
        found.append(item)
    most = payload.get("most_examples")
    if most is not None:  # only part of the dataset
        if isinstance(most, bool) or not isinstance(most, int) or most < 1:
            raise ValueError("most_examples must be a whole number above 0")
        found[2] = replace(found[2], examples=min(most, found[2].examples))
    return tuple(found)


def _start_run(payload: dict, context) -> dict:
    """Start a job on this computer, on its plan or straight away, or go on with one
    that did not finish."""
    if scans.busy():
        raise ValueError("A hardware scan is running. Start when it has finished.")
    prices = [[point.timestamp.timestamp(), point.price]
              for point in context.series if point.price is not None]
    if "carry_on" in payload:
        return training_runs.carry_on(payload["carry_on"], prices, context.currency,
                                      context.market_key)
    device, setup, data = _picked(payload)
    pue = payload.get("pue", 1.0)
    if (isinstance(pue, bool) or not isinstance(pue, (int, float))
            or not 1 <= pue <= 5):
        raise ValueError("pue must be from 1 to 5")
    return training_runs.start(
        payload.get("job_id") or "job", device, setup, data,
        saved_devices.estimate(device, setup, data),
        None if payload.get("now") else payload.get("sections"),
        prices, context.currency, pue, context.market_key)


def _change_saved(path: str, payload) -> tuple[dict, int]:
    """Save, delete or try something saved on the Components page. Returns the
    reply and its status."""
    if not isinstance(payload, dict):
        raise ValueError("the request must be an object")
    if path.endswith("/estimate"):
        device, setup, data = _picked(payload)
        devices, setups = _devices(), saved_devices.available_setups()
        try:
            result, problem = saved_devices.estimate(device, setup, data), None
        except saved_devices.DeviceError as exc:
            result, problem = None, str(exc)
        run = None
        if result and device.source == "detected":
            reason = training_runs.problem(device, setup, data, result["fits"])
            run = {"ok": reason is None, "reason": reason, "trial": result["trial"]}
        return {
            "api_version": api.API_VERSION,
            "fits": saved_devices.pairings(device, devices, setup, setups,
                                           data),
            "estimate": result, "problem": problem, "run": run,
            "changes": saved_devices.changes(
                device, devices, setup, setups, data,
                saved_devices.available_datasets()),
        }, 200
    base = path.removesuffix("/delete")
    shelf, one, _, _ = _SHELVES[base]
    before = next((item for item in shelf.load() if item.id == payload.get("id")), None)
    if getattr(before, "own", None) and (path != base or payload.get("own") != before.own):
        if training_runs.using(before.own):
            raise ValueError("a training run is using this data. Stop it first, "
                             "or wait until it has finished")
    if path != base:
        shelf.delete(payload.get("id"))
        own.delete(getattr(before, "own", None))
        return {"api_version": api.API_VERSION, "deleted": True}, 200
    new = shelf.save(payload)
    old = getattr(before, "own", None)
    if old and not (new.own and set(old["files"]) & set(new.own["files"])):
        own.delete(old)  # a new file replaced it
    return {"api_version": api.API_VERSION, one: new.public()}, 201


#: Each kind of saved thing: where it is kept, its name in a reply for one and
#: for many, and what lists them.
_SHELVES = {
    "/api/v1/devices": (saved_devices.DEVICES, "device", "devices", _devices),
    "/api/v1/model-setups": (saved_devices.SETUPS, "setup", "setups",
                             saved_devices.available_setups),
    "/api/v1/datasets": (saved_devices.DATASETS, "dataset", "datasets",
                         saved_devices.available_datasets),
}


class _Body(io.RawIOBase):
    """The body of one request, which ends where its length says."""

    def __init__(self, stream, size: int) -> None:
        self._stream, self._left = stream, max(0, size)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        wanted = min(len(buffer), self._left)
        data = self._stream.read1(wanted) if wanted else b""
        if wanted and not data:
            raise ConnectionError("the file stopped arriving")
        buffer[:len(data)] = data
        self._left -= len(data)
        return len(data)

    def finish(self) -> None:
        """Read past whatever is left."""
        while self._left:
            data = self._stream.read1(min(1 << 20, self._left))
            if not data:
                return
            self._left -= len(data)


def _site_profile_path() -> Path:
    override = os.environ.get("SITE_PROFILE")
    return Path(override) if override else site_profile.DEFAULT_PATH


def _apply_site_profile(payload: dict, context) -> dict | None:
    """Replace a typed facility with the site the operator declared.

    Fetches weather at each declared plant, converts it to available power,
    and builds the per-interval power ceiling the portfolio scheduler uses.

    `facility` and `use_site_profile` cannot be sent together, so a stale
    browser field cannot override the declared site. Spending caps are
    policy, not site facts, so they come separately in `limits`.
    """
    if not isinstance(payload, dict) or not payload.get("use_site_profile"):
        return None
    if payload.get("facility"):
        raise ValueError(
            "send either facility or use_site_profile, not both: the "
            "declared site profile is authoritative")
    profile = site_profile.load(_site_profile_path())
    if profile is None:
        raise ValueError(
            "no site profile is declared; POST one to /api/v1/site-profile "
            "or send an explicit facility object")

    stamps = [point.timestamp for point in context.series]
    weather, warnings = site_profile.fetch_weather(profile, stamps)
    payload["facility"] = site_profile.to_facility_payload(
        profile, stamps, weather)
    limits = payload.pop("limits", None) or {}
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    unknown = set(limits) - {"max_total_cost", "max_total_carbon_kg"}
    if unknown:
        raise ValueError(f"unsupported limits: {', '.join(sorted(unknown))}")
    payload["facility"].update(limits)
    envelope = payload["facility"].get("power_profile_kw") or []
    return {
        "site_id": profile.site["site_id"],
        "declared_by": profile.declared_by,
        "declared_at": profile.declared_at,
        "sources": len(profile.sources),
        "weather_backed_sources": sorted(weather),
        "peak_available_kw": round(max(envelope), 3) if envelope else None,
        "lowest_available_kw": round(min(envelope), 3) if envelope else None,
        "warnings": list(profile.warnings) + warnings,
    }


#: One shared collector so CPU percentages are real deltas between ticks
#: rather than each request blocking to sample its own interval.
TELEMETRY = telemetry.TelemetryCollector()

#: A stream is capped rather than left open forever; the browser's EventSource
#: reconnects on its own, so no thread outlives its usefulness.
TELEMETRY_STREAM_SECONDS = 600.0
TELEMETRY_MIN_INTERVAL = 0.5
TELEMETRY_MAX_INTERVAL = 30.0


#: How long a page may be served while a fresher copy is built behind it.
#: Past this, the visitor waits for the rebuild, so a server that lost its
#: network does not keep showing yesterday's prices.
STALE_LIMIT_SECONDS = 3 * 3600


class _Cache:
    """Cached builds by key.

    Each key builds on its own, so a slow page does not hold up the others.
    With `serve_stale`, an entry past CACHE_SECONDS is returned straight
    away and rebuilt in a background thread, so visitors only wait for a
    page the first time it is built. Market data uses the plain mode: its
    callers are mostly page builds, which already run in the background.
    """

    def __init__(self, *, serve_stale: bool = False) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[object, float]] = {}
        self._key_locks: dict[str, threading.Lock] = {}
        self._refreshing: set[str] = set()
        self._serve_stale = serve_stale

    def _rebuild(self, build, key: str) -> None:
        try:
            value = build()
        except Exception:
            value = None  # keep the old copy; the next stale visit tries again
        with self._lock:
            if value is not None:
                self._entries[key] = (value, time.monotonic())
            self._refreshing.discard(key)

    def get(self, build, key: str = "default") -> tuple[object, bool]:
        """Return (value, was_cached)."""
        with self._lock:
            entry = self._entries.get(key)
            age = time.monotonic() - entry[1] if entry else None
            if entry and age < CACHE_SECONDS:
                return entry[0], True
            if entry and self._serve_stale and age < STALE_LIMIT_SECONDS:
                if key not in self._refreshing:
                    self._refreshing.add(key)
                    threading.Thread(target=self._rebuild, args=(build, key),
                                     daemon=True, name=f"rebuild-{key}").start()
                return entry[0], True
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            # Another request may have built it while this one waited.
            with self._lock:
                entry = self._entries.get(key)
                if entry and time.monotonic() - entry[1] < CACHE_SECONDS:
                    return entry[0], True
            value = build()
            with self._lock:
                self._entries[key] = (value, time.monotonic())
            return value, False


class _AsyncSiteCache:
    """Background weather and regional-carbon fetches for the Simulator.

    The page renders straight away and polls a local endpoint for these, so a
    slow source never blocks the page.
    """

    def __init__(self, build=None) -> None:
        self._build = build or (lambda: simulator.build_sites())
        self._lock = threading.Lock()
        self._data: dict = {}
        self._updated = 0.0
        self._refreshing = False

    def _refresh(self) -> None:
        try:
            result = self._build()
        except Exception:
            result = {}
        with self._lock:
            if result:
                self._data = result
                self._updated = time.monotonic()
            self._refreshing = False

    def snapshot(self) -> tuple[dict, bool]:
        with self._lock:
            stale = (not self._data or
                     (time.monotonic() - self._updated) >= SITE_CACHE_SECONDS)
            if stale and not self._refreshing:
                self._refreshing = True
                threading.Thread(target=self._refresh, daemon=True,
                                 name="site-signal-refresh").start()
            return dict(self._data), self._refreshing


def _error_page(message: str) -> str:
    return template.fill(template.load("error.html"), {
        "__THEME_BOOTSTRAP__": THEME_BOOTSTRAP, "__THEME_CSS__": THEME_CSS,
        "__THEME_CONTROL__": THEME_CONTROL, "__PRODUCT_NAV__": product_nav(""),
        "__MESSAGE__": html.escape(message)})


def make_handler(days: int, job: Job, cache: _Cache, sim_cache: _Cache,
                 planner_cache: _Cache, data_cache: _Cache,
                 site_cache: _AsyncSiteCache | None = None):
    site_cache = site_cache or _AsyncSiteCache()
    def get_context(market: str, location: str, *, planning: bool, span: int):
        key = f"{market}:{location}:{planning}:{span}"
        value, _ = data_cache.get(
            lambda: load_market(market, location, days=span, planner=planning),
            key,
        )
        return value

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, status: int, content_type: str,
                  cache: str = "no-store", name: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            if name:  # saved as a file, not shown
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self' data:; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                "form-action 'self'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # Browsers cancel superseded navigation requests routinely.
                # The response is abandoned; the server itself remains healthy.
                pass

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(
                payload, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
            self._send(body, status, "application/json; charset=utf-8")

        def _stream_telemetry(self, query: dict[str, list[str]]) -> None:
            """Push a reading every interval over Server-Sent Events. The
            stream is capped and the browser's EventSource reconnects when it
            ends."""
            try:
                interval = float(query.get("interval", ["2"])[0])
            except (TypeError, ValueError):
                interval = 2.0
            interval = min(max(interval, TELEMETRY_MIN_INTERVAL),
                           TELEMETRY_MAX_INTERVAL)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            deadline = time.monotonic() + TELEMETRY_STREAM_SECONDS
            try:
                while time.monotonic() < deadline:
                    payload = json.dumps(TELEMETRY.snapshot(),
                                         ensure_ascii=False, allow_nan=False)
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(interval)
            except (BrokenPipeError, ConnectionResetError):
                # The tab closed or navigated away. Normal, not an error.
                pass
            except Exception as exc:  # a failing sensor must not kill the loop
                try:
                    error = json.dumps({"error": str(exc)})
                    self.wfile.write(f"event: error\ndata: {error}\n\n".encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ValueError):
                    pass

        @staticmethod
        def _market_location(query: dict[str, list[str]]) -> tuple[str, str]:
            if "market" not in query and "custom_node" not in query:
                # The saved site is where the operator works, so a page opened
                # without an explicit market starts there rather than in GB.
                try:
                    profile = site_profile.load(_site_profile_path())
                except site_profile.ProfileError:
                    profile = None
                if profile is not None:
                    return profile.market.upper(), profile.location
            market = query.get("market", ["GB"])[0].upper()
            default_location = {"CAISO": "sp15", "NYISO": "nyc", "MISO": "indiana", "ERCOT": "houston"}.get(
                market, "national"
            )
            custom_node = query.get("custom_node", [""])[0].strip()
            location = custom_node or query.get("location", [default_location])[0]
            return market, location

        def do_GET(self):  # noqa: N802 - stdlib naming
            request = urlsplit(self.path)
            path = request.path.rstrip("/") or "/"
            query = parse_qs(request.query)
            if path == "/api/v1/health":
                self._send_json({
                    "status": "ok",
                    "api_version": api.API_VERSION,
                    "product_version": api.PRODUCT_VERSION,
                    "local_only": True,
                })
                return
            if path == "/api/v1/sites":
                sites, refreshing = site_cache.snapshot()
                self._send_json({
                    "api_version": api.API_VERSION,
                    "sites": sites,
                    "refreshing": refreshing,
                })
                return
            if path == "/api/v1/workload-types":
                # Every workload type, its label, and its form fields. The UI
                # is generated from this.
                self._send_json({
                    "api_version": api.API_VERSION,
                    "product_version": api.PRODUCT_VERSION,
                    "workload_types": workload_types.catalogue(),
                    "objectives": objectives.catalogue(),
                    "work_units": sorted(workload_types.WORK_UNITS),
                    "energy_source_kinds": sorted(energy.SOURCE_KINDS),
                    "delivery_types": sorted(energy.DELIVERY_TYPES),
                })
                return
            if path == "/api/v1/scan":
                try:
                    report = hardware_scan.scan()
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "scan": report.as_dict(),
                    })
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 503)
                return
            if path == "/api/v1/telemetry":
                self._send_json({
                    "api_version": api.API_VERSION,
                    "telemetry": TELEMETRY.snapshot(),
                })
                return
            if path == "/api/v1/telemetry/stream":
                self._stream_telemetry(query)
                return
            if path == "/api/v1/inventory":
                try:
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "configured": _discovery_config_path().exists(),
                        "summary": inventory_store.summary(),
                        "snapshot": inventory_store.latest(),
                    })
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                return
            if path == "/api/v1/evidence/profiles":
                try:
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "summary": evidence_store.summary(),
                        "profiles": evidence_store.list_profiles(),
                        "collectors": [catalogue_entry()],
                    })
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                return
            if path == "/api/v1/decisions":
                try:
                    limit = int(query.get("limit", ["50"])[0])
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "decisions": audit_store.list_decisions(limit),
                    })
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                return
            if path == "/api/v1/runs":
                history = training_runs.history()
                self._send_json({"api_version": api.API_VERSION,
                                 "run": training_runs.latest(),
                                 "history": history,
                                 "totals": results.totals(history),
                                 "energy_method": training_runs.power_method()})
                return
            if path == "/api/v1/trained-models":
                self._send_json({"api_version": api.API_VERSION,
                                 "models": training_runs.trained()})
                return
            if found := re.fullmatch(r"/api/v1/runs/([\w-]+)/answers", path):
                sheet = training_runs.answers(found[1])
                if sheet is None:
                    self._send_json({"error": "that run wrote no answers"}, 404)
                else:  # the mark at the start tells Excel which letters these are
                    self._send(sheet.encode("utf-8-sig"), 200, "text/csv; charset=utf-8",
                               name=f"answers-{found[1]}.csv")
                return
            if found := re.fullmatch(r"/api/v1/runs/([\w-]+)/answers/measure", path):
                try:
                    counted = training_runs.measured_answers(found[1])
                except dataset_file.DatasetFileError:
                    counted = None  # it finished without writing any
                self._send_json({"api_version": api.API_VERSION, **counted} if counted else
                                {"error": "that run wrote no answers"},
                                200 if counted else 404)
                return
            if path == "/api/v1/hardware-scan":
                self._send_json({"api_version": api.API_VERSION, **scans.status()})
                return
            if path in _SHELVES:
                _, _, many, listed = _SHELVES[path]
                try:
                    rows = [item.public() for item in listed()]
                    if many == "setups":
                        for row, item in zip(rows, listed()):
                            row["runs_here"] = training_runs.setup_problem(item) is None
                    self._send_json({"api_version": api.API_VERSION, many: rows})
                except saved_devices.DeviceError as exc:
                    self._send_json({"error": str(exc)}, 422)
                return
            if path == "/api/v1/site-profile":
                # What the operator declared about this site, once, instead of
                # typing it into a form per request.
                config = Path(os.environ.get("SITE_PROFILE",
                                             site_profile.DEFAULT_PATH))
                try:
                    profile = site_profile.load(config)
                except site_profile.ProfileError as exc:
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "configured": True, "valid": False,
                        "error": str(exc),
                    }, 422)
                    return
                self._send_json({
                    "api_version": api.API_VERSION,
                    "product_version": api.PRODUCT_VERSION,
                    "configured": profile is not None,
                    "valid": profile is not None,
                    "profile": None if profile is None else profile.public_dict(),
                })
                return
            if path == "/api/v1/site-supply":
                # Fetch each plant's weather, convert to available power, and
                # return the ceiling the scheduler will use.
                profile = None
                try:
                    profile = site_profile.load(_site_profile_path())
                except site_profile.ProfileError as exc:
                    self._send_json({"error": str(exc)}, 422)
                    return
                if profile is None:
                    self._send_json({"error": "no site profile is declared"}, 409)
                    return
                market, location = self._market_location(query)
                context = get_context(market, location, planning=True, span=2)
                stamps = [point.timestamp for point in context.series]
                weather, warnings = site_profile.fetch_weather(profile, stamps)
                envelope = site_profile.power_envelope(
                    profile, stamps, weather,
                    electrical_limit_kw=profile.electrical_limit_kw)
                self._send_json({
                    "api_version": api.API_VERSION,
                    "site_id": profile.site["site_id"],
                    "import_limit_kw": profile.max_import_kw,
                    "electrical_limit_kw": profile.electrical_limit_kw,
                    "peak_available_kw": max(v for _, v in envelope),
                    "lowest_available_kw": min(v for _, v in envelope),
                    "weather_backed_sources": sorted(weather),
                    "available_kw": [
                        {"timestamp": stamp.isoformat(), "kw": round(value, 3)}
                        for stamp, value in envelope
                    ],
                    "warnings": list(profile.warnings) + warnings,
                    "boundary": (
                        "Availability is a physics conversion of a public "
                        "weather forecast, not plant telemetry."),
                })
                return
            if path == "/api/v1/pilot-report":
                # Pilot summary from the journal. `format=text` returns plain
                # text for pasting into a document.
                try:
                    report = pilot_report.build(
                        limit=int(query.get("limit", ["200"])[0]),
                        since=(query.get("since", [None])[0] or None),
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return
                if query.get("format", [""])[0] == "text":
                    self._send(pilot_report.render(report).encode("utf-8"),
                               200, "text/plain; charset=utf-8")
                    return
                self._send_json({
                    "api_version": api.API_VERSION,
                    "product_version": api.PRODUCT_VERSION,
                    "report": report,
                })
                return
            if path.startswith("/api/v1/decisions/"):
                decision_id = path.rsplit("/", 1)[-1]
                decision = audit_store.get_decision(decision_id)
                if decision is None:
                    self._send_json({"error": "decision not found"}, 404)
                else:
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "decision": decision,
                    })
                return
            if path == "/long":
                self._send(long_jobs.render().encode("utf-8"), 200,
                           "text/html; charset=utf-8")
                return
            if path in ("/api/v1/long-jobs", "/api/v1/long-jobs/unseen"):
                try:
                    self._send_json(long_jobs.unseen() if path.endswith("unseen")
                                    else long_jobs.listing())
                except long_jobs.PricesUnavailable as exc:
                    self._send_json({"error": str(exc)}, 503)
                return
            if path == "/control":
                self._send(control.render().encode("utf-8"), 200,
                           "text/html; charset=utf-8")
                return
            if path in ("/api/v1/control", "/api/v1/control/example"):
                try:
                    self._send_json(control.example(query)
                                    if path.endswith("example")
                                    else control.status())
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                return
            if path not in ("/", "/index.html", "/operations", "/grid",
                            "/simulator", "/planner", "/workloads", "/decisions",
                            "/components",
                            "/site", "/api/v1/market"):
                self.send_error(404, "Not found")
                return

            market, location = self._market_location(query)
            market_cache_key = f"{market}:{location}:{days}"

            if path == "/api/v1/market":
                try:
                    context = get_context(market, location, planning=True, span=2)
                    self._send_json(api.market_response(context))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 503)
                return

            def build_simulator() -> str:
                context = get_context(market, location, planning=True, span=2)
                return simulator.render(simulator.device_specs(),
                                        simulator.model_specs(),
                                        summarise_market(context),
                                        site_cache.snapshot()[0],
                                        LocalDetector().detect().public_dict())

            def build_dashboard() -> str:
                # The regional carbon card makes its own API call, so it runs
                # while the market data loads instead of after it.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    regions = (pool.submit(dashboard.regions_card)
                               if market.upper() == "GB" else None)
                    context = get_context(market, location, planning=False, span=days)
                    if not context.series:
                        raise RuntimeError("no market data available")
                    return dashboard.render(
                        context.series, job, context.market_name, context.currency,
                        context=context, regions=regions.result() if regions else None)

            def build_planner() -> str:
                context = get_context(market, location, planning=True, span=2)
                if not context.series:
                    raise RuntimeError("no complete planning data available")
                return planner.render(context)

            def build_workloads() -> str:
                context = get_context(market, location, planning=True, span=2)
                if not context.series:
                    raise RuntimeError("no complete planning data available")
                return workloads.render(context)

            try:
                if path == "/site":
                    html, cached = site.render(), True
                elif path == "/decisions":
                    html, cached = decisions.render(), True
                elif path == "/components":
                    html, cached = components.render(market, location), True
                elif path in ("/", "/index.html", "/operations", "/workloads"):
                    html, cached = planner_cache.get(
                        build_workloads, "workloads:" + market_cache_key
                    )
                elif path == "/simulator":
                    html, cached = sim_cache.get(build_simulator, market_cache_key)
                elif path == "/planner":
                    html, cached = planner_cache.get(build_planner, market_cache_key)
                elif path == "/grid":
                    html, cached = cache.get(build_dashboard, market_cache_key)
                else:  # guarded above; keeps static analysers exhaustive
                    raise RuntimeError("unsupported page route")
                status = 200
            except Exception as exc:  # network down, API outage, bad date range
                html, cached, status = _error_page(str(exc)), False, 503

            body = html.encode("utf-8")
            self._send(body, status, "text/html; charset=utf-8")
            print(f"  {path} -> {status} ({'cached' if cached else 'rebuilt from market data'})")

        def _measure_dataset(self, query: str) -> None:
            """Count a dataset file as it arrives, however large it is."""
            if not control.same_site(self.headers.get("Host"),
                                     self.headers.get("Origin")):
                self.close_connection = True
                self._send_json({"error": "request refused"}, 403)
                return
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.close_connection = True
                self._send_json({"error": "invalid Content-Length"}, 400)
                return
            body, asked = _Body(self.rfile, size), parse_qs(query)
            copy = None
            try:
                if asked.get("keep") == ["1"]:
                    own.tidy({name for item in saved_devices.DATASETS.load()
                              if item.own for name in item.own["files"]})
                    copy = own.Copy()
                reply, status = {
                    "api_version": api.API_VERSION,
                    **dataset_file.measure(io.BufferedReader(body, 1 << 20),
                                           asked.get("name", [""])[0], size,
                                           copy and copy.row)}, 200
                if copy:
                    reply["copy"], copy = copy.finish(), None
            except (dataset_file.DatasetFileError, saved_devices.DeviceError) as exc:
                reply, status = {"error": str(exc)}, 422
            except ConnectionError:  # the page was closed or changed file
                self.close_connection = True
                return
            except OSError as exc:  # a full disk, for one
                reply, status = {"error": f"the copy could not be kept: {exc.strerror}"}, 422
            finally:
                if copy:
                    copy.drop()
            # A browser only reads the reply once the whole file is sent.
            body.finish()
            self._send_json(reply, status)

        def do_POST(self):  # noqa: N802 - stdlib naming
            request = urlsplit(self.path)
            path = request.path.rstrip("/") or "/"
            score_prefix = "/api/v1/decisions/"
            is_score = path.startswith(score_prefix) and path.endswith("/score")
            is_portfolio = path == "/api/v1/portfolio"
            is_evidence = path == "/api/v1/evidence/observations"
            is_evidence_probe = path == "/api/v1/evidence/probe"
            is_inventory_refresh = path == "/api/v1/inventory/refresh"
            is_site_profile = path == "/api/v1/site-profile"
            is_saved = (path.removesuffix("/delete") in _SHELVES
                        or path == "/api/v1/devices/estimate")
            is_link = path == "/api/v1/datasets/link"
            is_combinations = path == "/api/v1/combinations"
            is_scan = path == "/api/v1/hardware-scan"
            is_control = path in control.CHANGES
            is_run = path in ("/api/v1/runs", "/api/v1/runs/stop")
            is_long = path in long_jobs.ROUTES
            if path == "/api/v1/datasets/measure":
                self._measure_dataset(request.query)
                return
            if (path != "/api/v1/plan" and not is_portfolio
                    and not is_score and not is_evidence
                    and not is_evidence_probe and not is_inventory_refresh
                    and not is_site_profile and not is_control
                    and not is_saved and not is_run and not is_link
                    and not is_scan and not is_long and not is_combinations):
                self.send_error(404, "Not found")
                return
            if (is_control or is_run or is_link or is_scan
                    or is_long) and not control.same_site(
                    self.headers.get("Host"), self.headers.get("Origin")):
                # These can start and stop real jobs or fetch a file, so another website open in the
                # same browser must not be able to send them.
                self._send_json({"error": "request refused"}, 403)
                return
            if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                self._send_json({"error": "Content-Type must be application/json"}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "invalid Content-Length"}, 400)
                return
            if length <= 0 or length > 65_536:
                self._send_json({"error": "JSON body must be between 1 byte and 64 KiB"}, 413)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if is_control:
                    if not isinstance(payload, dict):
                        raise ValueError("the request must be an object")
                    self._send_json(control.CHANGES[path](payload), 201)
                    return
                if is_long:
                    try:
                        self._send_json({"api_version": api.API_VERSION,
                                         **long_jobs.post(path, payload, _picked)}, 201)
                    except long_jobs.PricesUnavailable as exc:
                        self._send_json({"error": str(exc)}, 503)
                    return
                if is_run:
                    if not isinstance(payload, dict):
                        raise ValueError("the request must be an object")
                    if path.endswith("/stop"):
                        reply = training_runs.stop(payload.get("id"))
                    else:
                        reply = _start_run(payload, get_context(
                            *self._market_location(
                                {key: [str(payload[key])] for key in
                                 ("market", "location") if key in payload}),
                            planning=True, span=2))
                    self._send_json({"api_version": api.API_VERSION,
                                     "run": reply}, 201)
                    return
                if is_scan:
                    if not isinstance(payload, dict):
                        raise ValueError("the request must be an object")
                    if "allowed" in payload:
                        if not isinstance(payload["allowed"], bool):
                            raise ValueError("allowed must be true or false")
                        known.allow(payload["allowed"])
                    else:
                        scans.start()
                    self._send_json({"api_version": api.API_VERSION,
                                     **scans.status()}, 201)
                    return
                if is_link:
                    if not isinstance(payload, dict):
                        raise ValueError("the request must be an object")
                    self._send_json({"api_version": api.API_VERSION,
                                     **dataset_link.measure(payload.get("url"))})
                    return
                if is_saved:
                    self._send_json(*_change_saved(path, payload))
                    return
                if is_inventory_refresh:
                    if not isinstance(payload, dict):
                        raise ValueError("refresh request must be an object")
                    config = _discovery_config_path()
                    if not config.exists():
                        self._send_json({
                            "error": f"no discovery configuration at {config}; "
                                     "declare read-only endpoints per docs/discovery.md",
                        }, 409)
                        return
                    result = RedfishFleetProvider.from_config(config).detect()
                    snapshot = result.public_dict()
                    snapshot_id = inventory_store.record_snapshot(snapshot)
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "snapshot_id": snapshot_id,
                        "snapshot": snapshot,
                        "summary": inventory_store.summary(),
                    }, 201)
                    return
                if is_evidence_probe:
                    if not isinstance(payload, dict):
                        raise ValueError("probe request must be an object")
                    result = apple_benchmark.run_mlx_probe(
                        payload.get("matrix_size", 256),
                        payload.get("iterations", 5),
                    )
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "probe": result,
                    })
                    return
                if is_evidence:
                    result = evidence_store.ingest_payload(payload)
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "result": result,
                        "summary": evidence_store.summary(),
                    }, 200 if result["duplicate"] else 201)
                    return
                if is_site_profile:
                    # Validate the whole declaration before replacing the old
                    # one.
                    if not isinstance(payload, dict):
                        raise ValueError("site profile must be an object")
                    profile = site_profile.parse(payload)
                    target = _site_profile_path()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(payload, indent=2))
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "product_version": api.PRODUCT_VERSION,
                        "stored": True,
                        "profile": profile.public_dict(),
                    }, 201)
                    return
                if is_score:
                    decision_id = path[len(score_prefix):-len("/score")].strip("/")
                    decision = audit_store.get_decision(decision_id)
                    if decision is None:
                        self._send_json({"error": "decision not found"}, 404)
                        return
                    score = api.score_response(decision, payload)
                    audit_store.save_score(decision_id, score)
                    self._send_json({
                        "api_version": api.API_VERSION,
                        "score": score,
                    })
                    return
                query = parse_qs(request.query)
                if isinstance(payload, dict):
                    query.setdefault("market", [str(payload.get("market", "GB"))])
                    default = {"CAISO": "sp15", "NYISO": "nyc", "MISO": "indiana", "ERCOT": "houston"}.get(
                        str(payload.get("market", "GB")).upper(), "national"
                    )
                    query.setdefault("location", [str(payload.get("location", default))])
                market, location = self._market_location(query)
                context = get_context(market, location, planning=True, span=2)
                if is_combinations:
                    asked = payload.get("request")
                    if not isinstance(asked, dict):
                        raise ValueError("request must be what the planner is sent")
                    _apply_site_profile(asked, context)
                    self._send_json({"api_version": api.API_VERSION,
                                     "currency": context.currency,
                                     **combinations.rank(
                                         asked, _picked(payload), _devices(),
                                         lambda one: api.portfolio_response(
                                             one, context, evidence_store.profile_map()))})
                    return
                if is_portfolio:
                    save = payload.pop("save_to_history", False)
                    if not isinstance(save, bool):
                        raise ValueError("save_to_history must be true or false")
                    notes = _apply_site_profile(payload, context)
                    response = api.portfolio_response(
                        payload, context, evidence_store.profile_map(),
                    )
                    if notes:
                        response["site_profile"] = notes
                    if save:
                        # Recomputed on the server so History stores the
                        # server's result, not the browser's.
                        response["decision_id"] = audit_store.save_decision(
                            market=context.market_key,
                            location=context.location_name,
                            signal_mode=context.signal_mode,
                            request=payload,
                            response=response,
                            signals=context.series,
                        )
                    self._send_json(response)
                    return
                response = api.plan_response(payload, context, load_profiles())
                decision_id = audit_store.save_decision(
                    market=context.market_key,
                    location=context.location_name,
                    signal_mode=context.signal_mode,
                    request=payload,
                    response=response,
                    signals=context.series,
                )
                response["decision_id"] = decision_id
                self._send_json(response)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json({"error": f"invalid JSON: {exc}"}, 400)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 503)

        def log_message(self, *args):  # quieter than the stdlib default
            pass

    return Handler


#: Built as soon as the server starts, Overview first because it opens
#: first. Each takes about half a second, almost all of it waiting on the
#: grid APIs.
WARM_PATHS = ("/", "/planner", "/simulator", "/grid")


def _warm(url: str) -> None:
    """Request each page once, through the normal route, so the first real
    visit finds it built. A request that arrives first simply waits for the
    same build instead of starting another."""
    for path in WARM_PATHS:
        try:
            with urlopen(url + path, timeout=120) as response:
                response.read()
        except Exception:
            pass  # offline: the page shows its own error when visited


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the AI operations console locally.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--power", type=float, default=6.5, help="job power draw in kW")
    ap.add_argument("--hours", type=float, default=4.0, help="job duration in hours")
    ap.add_argument("--deadline", type=float, default=24.0, help="deadline in hours")
    ap.add_argument("--no-open", action="store_true", help="don't open a browser")
    args = ap.parse_args()

    job = Job(
        name="fine-tune run",
        power_kw=args.power,
        duration_periods=max(int(args.hours * 2), 1),
        deadline_periods=max(int(args.deadline * 2), 1),
    )

    url = f"http://localhost:{args.port}"
    # 127.0.0.1, not 0.0.0.0 - loopback only, so nothing outside this machine
    # can reach it.
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        make_handler(args.days, job, _Cache(serve_stale=True),
                     _Cache(serve_stale=True), _Cache(serve_stale=True), _Cache()),
    )
    threading.Thread(target=_warm, args=(url,), daemon=True, name="warm-pages").start()

    scans.keep_checking()
    long_jobs.keep_updated()
    backfill.keep_filled(args.days, "GB",
                         log=lambda message: print(message, flush=True))

    print(f"Power by 3x running at {url}")
    print("  Local only - nothing is exposed to the network. Ctrl-C to stop.")
    if not args.no_open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
