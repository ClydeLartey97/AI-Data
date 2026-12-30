"""Control page: what the controller is doing, and the example day."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from app import template
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav
from control import simulated
from control.store import DEFAULT_PATH, Store

_PAGE = template.load("control.html")
#: A controller that has not reported for this long is not running.
STALE = timedelta(minutes=6)
_LOCAL = {"localhost", "127.0.0.1", "::1"}


def store_path() -> Path:
    return Path(os.environ.get("CONTROL_STORE") or DEFAULT_PATH)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def render() -> str:
    return template.fill(_PAGE, {
        "__THEME_BOOTSTRAP__": THEME_BOOTSTRAP,
        "__THEME_CSS__": THEME_CSS,
        "__THEME_CONTROL__": THEME_CONTROL,
        "__PRODUCT_NAV__": product_nav("control"),
    })


def same_site(host: str | None, origin: str | None) -> bool:
    """Whether a request came from this app's own pages. The host is checked
    too, so a site that points its own name at this machine is refused."""
    if urlsplit(f"//{host or ''}").hostname not in _LOCAL:
        return False
    return origin is None or urlsplit(origin).netloc == host


def status() -> dict:
    """Everything the page shows about a real cluster."""
    if not store_path().exists():
        return {"connected": False}
    store = Store(store_path())
    try:
        now = _now()
        current = store.status()
        if current is None:
            return {"connected": False}
        return {
            "connected": True, "now": now.isoformat(),
            "running": now - datetime.fromisoformat(current["updated"]) < STALE,
            "status": current, "limits": store.limits(now),
            "waiting": [row for row in store.open_actions()
                        if row["status"] == "waiting"],
            "log": store.log(100),
            "samples": store.samples(now - timedelta(days=1)),
        }
    finally:
        store.close()


def example(query: dict[str, list[str]]) -> dict:
    def number(name: str, default: float) -> float:
        try:
            value = float(query.get(name, [default])[0])
        except ValueError as exc:
            raise ValueError(f"{name} must be a number") from exc
        if value != value:
            raise ValueError(f"{name} must be a number")
        return value
    return simulated.example_day(number("cut", 30), number("from", 16),
                                 number("hours", 3))


def _change(work) -> dict:
    if not store_path().exists():
        raise ValueError("no controller has run on this machine yet")
    store = Store(store_path())
    try:
        return work(store)
    finally:
        store.close()


def set_limit(payload: dict) -> dict:
    """Lower the site's limit for a while, starting now."""
    return _change(lambda store: {"id": store.add_limit(
        payload.get("limit_kw"), _now(), payload.get("hours"),
        payload.get("reason") or "Set on the Control page", _now())})


def cancel_limit(payload: dict) -> dict:
    limit_id = payload.get("id")
    if isinstance(limit_id, bool) or not isinstance(limit_id, int):
        raise ValueError("id must be a whole number")
    return _change(lambda store: {"cancelled": store.cancel_limit(limit_id)})


def answer(payload: dict) -> dict:
    ids, approve = payload.get("ids"), payload.get("approve")
    if (not isinstance(ids, list) or len(ids) > 1000 or not isinstance(approve, bool)
            or not all(isinstance(i, int) and not isinstance(i, bool)
                       for i in ids)):
        raise ValueError("ids must be a list of numbers and approve true or false")
    return _change(lambda store: {"answered": store.answer(ids, approve)})


CHANGES = {"/api/v1/control/limit": set_limit,
           "/api/v1/control/limit/cancel": cancel_limit,
           "/api/v1/control/answer": answer}
