"""The site's hardware: what is connected, live readings, and measurements.

Shown on Site setup. The markup, script and styles are in
``app/templates/fleet.*``.
"""
from __future__ import annotations

from app import template

FLEET_CSS = template.load("fleet.css")
FLEET_HTML = template.load("fleet.html")
FLEET_JS = template.load("fleet.js")
