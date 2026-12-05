"""Site setup page: plants, contracts, connection.

The input form for `facility-energy-v1`. Every field is something the
operator knows from a connection agreement, PPA or datasheet.
"""
from __future__ import annotations

from app import template
from app.fleet import FLEET_CSS, FLEET_HTML, FLEET_JS
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav

_PAGE = template.load("site.html")


def render() -> str:
    """Return the self-contained declaration page."""
    return template.fill(_PAGE, {
        "__THEME_BOOTSTRAP__": THEME_BOOTSTRAP,
        "__THEME_CSS__": THEME_CSS,
        "__FLEET_CSS__": FLEET_CSS,
        "__FLEET_HTML__": FLEET_HTML,
        "__FLEET_JS__": FLEET_JS,
        "__PRODUCT_NAV__": product_nav("site"),
        "__THEME_CONTROL__": THEME_CONTROL,
    })
