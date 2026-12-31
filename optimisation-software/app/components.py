"""Components page: the datasets, model setups and devices a job is made of."""
from __future__ import annotations

import json
from urllib.parse import urlencode

from app import simulator, template
from app.theme import THEME_BOOTSTRAP, THEME_CONTROL, THEME_CSS, product_nav
from hardware import saved

_PAGE = template.load("components.html")


def render(market: str = "GB", location: str = "national") -> str:
    devices = simulator.device_specs()
    query = "?" + urlencode({"market": market, "location": location})
    return template.fill(_PAGE, {
        "__THEME_BOOTSTRAP__": THEME_BOOTSTRAP,
        "__THEME_CSS__": THEME_CSS,
        "__THEME_CONTROL__": THEME_CONTROL,
        "__PRODUCT_NAV__": product_nav("components", {
            "overview": "/" + query, "components": "/components" + query,
            "plan": "/planner" + query, "hardware": "/simulator" + query,
            "energy": "/grid" + query,
        }),
        "__MODEL_OPTIONS__": simulator.model_options(
            simulator.model_specs(saved.READS)),
        "__PRECISION_OPTIONS__": simulator.precision_options(),
        "__DEVICE_OPTIONS__": simulator.device_options(devices),
        "__DEVICES_JSON__": json.dumps(devices),
    })
