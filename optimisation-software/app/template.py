"""Page templates kept as files, filled by ``__TOKEN__`` substitution.

The HTML, CSS and JavaScript for each page are in ``app/templates/``. Filling
is a single pass, so a value containing ``__SOMETHING__`` is not substituted
again. A token with no value, or a value with no token, raises an error.
"""
from __future__ import annotations

import re
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parent / "templates"
_TOKEN = re.compile(r"__[A-Z][A-Z0-9_]*?__")


def load(name: str) -> str:
    """Read one template file exactly as written."""
    return (TEMPLATES / name).read_text(encoding="utf-8")


def fill(template: str, values: dict[str, object]) -> str:
    """Replace every ``__TOKEN__`` in ``template`` with ``str(values[TOKEN])``."""
    found = set(_TOKEN.findall(template))
    missing = sorted(found - values.keys())
    unused = sorted(values.keys() - found)
    if missing or unused:
        raise KeyError(f"template tokens without values: {missing}; "
                       f"values without tokens: {unused}")
    return _TOKEN.sub(lambda match: str(values[match.group()]), template)


def money(symbol: str, value: float) -> str:
    """An amount to two decimals, with any minus sign before the symbol.
    Electricity prices do go below zero."""
    text = f"{abs(value):,.2f}"
    return f"{'-' if value < 0 and text != '0.00' else ''}{symbol}{text}"
