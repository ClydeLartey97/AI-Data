"""Shared appearance and primary navigation for every product page."""

from __future__ import annotations

import html

from app import template

THEME_BOOTSTRAP = r"""<script>
(function(){try{var saved=localStorage.getItem("optimisation-theme");
var theme=saved==="light"||saved==="dark"?saved:
(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light");
document.documentElement.dataset.theme=theme;}catch(error){}})();
</script>"""

THEME_CSS = template.load("theme.css")
#: The list used by every select goes with the control, which is on every page.
THEME_CONTROL = (template.load("theme_control.html")
                 + f"<script>{template.load('picker.js')}</script>")


_NAVIGATION = (
    ("overview", "Overview", "/"),
    ("long", "Long jobs", "/long"),
    ("control", "Control", "/control"),
    ("history", "History", "/decisions"),
    ("plan", "Plan work", "/planner"),
    ("hardware", "Hardware", "/simulator"),
    ("energy", "Energy", "/grid"),
    ("components", "Components", "/components"),
    ("site", "Site setup", "/site"),
)
#: The menu's groups, each with the page that starts it.
_GROUPS = {"overview": "Run", "plan": "Compare", "components": "Set up"}


def product_nav(active: str, hrefs: dict[str, str] | None = None) -> str:
    """Render one task-labelled navigation contract across every page."""
    hrefs = hrefs or {}
    groups = []
    for key, label, default_href in _NAVIGATION:
        if key in _GROUPS:
            groups.append(f"<span>{_GROUPS[key]}</span>")
        current = ' class="on" aria-current="page"' if key == active else ""
        href = html.escape(hrefs.get(key, default_href), quote=True)
        groups[-1] += f'<a href="{href}"{current}>{label}</a>'
    return ('<nav class="product-nav" aria-label="Primary navigation">'
            + "".join(f'<div class="nav-group">{group}</div>' for group in groups)
            + "</nav>")
