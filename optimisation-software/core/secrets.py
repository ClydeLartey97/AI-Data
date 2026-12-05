"""Local API keys, loaded from a gitignored file into the environment.

Some data sources (currently Renewables.ninja) are free but need a token.
Keeping keys in a gitignored file means they survive a new shell and are
never committed.

Standard library only. Existing environment variables always win
(`setdefault`), so a key from the shell, CI or a secret manager is not
overridden by the local file.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env_file(path: Path | None = None) -> list[str]:
    """Load ``KEY=VALUE`` lines into ``os.environ``. Returns the names set,
    never the values."""
    env_file = path or DEFAULT_ENV_FILE
    if not env_file.is_file():
        return []

    loaded = []
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not key:
            continue
        # Strip one layer of matching quotes, so a pasted value that arrived
        # wrapped in them does not become part of the token.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if value:
            os.environ.setdefault(key, value)
            loaded.append(key)
    return loaded


def describe(*names: str) -> dict[str, bool]:
    """Which of ``names`` are set. Presence only - never the value."""
    load_env_file()
    return {name: bool(os.environ.get(name)) for name in names}
