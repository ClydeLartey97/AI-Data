"""A small copy on disk of forecasts already fetched, by the day they were made
and the day they are about. What was forecast on a past day does not change."""
from __future__ import annotations

import json
import os
import threading
from datetime import date, timedelta
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / "data" / "cache"

Made = dict[date, dict[date, np.ndarray]]


class ForecastCopy:
    def __init__(self, name: str, setting: str, days: int = 45) -> None:
        """`setting` is an environment variable that can name another file."""
        self.name, self.setting, self.days = name, setting, days
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return Path(os.environ.get(self.setting) or FOLDER / self.name)

    def read(self) -> Made:
        try:
            body = json.loads(self.path.read_text(encoding="utf-8"))
            return {date.fromisoformat(made): {date.fromisoformat(day): np.array(row)
                                               for day, row in days.items()}
                    for made, days in body.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            return {}

    def add(self, found: Made) -> Made:
        """Keep these too, and drop the oldest. Returns all that is held."""
        with self._lock:
            kept = self.read()
            for made, days in found.items():
                kept[made] = {**kept.get(made, {}), **days}
            if not found:
                return kept
            oldest = max(kept) - timedelta(days=self.days)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                draft = self.path.with_suffix(".tmp")
                draft.write_text(json.dumps({
                    made.isoformat(): {day.isoformat(): np.round(row, 3).tolist()
                                       for day, row in sorted(kept[made].items())}
                    for made in sorted(kept) if made >= oldest}), encoding="utf-8")
                draft.replace(self.path)
            except OSError:
                pass  # the copy is only a help
            return kept
