"""Append-only JSONL audit log. One line per pipeline step for every ticket.

Only redacted text and derived values are ever written here, never the raw ticket.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, ticket_id: str, step: str, **payload: Any) -> None:
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "ticket_id": ticket_id,
            "step": step,
            **payload,
        }
        line = json.dumps(event, default=str, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def read(self, ticket_id: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh if line.strip()]
        if ticket_id is not None:
            events = [e for e in events if e["ticket_id"] == ticket_id]
        return events
