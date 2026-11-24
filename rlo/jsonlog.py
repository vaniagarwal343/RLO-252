"""Private append-only JSONL event log (mode 0600, locked appends). Holds raw requests/responses."""
from __future__ import annotations

import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REDACT_HEADER_NAMES = frozenset({"authorization", "x-api-key", "x-api-key-id", "api-key"})


def redact_headers(headers):
    """Header names are kept; every value of an auth-bearing header is replaced."""
    return {k: ("<redacted>" if k.lower() in REDACT_HEADER_NAMES or "key" in k.lower() or "token" in k.lower()
                else v) for k, v in headers.items()}


class JsonlLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event, **fields):
        row = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        line = (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                os.write(fd, line)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return row


class MemoryLog:
    """Test double with the same interface."""

    def __init__(self):
        self.rows = []

    def write(self, event, **fields):
        row = {"event": event, **fields}
        self.rows.append(json.loads(json.dumps(row, default=str)))
        return row
