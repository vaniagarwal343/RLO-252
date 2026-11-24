"""Domain blocklist applied after a search API returns, identically for every backend."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Rule:
    pattern: str          # "host.suffix" or "host.suffix/path/prefix"
    host: str
    path: str             # "" for host-only rules


class Blocklist:
    def __init__(self, patterns, tiers=None):
        self.tiers = dict(tiers or {})
        rules = []
        for pattern in patterns:
            text = str(pattern).strip().lower()
            if not text or "://" in text or " " in text:
                raise ValueError("blocklist entries are bare host suffixes or host/path prefixes")
            host, _, path = text.partition("/")
            if not host or host.startswith(".") or host.endswith("."):
                raise ValueError("invalid blocklist host")
            rules.append(Rule(pattern=text, host=host, path=("/" + path.rstrip("/")) if path else ""))
        self.rules = tuple(rules)

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([row["pattern"] for row in data["rules"]],
                   tiers={row["pattern"].strip().lower(): row.get("tier") for row in data["rules"]})

    def tier_of(self, pattern):
        return self.tiers.get(pattern)

    def match(self, url):
        """Return the matching pattern or None. Unparseable URLs are not blocked here (the wrapper drops them)."""
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").lower().rstrip(".")
            path = parts.path or "/"
        except ValueError:
            return None
        if not host:
            return None
        for rule in self.rules:
            if host == rule.host or host.endswith("." + rule.host):
                if not rule.path:
                    return rule.pattern
                if path == rule.path or path.startswith(rule.path + "/"):
                    return rule.pattern
        return None
