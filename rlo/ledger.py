"""Cost ledger: one append-only JSONL file for every API call, token count and GPU second.

Rows hold raw units only (calls, tokens, characters, seconds, vendor-reported cost fields).
Dollar figures are computed later from config/prices.observed.json so that a price change never
rewrites history. Field names are whitelisted, so a credential can never be written by accident
through an unexpected keyword.
"""
from __future__ import annotations

import collections
import contextlib
import fcntl
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

VENDORS = frozenset({"exa", "serper", "perplexity", "keenable", "parallel", "offline_pool",
                     "jev", "codex", "runpod", "huggingface"})
STAGES = frozenset({"test", "stage2_connectivity", "stage2_probe", "stage2_update", "stage2_judging",
                    "pilot", "train", "preflight", "exam", "labeling", "screen2_calibration", "screen2"})
ARMS = frozenset({"exa", "serper", "perplexity", "keenable", "parallel", "no_search", "offline_pool",
                  "base", "none"})
KINDS = frozenset({"search_call", "judge_call", "gpu_seconds", "storage", "download"})
# Optional fields a row may carry. Anything else is refused.
FIELDS = {
    "run_id": str, "seed": int, "attempt_id": str, "case_id": str, "request_id": str, "phase": str,
    "ok": bool, "error": str, "http_status": int, "latency_s": float,
    "calls": int, "results": int, "blocked": int, "chars_raw": int, "chars_delivered": int,
    "tokens_in": int, "tokens_out": int, "gpu_seconds": float, "gpu_type": str, "pod_id": str,
    "vendor_cost_usd": float, "vendor_credits": float, "vendor_credits_remaining": float,
    "vendor_usage": str, "model": str, "condition": str, "attempt_no": int,
    "blocked_a": int, "blocked_b": int, "result_chars": str, "nulls": int, "paused": bool,
}


class LedgerError(ValueError):
    pass


def _check(name, value, expected):
    if value is None:
        return
    if expected is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    elif expected is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, expected)
    if not ok:
        raise LedgerError(f"ledger field {name} has the wrong type")


class CostLedger:
    def __init__(self, path, *, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock

    def record(self, *, kind, vendor, arm, stage, **fields):
        if kind not in KINDS:
            raise LedgerError("unknown ledger kind")
        if vendor not in VENDORS:
            raise LedgerError("unknown ledger vendor")
        if arm not in ARMS:
            raise LedgerError("unknown ledger arm")
        if stage not in STAGES:
            raise LedgerError("unknown ledger stage")
        unknown = set(fields) - set(FIELDS)
        if unknown:
            raise LedgerError("ledger refuses unknown fields: " + ", ".join(sorted(unknown)))
        for name, value in fields.items():
            _check(name, value, FIELDS[name])
        row = {"ts": datetime.fromtimestamp(self._clock(), timezone.utc).isoformat(),
               "kind": kind, "vendor": vendor, "arm": arm, "stage": stage}
        row.update({k: v for k, v in fields.items() if v is not None})
        line = (json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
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

    @contextlib.contextmanager
    def gpu_timer(self, *, arm, stage, phase, gpu_type=None, pod_id=None, run_id=None, seed=None,
                  clock=time.monotonic):
        """Record wall seconds of a GPU phase (e.g. sampling, update, load, idle_wait)."""
        start = clock()
        try:
            yield
        finally:
            self.record(kind="gpu_seconds", vendor="runpod", arm=arm, stage=stage, phase=phase,
                        gpu_seconds=float(clock() - start), gpu_type=gpu_type, pod_id=pod_id,
                        run_id=run_id, seed=seed)


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise LedgerError(f"ledger line {number} is not valid JSON") from exc
    return rows


def summarize(path):
    """Totals per (vendor, arm, stage, kind): rows, calls, failures, tokens, chars, GPU seconds, vendor cost."""
    out = collections.defaultdict(collections.Counter)
    for row in read_rows(path):
        key = (row["vendor"], row["arm"], row["stage"], row["kind"])
        bucket = out[key]
        bucket["rows"] += 1
        bucket["calls"] += row.get("calls", 1 if row["kind"] in ("search_call", "judge_call") else 0)
        bucket["failures"] += 0 if row.get("ok", True) else 1
        for name in ("tokens_in", "tokens_out", "chars_raw", "chars_delivered", "results", "blocked",
                     "blocked_a", "blocked_b"):
            bucket[name] += row.get(name, 0)
        for name in ("gpu_seconds", "vendor_cost_usd", "vendor_credits", "latency_s"):
            bucket[name] += float(row.get(name, 0.0))
    return {"|".join(key): dict(value) for key, value in sorted(out.items())}
