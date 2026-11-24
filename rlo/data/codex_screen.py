"""Second question screen (user, 2026-11-22): Codex GPT-6.2 Sol, run through CodexJudge.run_structured, so it uses
the same isolation as the exam judge (fresh CODEX_HOME/HOME/cwd, web search and every tool off, strict config,
any tool item rejects the batch).

Codex sees only the question, the gold answer and the aliases, under opaque ids. One reason per flagged question,
from three: wrong_or_outdated_gold, multiple_readings, multiple_valid_answers.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from rlo.judges.codex import CASE_ID

PROMPT_PATH = Path(__file__).resolve().parents[2] / "config" / "screen" / "question_screen2.codex-002.txt"   # 001: first draft, superseded 2026-11-22
REASONS = ("wrong_or_outdated_gold", "multiple_readings", "multiple_valid_answers")
ITEM_FIELDS = ("question", "reference_answer", "reference_aliases")
SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "decision": {"type": "string", "enum": ["keep", "flag"]},
                       "reason": {"type": "string", "enum": ["none", *REASONS]}, "note": {"type": "string"}},
        "required": ["id", "decision", "reason", "note"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}


def prompt_text():
    return PROMPT_PATH.read_text(encoding="utf-8")


def prompt_sha256():
    return hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()


def make_item(question, reference_answer, aliases):
    return {"question": question, "reference_answer": reference_answer, "reference_aliases": list(aliases or [])}


def build_prompt(items):
    body = [{"id": iid, **item} for iid, item in items]
    return prompt_text().rstrip() + "\n\nITEMS:\n" + json.dumps(body, ensure_ascii=False, indent=1) + "\n"


def parse_entry(e):
    """keep <-> reason none; flag <-> exactly one listed reason."""
    if e["decision"] not in ("keep", "flag") or e["reason"] not in ("none", *REASONS):
        raise ValueError
    if (e["decision"] == "flag") != (e["reason"] != "none"):
        raise ValueError
    return {"decision": e["decision"], "reason": e["reason"], "note": e["note"]}


def screen_batch(judge, items, *, batch_id, shuffle_seed=None, ledger_arm="none", run_id=None):
    """items: list of (opaque_id, item). Returns the CodexBatchResult; verdicts map id -> parse_entry dict."""
    if not items:
        raise ValueError("empty batch")
    for iid, item in items:
        if not CASE_ID.match(iid) or tuple(sorted(item)) != tuple(sorted(ITEM_FIELDS)):
            raise ValueError("items must use opaque ids and only question, reference_answer, reference_aliases")
    if len({iid for iid, _ in items}) != len(items):
        raise ValueError("duplicate ids in batch")
    seed = shuffle_seed if shuffle_seed is not None else int(hashlib.sha256(batch_id.encode()).hexdigest()[:8], 16)
    items = list(items)
    random.Random(seed).shuffle(items)
    return judge.run_structured(build_prompt(items), [iid for iid, _ in items], batch_id=batch_id, schema=SCHEMA,
                                list_key="items", id_key="id", parse=parse_entry, ledger_arm=ledger_arm,
                                run_id=run_id)
