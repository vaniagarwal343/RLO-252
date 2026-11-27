#!/usr/bin/env python3
"""Graded exam rows (rlo/rl/exam.py format + grades) -> the analysis row format [P0.12]. Stdlib only.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python convert.py --config config/rlo.draft.json \
        --in <graded exam JSONL files or dirs> --out graded_rows.jsonl

Input row = one line written by rlo/rl/exam.py run_exam_cell (its KEEP fields plus model_label, condition, mode),
with three fields added by the grading step:
    "jev":   null, or Jev's grade with at least {"choice": correct|incorrect|needs_review, "p_chosen": float}
             (rlo/judges/jev.py JevGrade; the same shape route_for_codex reads);
    "codex": {"verdict": correct|incorrect|needs_review, "reason": str} (rlo/judges/codex.py _parse_grade); null is
             refused: Codex grades every exam answer (user, B2);
    "exact_match": true | false | null.
Facts in exam.py rows that this step depends on (checked here, see the exam-side list):
    row["arm"]  is the exam condition (RolloutRunner(arm=condition)), not the training arm: must equal "condition";
    row["seed"] is the per-attempt sampling seed (exam_attempt_seed), not the training seed: kept as attempt_seed;
    the training arm and seed exist only in model_label, read as "untrained" or "<arm>-s<seed>" (exam-side item 4);
    attempt_id must equal exam_attempt_id(model_label, condition, question_id).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import UNTRAINED, InputError, read_jsonl  # noqa: E402

VERDICTS = ("correct", "incorrect", "needs_review")
LABEL = re.compile(r"^(?P<arm>[a-z_]+)-s(?P<seed>\d+)$")
EXAM_ROW_FIELDS = ("question_id", "dataset", "attempt_id", "arm", "seed", "answer", "status", "generated_tokens",
                   "searches", "search_failures", "blocked_results", "chars_delivered", "model_label", "condition",
                   "mode")
GRADE_FIELDS = ("jev", "codex", "exact_match")
OUT_FIELDS = ("question_id", "dataset", "arm", "seed", "condition", "status", "codex", "jev", "exact_match",
              "jev_p_chosen", "searches", "search_failures", "blocked_results", "chars_delivered", "generated_tokens",
              "mode", "model_label", "attempt_id", "attempt_seed")


def exam_attempt_id(model_label, condition, question_id):
    """Same string as rlo.rl.exam.exam_attempt_id (the tests compare the two)."""
    return f"exam:{model_label}:{condition}:{question_id}"


def parse_label(label, arms, seeds):
    if label == UNTRAINED:
        return UNTRAINED, None
    m = LABEL.match(label or "")
    if not m or m["arm"] not in arms or int(m["seed"]) not in seeds:
        raise InputError(f"model_label {label!r}: expected 'untrained' or '<arm>-s<seed>' with a config arm and seed")
    return m["arm"], int(m["seed"])


def convert_row(row, *, arms, seeds, conditions):
    where = f"attempt {row.get('attempt_id')!r}"
    missing = [k for k in EXAM_ROW_FIELDS + GRADE_FIELDS if k not in row]
    if missing:
        raise InputError(f"{where}: missing fields {missing}")
    cond = row["condition"]
    if cond not in conditions:
        raise InputError(f"{where}: unknown exam condition {cond!r}")
    if row["arm"] != cond:
        raise InputError(f"{where}: exam.py row arm {row['arm']!r} != condition {cond!r}")
    if row["attempt_id"] != exam_attempt_id(row["model_label"], cond, row["question_id"]):
        raise InputError(f"{where}: attempt_id does not match model_label/condition/question_id")
    arm, seed = parse_label(row["model_label"], arms, seeds)
    codex = row["codex"]
    if not isinstance(codex, dict) or codex.get("verdict") not in VERDICTS:
        raise InputError(f"{where}: no valid Codex verdict (Codex grades every exam answer)")
    jev = row["jev"]
    if jev is not None and (not isinstance(jev, dict) or jev.get("choice") not in VERDICTS):
        raise InputError(f"{where}: unreadable Jev grade")
    em = row["exact_match"]
    if em not in (True, False, None):
        raise InputError(f"{where}: exact_match must be true, false or null")
    out = {"question_id": row["question_id"], "dataset": row["dataset"], "arm": arm, "seed": seed,
           "condition": cond, "status": row["status"], "codex": codex["verdict"],
           "jev": jev["choice"] if jev else None, "exact_match": em,
           "jev_p_chosen": jev.get("p_chosen") if jev else None,
           "searches": row["searches"], "search_failures": row["search_failures"],
           "blocked_results": row["blocked_results"], "chars_delivered": row["chars_delivered"],
           "generated_tokens": row["generated_tokens"], "mode": row["mode"], "model_label": row["model_label"],
           "attempt_id": row["attempt_id"], "attempt_seed": row["seed"]}
    assert tuple(out) == OUT_FIELDS
    return out


def convert(rows, config):
    arms = set(config["arms"])
    seeds = set(config["seeds"]["values"])
    conditions = set(config["exam"]["conditions"])
    out = [convert_row(r, arms=arms, seeds=seeds, conditions=conditions) for r in rows]
    ids = [r["attempt_id"] for r in out]
    if len(ids) != len(set(ids)):
        raise InputError("duplicate attempt_id")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--in", dest="inp", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    config = json.loads(Path(a.config).read_text())
    out = convert(read_jsonl(a.inp), config)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(json.dumps({"rows": len(out), "out": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
