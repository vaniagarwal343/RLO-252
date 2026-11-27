"""Exam grading step: every exam row gets a Jev grade, a Codex verdict and a normalized exact match.

Input rows are rlo/rl/exam.py rows. Each graded row is the exam row plus three fields (the analysis plan's 0.12
format, read by convert.py):
    "jev":   {"choice", "p_chosen", "probabilities", "confidence", "model", "attempts"}, or null when Jev still
             fails after the client's retries (logged and counted in the ledger);
    "codex": {"verdict", "reason"} for every row (config judges.codex.roles: every exam answer);
    "exact_match": true / false / null (rlo/judges/exact_match.py).
No row is skipped because of its Jev grade or its status: a row without a final answer is graded with an empty
candidate answer, which the rubric calls incorrect.
Codex: batches of judges.codex.batch_size (10; the batch rule's 40-answer check matched 40 of 40 in Stage 2), the
order shuffled with a seed, under opaque case IDs; a case carries only question, reference answer, aliases and
candidate answer, never model, arm, condition or seed (judges.blind_to_arm). A batch that fails leaves its rows'
"codex" null; `regrade_codex` fills them later. A Codex usage limit stops grading (pause; resume at reset).
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

from rlo.judges.codex import opaque_case_id
from rlo.judges.exact_match import exact_match
from rlo.judges.jev import JevError
from rlo.judges.rubric import make_case


class CodexPaused(RuntimeError):
    """Codex reported a usage limit; the rows graded so far are kept."""


def _case(row, questions):
    q = questions[(row["dataset"], row["question_id"])]
    candidate = row.get("answer") if row.get("status") == "answered" else ""
    return make_case(q["question"], q["answer"], q.get("aliases") or [], candidate or "")


def _jev_one(jev, row, questions):
    try:
        g = jev.grade(_case(row, questions), case_id=row["attempt_id"], arm=row["condition"])
    except JevError:
        return None
    return {"choice": g.choice, "p_chosen": g.p_chosen, "probabilities": g.probabilities,
            "confidence": g.confidence, "model": g.model, "attempts": g.attempts}


def grade_codex(rows, questions, codex, *, batch_size, shuffle_seed, batch_prefix):
    """{attempt_id: {"verdict", "reason"}} for the rows Codex graded. Raises CodexPaused on a usage limit, after
    returning nothing for that batch (the caller keeps what it already has)."""
    cases = [(opaque_case_id(), row["attempt_id"], _case(row, questions)) for row in rows]
    random.Random(shuffle_seed).shuffle(cases)
    out = {}
    for b in range(0, len(cases), batch_size):
        chunk = cases[b:b + batch_size]
        res = codex.grade_batch([(cid, case) for cid, _, case in chunk], batch_id=f"{batch_prefix}-{b // batch_size:05d}",
                                ledger_arm="none")
        if not res.ok:
            if res.error == "usage_limit":
                raise CodexPaused(out)
            continue
        for cid, attempt_id, _ in chunk:
            out[attempt_id] = dict(res.verdicts[cid])
    return out


def grade_rows(rows, questions, *, jev, codex, codex_batch_size, shuffle_seed, batch_prefix, jev_workers=8):
    """Graded copies of `rows`, same order. `questions` maps (dataset, id) to a row with question, answer, aliases."""
    rows = list(rows)
    if len({r["attempt_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate attempt_id in the rows to grade")
    with ThreadPoolExecutor(max_workers=max(1, min(jev_workers, len(rows) or 1))) as pool:
        jev_grades = list(pool.map(lambda r: _jev_one(jev, r, questions), rows))
    try:
        verdicts = grade_codex(rows, questions, codex, batch_size=codex_batch_size, shuffle_seed=shuffle_seed,
                               batch_prefix=batch_prefix)
        paused = False
    except CodexPaused as exc:
        verdicts, paused = exc.args[0], True
    graded = []
    for row, jg in zip(rows, jev_grades):
        q = questions[(row["dataset"], row["question_id"])]
        answer = row.get("answer") if row.get("status") == "answered" else ""
        graded.append({**row, "jev": jg, "codex": verdicts.get(row["attempt_id"]),
                       "exact_match": exact_match(answer or "", q["answer"], q.get("aliases") or [])})
    return graded, {"rows": len(graded), "codex_graded": sum(1 for g in graded if g["codex"]),
                    "jev_graded": sum(1 for g in graded if g["jev"]), "codex_paused": paused}


def regrade_codex(graded, questions, codex, *, batch_size, shuffle_seed, batch_prefix):
    """Fill "codex" where it is null (a failed batch or a pause). Returns (graded, filled count)."""
    missing = [g for g in graded if not g.get("codex")]
    try:
        verdicts = grade_codex(missing, questions, codex, batch_size=batch_size, shuffle_seed=shuffle_seed,
                               batch_prefix=batch_prefix)
    except CodexPaused as exc:
        verdicts = exc.args[0]
    out = [{**g, "codex": verdicts.get(g["attempt_id"], g.get("codex"))} if not g.get("codex") else g for g in graded]
    return out, len(verdicts)
