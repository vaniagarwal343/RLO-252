"""Exam runner: 22 models x 6 conditions x 300 questions, one attempt per cell entry.

A cell is (model_label, condition). Rows are appended to the cell's JSONL file on the run volume as soon as they
exist, so an interrupted cell resumes by skipping question ids already written. Generation is sequential
(September's RolloutRunner) or batched (rlo.rl.batched, decision 14 -- only after the comparison is accepted).
Grading and Codex routing are separate steps over the written rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rlo.rl.rollout import RolloutRunner

CONDITIONS = ("exa", "serper", "perplexity", "keenable", "parallel", "no_search")
KEEP = ("question_id", "dataset", "attempt_id", "arm", "seed", "answer", "status", "generated_tokens",
        "environment_tokens", "searches", "search_failures", "blocked_results", "chars_delivered",
        "question_reproduced_results", "generation_seconds", "tool_seconds", "seconds")


def exam_attempt_seed(seed, model_label, condition, question_id):
    material = f"exam:{seed}:{model_label}:{condition}:{question_id}"
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:4], "big")


def exam_attempt_id(model_label, condition, question_id):
    return f"exam:{model_label}:{condition}:{question_id}"


def done_ids(path):
    path = Path(path)
    if not path.exists():
        return set()
    out = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.add(json.loads(line)["question_id"])
    return out


def run_exam_cell(*, model_label, condition, questions, model_adapter, tool_factory, log, limits, out_path, seed,
                  mode="sequential", batch_size=16, generate_batch=None, guard=None):
    if condition not in CONDITIONS:
        raise ValueError("unknown exam condition")
    if mode not in ("sequential", "batched"):
        raise ValueError("mode must be sequential or batched")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out_path)
    todo = [row for row in questions if row["id"] not in finished]
    written = 0

    def emit(result):
        nonlocal written
        row = {k: result[k] for k in KEEP if k in result}
        row.update({"model_label": model_label, "condition": condition, "mode": mode})
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1

    if mode == "sequential":
        runner = RolloutRunner(arm=condition, tool_factory=tool_factory, log=log, limits=limits, guard=guard)
        for row in todo:
            emit(runner(row, model_adapter, exam_attempt_id(model_label, condition, row["id"]),
                        exam_attempt_seed(seed, model_label, condition, row["id"])))
    else:
        from rlo.rl.batched import BatchedRolloutRunner
        if generate_batch is None:
            raise ValueError("batched mode needs generate_batch")
        runner = BatchedRolloutRunner(arm=condition, tool_factory=tool_factory, log=log, limits=limits,
                                      generate_batch=generate_batch, model_adapter=model_adapter)
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            for result in runner.run(chunk, [exam_attempt_id(model_label, condition, r["id"]) for r in chunk],
                                     [exam_attempt_seed(seed, model_label, condition, r["id"]) for r in chunk]):
                emit(result)
    return {"model_label": model_label, "condition": condition, "already_done": len(finished), "written": written,
            "total": len(done_ids(out_path))}


def route_for_codex(graded_rows, *, p_threshold=0.90, sample_fraction=0.10, seed):
    """Jev low-confidence rows (needs_review or P(chosen) < threshold) plus a seeded random sample of ALL rows.

    Returns rows with flags low_confidence / random_sample; the union goes to Codex. The random sample is drawn
    from all rows (not only confident ones) so Jev-Codex agreement can be estimated without selection bias.
    """
    out = []
    for row in graded_rows:
        jev = row["jev"]
        low = jev["choice"] == "needs_review" or jev["p_chosen"] < p_threshold
        h = int(hashlib.sha256(f"codex-sample:{seed}:{row['attempt_id']}".encode()).hexdigest()[:8], 16)
        sampled = (h / 0xFFFFFFFF) < sample_fraction
        if low or sampled:
            out.append({**row, "low_confidence": low, "random_sample": sampled})
    return out
