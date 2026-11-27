"""Exam runner: up to 22 models x 6 conditions x 252 questions, one attempt per cell entry.

A cell is (model_label, condition). Rows are appended to the cell's JSONL file as soon as they exist, so an
interrupted cell resumes by skipping question ids already written. Generation is sequential (September's
RolloutRunner) or batched (rlo.rl.batched; config exam.generation: no_search only).
Grading (Jev, Codex, normalized exact match) is a separate step over the written rows: rlo/rl/exam_grading.py.

Exam gate: a cell refuses to start if any of its questions is an exam question (config/questions.manifest.json
"exam") while analysis/analysis.sha256.json (the analysis plan's hash) does not exist or does not cover 252 exam
questions.
Model label: "untrained" or "<arm>-s<seed>" (the training run's name); exam rows carry the training arm and seed
only there, since a row's own "arm" is the exam condition and its "seed" the per-attempt seed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from rlo.rl.rollout import RolloutRunner

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_HASH = Path("analysis") / "analysis.sha256.json"
EXAM_QUESTIONS = 252
UNTRAINED = "untrained"
_LABEL = re.compile(r"^(?P<arm>[a-z_]+)-s(?P<seed>\d+)$")


class ExamGateClosed(RuntimeError):
    """Exam questions were given to a cell before the analysis plan was hashed."""


def model_label(arm=None, seed=None):
    """'untrained' for the base model, else the training run's name '<arm>-s<seed>'."""
    if arm is None and seed is None:
        return UNTRAINED
    return f"{arm}-s{int(seed)}"


def parse_model_label(label, *, arms, seeds):
    """(arm, seed) for a trained model, (None, None) for 'untrained'; anything else raises ValueError."""
    if label == UNTRAINED:
        return None, None
    m = _LABEL.match(label if isinstance(label, str) else "")
    if not m or m["arm"] not in set(arms) or int(m["seed"]) not in set(seeds):
        raise ValueError(f"model_label {label!r}: expected 'untrained' or '<arm>-s<seed>' with a config arm and seed")
    return m["arm"], int(m["seed"])


def exam_question_keys(root=ROOT):
    manifest = json.loads((Path(root) / "config" / "questions.manifest.json").read_text())
    return {(q["dataset"], q["id"]) for q in manifest["exam"]}


def analysis_hash_ok(root=ROOT):
    path = Path(root) / ANALYSIS_HASH
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(payload, dict) and isinstance(payload.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", payload["sha256"]) is not None
            and payload.get("exam_questions") == EXAM_QUESTIONS)


def check_exam_gate(questions, root=ROOT):
    """Raise ExamGateClosed if any question is an exam question and the analysis hash file is missing or invalid.
    Returns the number of exam questions among `questions`."""
    exam = exam_question_keys(root)
    n = sum(1 for row in questions if (row["dataset"], row["id"]) in exam)
    if n and not analysis_hash_ok(root):
        raise ExamGateClosed(f"{n} exam question(s) refused: {ANALYSIS_HASH} does not exist or is invalid "
                             "(the analysis plan is hashed before any exam answer)")
    return n


CONDITIONS = ("exa", "serper", "perplexity", "keenable", "parallel", "no_search")
KEEP = ("question_id", "dataset", "attempt_id", "arm", "seed", "answer", "status", "generated_tokens",
        "environment_tokens", "searches", "search_failures", "blocked_results", "chars_delivered",
        "question_reproduced_results", "generation_seconds", "tool_seconds", "seconds")


SPLITS = ("exam", "training")


def exam_attempt_seed(seed, split, dataset, question_id):
    """September's evaluation seed rule (improving-rl src/rl_search/experiment_003.py _seed): the first four SHA-256
    bytes, big endian, of the compact JSON [seed, split, dataset, id, 0]. It deliberately excludes the model, the
    condition, the scheduling position and time, so every model answering a question shares the seed under every
    condition. Generation adds the assistant turn index (rlo/rl/rollout.py: seed + turn)."""
    if split not in SPLITS:
        raise ValueError("split must be exam or training")
    value = json.dumps([int(seed), split, dataset, question_id, 0], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "big")


def exam_attempt_id(model_label, condition, question_id):
    return f"exam:{model_label}:{condition}:{question_id}"


def done_ids(path):
    """Question ids already written to a cell file. A last line cut short by a crash is not an answer: it is
    ignored here and its question is answered again (it was never written)."""
    path = Path(path)
    if not path.exists():
        return set()
    out = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    out.add(json.loads(line)["question_id"])
                except (ValueError, KeyError):
                    continue
    return out


def append_row(path, row):
    """Append one JSON line with a single O_APPEND write and fsync; never rewrites the file. If the file does not end
    with a newline (a line cut short by a crash), a newline is written first so the new row stands on its own line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        if os.fstat(fd).st_size:
            with open(path, "rb") as h:
                h.seek(-1, os.SEEK_END)
                if h.read(1) != b"\n":
                    data = b"\n" + data
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def model_order(seed, condition, question_id, labels):
    """The model order for one question under one condition: a shuffle seeded from (exam seed, condition, question),
    independent of which answers already exist, so a restart keeps the same order."""
    import random
    material = f"exam-order:{seed}:{condition}:{question_id}".encode()
    order = sorted(labels)
    random.Random(int.from_bytes(hashlib.sha256(material).digest()[:8], "big")).shuffle(order)
    return order


def _keep(result, model_label, condition, mode):
    row = {k: result[k] for k in KEEP if k in result}
    row.update({"model_label": model_label, "condition": condition, "mode": mode})
    return row


def run_exam_cell(*, model_label, condition, questions, model_adapter, tool_factory, log, limits, out_path, seed,
                  mode="sequential", batch_size=16, generate_batch=None, guard=None, root=ROOT, split="exam"):
    """`guard` is a callable run before every model turn (sequential mode only; e.g. a deadline check). Vendor
    guards (payment errors, Keenable allowance) wrap the search tools inside tool_factory."""
    if condition not in CONDITIONS:
        raise ValueError("unknown exam condition")
    if mode not in ("sequential", "batched"):
        raise ValueError("mode must be sequential or batched")
    if mode == "batched" and guard is not None:
        raise ValueError("batched mode does not run the per-turn guard; use sequential mode")
    check_exam_gate(questions, root)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(out_path)
    todo = [row for row in questions if row["id"] not in finished]
    written = 0

    def emit(result):
        nonlocal written
        append_row(out_path, _keep(result, model_label, condition, mode))
        written += 1

    if mode == "sequential":
        runner = RolloutRunner(arm=condition, tool_factory=tool_factory, log=log, limits=limits, guard=guard)
        for row in todo:
            emit(runner(row, model_adapter, exam_attempt_id(model_label, condition, row["id"]),
                        exam_attempt_seed(seed, split, row["dataset"], row["id"])))
    else:
        from rlo.rl.batched import BatchedRolloutRunner
        if generate_batch is None:
            raise ValueError("batched mode needs generate_batch")
        runner = BatchedRolloutRunner(arm=condition, tool_factory=tool_factory, log=log, limits=limits,
                                      generate_batch=generate_batch, model_adapter=model_adapter)
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            for result in runner.run(chunk, [exam_attempt_id(model_label, condition, r["id"]) for r in chunk],
                                     [exam_attempt_seed(seed, split, r["dataset"], r["id"]) for r in chunk]):
                emit(result)
    return {"model_label": model_label, "condition": condition, "already_done": len(finished), "written": written,
            "total": len(done_ids(out_path))}


def run_exam_interleaved(*, condition, questions, models, tool_factory_for, log, limits, out_dir, seed, guard=None,
                         root=ROOT, split="exam"):
    """One live-search condition, question by question across all models; for each question the model order is
    model_order(seed, condition, question). `models` maps model_label -> a callable returning that model's adapter
    (it switches the active LoRA adapter). `tool_factory_for(label)` gives the label's guarded tool factory.
    Rows go to <out_dir>/<label>/<condition>.jsonl; every answer already written is skipped, never regenerated."""
    if condition not in CONDITIONS or condition == "no_search":
        raise ValueError("interleaved order is for the live-search conditions")
    check_exam_gate(questions, root)
    out_dir = Path(out_dir)
    paths = {label: out_dir / label / f"{condition}.jsonl" for label in models}
    finished = {label: done_ids(path) for label, path in paths.items()}
    runners = {label: RolloutRunner(arm=condition, tool_factory=tool_factory_for(label), log=log, limits=limits,
                                    guard=guard) for label in models}
    written = skipped = 0
    for row in questions:
        for label in model_order(seed, condition, row["id"], models):
            if row["id"] in finished[label]:
                skipped += 1
                continue
            result = runners[label](row, models[label](), exam_attempt_id(label, condition, row["id"]),
                                    exam_attempt_seed(seed, split, row["dataset"], row["id"]))
            append_row(paths[label], _keep(result, label, condition, "sequential"))
            finished[label].add(row["id"])
            written += 1
    return {"condition": condition, "models": len(models), "written": written, "skipped_already_written": skipped}

