"""Exam-side amendment: gate, model labels, grading (Jev + Codex for every row + exact match), exam ledger tiers,
pod_exam plan checks. No GPU, no network."""
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rlo.jsonlog import MemoryLog  # noqa: E402
from rlo.judges.exact_match import exact_match, normalize  # noqa: E402
from rlo.judges.jev import JevError  # noqa: E402
from rlo.ledger import CostLedger  # noqa: E402
from rlo.rl import exam as E  # noqa: E402
from rlo.rl import exam_grading as G  # noqa: E402
from rlo.search.blocklist import Blocklist  # noqa: E402
from rlo.search.wrapper import SearchTool  # noqa: E402

LIMITS = {"physical_requests_per_attempt": 3, "max_assistant_turns": 4, "generated_tokens_per_turn": 1024,
          "generated_tokens_per_attempt": 4096, "context_tokens": 16384}
MANIFEST = json.loads((ROOT / "config" / "questions.manifest.json").read_text())
CFG = json.loads((ROOT / "config" / "rlo.draft.json").read_text())


@dataclass
class Gen:
    text: str
    token_ids: list


class AnswerModel:
    def __init__(self, replies=('{"answer":"Paris"}',)):
        self.replies = list(replies)

    def start(self, messages):
        return [1, 2, 3]

    def generate(self, prefix, max_new_tokens, seed):
        return Gen(self.replies[0] if len(self.replies) == 1 else self.replies.pop(0), [5, 6])

    def encode_environment(self, text, previous_ids):
        return [9] * 4


def code_root(tmp_path, with_hash):
    """A copy of the code root's manifest, with or without analysis/analysis.sha256.json."""
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "config" / "questions.manifest.json", tmp_path / "config" / "questions.manifest.json")
    if with_hash:
        (tmp_path / "analysis").mkdir(exist_ok=True)
        (tmp_path / "analysis" / "analysis.sha256.json").write_text(
            json.dumps({"sha256": "a" * 64, "exam_questions": 252}))
    return tmp_path


def exam_question():
    q = MANIFEST["exam"][0]
    return {"id": q["id"], "dataset": q["dataset"], "question": "placeholder text, not the exam question"}


def train_question():
    q = MANIFEST["train"][0]
    return {"id": q["id"], "dataset": q["dataset"], "question": "placeholder text"}


def cell(tmp_path, questions, root):
    return E.run_exam_cell(model_label="untrained", condition="no_search", questions=questions,
                           model_adapter=AnswerModel(), tool_factory=None, log=MemoryLog(), limits=LIMITS,
                           out_path=tmp_path / "out" / "cell.jsonl", seed=20261127, root=root)


# ---------------------------------------------------------------- gate

def test_exam_refuses_exam_questions_without_analysis_hash(tmp_path):
    root = code_root(tmp_path / "code", with_hash=False)
    with pytest.raises(E.ExamGateClosed):
        cell(tmp_path, [train_question(), exam_question()], root)
    assert not (tmp_path / "out" / "cell.jsonl").exists()      # refused before any answer was written


def test_exam_gate_rejects_an_invalid_hash_file(tmp_path):
    root = code_root(tmp_path / "code", with_hash=True)
    (root / "analysis" / "analysis.sha256.json").write_text(json.dumps({"sha256": "a" * 64, "exam_questions": 300}))
    with pytest.raises(E.ExamGateClosed):
        cell(tmp_path, [exam_question()], root)


def test_exam_gate_opens_with_the_hash_file_and_never_blocks_training_questions(tmp_path):
    assert cell(tmp_path, [train_question()], code_root(tmp_path / "a", with_hash=False))["written"] == 1
    assert cell(tmp_path / "b", [exam_question()], code_root(tmp_path / "c", with_hash=True))["written"] == 1


def test_real_repo_has_no_analysis_hash_yet_so_the_exam_is_closed():
    # analysis/ belongs to the analysis session; until it writes the hash file, exam questions are refused here too
    if (ROOT / "analysis" / "analysis.sha256.json").exists():
        pytest.skip("analysis hash present")
    assert not E.analysis_hash_ok(ROOT)
    with pytest.raises(E.ExamGateClosed):
        E.check_exam_gate([exam_question()], ROOT)


def test_batched_mode_refuses_a_per_turn_guard(tmp_path):
    with pytest.raises(ValueError):
        E.run_exam_cell(model_label="untrained", condition="no_search", questions=[train_question()],
                        model_adapter=AnswerModel(), tool_factory=None, log=MemoryLog(), limits=LIMITS,
                        out_path=tmp_path / "x.jsonl", seed=1, mode="batched", generate_batch=lambda *a: [],
                        guard=lambda: None, root=code_root(tmp_path / "code", with_hash=False))


def test_route_for_codex_is_gone():
    assert not hasattr(E, "route_for_codex")


# ---------------------------------------------------------------- labels

def test_model_labels():
    arms, seeds = CFG["arms"], CFG["seeds"]["values"]
    assert E.model_label() == "untrained" and E.model_label("keenable", 20261121) == "keenable-s20261121"
    assert E.parse_model_label("untrained", arms=arms, seeds=seeds) == (None, None)
    assert E.parse_model_label("offline_pool-s20261123", arms=arms, seeds=seeds) == ("offline_pool", 20261123)
    for bad in ("base", "keenable-s1", "valyu-s20261121", "keenable_s20261121", "", None):
        with pytest.raises(ValueError):
            E.parse_model_label(bad, arms=arms, seeds=seeds)


# ---------------------------------------------------------------- exact match

def test_exact_match():
    assert normalize("The  Eiffel-Tower!") == "eiffeltower"
    assert exact_match("eiffel tower", "The Eiffel Tower", []) is True
    assert exact_match("Paris, France", "Paris", ["Paris France"]) is True
    assert exact_match("Lyon", "Paris", []) is False
    assert exact_match("", "the", []) is None           # nothing left to compare against
    assert exact_match("", "Paris", []) is False


# ---------------------------------------------------------------- grading

@dataclass
class FakeGrade:
    choice: str
    p_chosen: float
    probabilities: dict
    confidence: float
    model: str = "jev-1.13.0"
    attempts: int = 1


class FakeJev:
    def __init__(self, fail_on=()):
        self.fail_on, self.cases = set(fail_on), []

    def grade(self, case, *, case_id, arm, **kw):
        self.cases.append((case_id, case))
        if case_id in self.fail_on:
            raise JevError("http_500")
        low = case["candidate_answer"] == "Lyon"
        return FakeGrade("needs_review" if low else "correct", 0.55 if low else 0.99, {"correct": 0.99}, 0.9)


@dataclass
class FakeBatch:
    ok: bool
    error: str | None
    verdicts: dict


class FakeCodex:
    def __init__(self, fail_batches=(), limit_at=None):
        self.calls, self.fail_batches, self.limit_at = [], set(fail_batches), limit_at

    def grade_batch(self, cases, *, batch_id, ledger_arm="base"):
        k = len(self.calls)
        self.calls.append([dict(c) for _, c in cases])
        assert ledger_arm == "none"
        if self.limit_at is not None and k >= self.limit_at:
            return FakeBatch(False, "usage_limit", {})
        if k in self.fail_batches:
            return FakeBatch(False, "invalid_final_message", {})
        return FakeBatch(True, None, {cid: {"verdict": "incorrect" if c["candidate_answer"] == "" else "correct",
                                            "reason": "r"} for cid, c in cases})


def rows_and_questions(n=23):
    questions, rows = {}, []
    for i in range(n):
        qid = f"q{i}"
        questions[("hotpotqa", qid)] = {"question": f"Q{i}?", "answer": "Paris", "aliases": ["Paris, France"]}
        status = "answered" if i % 5 else "turn_limit_no_answer"
        rows.append({"question_id": qid, "dataset": "hotpotqa", "attempt_id": f"exam:untrained:exa:{qid}",
                     "arm": "exa", "seed": 7, "answer": ("Lyon" if i % 3 == 0 else "Paris") if status == "answered" else "",
                     "status": status, "model_label": "untrained", "condition": "exa", "mode": "sequential"})
    return rows, questions


def test_every_row_gets_exactly_one_codex_verdict_whatever_its_jev_grade():
    rows, questions = rows_and_questions()
    codex = FakeCodex()
    graded, summary = G.grade_rows(rows, questions, jev=FakeJev(fail_on={rows[4]["attempt_id"]}), codex=codex,
                                   codex_batch_size=10, shuffle_seed=20261127, batch_prefix="t")
    sent = [c for batch in codex.calls for c in batch]
    assert len(sent) == len(rows) == 23 and [len(b) for b in codex.calls] == [10, 10, 3]
    assert all(g["codex"]["verdict"] in ("correct", "incorrect") for g in graded)
    assert summary["codex_graded"] == 23 and summary["jev_graded"] == 22
    assert graded[4]["jev"] is None                              # Jev failure: null, still Codex-graded
    assert any(g["jev"]["choice"] == "needs_review" for g in graded if g["jev"])
    # cases carry only the four rubric fields: no model, arm, condition or seed
    assert all(set(c) == {"question", "reference_answer", "reference_aliases", "candidate_answer"} for c in sent)
    # a row without a final answer is graded with an empty candidate answer
    assert graded[0]["status"] != "answered" and graded[0]["codex"]["verdict"] == "incorrect"
    assert graded[0]["exact_match"] is False and graded[1]["exact_match"] is True
    assert [g["attempt_id"] for g in graded] == [r["attempt_id"] for r in rows]


def test_failed_codex_batch_leaves_nulls_that_regrade_fills():
    rows, questions = rows_and_questions(12)
    graded, summary = G.grade_rows(rows, questions, jev=FakeJev(), codex=FakeCodex(fail_batches={0}),
                                   codex_batch_size=10, shuffle_seed=1, batch_prefix="t")
    assert summary["codex_graded"] == 2
    graded, filled = G.regrade_codex(graded, questions, FakeCodex(), batch_size=10, shuffle_seed=2, batch_prefix="r")
    assert filled == 10 and all(g["codex"] for g in graded)


def test_codex_usage_limit_pauses_and_keeps_what_was_graded():
    rows, questions = rows_and_questions(25)
    graded, summary = G.grade_rows(rows, questions, jev=FakeJev(), codex=FakeCodex(limit_at=1), codex_batch_size=10,
                                   shuffle_seed=1, batch_prefix="t")
    assert summary["codex_paused"] is True and summary["codex_graded"] == 10


def test_graded_rows_convert_with_the_analysis_converter_format():
    """The graded row carries every field convert.py (private/drafts/analysis_next) requires."""
    rows, questions = rows_and_questions(3)
    for r in rows:
        r.update({"generated_tokens": 4, "searches": 1, "search_failures": 0, "blocked_results": 0,
                  "chars_delivered": 10})
    graded, _ = G.grade_rows(rows, questions, jev=FakeJev(), codex=FakeCodex(), codex_batch_size=10, shuffle_seed=1,
                             batch_prefix="t")
    need = ("question_id", "dataset", "attempt_id", "arm", "seed", "answer", "status", "generated_tokens", "searches",
            "search_failures", "blocked_results", "chars_delivered", "model_label", "condition", "mode", "jev",
            "codex", "exact_match")
    assert all(all(k in g for k in need) for g in graded)
    assert all({"choice", "p_chosen"} <= set(g["jev"]) and set(g["codex"]) == {"verdict", "reason"} for g in graded)


# ---------------------------------------------------------------- exam ledger: stage and tiers

def test_exam_search_ledger_rows_have_stage_exam_and_integer_tiers(tmp_path):
    blocklist = Blocklist.from_file(ROOT / "config" / "blocklist.draft.json")

    class Backend:
        name = "exa"

        def fetch(self, query, *, n_results, chars_per_result):
            return ([{"title": "t", "url": "https://huggingface.co/datasets/x", "text": "a"},
                     {"title": "t", "url": "https://ok.example.org/x", "text": "b"}], {"latency_s": 0.1, "usage": {}})
    ledger = CostLedger(tmp_path / "ledger.jsonl")
    tool = SearchTool(Backend(), blocklist=blocklist, log=MemoryLog(), ledger=ledger, arm="exa", stage="exam",
                      run_id="keenable-s20261121", seed=20261127)
    tool.search("x", attempt_id="exam:keenable-s20261121:exa:q")
    rows = [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert rows and all(r["stage"] == "exam" for r in rows)
    assert all(isinstance(r["blocked_a"], int) and isinstance(r["blocked_b"], int) for r in rows)
    assert rows[0]["blocked_a"] == 1 and rows[0]["blocked_b"] == 0 and rows[0]["run_id"] == "keenable-s20261121"


# ---------------------------------------------------------------- pod_exam plan checks

def plan(**kw):
    p = {"stage": "smoke", "ledger_stage": "preflight", "question_set": "train",
         "question_keys": [[q["dataset"], q["id"]] for q in MANIFEST["train"][:5]],
         "cells": [{"model_label": "untrained", "condition": "no_search", "adapter_sha256": None},
                   {"model_label": "keenable-s20261121", "condition": "keenable", "adapter_sha256": "b" * 64}],
         "out_root": "/root/exam_out/smoke", "control_dir": "/root/exam_ctl", "deadline_epoch": 1.0}
    p.update(kw)
    return p


def test_pod_exam_plan_checks():
    import pod_exam as PE
    assert PE.check_plan(plan(), CFG, MANIFEST, analysis_ok=False) == []
    exam_keys = [[q["dataset"], q["id"]] for q in MANIFEST["exam"][:2]]
    assert PE.check_plan(plan(question_keys=exam_keys), CFG, MANIFEST, False)            # train plan, exam ids
    p = plan(question_set="exam", ledger_stage="exam", question_keys=exam_keys,
             out_root=CFG["exam"]["outputs"]["volume_root"] + "/checkpoint")
    assert any("analysis.sha256.json" in x for x in PE.check_plan(p, CFG, MANIFEST, analysis_ok=False))
    assert PE.check_plan(p, CFG, MANIFEST, analysis_ok=True) == []
    assert PE.check_plan(plan(ledger_stage="exam"), CFG, MANIFEST, False)                 # train rows never "exam"
    bad = plan(cells=[{"model_label": "base", "condition": "no_search", "adapter_sha256": None}])
    assert PE.check_plan(bad, CFG, MANIFEST, False)
    bad = plan(cells=[{"model_label": "keenable-s20261121", "condition": "offline_pool", "adapter_sha256": "b" * 64}])
    assert PE.check_plan(bad, CFG, MANIFEST, False)
    bad = plan(cells=[{"model_label": "keenable-s20261121", "condition": "keenable", "adapter_sha256": None}])
    assert PE.check_plan(bad, CFG, MANIFEST, False)


# ---------------------------------------------------------------- order, resume, append-only

class LabelModel(AnswerModel):
    def __init__(self, label, calls):
        super().__init__()
        self.label, self.calls = label, calls

    def generate(self, prefix, max_new_tokens, seed):
        self.calls.append(self.label)
        return Gen('{"answer":"x"}', [5])


def interleaved(tmp_path, labels, questions, calls, fail_after=None):
    def models_for(label):
        def get():
            if fail_after is not None and len(calls) >= fail_after:
                raise RuntimeError("pod stopped")
            return LabelModel(label, calls)
        return get
    return E.run_exam_interleaved(condition="exa", questions=questions, models={lb: models_for(lb) for lb in labels},
                                  tool_factory_for=lambda label: (lambda a, r: None), log=MemoryLog(), limits=LIMITS,
                                  out_dir=tmp_path / "out", seed=20261127,
                                  root=code_root(tmp_path / "code", with_hash=False))


def test_model_order_is_seeded_per_question_and_varies():
    labels = ["untrained", "keenable-s20261121", "keenable-s20261122", "keenable-s20261123"]
    a = E.model_order(20261127, "keenable", "q1", labels)
    assert a == E.model_order(20261127, "keenable", "q1", list(reversed(labels))) and sorted(a) == sorted(labels)
    orders = {tuple(E.model_order(20261127, "keenable", f"q{i}", labels)) for i in range(40)}
    assert len(orders) > 5


def test_interleaved_runs_question_by_question_in_the_seeded_order(tmp_path):
    labels = ["untrained", "keenable-s20261121", "keenable-s20261122"]
    qs = [dict(train_question(), id=f"t{i}") for i in range(4)]
    calls = []
    res = interleaved(tmp_path, labels, qs, calls)
    assert res["written"] == 12
    want = [lb for q in qs for lb in E.model_order(20261127, "exa", q["id"], labels)]
    assert calls == want


def test_restart_skips_written_answers_and_never_regenerates(tmp_path):
    labels = ["untrained", "keenable-s20261121"]
    qs = [dict(train_question(), id=f"t{i}") for i in range(5)]
    with pytest.raises(RuntimeError):
        interleaved(tmp_path, labels, qs, [], fail_after=3)
    files = {lb: tmp_path / "out" / lb / "exa.jsonl" for lb in labels}
    before = {lb: f.read_bytes() if f.exists() else b"" for lb, f in files.items()}
    assert sum(len(b.splitlines()) for b in before.values()) == 3
    calls = []
    res = interleaved(tmp_path, labels, qs, calls)
    assert res["written"] == 7 and res["skipped_already_written"] == 3 and len(calls) == 7
    for lb, f in files.items():
        assert f.read_bytes().startswith(before[lb])            # append-only: earlier bytes untouched
        ids = [json.loads(l)["question_id"] for l in f.read_text().splitlines()]
        assert sorted(ids) == sorted(q["id"] for q in qs) and len(ids) == len(set(ids))
    again = interleaved(tmp_path, labels, qs, [])
    assert again["written"] == 0 and again["skipped_already_written"] == 10


def test_a_line_cut_short_is_not_an_answer_and_the_next_row_starts_a_new_line(tmp_path):
    f = tmp_path / "c.jsonl"
    E.append_row(f, {"question_id": "a"})
    with f.open("ab") as h:
        h.write(b'{"question_id": "b", "ans')             # crash mid-write
    assert E.done_ids(f) == {"a"}
    E.append_row(f, {"question_id": "b"})
    assert E.done_ids(f) == {"a", "b"} and f.read_bytes().startswith(b'{"question_id": "a"}\n')


def test_stage_folder_fresh_resume_and_refusal(tmp_path):
    import pod_exam as PE
    p = plan(out_root=str(tmp_path / "s"))
    assert PE.open_stage_folder(tmp_path / "s", p) == "fresh"
    assert PE.open_stage_folder(tmp_path / "s", p) == "resume"
    with pytest.raises(SystemExit):
        PE.open_stage_folder(tmp_path / "s", plan(cells=p["cells"][:1]))
    (tmp_path / "other").mkdir()
    with pytest.raises(SystemExit):                           # an existing path that is not this stage's folder
        PE.open_stage_folder(tmp_path / "other", p)


def test_plan_output_folders():
    import pod_exam as PE
    vol = CFG["exam"]["outputs"]["volume_root"]
    exam_keys = [[q["dataset"], q["id"]] for q in MANIFEST["exam"][:2]]
    ok = plan(question_set="exam", ledger_stage="exam", question_keys=exam_keys, out_root=vol + "/checkpoint")
    assert PE.check_plan(ok, CFG, MANIFEST, True) == []
    assert PE.check_plan(dict(ok, out_root="/root/x"), CFG, MANIFEST, True)          # exam rows must reach the volume
    assert PE.check_plan(dict(ok, out_root="/workspace/rlo-252/runs/pilot/x"), CFG, MANIFEST, True)
    assert PE.check_plan(dict(ok, out_root=vol + "/../runs"), CFG, MANIFEST, True)
    assert PE.check_plan(dict(ok, control_dir="/workspace/rlo-252/ctl"), CFG, MANIFEST, True)


def test_models_share_the_per_answer_seed_on_a_question(tmp_path):
    labels = ["untrained", "keenable-s20261121", "keenable-s20261122"]
    qs = [dict(train_question(), id=f"t{i}") for i in range(3)]
    interleaved(tmp_path, labels, qs, [])
    seeds = {lb: {json.loads(l)["question_id"]: json.loads(l)["seed"]
                  for l in (tmp_path / "out" / lb / "exa.jsonl").read_text().splitlines()} for lb in labels}
    for q in qs:
        assert len({seeds[lb][q["id"]] for lb in labels}) == 1
        assert seeds["untrained"][q["id"]] == E.exam_attempt_seed(20261127, "exam", q["dataset"], q["id"])
