"""Tests for the pre-exam checkpoint, the conversion from rlo/rl/exam.py rows, and the analysis hash.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider private/drafts/analysis_next/tests

The conversion tests run the real rlo.rl.exam.run_exam_cell (with a fake model and a fake search tool; no network,
no GPU) so the rows converted are rows exam.py actually writes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "config" / "rlo.draft.json").exists())
sys.path.insert(0, str(HERE.parent))
sys.path.insert(1, str(ROOT))

import analysis_hash as H  # noqa: E402
import analyze as A  # noqa: E402
import convert as C  # noqa: E402
import simulate as S  # noqa: E402
from test_analyze import det_rows  # noqa: E402

CONFIG = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
N = 126


@pytest.fixture(scope="module")
def design():
    return A.Design(CONFIG)


def checkpoint_rows(design, count):
    rows, qs = det_rows(design, count)
    keep = [r for r in rows if r["arm"] in (A.CHECKPOINT_ARM, A.UNTRAINED) and r["condition"] in A.CHECKPOINT_CONDITIONS]
    return keep, rows, qs


def cp_count(design):
    def count(arm, s, t, d):
        if arm == A.UNTRAINED:
            return 50 if t == "keenable" else 20
        if arm == "keenable":
            return (60 + 3 * design.seeds.index(s)) if t == "keenable" else 22
        return 55
    return count


# ------------------------------------------------------------------------------------------------ checkpoint
def test_checkpoint_known_values(design):
    rows, _, qs = checkpoint_rows(design, cp_count(design))
    cp = A.checkpoint(rows, qs, design, n_boot=200)
    V = cp["values"]
    for i, s in enumerate(design.seeds):
        assert V[f"pooled|keenable|acc|{s}"]["point"] == pytest.approx((60 + 3 * i) / N)
        assert V[f"pooled|keenable|gain|{s}"]["point"] == pytest.approx((10 + 3 * i) / N)
        assert V[f"hotpotqa|no_search|gain|{s}"]["point"] == pytest.approx(2 / N)
        assert V[f"pooled|keenable|acc|{s}"]["lo"] is not None
    assert V["pooled|keenable|acc|mean"]["point"] == pytest.approx(63 / N)
    assert V["pooled|keenable|gain|mean"]["point"] == pytest.approx(13 / N)
    assert V["pooled|keenable|acc|untrained"]["point"] == pytest.approx(50 / N)
    sp = cp["seed_spread"]["keenable"]
    assert sp["raw_sd"] == pytest.approx(3 / N)
    assert 0 <= sp["tau_hat"] <= sp["raw_sd"] and sp["tau_hat_lo"] is not None
    assert cp["seed_spread"]["no_search"]["raw_sd"] == pytest.approx(0)
    f = cp["spread_flag"]
    assert f["threshold"] == 0.02 and f["above"] == (sp["tau_hat"] > 0.02)
    assert "under 8 points" in f["statement"]
    assert "not a rule" in f["guide"] and "17%" in f["guide"] and "45%" in f["guide"]
    assert not any(k.startswith("pair|") for k in V)                     # nothing compares vendors


def test_checkpoint_refuses_other_arms_conditions_and_missing_seeds(design):
    rows, all_rows, qs = checkpoint_rows(design, cp_count(design))
    exa = next(r for r in all_rows if r["arm"] == "exa" and r["condition"] == "keenable")
    with pytest.raises(A.InputError, match="checkpoint takes only"):
        A.checkpoint(rows + [exa], qs, design, n_boot=10)
    serper_cond = next(r for r in all_rows if r["arm"] == "keenable" and r["condition"] == "serper")
    with pytest.raises(A.InputError, match="checkpoint takes only"):
        A.checkpoint(rows + [serper_cond], qs, design, n_boot=10)
    s3 = design.seeds[2]
    with pytest.raises(A.InputError, match="needs all"):
        A.checkpoint([r for r in rows if r["seed"] != s3], qs, design, n_boot=10)
    runs = S.simulate_runs(design, seed=3, incomplete={("keenable", s3)})
    with pytest.raises(A.InputError, match="30/30 cleanly"):
        A.checkpoint(rows, qs, design, runs=runs, n_boot=10)


def test_checkpoint_cli(design, tmp_path):
    rows, _, qs = checkpoint_rows(design, cp_count(design))
    qf, ef, rf = tmp_path / "q.jsonl", tmp_path / "rows.jsonl", tmp_path / "runs.json"
    qf.write_text("".join(json.dumps({"id": q, "dataset": d}) + "\n" for d, ids in qs.items() for q in ids))
    ef.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rf.write_text(json.dumps(S.simulate_runs(design, seed=4)))
    out = tmp_path / "cp"
    assert A.main(["checkpoint", "--config", str(ROOT / "config" / "rlo.draft.json"), "--questions", str(qf),
                   "--exam", str(ef), "--runs", str(rf), "--out", str(out), "--n-boot", "100"]) == 0
    cp = json.loads((out / "checkpoint.json").read_text())
    assert cp["conditions"] == ["keenable", "no_search"] and "inputs" in cp
    md = (out / "checkpoint.md").read_text()
    assert "Nothing here compares vendors" in md and "Seed-to-seed spread" in md


# ------------------------------------------------------------------------------------------------ conversion
class _Reply:
    def __init__(self, text):
        self.text, self.token_ids = text, [7, 7]


class _Adapter:
    """Searches once on a live condition, then answers."""

    def __init__(self, search):
        self.search = search

    def start(self, messages):
        return [1, 2, 3]

    def generate(self, prefix, max_new_tokens, seed):
        first = len(prefix) == 3
        return _Reply('{"search":"capital of France"}' if (self.search and first) else '{"answer":"Paris"}')

    def encode_environment(self, text, previous_ids):
        return [0, 0, 0]


class _Outcome:
    ok = True
    blocked = [{"rank": 1, "url": "https://x.example/a", "rule": "x.example", "tier": "A"}]
    chars_delivered = 120
    results = [{"title": "t", "text": "x"}]

    def observation(self):
        return {"results": []}


class _Tool:
    def search(self, query, attempt_id):
        return _Outcome()


class _Log:
    def write(self, event, **kw):
        pass


def real_exam_rows(tmp_path, design, models, conditions):
    from rlo.rl.exam import run_exam_cell
    qs = {d: [f"{d}-{i:03d}" for i in range(n)] for d, n in design.per_dataset.items()}
    questions = [{"id": q, "dataset": d, "question": f"fake question {q}"} for d, ids in qs.items() for q in ids]
    limits = CONFIG["training"]["limits"]
    rows = []
    for label in models:
        for c in conditions:
            path = tmp_path / f"{label}.{c}.jsonl"
            run_exam_cell(model_label=label, condition=c, questions=questions, model_adapter=_Adapter(c != "no_search"),
                          tool_factory=lambda attempt_id, row: _Tool(), log=_Log(), limits=limits, out_path=path,
                          seed=20261130)
            rows += [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return rows, qs


def grade(rows):
    out = []
    for i, r in enumerate(rows):
        v = ("correct", "incorrect", "needs_review")[i % 3]
        out.append({**r, "jev": {"choice": v, "p_chosen": 0.9, "probabilities": {v: 0.9}},
                    "codex": {"verdict": v, "reason": "fake"}, "exact_match": v == "correct"})
    return out


def test_convert_real_exam_rows_and_checkpoint(design, tmp_path):
    import rlo.rl.exam as E
    labels = ["untrained"] + [f"keenable-s{s}" for s in design.seeds]
    raw, qs = real_exam_rows(tmp_path, design, labels, ["keenable", "no_search"])
    assert len(raw) == 4 * 2 * 252
    r0 = raw[0]
    assert r0["arm"] == r0["condition"] and r0["seed"] != 20261121          # exam.py facts the converter relies on
    assert C.exam_attempt_id("keenable-s20261121", "keenable", "q1") == E.exam_attempt_id("keenable-s20261121", "keenable", "q1")
    rows = C.convert(grade(raw), CONFIG)
    assert all(tuple(r) == C.OUT_FIELDS for r in rows)
    k = next(r for r in rows if r["arm"] == "keenable" and r["condition"] == "keenable")
    assert k["seed"] in design.seeds and k["searches"] == 1 and k["blocked_results"] == 1 and k["attempt_seed"] != k["seed"]
    u = next(r for r in rows if r["arm"] == A.UNTRAINED and r["condition"] == "no_search")
    assert u["seed"] is None and u["searches"] == 0
    assert {r["mode"] for r in rows} == {"sequential"}
    g = A.Grid(rows, qs, design, conditions=A.CHECKPOINT_CONDITIONS)
    assert sum(g.missing.values()) == 0
    cp = A.checkpoint(rows, qs, design, n_boot=20)
    assert cp["values"]["pooled|keenable|acc|untrained"]["point"] == pytest.approx(
        sum(r["codex"] == "correct" for r in rows if r["arm"] == A.UNTRAINED and r["condition"] == "keenable") / 252)


def test_convert_refusals(design, tmp_path):
    raw, _ = real_exam_rows(tmp_path, design, ["keenable-s20261121"], ["keenable"])
    good = grade(raw[:3])
    C.convert(good, CONFIG)
    cases = [
        (dict(good[0], codex=None), "Codex grades every exam answer"),
        (dict(good[0], codex={"verdict": "maybe"}), "Codex"),
        (dict(good[0], jev={"choice": "yes"}), "Jev"),
        (dict(good[0], arm="exa"), "arm"),
        (dict(good[0], model_label="keenable-20261121"), "model_label|attempt_id"),
        (dict(good[0], model_label="keenable-s1", attempt_id="exam:keenable-s1:keenable:" + good[0]["question_id"]),
         "model_label"),
        (dict(good[0], attempt_id="exam:x"), "attempt_id"),
        (dict(good[0], exact_match="yes"), "exact_match"),
        ({k: v for k, v in good[0].items() if k != "jev"}, "missing fields"),
    ]
    for row, msg in cases:
        with pytest.raises(A.InputError, match=msg):
            C.convert([row], CONFIG)
    with pytest.raises(A.InputError, match="duplicate"):
        C.convert([good[0], good[0]], CONFIG)
    untrained_bad = dict(good[0], model_label="untrained-s20261121",
                         attempt_id="exam:untrained-s20261121:keenable:" + good[0]["question_id"])
    with pytest.raises(A.InputError, match="model_label"):
        C.convert([untrained_bad], CONFIG)


def test_convert_cli(design, tmp_path):
    raw, _ = real_exam_rows(tmp_path, design, ["untrained"], ["no_search"])
    inp = tmp_path / "graded.jsonl"
    inp.write_text("".join(json.dumps(r) + "\n" for r in grade(raw)))
    out = tmp_path / "rows.jsonl"
    assert C.main(["--config", str(ROOT / "config" / "rlo.draft.json"), "--in", str(inp), "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 252


# ------------------------------------------------------------------------------------------------ analysis hash
def test_analysis_hash(tmp_path):
    plan, script, q = tmp_path / "plan.md", tmp_path / "s.py", tmp_path / "q.jsonl"
    plan.write_text("plan v1\n")
    script.write_text("print(1)\n")
    q.write_text(json.dumps({"id": "a", "dataset": "hotpotqa", "question": "x?"}) + "\n"
                 + json.dumps({"id": "b", "dataset": "musique", "question": "y?"}) + "\n")
    h1 = H.analysis_hash(plan, [script], q)
    assert h1 == H.analysis_hash(plan, [script], q) and h1["exam_questions"] == 2
    assert set(h1["files"]) == {"plan:plan.md", "script:s.py", "exam_id_list"}
    q.write_text(json.dumps({"id": "a", "dataset": "hotpotqa", "question": "CHANGED"}) + "\n"
                 + json.dumps({"id": "b", "dataset": "musique", "question": "y?"}) + "\n")
    assert H.analysis_hash(plan, [script], q)["sha256"] == h1["sha256"]          # ID list only
    q.write_text(json.dumps({"id": "b", "dataset": "musique"}) + "\n" + json.dumps({"id": "a", "dataset": "hotpotqa"}) + "\n")
    assert H.analysis_hash(plan, [script], q)["sha256"] != h1["sha256"]          # order is part of the list
    q.write_text(json.dumps({"id": "a", "dataset": "hotpotqa"}) + "\n" + json.dumps({"id": "b", "dataset": "musique"}) + "\n")
    assert H.analysis_hash(plan, [script], q)["sha256"] == h1["sha256"]
    script.write_text("print(2)\n")
    assert H.analysis_hash(plan, [script], q)["sha256"] != h1["sha256"]
    script.write_text("print(1)\n")
    plan.write_text("plan v2\n")
    assert H.analysis_hash(plan, [script], q)["sha256"] != h1["sha256"]
    q.write_text(json.dumps({"id": "a", "dataset": "hotpotqa"}) + "\n" + json.dumps({"id": "a", "dataset": "hotpotqa"}) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        H.analysis_hash(plan, [script], q)


def test_precision_estimate_still_uses_the_analysis_api(design):
    import precision_estimate as PE
    rows, qs = S.simulate_exam(design, seed=9, models=[(A.UNTRAINED, None)] + [(v, s) for v in design.vendors
                                                                              for s in design.seeds])
    grid = A.Grid(rows, qs, design, variants=("codex",))
    b = A.bootstrap(grid, ["codex"], ["pooled"], 5, 1, stats_fn=PE.pair_stats)[("codex", "pooled")]
    assert len([k for k in b if k.startswith("pair|")]) == 10
    acc = grid.cell_acc("codex", {d: [1] * N for d in design.datasets})["pooled"]
    assert A.permutation_test(design, acc, grid.models, 50, 1)["real_spread"] is not None


# ------------------------------------------------------------------------------------------------ amendment 1 formats
class _JevGrade:
    def __init__(self, choice):
        self.choice, self.p_chosen, self.probabilities = choice, 0.93, {choice: 0.93}
        self.confidence, self.model, self.attempts = 0.9, "jev-1.13.0", 1


class _Jev:
    def grade(self, case, *, case_id, arm, **kw):
        from rlo.judges.jev import JevError
        if case_id.endswith("-001"):
            raise JevError("fake failure after retries")
        return _JevGrade("correct" if hash(case_id) % 2 else "incorrect")


class _Codex:
    def grade_batch(self, cases, *, batch_id, ledger_arm="base", **kw):
        from rlo.judges.codex import CodexBatchResult
        verdicts = {cid: {"verdict": ("correct", "incorrect", "needs_review")[i % 3], "reason": "fake"}
                    for i, (cid, _) in enumerate(cases)}
        res = CodexBatchResult.__new__(CodexBatchResult)
        res.ok, res.error, res.verdicts = True, None, verdicts
        return res


def test_convert_rows_graded_by_the_real_grading_step(design, tmp_path):
    """Amendment 1: rlo/rl/exam_grading.grade_rows output converts unchanged; a failed Jev grade is null; an
    unanswered row is still graded; the per-answer seed is shared by every model on a question."""
    from rlo.rl.exam_grading import grade_rows
    labels = ["untrained", "keenable-s20261121"]
    raw, qs = real_exam_rows(tmp_path, design, labels, ["keenable"])
    raw[5] = dict(raw[5], status="no_answer", answer=None)
    questions = {(d, q): {"question": f"fake question {q}", "answer": "Paris", "aliases": []}
                 for d, ids in qs.items() for q in ids}
    graded, stats = grade_rows(raw, questions, jev=_Jev(), codex=_Codex(), codex_batch_size=10, shuffle_seed=1,
                               batch_prefix="t", jev_workers=1)
    assert stats["codex_graded"] == len(raw) and stats["codex_paused"] is False
    rows = C.convert(graded, CONFIG)
    assert len(rows) == len(raw) and all(r["codex"] in C.VERDICTS for r in rows)
    assert any(r["jev"] is None and r["jev_p_chosen"] is None for r in rows)          # failed Jev -> null
    assert rows[5]["status"] == "no_answer" and rows[5]["exact_match"] is False
    by_q = {}
    for r in rows:
        by_q.setdefault(r["question_id"], set()).add(r["attempt_seed"])
    assert all(len(s) == 1 for s in by_q.values())                                     # seed shared across models


def test_load_runs_accepts_the_clean_run_manifest(design, tmp_path):
    recs = [{"run": f"{a}-s{s}", "arm": a, "seed": s, "updates": "30/30", "status": "complete"}
            for a in design.arms for s in design.seeds]
    f = tmp_path / "clean_runs.json"
    f.write_text(json.dumps({"note": "x", "count": len(recs), "runs": recs,
                             "excluded_attempts": [{"run": "failed/exa-s20261122.attempt1", "reason": "r",
                                                    "replaced_by": "exa-s20261122"}]}))
    t = tmp_path / "training.json"
    t.write_text(json.dumps([{"arm": "exa", "seed": design.seeds[0], "status": "incomplete", "search_calls": 10,
                              "search_failures": 1}]))
    runs, excluded = A.load_runs(f, t)
    assert len(runs) == 21 and len(excluded) == 1 and A.clean_models(runs) == {(a, s) for a in design.arms
                                                                               for s in design.seeds}
    exa = next(r for r in runs if r["arm"] == "exa" and r["seed"] == design.seeds[0])
    assert exa["status"] == "complete" and exa["search_calls"] == 10                  # the clean list decides status
    summ = A.training_summaries(runs, design, excluded)
    assert summ["excluded_attempts"] == excluded and summ["missing_runs"] == []
    f.write_text(json.dumps({"runs": recs + recs[:1]}))
    with pytest.raises(A.InputError, match="two records"):
        A.load_runs(f)
    real = ROOT / "private" / "reports" / "clean_runs.json"
    if real.exists():                                                                  # structure only
        runs, _ = A.load_runs(real)
        assert A.clean_models(runs) <= {(a, s) for a in design.arms for s in design.seeds}


def test_analysis_hash_file_opens_the_exam_gate(tmp_path):
    from rlo.rl.exam import analysis_hash_ok
    plan, script, q = tmp_path / "plan.md", tmp_path / "s.py", tmp_path / "q.jsonl"
    plan.write_text("plan\n")
    script.write_text("x = 1\n")
    q.write_text("".join(json.dumps({"id": f"{d}-{i}", "dataset": d}) + "\n" for d in ("hotpotqa", "musique")
                         for i in range(126)))
    (tmp_path / "analysis").mkdir()
    out = tmp_path / "analysis" / "analysis.sha256.json"
    assert not analysis_hash_ok(tmp_path)
    assert H.main(["--plan", str(plan), "--scripts", str(script), "--questions", str(q), "--out", str(out)]) == 0
    assert analysis_hash_ok(tmp_path)
    q.write_text("".join(json.dumps({"id": f"hotpotqa-{i}", "dataset": "hotpotqa"}) + "\n" for i in range(10)))
    H.main(["--plan", str(plan), "--scripts", str(script), "--questions", str(q), "--out", str(out)])
    assert not analysis_hash_ok(tmp_path)                                              # not 252 questions
