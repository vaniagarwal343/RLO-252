"""Laptop exam-stage command (scripts/exam.py stage): cells, refusals, cap accounting, estimate, append-only copy."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import exam as X  # noqa: E402

CFG = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
RUNS = {f"{a}-s{s}": {"final_adapter_file_sha256": f"{i:064x}"}
        for i, (a, s) in enumerate((a, s) for a in CFG["arms"] for s in CFG["seeds"]["values"])}


def test_checkpoint_cells():
    cells = X.stage_cells(CFG, "checkpoint", RUNS)
    assert {(x["model_label"], x["condition"]) for x in cells} == {
        (m, c) for m in ("keenable-s20261121", "keenable-s20261122", "keenable-s20261123", "untrained")
        for c in ("keenable", "no_search")}
    assert all((x["adapter_sha256"] is None) == (x["model_label"] == "untrained") for x in cells)
    assert next(x for x in cells if x["model_label"] == "keenable-s20261122")["adapter_sha256"] == \
        RUNS["keenable-s20261122"]["final_adapter_file_sha256"]


def test_full_cells_are_every_other_cell_and_never_the_checkpoints():
    full = {(x["model_label"], x["condition"]) for x in X.stage_cells(CFG, "full", RUNS)}
    ck = {(x["model_label"], x["condition"]) for x in X.stage_cells(CFG, "checkpoint", RUNS)}
    assert len(RUNS) == 21 and not full & ck
    assert len(full | ck) == 22 * 6 and len(full) == 22 * 6 - 8


def test_stage_refusals(tmp_path):
    assert any("analysis.sha256.json" in p for p in X.stage_preconditions("checkpoint", tmp_path))
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "analysis.sha256.json").write_text(json.dumps({"sha256": "c" * 64, "exam_questions": 252}))
    assert X.stage_preconditions("checkpoint", tmp_path) == []
    assert any("checkpoint_decision" in p for p in X.stage_preconditions("full", tmp_path))
    (tmp_path / "analysis" / "checkpoint_decision.json").write_text(json.dumps({"date": "2026-12-01", "decision": ""}))
    assert X.stage_preconditions("full", tmp_path)
    (tmp_path / "analysis" / "checkpoint_decision.json").write_text(
        json.dumps({"date": "2026-12-01", "decision": "run the full exam", "reason": "r"}))
    assert X.stage_preconditions("full", tmp_path) == []
    assert X.stage_preconditions("smoke", tmp_path)


def test_real_repo_refuses_both_stages_until_the_analysis_session_hashes_the_plan():
    if (ROOT / "analysis" / "analysis.sha256.json").exists():
        pytest.skip("analysis hash present")
    with pytest.raises(SystemExit):
        X.stage("checkpoint")


def test_cap_accounting_and_estimate():
    assert X.stage_cap_hours(CFG, "checkpoint") == 6 and X.stage_cap_hours(CFG, "full") == 70
    st = {"sessions": [{"running_epoch": 0, "exited_epoch": 3600}, {"running_epoch": 10, "exited_epoch": 1810},
                       {"running_epoch": 5000}]}
    assert X.hours_used(st) == pytest.approx(1.5)
    cells = X.stage_cells(CFG, "checkpoint", RUNS)
    full = X.estimate_hours(cells, 252, {})
    assert full == pytest.approx(X.SETUP_HOURS + 4 * 252 * (3.25 + 0.14) / 3600)
    assert full < 0.7 * 6
    done = {(x["model_label"], x["condition"]): 252 for x in cells}
    assert X.estimate_hours(cells, 252, done) == pytest.approx(X.SETUP_HOURS)
    assert X.estimate_hours(X.stage_cells(CFG, "full", RUNS), 252, {}) < 0.7 * 70


def test_merge_copy_is_append_only(tmp_path, monkeypatch):
    monkeypatch.setattr(X.PL, "log", lambda msg: None)
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "m").mkdir(parents=True)
    (src / "m" / "a.jsonl").write_bytes(b"1\n")
    X.merge_copy(src, dst)
    (src / "m" / "a.jsonl").write_bytes(b"1\n2\n")
    (src / "m" / "b.jsonl").write_bytes(b"x\n")
    X.merge_copy(src, dst)
    assert (dst / "m" / "a.jsonl").read_bytes() == b"1\n2\n" and (dst / "m" / "b.jsonl").read_bytes() == b"x\n"
    (src / "m" / "a.jsonl").write_bytes(b"changed\n")
    (src / "m" / "c.jsonl").write_bytes(b"new\n")
    with pytest.raises(SystemExit):
        X.merge_copy(src, dst)
    assert (dst / "m" / "a.jsonl").read_bytes() == b"1\n2\n" and not (dst / "m" / "c.jsonl").exists()
