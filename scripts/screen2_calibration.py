"""Second question screen, test on September's calibration questions (user, 2026-11-22).

    .venv/bin/python -B scripts/screen2_calibration.py
The 300 calibration answers cover 101 distinct questions. "Flawed" = a question with at least one Fable 5.2 (chat)
row labelled unsure whose note is about the question or gold (not about the answer). All others count as "clean".
Resumable: questions already screened in a successful batch are skipped; failed batches are logged and rerun only on
the next invocation. Output: private/screen2/calibration-<prompt version>/ (private: question ids and model notes).
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

from rlo.data import codex_screen as S  # noqa: E402
from rlo.jsonlog import JsonlLog  # noqa: E402
from rlo.judges import codex as C  # noqa: E402
from rlo.ledger import CostLedger  # noqa: E402

CAL = ROOT / "private" / "labels" / "calibration"
OUT = ROOT / "private" / "screen2" / f"calibration-{S.PROMPT_PATH.stem.rsplit('.', 1)[-1]}"   # one folder per prompt version
CODEX_BIN = ROOT / "private" / "tools" / "codex" / "node_modules" / ".bin" / "codex"
BATCH = 10
SEED = 20261122
ANSWER_SIDE_NOTES = ("self-contradictory", "gives the gold answer, then retracts")


def judge():
    return C.CodexJudge(codex_bin=CODEX_BIN, model="gpt-6.2-sol", reasoning_effort="medium",
                        auth_master=Path.home() / ".rlo-codex" / "auth.json", log=JsonlLog(OUT / "codex_calls.jsonl"),
                        ledger=CostLedger(ROOT / "ledger" / "cost_ledger.jsonl"), stage="screen2_calibration",
                        timeout_s=900, work_root=ROOT / "private" / "codex_runs", path_prefix="/opt/homebrew/bin")


def questions():
    key = [json.loads(l) for l in (CAL / "key.jsonl").open()]
    by_q = {}
    for k in key:
        item = S.make_item(k["question"], k["reference_answer"], k.get("aliases") or [])
        if by_q.setdefault(k["question_id"], item) != item:
            raise SystemExit(f"question {k['question_id']} has differing gold/aliases across rows")
    notes = list(csv.DictReader((CAL / "fable_5_2_labels_with_notes.csv").open(newline="")))
    qid_of = {k["item_id"]: k["question_id"] for k in key}
    flawed = {}
    for r in notes:
        if r["label"] == "unsure" and not r["note"].startswith(ANSWER_SIDE_NOTES):
            flawed.setdefault(qid_of[r["id"]], set()).add(r["note"])
    rows = sum(1 for r in notes if r["label"] == "unsure" and not r["note"].startswith(ANSWER_SIDE_NOTES))
    dataset = {k["question_id"]: k["dataset"] for k in key}
    return by_q, flawed, rows, dataset


SINGLE_N = 20


def single_check(by_q, ids, got):
    """Batching check: SINGLE_N questions one per call (10 flagged + 10 kept by the batched run when available,
    seeded), compared with their batched verdicts. Resumable."""
    path = OUT / "single.jsonl"
    flagged = sorted(q for q, v in got.items() if v["decision"] == "flag")
    kept = sorted(q for q, v in got.items() if v["decision"] == "keep")
    rng = random.Random(SEED + 1)
    nf = min(len(flagged), SINGLE_N // 2)
    pick = rng.sample(flagged, nf) + rng.sample(kept, SINGLE_N - nf)
    done = {json.loads(l)["question_id"]: json.loads(l) for l in path.open()} if path.exists() else {}
    j = None
    for q in pick:
        if q in done:
            continue
        j = j or judge()
        sid = C.opaque_case_id()   # fresh opaque id, so the single call cannot be linked to the batch
        res = S.screen_batch(j, [(sid, by_q[q])], batch_id=f"screen2-cal-single-{q}")
        print(json.dumps({"single": q, "ok": res.ok, "error": res.error, "s": round(res.seconds, 1)}), flush=True)
        if res.error == "usage_limit":
            raise SystemExit("usage limit: paused; rerun after reset")
        if res.ok:
            done[q] = {"question_id": q, **res.verdicts[sid]}
            with path.open("a") as h:
                h.write(json.dumps(done[q]) + "\n")
    both = [q for q in pick if q in done]
    return {"n": len(pick), "compared": len(both),
            "decision_agree": sum(done[q]["decision"] == got[q]["decision"] for q in both),
            "reason_agree": sum(done[q]["reason"] == got[q]["reason"] for q in both),
            "decision_disagree": [{"question_id": q, "batched": got[q]["reason"], "single": done[q]["reason"]}
                                  for q in both if done[q]["decision"] != got[q]["decision"]],
            "reason_only_disagree": [{"question_id": q, "batched": got[q]["reason"], "single": done[q]["reason"]}
                                     for q in both if done[q]["decision"] == got[q]["decision"]
                                     and done[q]["reason"] != got[q]["reason"]]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    by_q, flawed, flawed_rows, dataset = questions()
    ids_path = OUT / "ids.json"
    if ids_path.exists():
        ids = json.loads(ids_path.read_text())
    else:
        ids = {qid: C.opaque_case_id() for qid in sorted(by_q)}
        ids_path.write_text(json.dumps(ids, indent=1))
    res_path = OUT / "verdicts.jsonl"
    done = {json.loads(l)["question_id"] for l in res_path.open()} if res_path.exists() else set()
    todo = sorted(q for q in by_q if q not in done)
    random.Random(SEED).shuffle(todo)
    j = judge() if todo else None
    for b in range(0, len(todo), BATCH):
        chunk = todo[b:b + BATCH]
        bid = f"screen2-cal-{len(done) + b:04d}"
        res = S.screen_batch(j, [(ids[q], by_q[q]) for q in chunk], batch_id=bid)
        print(json.dumps({"batch": bid, "ok": res.ok, "error": res.error, "n": res.n_cases, "s": round(res.seconds, 1),
                          "tokens_in": res.usage.get("input_tokens")}), flush=True)
        if res.error == "usage_limit":
            print("usage limit: paused; rerun after reset", flush=True)
            return 2
        if res.ok:
            with res_path.open("a") as h:
                for q in chunk:
                    h.write(json.dumps({"question_id": q, "dataset": dataset[q], **res.verdicts[ids[q]]}) + "\n")
    got = {json.loads(l)["question_id"]: json.loads(l) for l in res_path.open()}
    missing = sorted(set(by_q) - set(got))
    clean = sorted(set(by_q) - set(flawed))
    summary = {
        "prompt_sha256": S.prompt_sha256(), "model": "gpt-6.2-sol", "effort": "medium", "batch_size": BATCH,
        "questions": len(by_q), "screened": len(got), "missing": missing,
        "fable_flawed_rows": flawed_rows, "fable_flawed_questions": len(flawed),
        "flawed_caught": sorted(q for q in flawed if got.get(q, {}).get("decision") == "flag"),
        "flawed_missed": sorted(q for q in flawed if got.get(q, {}).get("decision") == "keep"),
        "clean_questions": len(clean),
        "clean_flagged": sorted(q for q in clean if got.get(q, {}).get("decision") == "flag"),
        "reasons_all": dict(Counter(v["reason"] for v in got.values() if v["decision"] == "flag")),
        "flag_rate_by_dataset": {d: f"{sum(1 for v in got.values() if v['dataset'] == d and v['decision'] == 'flag')}"
                                    f" / {sum(1 for v in got.values() if v['dataset'] == d)}"
                                 for d in sorted(set(dataset.values()))},
    }
    summary["single_call_check"] = single_check(by_q, ids, got)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
