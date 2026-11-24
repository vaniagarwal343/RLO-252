"""Stage 2 judging on the laptop: Jev, Codex (GPT-6.2 Sol, medium) and normalized exact match.

    .venv/bin/python -B scripts/stage2_judge.py jev                # every answered probe/compare answer
    .venv/bin/python -B scripts/stage2_judge.py codex-validate     # 40 probe answers: one per call vs batches of 10
    .venv/bin/python -B scripts/stage2_judge.py codex-rest         # remaining probe/compare answers
    .venv/bin/python -B scripts/stage2_judge.py codex-calibration  # the 300 September calibration answers
Unanswered attempts score 0 and are not sent to any judge (September's rule).
"""
from __future__ import annotations

import json
import random
import re
import string
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from rlo.jsonlog import JsonlLog  # noqa: E402
from rlo.judges import codex as C  # noqa: E402
from rlo.judges.jev import JevClient, JevError  # noqa: E402
from rlo.judges.rubric import make_case  # noqa: E402
from rlo.ledger import CostLedger  # noqa: E402
from rlo.search.http import HttpsJsonTransport  # noqa: E402

POD = ROOT / "runs" / "stage2" / "pod"
OUT = ROOT / "runs" / "stage2" / "judging"
CODEX_BIN = ROOT / "private" / "tools" / "codex" / "node_modules" / ".bin" / "codex"


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(answer, gold, aliases):
    return normalize(answer) in {normalize(g) for g in [gold, *(aliases or [])] if g}


def gold_map():
    rows = [json.loads(l) for l in (ROOT / "private" / "data" / "questions" / "train.jsonl").open()]
    return {(r["dataset"], r["id"]): r for r in rows}


def answers():
    out = []
    for path, source in [(POD / "probe" / "rows.jsonl", "probe")] + [
            (p, "compare:" + p.stem) for p in sorted((POD / "compare").glob("*.jsonl")) if p.name != "ledger.jsonl"
            and p.name != "trace.jsonl"]:
        if path.exists():
            for line in path.open():
                r = json.loads(line)
                r["source"] = source
                r["uid"] = f"{source}|{r['attempt_id']}"   # sequential and batched exam rows share attempt IDs
                out.append(r)
    return out


def env_values():
    return {k.strip(): v.strip() for k, v in (l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines()
                                              if "=" in l and not l.startswith("#"))}


def jev_phase():
    gold, env = gold_map(), env_values()
    OUT.mkdir(parents=True, exist_ok=True)
    client = JevClient(HttpsJsonTransport(timeout_s=30), log=JsonlLog(OUT / "jev_calls.jsonl"),
                       ledger=CostLedger(ROOT / "ledger" / "cost_ledger.jsonl"), stage="stage2_judging",
                       key_lookup=env.get, max_attempts=5)
    done = set()
    if (OUT / "jev.jsonl").exists():
        for line in (OUT / "jev.jsonl").open():
            g = json.loads(line)
            done.add(g.get("uid") or f"{g['source']}|{g['attempt_id']}")
    rows = [r for r in answers() if r["uid"] not in done]

    def one(r):
        g = gold[(r["dataset"], r["question_id"])]
        rec = {"uid": r["uid"], "attempt_id": r["attempt_id"], "source": r["source"], "backend": r.get("arm"),
               "status": r["status"],
               "exact_match": exact_match(r["answer"], g["answer"], g["aliases"]) if r["status"] == "answered" else False}
        if r["status"] != "answered":
            return {**rec, "jev": None, "score_jev": 0.0}
        try:
            gr = client.grade(make_case(g["question"], g["answer"], g["aliases"], r["answer"]),
                              case_id=r["attempt_id"], arm="base")
            return {**rec, "jev": {"choice": gr.choice, "p_chosen": gr.p_chosen, "confidence": gr.confidence,
                                   "input_tokens": gr.input_tokens, "output_tokens": gr.output_tokens,
                                   "latency_s": gr.latency_s, "attempts": gr.attempts},
                    "score_jev": gr.reward}
        except JevError as exc:
            return {**rec, "jev": {"error": exc.code}, "score_jev": None}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        graded = list(pool.map(one, rows))
    with (OUT / "jev.jsonl").open("a") as h:
        for g in graded:
            h.write(json.dumps(g) + "\n")
    print(json.dumps({"rows": len(graded), "graded": sum(1 for g in graded if g["jev"] and "choice" in g["jev"]),
                      "failed": sum(1 for g in graded if g["jev"] and "error" in g["jev"]),
                      "wall_seconds": round(time.monotonic() - started, 1)}))


def judge():
    return C.CodexJudge(codex_bin=CODEX_BIN, model="gpt-6.2-sol", reasoning_effort="medium",
                        auth_master=Path.home() / ".rlo-codex" / "auth.json", log=JsonlLog(OUT / "codex_calls.jsonl"),
                        ledger=CostLedger(ROOT / "ledger" / "cost_ledger.jsonl"), stage="stage2_judging", timeout_s=900,
                        work_root=ROOT / "private" / "codex_runs", path_prefix="/opt/homebrew/bin")


def cases_for(rows, gold):
    mapping, cases = {}, []
    for r in rows:
        g = gold[(r["dataset"], r["question_id"])]
        cid = C.opaque_case_id()
        mapping[cid] = r.get("uid", r["attempt_id"])
        cases.append((cid, make_case(g["question"], g["answer"], g["aliases"], r["answer"])))
    return cases, mapping


def validate_phase():
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "private" / "codex_runs").mkdir(parents=True, exist_ok=True)
    gold = gold_map()
    probe = [r for r in answers() if r["source"] == "probe" and r["status"] == "answered"]
    chosen = sorted(probe, key=lambda r: r["attempt_id"])
    random.Random(20261121).shuffle(chosen)
    chosen = chosen[:40]
    cases, mapping = cases_for(chosen, gold)
    j = judge()
    rep = C.compare_batched_vs_single(j, cases, batch_size=10, seed=20261121, id_prefix="validate")
    rep["cli_version"], rep["model"] = j.cli_version, j.model
    rep["attempt_ids"] = {cid: mapping[cid] for cid, _ in cases}
    (OUT / "codex_validation.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n", "compared", "agree", "failures", "seconds", "cli_version", "model")}
                     | {"disagree": len(rep["disagree"])}))


def grade_phase(rows, gold_lookup, label):
    validation = json.loads((OUT / "codex_validation.json").read_text())
    batch = 10 if validation["compared"] == validation["n"] == validation["agree"] else 1
    cases, mapping = cases_for(rows, gold_lookup)
    j = judge()
    random.Random(7).shuffle(cases)
    results, started = [], time.monotonic()
    for b in range(0, len(cases), batch):
        res = j.grade_batch(cases[b:b + batch], batch_id=f"{label}-{b // batch:04d}")
        for cid, _ in cases[b:b + batch]:
            v = res.verdicts.get(cid)
            results.append({"uid": mapping[cid], "verdict": v["verdict"] if v else None,
                            "error": None if res.ok else res.error})
        if not res.ok and res.error == "usage_limit":
            print("usage limit reached: pausing this phase (resume when the limit resets)")
            break
    with (OUT / f"codex_{label}.jsonl").open("w") as h:
        for r in results:
            h.write(json.dumps(r) + "\n")
    print(json.dumps({"label": label, "batch_size": batch, "graded": sum(1 for r in results if r["verdict"]),
                      "failed": sum(1 for r in results if not r["verdict"]), "wall_seconds": round(time.monotonic() - started, 1)}))


def rest_phase():
    gold = gold_map()
    done = {x if "|" in x else f"probe|{x}"   # validation ran on probe rows before uids existed
            for x in json.loads((OUT / "codex_validation.json").read_text())["attempt_ids"].values()}
    rows = [r for r in answers() if r["status"] == "answered" and r["uid"] not in done]
    grade_phase(rows, gold, "rest")


def calibration_phase():
    key = [json.loads(l) for l in (ROOT / "private" / "labels" / "calibration" / "key.jsonl").open()]
    gold = {("cal", k["item_id"]): {"question": k["question"], "answer": k["reference_answer"], "aliases": k["aliases"]}
            for k in key}
    rows = [{"dataset": "cal", "question_id": k["item_id"], "attempt_id": k["item_id"], "answer": k["candidate_answer"] or ""}
            for k in key]
    grade_phase(rows, gold, "calibration")


if __name__ == "__main__":
    {"jev": jev_phase, "codex-validate": validate_phase, "codex-rest": rest_phase,
     "codex-calibration": calibration_phase}[sys.argv[1]]()
