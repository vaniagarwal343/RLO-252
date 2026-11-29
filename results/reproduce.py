#!/usr/bin/env python3
"""Rerun analysis/analyze.py on the published files alone and compare with the published outputs.

    PYTHONDONTWRITEBYTECODE=1 python results/reproduce.py --out /tmp/rlo252-repro

Inputs: results/exam_rows.jsonl (one row per exam answer), results/runs.json, results/training.json,
analysis/checkpoint_decision.json, config/rlo.draft.json, the exam ID list in config/questions.manifest.json.
Search-ledger input for plan 6.2/6.8 is rebuilt from the per-answer counts (one record per search; an answer's
blocked, result and character counts go on its first search, which is a successful one whenever any is: failed
searches deliver no results).
Prints every difference between the rerun and results/full, results/checkpoint. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CHECKPOINT_ARMS = ("keenable", "untrained")
CHECKPOINT_CONDITIONS = ("keenable", "no_search")


def arm_seed(label):
    if label == "untrained":
        return "untrained", None
    arm, seed = label.rsplit("-s", 1)
    return arm, int(seed)


def build_inputs(work):
    work.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (RES / "exam_rows.jsonl").read_text().splitlines() if l.strip()]
    exam, ckpt, ledger = [], [], []
    for r in rows:
        arm, seed = arm_seed(r["model_label"])
        row = {**r, "arm": arm, "seed": seed}
        exam.append(row)
        if arm in CHECKPOINT_ARMS and r["condition"] in CHECKPOINT_CONDITIONS:
            ckpt.append(row)
        n, f = int(r["searches"] or 0), int(r["search_failures"] or 0)
        for i in range(n):
            first = i == 0
            ledger.append({"kind": "search_call", "stage": "exam", "vendor": r["condition"], "ok": i < n - f,
                           "blocked": int(r["blocked_results"] or 0) if first else 0,
                           "blocked_a": int(r["blocked_a"] or 0) if first else 0,
                           "blocked_b": int(r["blocked_b"] or 0) if first else 0,
                           "results": int(r["results"] or 0) if first else 0,
                           "chars_delivered": int(r["chars_delivered"] or 0) if first else 0})
    # ledger in run order: checkpoint stage first, then the full stage's conditions in config order
    conds = json.loads((ROOT / "config/rlo.draft.json").read_text())["exam"]["conditions"]
    for rec, r in zip(ledger, [x for x in exam for _ in range(int(x["searches"] or 0))]):
        rec["_ckpt"] = r["arm"] in CHECKPOINT_ARMS and r["condition"] in CHECKPOINT_CONDITIONS
    ledger.sort(key=lambda rec: (not rec["_ckpt"], conds.index(rec["vendor"])))
    for rec in ledger:
        rec.pop("_ckpt")
    manifest = json.loads((ROOT / "config/questions.manifest.json").read_text())["exam"]

    def dump(name, items):
        p = work / name
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        return p
    return (dump("exam.jsonl", exam), dump("checkpoint.jsonl", ckpt), dump("ledger.jsonl", ledger),
            dump("questions.jsonl", [{"dataset": q["dataset"], "id": q["id"]} for q in manifest]))


def run(args):
    r = subprocess.run([sys.executable, "-B", str(ROOT / "analysis/analyze.py"), *args], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"analyze.py {args[0]} failed:\n{r.stderr}")
    return r.stdout.strip()


def diff_json(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", a.get(k, "<absent>"), b.get(k, "<absent>")))
            else:
                out += diff_json(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff_json(x, y, f"{path}[{i}]")]
    return [] if a == b else [(path, a, b)]


def compare(pub_dir, new_dir):
    diffs = {}
    for p in sorted(pub_dir.iterdir()):
        q = new_dir / p.name
        if not q.exists():
            diffs[p.name] = [("<file>", "published", "not produced")]
        elif p.suffix == ".json":
            d = diff_json(json.loads(p.read_text()), json.loads(q.read_text()))
            if d:
                diffs[p.name] = d
        else:
            a, b = p.read_text().splitlines(), q.read_text().splitlines()
            d = [(f"line {i + 1}", x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
            if len(a) != len(b):
                d.append(("<lines>", len(a), len(b)))
            if d:
                diffs[p.name] = d
    return diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    exam, ckpt, ledger, questions = build_inputs(out / "inputs")
    common = ["--config", "config/rlo.draft.json", "--questions", str(questions), "--runs", str(RES / "runs.json")]
    run(["checkpoint", *common, "--exam", str(ckpt), "--out", str(out / "checkpoint")])
    run(["run", *common, "--exam", str(exam), "--training", str(RES / "training.json"),
         "--checkpoint-decision", "analysis/checkpoint_decision.json", "--exam-searches", str(ledger),
         "--out", str(out / "full")])
    total = 0
    for name in ("checkpoint", "full"):
        diffs = compare(RES / name, out / name)
        for f, ds in diffs.items():
            for where, x, y in ds:
                total += 1
                print(f"{name}/{f} {where}: published {str(x)[:160]!r} rerun {str(y)[:160]!r}")
    print(f"differences: {total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
