#!/usr/bin/env python3
"""Analysis hash [P0.11] (user, B6): one SHA-256 over the analysis plan, the analysis scripts and the exam question
ID list. Separate from the training settings hash (config/settings.sha256.json). Stdlib only.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python analysis_hash.py --plan <plan.md> \
        --scripts <analyze.py convert.py simulate.py precision_estimate.py analysis_hash.py tests/...> \
        --questions <exam question JSONL> --out analysis.sha256.json

The question file contributes only its ID list: one line "<dataset>\\t<id>\\n" per question, in file order (no
question text, answers or aliases). Method: sha256 of the lines "<sha256>  <label>\\n" sorted by label, where label is
"plan:<name>", "script:<relative path>" or "exam_id_list".
NOT RUN on the real plan today (the plan is hashed after the exam-side amendment, before any exam answer).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


METHOD = ('sha256 of the lines "<sha256>  <label>\\n" sorted by label; label is "plan:<name>", '
          '"script:<relative path>" or "exam_id_list" (lines "<dataset>\\t<id>\\n" in file order)')


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def id_list_bytes(question_path):
    lines = []
    with open(question_path, encoding="utf-8") as h:
        for line in h:
            if line.strip():
                r = json.loads(line)
                lines.append(f"{r['dataset']}\t{r['id']}\n")
    if len({ln for ln in lines}) != len(lines):
        raise ValueError("duplicate question in the exam question list")
    return "".join(lines).encode("utf-8"), len(lines)


def analysis_hash(plan, scripts, questions, base=None):
    base = Path(base) if base else None

    def label(p):
        p = Path(p).resolve()
        return str(p.relative_to(base.resolve())) if base else p.name

    items = {f"plan:{Path(plan).name}": sha256_bytes(Path(plan).read_bytes())}
    for s in scripts:
        key = f"script:{label(s)}"
        if key in items:
            raise ValueError(f"duplicate script label {key}")
        items[key] = sha256_bytes(Path(s).read_bytes())
    ids, n = id_list_bytes(questions)
    items["exam_id_list"] = sha256_bytes(ids)
    manifest = "".join(f"{h}  {k}\n" for k, h in sorted(items.items()))
    return {"sha256": sha256_bytes(manifest.encode("utf-8")), "files": dict(sorted(items.items())),
            "exam_questions": n, "method": METHOD}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--scripts", required=True, nargs="+")
    ap.add_argument("--questions", required=True)
    ap.add_argument("--base", help="scripts are labelled relative to this directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = analysis_hash(a.plan, a.scripts, a.questions, a.base)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(res["sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
