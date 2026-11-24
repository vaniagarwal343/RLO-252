"""Candidate pools -> September's ambiguity screen -> final sample (or a stop if a target is short).

    .venv/bin/python -B scripts/screen_and_sample.py --smoke          # 2 made-up items, checks the CLI argv
    .venv/bin/python -B scripts/screen_and_sample.py --run-id 001     # full screen and final draw
Exit code 3 = a target is short after the screen (stop and ask the user).

Rerunning needs September's private list of used question IDs (read from the September study folder), which is not
published; without it the September exclusions cannot be repeated. The resulting sample is in config/questions.manifest.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from rlo.data import families as F  # noqa: E402
from rlo.data import sampler as S  # noqa: E402
from rlo.data import screen as SC  # noqa: E402
from rlo.jsonlog import JsonlLog  # noqa: E402

CANDIDATES = {"exam": {"hotpotqa": 270, "musique": 520}, "train": {"hotpotqa": 210, "musique": 440}}
CLI = Path(os.path.expanduser("~/.local/bin/claude"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-id", default="001")
    args = ap.parse_args(argv)
    prompt = (ROOT / "config" / "screen" / "question_screen.formal-002.txt").read_text(encoding="utf-8")
    if args.smoke:
        items = [{"id": "smoke:1", "question": "What is the chemical symbol for gold?", "reference_answer": "Au",
                  "reference_aliases": []},
                 {"id": "smoke:2", "question": "Who is the current champion?", "reference_answer": "Smith",
                  "reference_aliases": []}]
        out = ROOT / "private" / "screen" / "smoke"
        res = SC.run_screen(items, prompt_text=prompt, cli_path=CLI, out_dir=out, log=JsonlLog(out / "calls.jsonl"))
        print(json.dumps([{k: r[k] for k in ("id", "decision", "category")} for r in res]))
        return 0
    cfg = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    local = json.loads((ROOT / "private" / "local_paths.json").read_text())
    q = cfg["questions"]
    expected = {f"{d}_{s}": q["datasets"][d][f"sha256_{s}"] for d in ("hotpotqa", "musique") for s in ("train", "dev")}
    sources, hashes = S.load_raw((ROOT / local["raw_data_dir"]).resolve(), expected_sha256=expected)
    sept_used, _ = S.september_used((ROOT / local["september_root"]).resolve())
    cand, stats = S.select(sources, seed=q["sampling_seed"], sept_used=sept_used, train_targets=CANDIDATES["train"],
                           exam_targets=CANDIDATES["exam"], title_disjoint=True,
                           max_per_family={"exam": {"musique": q["exam"]["max_per_family"]["musique"]}},
                           allow_short=True)
    run_dir = ROOT / "private" / "screen" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "candidates.json").write_text(json.dumps({"stats": stats, "train": cand["train"], "exam": cand["exam"]}))
    items = [{"id": f"{r['dataset']}:{r['id']}", "dataset": r["dataset"], "role": role, "question": r["question"],
              "reference_answer": r["answer"], "reference_aliases": r["aliases"]}
             for role in ("train", "exam") for r in cand[role]]
    decisions = SC.run_screen(items, prompt_text=prompt, cli_path=CLI, out_dir=run_dir / "calls",
                              log=JsonlLog(run_dir / "calls.jsonl"))
    with (run_dir / "decisions.jsonl").open("w") as handle:
        for d in decisions:
            handle.write(json.dumps(d) + "\n")
    keep = {tuple(d["id"].split(":", 1)) for d in decisions if d["decision"] == "keep"}
    rates = collections.defaultdict(lambda: {"screened": 0, "kept": 0, "categories": collections.Counter()})
    for d in decisions:
        key = f"{d['role']}/{d['dataset']}"
        rates[key]["screened"] += 1
        rates[key]["kept"] += d["decision"] == "keep"
        if d["decision"] == "drop":
            rates[key]["categories"][d["category"]] += 1
    report = {k: {"screened": v["screened"], "kept": v["kept"], "keep_rate": round(v["kept"] / v["screened"], 3),
                  "drop_categories": dict(v["categories"])} for k, v in sorted(rates.items())}
    targets = {"exam": q["exam"]["per_dataset"], "train": q["train"]["per_dataset"]}
    final, shortfalls = S.finalize_after_screen(cand, keep, targets)
    summary = {"candidate_supply": stats.get("supply"), "keep_rates": report, "shortfalls": shortfalls,
               "calls": len({d["chunk"] for d in decisions})}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if shortfalls:
        print(json.dumps(summary, indent=1))
        return 3
    checks = S.check_disjoint(final, sept_used)
    records = F.records_from_sources(sources)
    labels = F.family_labels(records)
    sept_fams = {(r.dataset, labels[r.key]) for r in records if (r.dataset, r.identifier) in sept_used}
    checks["september_family_overlap"] = len({(r["dataset"], r["family_sha256"]) for r in final["train"] + final["exam"]} & sept_fams)
    fam_counts = collections.Counter((r["dataset"], r["family_sha256"]) for r in final["exam"])
    checks["exam_musique_families_over_cap"] = sum(1 for (d, _), n in fam_counts.items() if d == "musique" and n > 2)
    checks["exam_hotpotqa_families_over_cap"] = sum(1 for (d, _), n in fam_counts.items() if d == "hotpotqa" and n > 1)
    if any(checks.values()):
        raise SystemExit(f"DISJOINTNESS CHECK FAILED: {checks}")
    out = ROOT / "private" / "data" / "questions"
    out.mkdir(parents=True, exist_ok=True)
    for role in ("train", "exam"):
        with (out / f"{role}.jsonl").open("w", encoding="utf-8") as handle:
            for row in final[role]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    man = S.manifest(final, stats, seed=q["sampling_seed"], source_hashes=hashes, title_disjoint=True,
                     train_split="train", exam_split="dev")
    man.update({"status": "screened", "screen": {"prompt_sha256": SC.PROMPT_SHA256, "model": SC.MODEL,
                                                 "keep_rates": report, "run_id": args.run_id},
                "checks": checks, "max_per_family": {"exam": q["exam"]["max_per_family"], "train": 1}})
    (ROOT / "config" / "questions.manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"keep_rates": report, "counts": man["counts"], "checks": checks,
                      "exam_musique_families": sum(1 for (d, _) in fam_counts if d == "musique")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
