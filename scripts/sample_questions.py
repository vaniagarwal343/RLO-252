"""Draw the RLO-252 question sets from local raw data (no network). Uses config values, or the proposed_* value
when a decision is still open, and records which were used.

    .venv/bin/python scripts/sample_questions.py --config config/rlo.draft.json --sept-root <September study folder>

Rerunning needs September's private list of used question IDs (read from the September study folder), which is not
published; without it the September exclusions cannot be repeated. The resulting sample is in config/questions.manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlo.data import families as F  # noqa: E402
from rlo.data import sampler as S  # noqa: E402


def pick(block, name):
    value = block.get(name)
    if value is None:
        return block.get("proposed_" + name), "proposed"
    return value, "decided"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "rlo.draft.json")
    ap.add_argument("--sept-root", type=Path, default=Path(json.loads((ROOT / "private" / "local_paths.json").read_text())["september_root"]))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "private" / "data" / "questions")
    ap.add_argument("--manifest", type=Path, default=ROOT / "config" / "questions.manifest.json")
    ap.add_argument("--status", default="interim: unscreened (ambiguity screen pending approval)")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    q = cfg["questions"]
    seed, seed_src = pick(q, "sampling_seed")
    train_targets, tt_src = pick(q["train"], "per_dataset")
    train_split, ts_src = pick(q["train"], "source_split")
    exam_split, es_src = pick(q["exam"], "source_split")
    title_disjoint, td_src = pick(q["train_exam_disjointness"], "by_supporting_title")
    exam_targets = q["exam"]["per_dataset"]
    expected = {"hotpotqa_train": q["datasets"]["hotpotqa"]["sha256_train"],
                "hotpotqa_dev": q["datasets"]["hotpotqa"]["sha256_dev"],
                "musique_train": q["datasets"]["musique"]["sha256_train"],
                "musique_dev": q["datasets"]["musique"]["sha256_dev"]}
    t0 = time.time()
    raw_dir = (ROOT / q["raw_data_dir"]).resolve()
    sources, hashes = S.load_raw(raw_dir, expected_sha256=expected)
    t_load = time.time() - t0
    sept_used, sept_files = S.september_used(args.sept_root)
    selection, stats = S.select(sources, seed=seed, sept_used=sept_used, train_targets=train_targets,
                                exam_targets=exam_targets, title_disjoint=title_disjoint,
                                train_split=train_split, exam_split=exam_split)
    checks = S.check_disjoint(selection, sept_used)
    # Independent family-level check against September: recompute labels from scratch.
    records = F.records_from_sources(sources)
    labels = F.family_labels(records)
    sept_fams = {(r.dataset, labels[r.key]) for r in records if (r.dataset, r.identifier) in sept_used}
    selected_fams = {(r["dataset"], r["family_sha256"]) for r in selection["train"] + selection["exam"]}
    checks["september_family_overlap"] = len(selected_fams & sept_fams)
    checks["label_recomputation_mismatch"] = sum(
        1 for r in selection["train"] + selection["exam"]
        if labels[(r["dataset"], r["source_split"], r["id"])] != r["family_sha256"])
    if any(checks.values()):
        raise SystemExit(f"DISJOINTNESS CHECK FAILED: {checks}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for role in ("train", "exam"):
        with (args.out_dir / f"{role}.jsonl").open("w", encoding="utf-8") as handle:
            for row in selection[role]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    man = S.manifest(selection, stats, seed=seed, source_hashes=hashes, title_disjoint=title_disjoint,
                     train_split=train_split, exam_split=exam_split)
    man["status"] = args.status
    man["values_used"] = {"sampling_seed": seed_src, "train.per_dataset": tt_src, "train.source_split": ts_src,
                          "exam.source_split": es_src, "by_supporting_title": td_src}
    man["checks"] = checks
    man["september_files_scanned"] = len(sept_files)
    args.manifest.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    summary = {"load_seconds": round(t_load, 1), "stats": stats, "checks": checks, "counts": man["counts"],
               "september_unique_ids": len(sept_used), "values_used": man["values_used"],
               "manifest_sha256": man["manifest_sha256"]}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
