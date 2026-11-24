"""Question sampler for RLO-252.

Draws exam questions (dev splits) first, then training questions (train splits), with:
  * every (dataset, id) September used excluded, together with its whole family;
  * at most one question per family, so no family appears in both splits;
  * optional supporting-title disjointness between training and exam;
  * selection order = September's seeded hash rank (families.rank).
Outputs: private full records (question, answer, aliases, paragraphs) and a committed manifest of IDs and
SHA-256 hashes. Training order per seed reuses September v2's interleave (seeded rank per dataset, then
round-robin musique/hotpotqa).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rlo.data.families import (DataError, FAMILY_ALGORITHM, digest, encoded, family_labels, normalize_question,
                                  rank, records_from_sources, require)

ALGORITHM = "rlo-sampler-v1"
RAW_FILES = {
    "hotpotqa_train": "hotpotqa/hotpot_train_v1.1.json",
    "hotpotqa_dev": "hotpotqa/hotpot_dev_distractor_v1.json",
    "musique_train": "musique/musique_ans_v1.0_train.jsonl",
    "musique_dev": "musique/musique_ans_v1.0_dev.jsonl",
}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_raw(raw_dir, expected_sha256=None, names=None):
    """Load the four source files; refuse any whose SHA-256 differs from the expected value."""
    raw_dir = Path(raw_dir)
    sources, hashes = {}, {}
    for name, rel in RAW_FILES.items():
        if names is not None and name not in names:
            continue
        path = raw_dir / rel
        hashes[name] = sha256_file(path)
        if expected_sha256 is not None:
            require(hashes[name] == expected_sha256[name], f"Source file hash differs: {name}")
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                sources[name] = [json.loads(line) for line in handle if line.strip()]
        else:
            with path.open(encoding="utf-8") as handle:
                sources[name] = json.load(handle)
    return sources, hashes


def paragraphs_of(dataset, row):
    if dataset == "hotpotqa":
        support = {title for title, _ in row.get("supporting_facts", [])}
        return [{"title": title, "text": "".join(sentences), "is_supporting": title in support}
                for title, sentences in row["context"]]
    return [{"title": p["title"], "text": p["paragraph_text"], "is_supporting": bool(p["is_supporting"])}
            for p in row["paragraphs"]]


def supporting_titles(dataset, row):
    return sorted({p["title"] for p in paragraphs_of(dataset, row) if p["is_supporting"]})


def september_used(sept_root):
    """Every (dataset, id) in September's private question/answer/manifest files."""
    sept_root = Path(sept_root)
    used, files = set(), []
    for base in (sept_root / "data" / "private", sept_root / "tasks"):
        for path in sorted(base.rglob("*.jsonl")):
            n_before = len(used)
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    dataset = row.get("dataset")
                    identifier = row.get("id", row.get("question_id"))
                    if dataset in ("hotpotqa", "musique") and isinstance(identifier, str) and identifier:
                        used.add((dataset, identifier))
            files.append({"path": str(path.relative_to(sept_root)), "new_ids": len(used) - n_before})
    return used, files


def select(sources, *, seed, sept_used, train_targets, exam_targets, title_disjoint=True,
           train_split="train", exam_split="dev", max_per_family=None, allow_short=False):
    """Return (selection dict, stats). Deterministic given sources, seed and exclusions.

    max_per_family: {"exam": {"musique": 2, ...}, "train": {...}} (default 1 everywhere). A family never
    appears in both roles. allow_short=True (candidate pools) takes what is available instead of failing.
    """
    caps = {"exam": {"musique": 1, "hotpotqa": 1}, "train": {"musique": 1, "hotpotqa": 1}}
    for role, per in (max_per_family or {}).items():
        caps[role].update(per)
    from collections import Counter
    family_count, family_role = Counter(), {}
    require(type(seed) is int and 0 <= seed < 2 ** 32, "Invalid sampling seed")
    records = records_from_sources(sources)
    labels = family_labels(records)
    rows = {}
    for name, (dataset, split) in (("hotpotqa_train", ("hotpotqa", "train")), ("hotpotqa_dev", ("hotpotqa", "dev")),
                                   ("musique_train", ("musique", "train")), ("musique_dev", ("musique", "dev"))):
        for row in sources.get(name, []):
            rows[(dataset, split, row["_id" if dataset == "hotpotqa" else "id"])] = row
    by_id = {}
    for r in records:
        by_id.setdefault((r.dataset, r.identifier), []).append(r)
    excluded_families = set()
    matched_sept = 0
    for dataset, identifier in sept_used:
        for r in by_id.get((dataset, identifier), []):
            matched_sept += 1
            excluded_families.add((r.dataset, labels[r.key]))
    stats = {"records": len(records), "september_ids": len(sept_used), "september_ids_matched": matched_sept,
             "excluded_families": len(excluded_families)}
    selection = {"exam": [], "train": []}
    exam_titles = set()
    skipped = {"exam": {"excluded_family": 0, "family_taken": 0, "family_full": 0},
               "train": {"excluded_family": 0, "family_taken": 0, "family_full": 0, "shares_exam_title": 0}}
    for role, split, targets in (("exam", exam_split, exam_targets), ("train", train_split, train_targets)):
        for dataset in ("musique", "hotpotqa"):
            want = targets.get(dataset, 0)
            pool = [r for r in records if r.dataset == dataset and r.source_split == split]
            pool.sort(key=lambda r: rank(seed, ALGORITHM, role, dataset, r.identifier))
            got = []
            for r in pool:
                if len(got) == want:
                    break
                fam = (r.dataset, labels[r.key])
                if fam in excluded_families:
                    skipped[role]["excluded_family"] += 1
                    continue
                if fam in family_role and family_role[fam] != role:
                    skipped[role]["family_taken"] += 1
                    continue
                if family_count[fam] >= caps[role][dataset]:
                    skipped[role]["family_full"] += 1
                    continue
                raw = rows[r.key]
                titles = supporting_titles(dataset, raw)
                if role == "train" and title_disjoint and exam_titles.intersection((dataset, t) for t in titles):
                    skipped[role]["shares_exam_title"] += 1
                    continue
                family_role[fam] = role
                family_count[fam] += 1
                if role == "exam":
                    exam_titles.update((dataset, t) for t in titles)
                got.append({"id": r.identifier, "dataset": dataset, "source_split": split, "question": r.question,
                            "answer": r.answer, "aliases": list(r.aliases),
                            "paragraphs": paragraphs_of(dataset, raw), "supporting_titles": titles,
                            "family_sha256": labels[r.key],
                            "question_sha256": digest(normalize_question(r.question).encode("utf-8")),
                            "source_record_sha256": r.source_record_sha256})
            if not allow_short:
                require(len(got) == want, f"Insufficient supply for {role}/{dataset}")
            stats.setdefault("supply", {})[f"{role}/{dataset}"] = {"wanted": want, "got": len(got)}
            selection[role].extend(got)
    stats["skipped"] = skipped
    return selection, stats


def training_order(train_rows, seed):
    """September v2 interleave: seeded rank within each dataset, then musique/hotpotqa round-robin."""
    ordered = {d: sorted([r["id"] for r in train_rows if r["dataset"] == d],
                         key=lambda i, d=d: rank(seed, ALGORITHM, "training-order", d, i))
               for d in ("musique", "hotpotqa")}
    out = []
    for position in range(max(len(v) for v in ordered.values())):
        for d in ("musique", "hotpotqa"):
            if position < len(ordered[d]):
                out.append(ordered[d][position])
    require(len(set(out)) == len(out), "Training identifiers repeat")
    return out


def probe_questions(train_rows, seed, per_dataset=10):
    out = []
    for d in ("musique", "hotpotqa"):
        ids = sorted([r["id"] for r in train_rows if r["dataset"] == d],
                     key=lambda i, d=d: rank(seed, ALGORITHM, "probe", d, i))
        out.extend((d, i) for i in ids[:per_dataset])
    return out


def manifest(selection, stats, *, seed, source_hashes, title_disjoint, train_split, exam_split):
    def rows(role):
        return [{"dataset": r["dataset"], "id": r["id"], "source_split": r["source_split"],
                 "question_sha256": r["question_sha256"], "source_record_sha256": r["source_record_sha256"],
                 "family_sha256": r["family_sha256"]} for r in selection[role]]
    body = {"algorithm": ALGORITHM, "family_algorithm": FAMILY_ALGORITHM, "sampling_seed": seed,
            "train_split": train_split, "exam_split": exam_split, "title_disjoint": title_disjoint,
            "source_sha256": source_hashes, "stats": stats,
            "counts": {role: {d: sum(1 for r in selection[role] if r["dataset"] == d) for d in ("hotpotqa", "musique")}
                       for role in ("train", "exam")},
            "train": rows("train"), "exam": rows("exam")}
    body["manifest_sha256"] = digest(encoded({k: v for k, v in body.items()}))
    return body


def check_disjoint(selection, sept_used):
    """Independent re-check of every disjointness claim; returns a dict of violation counts (all must be 0)."""
    train, exam = selection["train"], selection["exam"]
    ids = lambda rows: {(r["dataset"], r["id"]) for r in rows}
    fams = lambda rows: {(r["dataset"], r["family_sha256"]) for r in rows}
    qs = lambda rows: {(r["dataset"], r["question_sha256"]) for r in rows}
    titles = lambda rows: {(r["dataset"], t) for r in rows for t in r["supporting_titles"]}
    return {
        "train_exam_id_overlap": len(ids(train) & ids(exam)),
        "train_exam_family_overlap": len(fams(train) & fams(exam)),
        "train_exam_question_text_overlap": len(qs(train) & qs(exam)),
        "train_exam_supporting_title_overlap": len(titles(train) & titles(exam)),
        "september_id_overlap": len((ids(train) | ids(exam)) & set(sept_used)),
        "duplicate_ids_within_train": len(train) - len(ids(train)),
        "duplicate_ids_within_exam": len(exam) - len(ids(exam)),
    }


def finalize_after_screen(candidates, keep_ids, targets):
    """Take the first `targets[role][dataset]` kept candidates in their existing rank order.

    keep_ids: set of (dataset, id) the screen kept. Returns (selection, shortfalls) where shortfalls lists every
    (role, dataset) that has fewer kept candidates than its target.
    """
    out, shortfalls = {"exam": [], "train": []}, {}
    for role in ("exam", "train"):
        for dataset in ("musique", "hotpotqa"):
            kept = [r for r in candidates[role] if r["dataset"] == dataset and (dataset, r["id"]) in keep_ids]
            want = targets[role][dataset]
            if len(kept) < want:
                shortfalls[f"{role}/{dataset}"] = {"target": want, "kept": len(kept)}
            out[role].extend(kept[:want])
    return out, shortfalls
