"""Blind hand-label sheet: 300 exam answers, no arm / seed / condition / model / judge verdict visible.

build_sheet() selects answers (default: equal allocation over the 8 training groups, seeded), gives each an
opaque random item_id, shuffles, and splits the data into a CSV for the labeler and a private key file that
maps item_id back to everything else. read_labels() validates a filled sheet and joins it to the key.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import secrets
from pathlib import Path

GROUPS = ("exa", "serper", "perplexity", "keenable", "parallel", "no_search", "offline_pool", "base")
SHEET_COLUMNS = ("item_id", "question", "reference_answer", "accepted_aliases", "candidate_answer", "label", "notes")
LABELS = ("correct", "incorrect", "unsure")
REQUIRED = ("answer_id", "training_group", "question", "reference_answer", "aliases", "candidate_answer")


class SheetError(ValueError):
    pass


def _rank(seed, *parts):
    return hashlib.sha256(json.dumps([seed, *parts]).encode()).hexdigest()


def allocation(n, groups, seed):
    base, extra = divmod(n, len(groups))
    order = sorted(groups, key=lambda g: _rank(seed, "alloc", g))
    return {g: base + (1 if i < extra else 0) for i, g in enumerate(order)}


def build_sheet(answers, *, n=300, seed, groups=GROUPS, token=secrets.token_hex):
    answers = list(answers)
    for a in answers:
        missing = [k for k in REQUIRED if k not in a]
        if missing:
            raise SheetError("answer row missing fields: " + ", ".join(missing))
    if len({a["answer_id"] for a in answers}) != len(answers):
        raise SheetError("duplicate answer_id")
    alloc = allocation(n, groups, seed)
    chosen = []
    for g in groups:
        pool = sorted((a for a in answers if a["training_group"] == g), key=lambda a: _rank(seed, "pick", a["answer_id"]))
        if len(pool) < alloc[g]:
            raise SheetError(f"group {g} has {len(pool)} answers, needs {alloc[g]}")
        chosen.extend(pool[: alloc[g]])
    chosen.sort(key=lambda a: _rank(seed, "order", a["answer_id"]))
    sheet, key, used = [], [], set()
    for a in chosen:
        item_id = token(6)
        while item_id in used:
            item_id = token(6)
        used.add(item_id)
        sheet.append({"item_id": item_id, "question": a["question"], "reference_answer": a["reference_answer"],
                      "accepted_aliases": " | ".join(a["aliases"] or []), "candidate_answer": a["candidate_answer"] or "",
                      "label": "", "notes": ""})
        key.append({"item_id": item_id, **{k: v for k, v in a.items()}})
    return sheet, key, {"n": len(sheet), "seed": seed, "allocation": alloc}


def write_sheet(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_key(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_labels(sheet_path, key_path):
    with Path(key_path).open(encoding="utf-8") as handle:
        key = {row["item_id"]: row for row in map(json.loads, handle)}
    out, problems = [], []
    with Path(sheet_path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SHEET_COLUMNS:
            raise SheetError("sheet columns were changed")
        seen = set()
        for line, row in enumerate(reader, start=2):
            item = row["item_id"].strip()
            label = row["label"].strip().lower()
            if item not in key or item in seen:
                problems.append(f"line {line}: unknown or repeated item_id")
                continue
            seen.add(item)
            if label and label not in LABELS:
                problems.append(f"line {line}: label must be one of {', '.join(LABELS)} or blank")
                continue
            out.append({**key[item], "human_label": label or None, "human_notes": row["notes"].strip() or None})
    if problems:
        raise SheetError("; ".join(problems))
    missing = set(key) - {r["item_id"] for r in out}
    return out, {"labelled": sum(1 for r in out if r["human_label"]), "blank": sum(1 for r in out if not r["human_label"]),
                 "missing_rows": len(missing)}


# ----- decision 15a: calibration sheet from September's exam answers -----
P_BANDS = ((0.0, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 0.99), (0.99, 1.0000001))


def band_of(p):
    for i, (lo, hi) in enumerate(P_BANDS):
        if lo <= p < hi:
            return i
    raise SheetError("probability outside [0, 1]")


def build_calibration_sheet(answers, *, seed, per_cell=10, token=secrets.token_hex):
    """answers: rows with answer_id, model_version, p_chosen (Jev) and the question/answer fields.

    Allocation: model_version x probability band, `per_cell` each. A short cell gives its shortfall to the same
    model version's other bands, lowest-probability band first (those decide the threshold). The labeler never
    sees model version, condition, band or any judge verdict.
    """
    answers = list(answers)
    versions = sorted({a["model_version"] for a in answers})
    chosen = []
    for v in versions:
        pools = {b: sorted((a for a in answers if a["model_version"] == v and band_of(a["p_chosen"]) == b),
                           key=lambda a: _rank(seed, "cal", a["answer_id"])) for b in range(len(P_BANDS))}
        take = {b: min(per_cell, len(pools[b])) for b in pools}
        short = per_cell * len(P_BANDS) - sum(take.values())
        for b in sorted(pools):                       # lowest-probability band first
            extra = min(short, len(pools[b]) - take[b])
            take[b] += extra
            short -= extra
        if short:
            raise SheetError(f"model version {v} has too few answers for {per_cell * len(P_BANDS)} items")
        for b in pools:
            chosen.extend(pools[b][: take[b]])
    rows = [{**a, "training_group": a["model_version"]} for a in chosen]
    sheet, key, meta = _finish(rows, seed, token)
    meta["allocation"] = {v: {f"{lo:.2f}-{min(hi, 1):.2f}": sum(1 for r in chosen if r["model_version"] == v
                                                                and band_of(r["p_chosen"]) == b)
                              for b, (lo, hi) in enumerate(P_BANDS)} for v in versions}
    return sheet, key, meta


def _finish(rows, seed, token):
    rows = sorted(rows, key=lambda a: _rank(seed, "order", a["answer_id"]))
    sheet, key, used = [], [], set()
    for a in rows:
        item_id = token(6)
        while item_id in used:
            item_id = token(6)
        used.add(item_id)
        sheet.append({"item_id": item_id, "question": a["question"], "reference_answer": a["reference_answer"],
                      "accepted_aliases": " | ".join(a["aliases"] or []), "candidate_answer": a["candidate_answer"] or "",
                      "label": "", "notes": ""})
        key.append({"item_id": item_id, **a})
    return sheet, key, {"n": len(sheet), "seed": seed}


# ----- decision 15b: post-exam adjudication of Jev-Codex disagreements -----
def build_disagreement_sheet(answers, *, seed, cap=200, groups=GROUPS, token=secrets.token_hex):
    """Only rows where Jev's choice differs from Codex's verdict; equal allocation over the 8 groups up to `cap`.
    A group with fewer disagreements than its share contributes all it has; the rest is NOT backfilled, so the
    sample stays equal across groups (the shortfall is reported)."""
    rows = [a for a in answers if a.get("codex_verdict") and a["jev_choice"] != a["codex_verdict"]]
    share = cap // len(groups)
    chosen, shortfall = [], {}
    for g in groups:
        pool = sorted((a for a in rows if a["training_group"] == g), key=lambda a: _rank(seed, "dis", a["answer_id"]))
        chosen.extend(pool[:share])
        if len(pool) < share:
            shortfall[g] = share - len(pool)
    sheet, key, meta = _finish(chosen, seed, token)
    meta.update({"disagreements_available": len(rows), "per_group_share": share, "shortfall": shortfall})
    return sheet, key, meta


# ----- calibration set for model opinions (no human labelling) -----
MODEL_SHEET_COLUMNS = ("id", "question", "gold_answer", "aliases", "model_answer")
CHAT_OPINION_SOURCE = "Fable 5.2 (chat), third model opinion"


def write_model_review_sheet(key_rows, path):
    """Exactly five columns, nothing that reveals model version, condition or any judge's verdict."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MODEL_SHEET_COLUMNS)
        writer.writeheader()
        for r in key_rows:
            writer.writerow({"id": r["item_id"], "question": r["question"], "gold_answer": r["reference_answer"],
                             "aliases": " | ".join(r.get("aliases") or []), "model_answer": r["candidate_answer"] or ""})


def read_model_opinions(path, *, valid_ids, source=CHAT_OPINION_SOURCE):
    """CSV of id,label returned by the user from a chat with Fable 5.2. Recorded as a model opinion, never as human."""
    out, problems = {}, []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        cols = [c.strip().lower() for c in (reader.fieldnames or [])]
        if cols[:2] != ["id", "label"]:
            raise SheetError("expected columns: id,label")
        for line, row in enumerate(reader, start=2):
            rid = (row.get("id") or row.get("ID") or "").strip()
            label = (row.get("label") or row.get("LABEL") or "").strip().lower()
            if rid not in valid_ids or rid in out:
                problems.append(f"line {line}: unknown or repeated id")
            elif label not in ("correct", "incorrect", "needs_review", "unsure"):
                problems.append(f"line {line}: unexpected label")
            else:
                out[rid] = {"label": label, "source": source}
    if problems:
        raise SheetError("; ".join(problems[:10]))
    return out
