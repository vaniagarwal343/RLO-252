import csv
import json
import re
from collections import Counter

import pytest

from rlo.labeling import sheet as S

META_WORDS = ("exa", "serper", "perplexity", "keenable", "parallel", "no_search", "offline_pool", "base",
              "seed", "trained", "jev", "codex")


def answers(per_group=100):
    rows = []
    for g in S.GROUPS:
        for i in range(per_group):
            rows.append({"answer_id": f"{g}:{i}", "training_group": g, "seed": i % 3, "condition": "keenable",
                         "model_label": f"{g}-s{i % 3}", "dataset": "hotpotqa", "question_id": f"q{i}",
                         "question": f"Question number {i}?", "reference_answer": f"Answer {i}",
                         "aliases": [f"Alt {i}"], "candidate_answer": f"Answer {i}",
                         "jev": {"choice": "correct", "p": 0.99}, "codex": None})
    return rows


def test_allocation_and_determinism():
    sheet, key, meta = S.build_sheet(answers(), seed=42)
    assert len(sheet) == 300 and len(key) == 300
    groups = Counter(k["training_group"] for k in key)
    assert sorted(groups.values()) == [37] * 4 + [38] * 4 and set(groups) == set(S.GROUPS)
    sheet2, key2, _ = S.build_sheet(answers(), seed=42)
    assert [k["answer_id"] for k in key2] == [k["answer_id"] for k in key]
    _, key3, _ = S.build_sheet(answers(), seed=43)
    assert [k["answer_id"] for k in key3] != [k["answer_id"] for k in key]


def test_sheet_is_blind(tmp_path):
    sheet, key, _ = S.build_sheet(answers(), seed=1)
    path = tmp_path / "sheet.csv"
    S.write_sheet(sheet, path)
    text = path.read_text(encoding="utf-8-sig")
    header = text.splitlines()[0].split(",")
    assert tuple(header) == S.SHEET_COLUMNS
    low = text.lower()
    for word in META_WORDS:
        assert not re.search(r"\b" + re.escape(word) + r"\b", low), word
    assert all(re.fullmatch(r"[0-9a-f]{12}", r["item_id"]) for r in sheet)
    assert len({r["item_id"] for r in sheet}) == 300
    # order is not grouped by arm
    first_groups = [next(k["training_group"] for k in key if k["item_id"] == r["item_id"]) for r in sheet[:16]]
    assert len(set(first_groups)) > 3


def test_key_file_private_and_complete(tmp_path):
    sheet, key, _ = S.build_sheet(answers(), seed=1)
    S.write_key(key, tmp_path / "key.jsonl")
    assert (tmp_path / "key.jsonl").stat().st_mode & 0o777 == 0o600
    rows = [json.loads(l) for l in (tmp_path / "key.jsonl").read_text().splitlines()]
    assert {r["item_id"] for r in rows} == {r["item_id"] for r in sheet}
    with pytest.raises(FileExistsError):
        S.write_key(key, tmp_path / "key.jsonl")


def test_read_labels_round_trip_and_validation(tmp_path):
    sheet, key, _ = S.build_sheet(answers(), seed=1)
    S.write_key(key, tmp_path / "key.jsonl")
    for i, r in enumerate(sheet):
        r["label"] = ["correct", "Incorrect", "unsure", ""][i % 4]
    S.write_sheet(sheet, tmp_path / "filled.csv")
    rows, stats = S.read_labels(tmp_path / "filled.csv", tmp_path / "key.jsonl")
    assert stats == {"labelled": 225, "blank": 75, "missing_rows": 0}
    assert all(r["training_group"] in S.GROUPS for r in rows)
    sheet[0]["label"] = "probably"
    S.write_sheet(sheet, tmp_path / "bad.csv")
    with pytest.raises(S.SheetError):
        S.read_labels(tmp_path / "bad.csv", tmp_path / "key.jsonl")
    sheet[0]["label"] = "correct"
    sheet[1]["item_id"] = "deadbeef0000"
    S.write_sheet(sheet, tmp_path / "bad2.csv")
    with pytest.raises(S.SheetError):
        S.read_labels(tmp_path / "bad2.csv", tmp_path / "key.jsonl")


def test_insufficient_group_and_missing_fields():
    rows = [a for a in answers() if not (a["training_group"] == "base" and int(a["answer_id"].split(":")[1]) > 10)]
    with pytest.raises(S.SheetError):
        S.build_sheet(rows, seed=1)
    with pytest.raises(S.SheetError):
        S.build_sheet([{"answer_id": "x"}], seed=1)


def cal_answers():
    rows, i = [], 0
    for v in ("original", "trained-none", "trained-exa", "trained-serper", "trained-pplx"):
        for p, n in ((0.6, 4), (0.75, 30), (0.85, 30), (0.92, 30), (0.97, 40), (0.995, 300)):
            for _ in range(n):
                rows.append({"answer_id": f"a{i}", "model_version": v, "p_chosen": p, "question": f"Question {i}?",
                             "reference_answer": f"Ref {i}", "aliases": [], "candidate_answer": f"Cand {i}",
                             "condition": "keenable", "jev_choice": "correct"})
                i += 1
    return rows


def test_calibration_allocation_and_blindness(tmp_path):
    sheet, key, meta = S.build_calibration_sheet(cal_answers(), seed=5)
    assert len(sheet) == 300 and len({r["item_id"] for r in sheet}) == 300
    for v, bands in meta["allocation"].items():
        assert sum(bands.values()) == 60
        assert bands["0.00-0.70"] == 4 and bands["0.70-0.80"] == 16    # shortfall of 6 went to the next-lowest band
    S.write_sheet(sheet, tmp_path / "cal.csv")
    low = (tmp_path / "cal.csv").read_text(encoding="utf-8-sig").lower()
    for word in ("trained", "original", "keenable", "jev", "0.995", "correct"):
        assert word not in low, word


def test_disagreement_sheet_equal_no_backfill():
    rows = []
    for g in S.GROUPS:
        n = 10 if g == "base" else 40
        for i in range(n):
            rows.append({"answer_id": f"{g}{i}", "training_group": g, "jev_choice": "correct",
                         "codex_verdict": "incorrect", "question": "Q?", "reference_answer": "R", "aliases": [],
                         "candidate_answer": "C"})
        rows.append({"answer_id": f"{g}agree", "training_group": g, "jev_choice": "correct", "codex_verdict": "correct",
                     "question": "Q?", "reference_answer": "R", "aliases": [], "candidate_answer": "C"})
    sheet, key, meta = S.build_disagreement_sheet(rows, seed=1)
    assert len(sheet) == 7 * 25 + 10 and meta["shortfall"] == {"base": 15}
    assert all(k["jev_choice"] != k["codex_verdict"] for k in key)


def test_model_review_sheet_has_exactly_five_columns(tmp_path):
    sheet, key, _ = S.build_calibration_sheet(cal_answers(), seed=5)
    S.write_model_review_sheet(key, tmp_path / "s.csv")
    rows = list(csv.reader((tmp_path / "s.csv").open(encoding="utf-8")))
    assert tuple(rows[0]) == S.MODEL_SHEET_COLUMNS and len(rows) == 301
    assert all(len(r) == 5 for r in rows)


def test_chat_opinions_recorded_as_fable_5_2_model_not_human(tmp_path):
    ids = {"aaa111bbb222", "ccc333ddd444"}
    (tmp_path / "back.csv").write_text("id,label\naaa111bbb222,correct\nccc333ddd444,Incorrect\n")
    got = S.read_model_opinions(tmp_path / "back.csv", valid_ids=ids)
    assert got["ccc333ddd444"] == {"label": "incorrect", "source": "Fable 5.2 (chat), third model opinion"}
    (tmp_path / "bad.csv").write_text("id,label\nzzz,correct\n")
    with pytest.raises(S.SheetError):
        S.read_model_opinions(tmp_path / "bad.csv", valid_ids=ids)
