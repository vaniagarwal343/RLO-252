import importlib.util
from pathlib import Path

import pytest

from rlo.data import families as F
from rlo.data import sampler as S



def hp(i, titles=("A", "B"), q=None):
    return {"_id": f"h{i}", "question": q or f"hotpot question {i}?", "answer": f"ans{i}",
            "supporting_facts": [[titles[0], 0], [titles[1], 0]],
            "context": [[titles[0], [f"{titles[0]} s1.", " s2."]], [titles[1], [f"{titles[1]} s1."]],
                        [f"D{i}", ["distractor."]]]}


def mq(i, comps, titles=("X", "Y")):
    return {"id": f"2hop__{'_'.join(map(str, comps))}__{i}", "question": f"musique question {i}?", "answer": f"m{i}",
            "answer_aliases": [f"alias{i}"], "answerable": True,
            "question_decomposition": [{"id": c, "question": f"sub {c}", "answer": f"a{c}"} for c in comps],
            "paragraphs": [{"idx": 0, "title": titles[0], "paragraph_text": "p0", "is_supporting": True},
                           {"idx": 1, "title": titles[1], "paragraph_text": "p1", "is_supporting": True},
                           {"idx": 2, "title": f"Z{i}", "paragraph_text": "p2", "is_supporting": False}]}


def sources():
    return {
        "hotpotqa_train": [hp(i, titles=(f"T{i}", f"U{i}")) for i in range(30)] + [hp(99, titles=("E0", "W"))],
        "hotpotqa_dev": [hp(100 + i, titles=(f"E{i}", f"F{i}")) for i in range(10)],
        "musique_train": [mq(i, (1000 + i, 2000 + i), titles=(f"M{i}", f"N{i}")) for i in range(30)]
                         + [mq(98, (5000, 7777), titles=("Q", "R"))],
        "musique_dev": [mq(200 + i, (5000 + i, 6000 + i), titles=(f"G{i}", f"H{i}")) for i in range(10)],
    }


def test_select_counts_disjoint_and_deterministic():
    src = sources()
    sept = {("musique", src["musique_dev"][0]["id"])}  # its component 5000 is shared with train mq(98)
    sel, stats = S.select(src, seed=7, sept_used=sept, train_targets={"hotpotqa": 5, "musique": 5},
                          exam_targets={"hotpotqa": 3, "musique": 3})
    assert len(sel["train"]) == 10 and len(sel["exam"]) == 6
    assert all(r["source_split"] == "train" for r in sel["train"]) and all(r["source_split"] == "dev" for r in sel["exam"])
    chk = S.check_disjoint(sel, sept)
    assert all(v == 0 for v in chk.values()), chk
    ids = {r["id"] for r in sel["train"] + sel["exam"]}
    assert src["musique_dev"][0]["id"] not in ids
    assert stats["september_ids_matched"] == 1
    sel2, _ = S.select(src, seed=7, sept_used=sept, train_targets={"hotpotqa": 5, "musique": 5},
                       exam_targets={"hotpotqa": 3, "musique": 3})
    assert sel2 == sel


def test_september_family_excludes_related_train_question():
    src = sources()
    sept = {("musique", src["musique_dev"][0]["id"])}
    # musique_train has 31 rows; mq(98) shares component 5000 with the September question, so only 30 are eligible
    with pytest.raises(F.DataError):
        S.select(src, seed=1, sept_used=sept, train_targets={"hotpotqa": 0, "musique": 31},
                 exam_targets={"hotpotqa": 0, "musique": 0})
    sel, _ = S.select(src, seed=1, sept_used=sept, train_targets={"hotpotqa": 0, "musique": 30},
                      exam_targets={"hotpotqa": 0, "musique": 0})
    assert "2hop__5000_7777__98" not in {r["id"] for r in sel["train"]}


def test_title_disjointness_switch():
    src = sources()
    # hp(99) shares supporting title "E0" with exam candidate hp(100); force all exam hotpot in by asking for 10
    sel, stats = S.select(src, seed=3, sept_used=set(), train_targets={"hotpotqa": 30, "musique": 0},
                          exam_targets={"hotpotqa": 10, "musique": 0}, title_disjoint=True)
    assert "h99" not in {r["id"] for r in sel["train"]}
    assert stats["skipped"]["train"]["shares_exam_title"] == 1
    with pytest.raises(F.DataError):
        S.select(src, seed=3, sept_used=set(), train_targets={"hotpotqa": 31, "musique": 0},
                 exam_targets={"hotpotqa": 10, "musique": 0}, title_disjoint=True)
    sel, _ = S.select(src, seed=3, sept_used=set(), train_targets={"hotpotqa": 31, "musique": 0},
                      exam_targets={"hotpotqa": 10, "musique": 0}, title_disjoint=False)
    assert "h99" in {r["id"] for r in sel["train"]}


def test_records_carry_paragraphs_and_answers():
    src = sources()
    sel, _ = S.select(src, seed=5, sept_used=set(), train_targets={"hotpotqa": 2, "musique": 2},
                      exam_targets={"hotpotqa": 1, "musique": 1})
    h = next(r for r in sel["train"] if r["dataset"] == "hotpotqa")
    assert h["paragraphs"][0]["text"].endswith(" s1. s2.") and h["paragraphs"][0]["is_supporting"]
    assert len(h["paragraphs"]) == 3 and h["aliases"] == []
    m = next(r for r in sel["train"] if r["dataset"] == "musique")
    assert m["aliases"] and len(m["paragraphs"]) == 3 and len(m["supporting_titles"]) == 2
    assert len(h["question_sha256"]) == 64 and len(h["source_record_sha256"]) == 64


def test_training_order_interleaves_and_depends_on_seed():
    src = sources()
    sel, _ = S.select(src, seed=5, sept_used=set(), train_targets={"hotpotqa": 8, "musique": 8},
                      exam_targets={"hotpotqa": 0, "musique": 0})
    o1 = S.training_order(sel["train"], 11)
    o2 = S.training_order(sel["train"], 12)
    assert sorted(o1) == sorted(r["id"] for r in sel["train"]) and o1 != o2
    assert S.training_order(sel["train"], 11) == o1
    ds = {r["id"]: r["dataset"] for r in sel["train"]}
    for b in range(2):
        batch = o1[b * 8:(b + 1) * 8]
        assert sum(ds[i] == "musique" for i in batch) == 4


def test_probe_questions():
    src = sources()
    sel, _ = S.select(src, seed=5, sept_used=set(), train_targets={"hotpotqa": 12, "musique": 12},
                      exam_targets={"hotpotqa": 0, "musique": 0})
    p = S.probe_questions(sel["train"], 1, per_dataset=10)
    assert len(p) == 20 and len(set(p)) == 20


def test_manifest_has_no_question_text():
    src = sources()
    sel, stats = S.select(src, seed=5, sept_used=set(), train_targets={"hotpotqa": 2, "musique": 2},
                          exam_targets={"hotpotqa": 1, "musique": 1})
    m = S.manifest(sel, stats, seed=5, source_hashes={}, title_disjoint=True, train_split="train", exam_split="dev")
    text = str(m)
    assert "question 0" not in text and "hotpot question" not in text and "musique question" not in text
    assert m["counts"]["train"] == {"hotpotqa": 2, "musique": 2}
