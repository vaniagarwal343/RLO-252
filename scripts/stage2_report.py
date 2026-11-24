"""Stage 2 tables from the judged probe/compare answers and the calibration grades.

    .venv/bin/python -B scripts/stage2_report.py > runs/stage2/report.json
Scores: Codex (grader of record), Jev, normalized exact match (EM). Every Stage 2 answer was answered, so no
unanswered-attempt rule is exercised here. Codex `needs_review` counts as not correct and is reported separately
(user decision 2026-11-22). Jev `needs_review` is treated the same way (my choice; not from September or the user).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import stage2_judge as SJ  # noqa: E402
from rlo.labeling.sheet import CHAT_OPINION_SOURCE, read_model_opinions  # noqa: E402

J = ROOT / "runs" / "stage2" / "judging"
CAL = ROOT / "private" / "labels" / "calibration"


def rows(path):
    return [json.loads(l) for l in Path(path).open()] if Path(path).exists() else []


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def codex_by_uid():
    out = {}
    val = json.loads((J / "codex_validation.json").read_text())
    for cid, aid in val["attempt_ids"].items():
        out[aid if "|" in aid else f"probe|{aid}"] = val["single_verdicts"].get(cid)
    for r in rows(J / "codex_rest.jsonl"):
        out[r["uid"]] = r["verdict"]
    return out


def scores():
    jev = {g.get("uid") or f"{g['source']}|{g['attempt_id']}": g for g in rows(J / "jev.jsonl")}
    codex = codex_by_uid()
    out = {}
    for r in SJ.answers():
        g = jev.get(r["uid"], {})
        choice = (g.get("jev") or {}).get("choice")
        verdict = codex.get(r["uid"])
        out[r["uid"]] = {"row": r, "tool": r.get("condition") or r.get("arm"), "codex_verdict": verdict,
                         "jev_choice": choice, "em": bool(g.get("exact_match")),
                         "codex": None if verdict is None else float(verdict == "correct"),
                         "jev": None if choice is None else float(choice == "correct")}
    return out


def batched_vs_sequential(sc):
    out = {}
    for cond in ("no_search", "keenable"):
        seq = {v["row"]["question_id"]: v for v in sc.values() if v["row"]["source"] == f"compare:{cond}_sequential"}
        bat = {v["row"]["question_id"]: v for v in sc.values() if v["row"]["source"] == f"compare:{cond}_batched"}
        qs = sorted(set(seq) & set(bat))
        rec = {"questions": len(qs),
               "answers_differ_raw": sum(seq[q]["row"]["answer"] != bat[q]["row"]["answer"] for q in qs),
               "answers_differ_normalized": sum(SJ.normalize(seq[q]["row"]["answer"]) != SJ.normalize(bat[q]["row"]["answer"])
                                                for q in qs),
               "searches_per_attempt": {"sequential": sum(seq[q]["row"]["searches"] for q in qs) / len(qs),
                                        "batched": sum(bat[q]["row"]["searches"] for q in qs) / len(qs)}}
        for score in ("codex", "jev", "em"):
            pairs = [(seq[q][score], bat[q][score]) for q in qs if seq[q][score] is not None and bat[q][score] is not None]
            b = sum(1 for s, t in pairs if s == 1 and t == 0)
            c = sum(1 for s, t in pairs if s == 0 and t == 1)
            rec[score] = {"pairs": len(pairs), "accuracy_sequential": sum(s for s, _ in pairs) / len(pairs) if pairs else None,
                          "accuracy_batched": sum(t for _, t in pairs) / len(pairs) if pairs else None,
                          "seq_right_batch_wrong": b, "seq_wrong_batch_right": c, "mcnemar_exact_p": mcnemar_exact(b, c)}
        out[cond] = rec
    return out


def agreement(sc):
    def pair_stats(items):
        res = {}
        for a, b in (("codex", "jev"), ("codex", "em"), ("jev", "em")):
            both = [(i[a], i[b]) for i in items if i[a] is not None and i[b] is not None]
            res[f"{a}_vs_{b}"] = {"n": len(both), "agree": sum(1 for x, y in both if x == y),
                                  "rate": (sum(1 for x, y in both if x == y) / len(both)) if both else None}
        res["accuracy"] = {s: (sum(i[s] for i in items if i[s] is not None) / max(1, sum(1 for i in items if i[s] is not None)))
                           for s in ("codex", "jev", "em")}
        res["codex_needs_review"] = sum(1 for i in items if i["codex_verdict"] == "needs_review")
        res["jev_needs_review"] = sum(1 for i in items if i["jev_choice"] == "needs_review")
        res["n"] = len(items)
        return res
    by_tool = defaultdict(list)
    for v in sc.values():
        by_tool[v["tool"]].append(v)
    return {"all": pair_stats(list(sc.values())), "by_tool": {t: pair_stats(v) for t, v in sorted(by_tool.items())}}


def calibration():
    key = {k["item_id"]: k for k in rows(CAL / "key.jsonl")}
    codex = {r["uid"]: r["verdict"] for r in rows(J / "codex_calibration.jsonl")}
    chat = {}
    chat_path = CAL / "fable_5_2_labels.csv"   # the user's returned CSV (id,label): Fable 5.2 (chat), third model opinion
    if chat_path.exists():
        chat = {i: v["label"] for i, v in read_model_opinions(chat_path, valid_ids=set(key)).items()}
    judges = {"codex_sol": codex, "jev_september_run": {i: k["jev_choice"] for i, k in key.items()},
              "claude_september": {i: k["claude_verdict"] for i, k in key.items()}}
    if chat:
        judges["fable_5_2_chat_third_opinion"] = chat
    names = list(judges)
    pairs = {}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = judges[names[x]], judges[names[y]]
            ids = [i for i in key if a.get(i) and b.get(i)]
            pairs[f"{names[x]}_vs_{names[y]}"] = {"n": len(ids), "agree": sum(a[i] == b[i] for i in ids)}
    split = sorted(i for i in key if len({judges[n].get(i) for n in names if judges[n].get(i)}) > 1)
    return {"items": len(key), "graded": {n: sum(1 for i in key if judges[n].get(i)) for n in names},
            "verdict_counts": {n: dict(Counter(judges[n].get(i) for i in key)) for n in names},
            "pairwise": pairs, "split_items": len(split), "split_item_ids": split,
            "third_opinion_source": CHAT_OPINION_SOURCE,
            "third_opinion_labels": "received" if chat else "not yet received",
            "codex_needs_review_rule": "counted as not correct; reported separately (user decision 2026-11-22)"}


def main():
    sc = scores()
    print(json.dumps({"batched_vs_sequential": batched_vs_sequential(sc), "agreement_probe_and_compare": agreement(sc),
                      "calibration": calibration()}, indent=1))


if __name__ == "__main__":
    main()
