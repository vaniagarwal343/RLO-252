"""Second question screen on the new sets (approved by the user 2026-11-22: prompt codex-002, batches of 10).

    .venv/bin/python -B scripts/screen2_sets.py screen     # Codex calls; resumable; pauses at a usage limit
    .venv/bin/python -B scripts/screen2_sets.py finalize   # rebuild the sets, run every check, write the manifest

Screened: every first-screen survivor (private/screen/001): the current sample and all spares. Questions are
shuffled into batches with SHUFFLE_SEED. Rebuild: for each role and dataset, the first candidates in the
first-screen rank order that both screens kept (that is the refill rule: spares in the same order the first sample
used; never from another split). Exam: up to 150 per dataset, every survivor kept, no cutting one dataset to match
the other; exit 3 without writing if the exam total would fall below 200. Training: exactly 120 + 120; exit 4
without writing if a dataset is short (more train-split candidates must then pass both screens).
"""
from __future__ import annotations

import collections
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

from rlo.data import codex_screen as S2  # noqa: E402
from rlo.data import families as F  # noqa: E402
from rlo.data import sampler as S  # noqa: E402
from rlo.data import screen as SC  # noqa: E402
from rlo.jsonlog import JsonlLog  # noqa: E402
from rlo.judges import codex as C  # noqa: E402
from rlo.ledger import CostLedger  # noqa: E402

SCREEN1 = ROOT / "private" / "screen" / "001"
EXT = ROOT / "private" / "screen" / "002-train-ext"   # more train-split candidates, only if training is short
EXT_TRAIN_TARGETS = {"hotpotqa": 210, "musique": 504}  # first run drew 210 / 440; 64 more MuSiQue = one screen-1 call
OUT = ROOT / "private" / "screen2" / "sets"
QDIR = ROOT / "private" / "data" / "questions"
CODEX_BIN = ROOT / "private" / "tools" / "codex" / "node_modules" / ".bin" / "codex"
BATCH = 10
SHUFFLE_SEED = 20261124
EXAM_MAX = 150
EXAM_FLOOR = 200
TRAIN_EXACT = 120


def judge():
    return C.CodexJudge(codex_bin=CODEX_BIN, model="gpt-6.2-sol", reasoning_effort="medium",
                        auth_master=Path.home() / ".rlo-codex" / "auth.json", log=JsonlLog(OUT / "codex_calls.jsonl"),
                        ledger=CostLedger(ROOT / "ledger" / "cost_ledger.jsonl"), stage="screen2",
                        timeout_s=900, work_root=ROOT / "private" / "codex_runs", path_prefix="/opt/homebrew/bin")


def survivors1():
    """First-screen survivors in candidate rank order: {role: [row, ...]}."""
    cand = json.loads((SCREEN1 / "candidates.json").read_text())
    keep = {json.loads(l)["id"] for l in (SCREEN1 / "decisions.jsonl").open() if json.loads(l)["decision"] == "keep"}
    if (EXT / "decisions.jsonl").exists():   # extension rows rank after every first-run row of their dataset
        ext = json.loads((EXT / "candidates.json").read_text())
        cand["train"] = cand["train"] + ext["train"]
        cand["stats"]["train_extension"] = ext["stats_note"]
        keep |= {json.loads(l)["id"] for l in (EXT / "decisions.jsonl").open() if json.loads(l)["decision"] == "keep"}
    return cand, {role: [r for r in cand[role] if f"{r['dataset']}:{r['id']}" in keep] for role in ("exam", "train")}


def key_of(role, r):
    return f"{role}|{r['dataset']}:{r['id']}"


def screen():
    OUT.mkdir(parents=True, exist_ok=True)
    _, surv = survivors1()
    rows = {key_of(role, r): r for role in ("exam", "train") for r in surv[role]}
    ids_path = OUT / "ids.json"
    if ids_path.exists():
        ids = json.loads(ids_path.read_text())
    else:
        ids = {}
    new = sorted(set(rows) - set(ids))
    if new:   # first run, or rows added by `extend`
        ids.update({k: C.opaque_case_id() for k in new})
        ids_path.write_text(json.dumps(ids, indent=1))
    order = sorted(rows)
    random.Random(SHUFFLE_SEED).shuffle(order)
    res_path = OUT / "verdicts.jsonl"
    done = {json.loads(l)["key"] for l in res_path.open()} if res_path.exists() else set()
    j = None
    for b in range(0, len(order), BATCH):
        chunk = order[b:b + BATCH]
        if all(k in done for k in chunk):
            continue
        chunk = [k for k in chunk if k not in done]
        j = j or judge()
        bid = f"screen2-sets-{b // BATCH:03d}" + ("" if not done else f"-r{len(done)}")
        items = [(ids[k], S2.make_item(rows[k]["question"], rows[k]["answer"], rows[k]["aliases"])) for k in chunk]
        res = S2.screen_batch(j, items, batch_id=bid)
        print(json.dumps({"batch": bid, "ok": res.ok, "error": res.error, "n": res.n_cases,
                          "s": round(res.seconds, 1)}), flush=True)
        if res.error == "usage_limit":
            print("usage limit: paused; rerun after reset", flush=True)
            return 2
        if res.ok:
            with res_path.open("a") as h:
                for k in chunk:
                    h.write(json.dumps({"key": k, "batch": bid, **res.verdicts[ids[k]]}) + "\n")
    got = {json.loads(l)["key"] for l in res_path.open()}
    missing = sorted(set(rows) - got)
    print(json.dumps({"screened": len(got), "of": len(rows), "missing": len(missing)}))
    return 0 if not missing else 1


def extend():
    """Draw more train-split candidates under the same sampler, seed and rules; run September's screen on the new
    tail only. The larger draw must reproduce the first draw exactly as a prefix."""
    if EXT.exists():
        raise SystemExit(f"{EXT} exists; not redrawing")
    cfg = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    local = json.loads((ROOT / "private" / "local_paths.json").read_text())
    q = cfg["questions"]
    expected = {f"{d}_{s}": q["datasets"][d][f"sha256_{s}"] for d in ("hotpotqa", "musique") for s in ("train", "dev")}
    sources, _ = S.load_raw((ROOT / local["raw_data_dir"]).resolve(), expected_sha256=expected)
    sept_used, _ = S.september_used((ROOT / local["september_root"]).resolve())
    import screen_and_sample as SS
    cand, stats = S.select(sources, seed=q["sampling_seed"], sept_used=sept_used, train_targets=EXT_TRAIN_TARGETS,
                           exam_targets=SS.CANDIDATES["exam"], title_disjoint=True,
                           max_per_family={"exam": {"musique": q["exam"]["max_per_family"]["musique"]}},
                           allow_short=True)
    first = json.loads((SCREEN1 / "candidates.json").read_text())
    ident = lambda rows: [(r["dataset"], r["id"]) for r in rows]
    if ident(cand["exam"]) != ident(first["exam"]):
        raise SystemExit("exam candidates differ from the first draw")
    for ds in ("hotpotqa", "musique"):
        old = [x for x in ident(first["train"]) if x[0] == ds]
        new = [x for x in ident(cand["train"]) if x[0] == ds]
        if new[:len(old)] != old:
            raise SystemExit(f"train/{ds}: larger draw is not a prefix extension of the first draw")
    first_ids = set(ident(first["train"]))
    tail = [r for r in cand["train"] if (r["dataset"], r["id"]) not in first_ids]
    EXT.mkdir(parents=True)
    note = {"targets": EXT_TRAIN_TARGETS, "supply": stats["supply"], "tail": collections.Counter(r["dataset"] for r in tail)}
    (EXT / "candidates.json").write_text(json.dumps({"train": tail, "stats_note": note}))
    items = [{"id": f"{r['dataset']}:{r['id']}", "dataset": r["dataset"], "role": "train", "question": r["question"],
              "reference_answer": r["answer"], "reference_aliases": r["aliases"]} for r in tail]
    prompt = (ROOT / "config" / "screen" / "question_screen.formal-002.txt").read_text(encoding="utf-8")
    decisions = SC.run_screen(items, prompt_text=prompt, cli_path=SS.CLI, out_dir=EXT / "calls",
                              log=JsonlLog(EXT / "calls.jsonl"))
    with (EXT / "decisions.jsonl").open("w") as handle:
        for d in decisions:
            handle.write(json.dumps(d) + "\n")
    kept = sum(d["decision"] == "keep" for d in decisions)
    print(json.dumps({"tail": dict(note["tail"]), "supply": stats["supply"], "screen1_kept": kept,
                      "screen1_categories": dict(collections.Counter(d["category"] for d in decisions
                                                                     if d["decision"] == "drop"))}, indent=1))
    return 0


def run_checks(final, cfg, local):
    """Every disjointness and family-cap check, as for the first sample. Returns (checks, source hashes)."""
    q = cfg["questions"]
    expected = {f"{d}_{s}": q["datasets"][d][f"sha256_{s}"] for d in ("hotpotqa", "musique") for s in ("train", "dev")}
    sources, hashes = S.load_raw((ROOT / local["raw_data_dir"]).resolve(), expected_sha256=expected)
    sept_used, _ = S.september_used((ROOT / local["september_root"]).resolve())
    checks = S.check_disjoint(final, sept_used)
    records = F.records_from_sources(sources)
    labels = F.family_labels(records)
    sept_fams = {(r.dataset, labels[r.key]) for r in records if (r.dataset, r.identifier) in sept_used}
    checks["september_family_overlap"] = len({(r["dataset"], r["family_sha256"]) for r in final["train"] + final["exam"]} & sept_fams)
    fam = collections.Counter((r["dataset"], r["family_sha256"]) for r in final["exam"])
    checks["exam_musique_families_over_cap"] = sum(1 for (d, _), n in fam.items() if d == "musique" and n > 2)
    checks["exam_hotpotqa_families_over_cap"] = sum(1 for (d, _), n in fam.items() if d == "hotpotqa" and n > 1)
    tfam = collections.Counter((r["dataset"], r["family_sha256"]) for r in final["train"])
    checks["train_families_over_cap"] = sum(1 for n in tfam.values() if n > 1)
    return checks, hashes


def finalize():
    cfg = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    local = json.loads((ROOT / "private" / "local_paths.json").read_text())
    cand, surv = survivors1()
    verdict = {json.loads(l)["key"]: json.loads(l) for l in (OUT / "verdicts.jsonl").open()}
    for role in ("exam", "train"):
        for r in surv[role]:
            if key_of(role, r) not in verdict:
                raise SystemExit(f"not screened: {key_of(role, r)}")
    old = {role: [json.loads(l) for l in (QDIR / f"{role}.jsonl").open()] for role in ("exam", "train")}
    old_ids = {role: {(r["dataset"], r["id"]) for r in old[role]} for role in old}
    final, counts, rates, flagged = {"exam": [], "train": []}, {}, {}, []
    for role in ("exam", "train"):
        for ds in ("hotpotqa", "musique"):
            pool = [r for r in surv[role] if r["dataset"] == ds]
            ok = [r for r in pool if verdict[key_of(role, r)]["decision"] == "keep"]
            in_sample = [r for r in pool if (ds, r["id"]) in old_ids[role]]
            want = EXAM_MAX if role == "exam" else TRAIN_EXACT
            take = ok[:want]
            final[role].extend(take)
            counts[f"{role}/{ds}"] = len(take)
            reasons = collections.Counter(verdict[key_of(role, r)]["reason"] for r in pool
                                          if verdict[key_of(role, r)]["decision"] == "flag")
            rates[f"{role}/{ds}"] = {
                "screened": len(pool), "kept": len(ok), "keep_rate": round(len(ok) / len(pool), 3),
                "flag_reasons": dict(reasons),
                "original_sample": {"n": len(in_sample),
                                    "flagged": sum(verdict[key_of(role, r)]["decision"] == "flag" for r in in_sample)},
                "refills_used": sum(1 for r in take if (ds, r["id"]) not in old_ids[role]),
                "spares_left": len(ok) - len(take)}
            if role == "exam":
                flagged += [{"dataset": ds, "id": r["id"], "question": r["question"], "gold": r["answer"],
                             "aliases": r["aliases"], "reason": verdict[key_of(role, r)]["reason"],
                             "note": verdict[key_of(role, r)]["note"], "in_original_sample": (ds, r["id"]) in old_ids[role]}
                            for r in pool if verdict[key_of(role, r)]["decision"] == "flag"]
    report = {"counts": counts, "exam_total": counts["exam/hotpotqa"] + counts["exam/musique"],
              "train_total": counts["train/hotpotqa"] + counts["train/musique"], "rates": rates,
              "shuffle_seed": SHUFFLE_SEED, "batch_size": BATCH, "prompt_sha256": S2.prompt_sha256()}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    (OUT / "flagged_exam.json").write_text(json.dumps(flagged, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1))
    if report["exam_total"] < EXAM_FLOOR:
        print(f"STOP: exam total {report['exam_total']} < {EXAM_FLOOR}; nothing written")
        return 3
    short = {f"train/{d}": counts[f"train/{d}"] for d in ("hotpotqa", "musique") if counts[f"train/{d}"] < TRAIN_EXACT}
    if short:
        print(f"STOP: training short {short}; more train-split candidates must pass both screens; nothing written")
        return 4
    checks, hashes = run_checks(final, cfg, local)
    if any(checks.values()):
        raise SystemExit(f"DISJOINTNESS CHECK FAILED: {checks}; nothing written")
    q = cfg["questions"]
    backup = QDIR / "before_screen2"
    backup.mkdir(exist_ok=True)
    for role in ("train", "exam"):
        shutil.copyfile(QDIR / f"{role}.jsonl", backup / f"{role}.jsonl")
        with (QDIR / f"{role}.jsonl").open("w", encoding="utf-8") as handle:
            for row in final[role]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    man_path = ROOT / "config" / "questions.manifest.json"
    prev = json.loads(man_path.read_text())
    man = S.manifest(final, cand["stats"], seed=q["sampling_seed"], source_hashes=hashes, title_disjoint=True,
                     train_split="train", exam_split="dev")
    man.update({"status": "screened_twice_fixed", "screen": prev["screen"],
                "screen2": {"prompt": "config/screen/question_screen2.codex-002.txt", "prompt_sha256": S2.prompt_sha256(),
                            "model": "gpt-6.2-sol", "effort": "medium", "batch_size": BATCH,
                            "shuffle_seed": SHUFFLE_SEED, "rates": rates},
                "checks": checks, "max_per_family": prev["max_per_family"],
                "fixed": "no question is added or removed after this point (user, 2026-11-22)"})
    man_path.write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"written": man["counts"], "checks": checks}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit({"screen": screen, "extend": extend, "finalize": finalize}[sys.argv[1]]())
