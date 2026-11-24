"""RLO-252 final exam size (user, 2026-11-22): 126 HotpotQA + 126 MuSiQue; training unchanged at 120 + 120.

    .venv/bin/python -B scripts/finalize_rlo252.py
HotpotQA keeps the first 126 exam questions in the seeded first-screen rank order (no question is read or picked);
the rest are dropped. MuSiQue and training are unchanged. Every disjointness and family-cap check is rerun before
anything is written; the previous files go to private/data/questions/before_rlo252/.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

import screen2_sets as X  # noqa: E402
from rlo.data import sampler as S  # noqa: E402

PER_DATASET = 126


def main():
    cfg = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    local = json.loads((ROOT / "private" / "local_paths.json").read_text())
    cur = {role: [json.loads(l) for l in (X.QDIR / f"{role}.jsonl").open()] for role in ("exam", "train")}
    _, surv = X.survivors1()
    rank = {r["id"]: i for i, r in enumerate(r for r in surv["exam"] if r["dataset"] == "hotpotqa")}
    hp = [r for r in cur["exam"] if r["dataset"] == "hotpotqa"]
    mq = [r for r in cur["exam"] if r["dataset"] == "musique"]
    if len(hp) != 150 or len(mq) != PER_DATASET or [rank[r["id"]] for r in hp] != sorted(rank[r["id"]] for r in hp):
        raise SystemExit("unexpected starting state: expected 150 HotpotQA in rank order and 126 MuSiQue")
    keep_hp, dropped = hp[:PER_DATASET], hp[PER_DATASET:]
    final = {"exam": [r for r in cur["exam"] if r["dataset"] == "musique" or r in keep_hp],   # stored order kept
             "train": cur["train"]}
    checks, hashes = X.run_checks(final, cfg, local)
    counts = {role: {d: sum(r["dataset"] == d for r in final[role]) for d in ("hotpotqa", "musique")} for role in final}
    print(json.dumps({"counts": counts, "checks": checks, "dropped_hotpotqa_rank_positions": [rank[r["id"]] for r in dropped]},
                     indent=1))
    if any(checks.values()) or counts != {"exam": {"hotpotqa": 126, "musique": 126}, "train": {"hotpotqa": 120, "musique": 120}}:
        raise SystemExit("CHECK FAILED; nothing written")
    backup = X.QDIR / "before_rlo252"
    backup.mkdir(exist_ok=False)
    for role in ("exam", "train"):
        shutil.copyfile(X.QDIR / f"{role}.jsonl", backup / f"{role}.jsonl")
    with (X.QDIR / "exam.jsonl").open("w", encoding="utf-8") as h:
        for row in final["exam"]:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")
    man_path = ROOT / "config" / "questions.manifest.json"
    prev = json.loads(man_path.read_text())
    cand = json.loads((X.SCREEN1 / "candidates.json").read_text())
    man = S.manifest(final, cand["stats"], seed=cfg["questions"]["sampling_seed"], source_hashes=hashes,
                     title_disjoint=True, train_split="train", exam_split="dev")
    man.update({k: prev[k] for k in ("screen", "screen2", "max_per_family")})
    man.update({"name": "RLO-252", "status": "final",
                "exam_size_rule": "126 HotpotQA + 126 MuSiQue; HotpotQA = the first 126 of the 150 two-screen survivors "
                                  "in the seeded first-screen rank order (user, 2026-11-22)",
                "checks": checks, "fixed": "final; nothing is added or removed (user, 2026-11-22)"})
    man_path.write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"written": man["counts"], "manifest_sha256": man["manifest_sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
