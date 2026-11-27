#!/usr/bin/env python3
"""RLO-252 analysis: every number in the analysis plan (private/drafts/analysis_plan.md, DRAFT), stdlib only.

    # pre-exam checkpoint [P4]: Keenable-trained models + untrained, keenable and no_search conditions only
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python analyze.py checkpoint \
        --config config/rlo.draft.json --questions <exam question list JSONL> \
        --exam <converted graded rows JSONL> --runs runs.json --out <dir>

    # full analysis (needs the user's dated checkpoint decision record [P4.4])
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python analyze.py run \
        --config config/rlo.draft.json --questions <exam question list JSONL> \
        --exam <converted graded rows JSONL files or dirs> --runs runs.json \
        --checkpoint-decision decision.json --exam-searches <exam search_call ledger JSONL>... --out <dir>

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python analyze.py collect-training --runs-root <dir> --out runs.json

Input rows are the graded-row format of convert.py (built from rlo/rl/exam.py rows). Facts (arms, live backends,
seeds, exam conditions, datasets, question counts) come from the config fields named in plan section 0. Plan rule
numbers are cited as [P<n>]. Accuracies are proportions internally; tables print percentage points.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

UNTRAINED = "untrained"
VARIANTS = ("codex", "jev", "exact_match", "codex_needs_review_correct")
PRIMARY = "codex"                       # [P1.1] grader of record
ALPHA = 0.05
EQUIV_MARGIN = 0.04                     # [P2.5] +-4 points
MATTERS_FRACTION = 0.95                 # [P2.4]
MIN_PRIMARY_VENDORS = 3                 # [P0.15] fewer vendors with 3 clean seeds: everything exploratory
N_BOOT = 10_000
N_PERM = 10_000
BOOT_SEED = 20261201                    # [P2.8]
PERM_SEED = 20261202                    # [P2.3]
TOL = 1e-12
CHECKPOINT_ARM = "keenable"             # [P4.1]
CHECKPOINT_CONDITIONS = ("keenable", "no_search")
CHECKPOINT_SPREAD_FLAG = 0.02           # [P4.3] 2 points, compared with section 11
VERDICT_MATTERS = "The training vendor matters"
VERDICT_NODIFF = "No meaningful difference"
VERDICT_INCONCLUSIVE = "Inconclusive"
VERDICT_UNINFORMATIVE = "Uninformative: the benchmark could not detect a training effect at this scale"
VERDICT_EXPLORATORY = "Exploratory only: fewer than 3 vendors have 3 clean seeds"


class InputError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------------- design
class Design:
    """Everything structural, from the config. [P0]. `seeds` overrides the config only in tests."""

    def __init__(self, config, seeds=None):
        self.arms = list(config["arms"])
        backends = list(config["live_search_backends"])
        self.conditions = list(config["exam"]["conditions"])
        self.vendors = [a for a in self.arms if a in backends]
        self.controls = [a for a in self.arms if a not in backends]
        self.live = [c for c in self.conditions if c in backends]
        self.seeds = list(seeds if seeds is not None else config["seeds"]["values"])
        self.per_dataset = {d: int(config["questions"]["final_counts"]["exam"][d])
                            for d in config["questions"]["exam"]["per_dataset"]}
        self.datasets = list(self.per_dataset)
        self.n_questions = int(config["exam"]["questions"])
        if sum(self.per_dataset.values()) != self.n_questions:
            raise InputError("config: questions.final_counts.exam does not sum to exam.questions")
        if dict(config["questions"]["exam"]["per_dataset"]) != self.per_dataset:
            raise InputError("config: questions.exam.per_dataset != questions.final_counts.exam")
        if set(self.vendors) != set(self.live):
            raise InputError("config: every vendor arm needs its own live exam condition and vice versa")
        if len(self.seeds) != len(set(self.seeds)):
            raise InputError("duplicate seeds")

    def own(self, arm):
        """[D6] own tool: the exam condition named like the training arm (vendors; no_search), else None."""
        return arm if arm in self.conditions else None

    def others(self, arm):
        """[D7] live exam tools the arm did not train on (untrained and controls: all live tools)."""
        return [t for t in self.live if t != self.own(arm)]

    def row_order(self):
        return self.vendors + self.controls + [UNTRAINED]


# ----------------------------------------------------------------------------------------------------------- input
def read_jsonl(paths):
    out = []
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            with f.open(encoding="utf-8") as h:
                for n, line in enumerate(h, 1):
                    if line.strip():
                        try:
                            out.append(json.loads(line))
                        except ValueError as e:
                            raise InputError(f"{f}:{n}: unreadable JSON line") from e
    return out


def load_questions(path, design):
    """Exam question list: reads only `id` and `dataset`. [P0.13] fixes the denominator at 252."""
    qs = {d: [] for d in design.datasets}
    for r in read_jsonl([path]):
        if r["dataset"] not in qs:
            raise InputError(f"question {r['id']}: dataset {r['dataset']} not in the config")
        qs[r["dataset"]].append(r["id"])
    return check_questions(qs, design)


def check_questions(qs, design):
    for d, ids in qs.items():
        if len(ids) != design.per_dataset[d] or len(set(ids)) != len(ids):
            raise InputError(f"{d}: {len(ids)} questions ({len(set(ids))} unique); config says {design.per_dataset[d]}")
    return qs


def correct(row, variant):
    """[D1] only an explicit `correct` counts; needs_review, null, a missing row and a failed attempt count as not
    correct. Exact match: true only. [P7.1] other bound: Codex needs_review counted as correct."""
    if variant == "exact_match":
        return row.get("exact_match") is True
    if variant == "codex_needs_review_correct":
        return row.get("codex") in ("correct", "needs_review")
    return row.get(variant) == "correct"


def model_key(row):
    arm = row["arm"]
    return (UNTRAINED, None) if arm == UNTRAINED else (arm, int(row["seed"]))


def clean_models(runs):
    """[P0.15] only runs that finished 30/30 cleanly (clean retries included) are examined."""
    return {(r["arm"], int(r["seed"])) for r in runs if r.get("status") == "complete"}


class Grid:
    """Per-answer scores aligned to the fixed question list. A cell is (arm, seed, condition)."""

    def __init__(self, rows, questions, design, models=None, variants=VARIANTS, conditions=None, clean=None):
        self.design, self.questions, self.variants = design, questions, tuple(variants)
        self.conditions = list(conditions or design.conditions)
        pos = {d: {q: i for i, q in enumerate(ids)} for d, ids in questions.items()}
        qd = {q: d for d, ids in questions.items() for q in ids}
        seen = set()
        found_models = set()
        by_cell = defaultdict(list)
        for r in rows:
            mk = model_key(r)
            if mk[0] != UNTRAINED and mk[0] not in design.arms:
                raise InputError(f"unknown arm {mk[0]}")
            if mk[1] is not None and mk[1] not in design.seeds:
                raise InputError(f"seed {mk[1]} not in the config seeds {design.seeds}")
            if r["condition"] not in self.conditions:
                raise InputError(f"exam condition {r['condition']} not allowed here ({self.conditions})")
            q = r["question_id"]
            if q not in qd:
                raise InputError(f"question {q} is not in the exam question list")
            if r.get("dataset") not in (None, qd[q]):
                raise InputError(f"question {q}: dataset {r.get('dataset')} != {qd[q]}")
            key = (mk, r["condition"], q)
            if key in seen:
                raise InputError(f"duplicate answer {key}")        # [P0.14]
            seen.add(key)
            found_models.add(mk)
            by_cell[(mk[0], mk[1], r["condition"])].append(r)
        if models is None:
            models = found_models
        else:
            models = {(UNTRAINED, None) if m["arm"] == UNTRAINED else (m["arm"], int(m["seed"])) for m in models}
            stray = found_models - models
            if stray:
                raise InputError(f"exam rows for models not in the model list: {sorted(stray, key=str)}")
        if (UNTRAINED, None) not in models:
            raise InputError("no untrained model")
        if clean is not None:
            unclean = sorted((m for m in models if m[0] != UNTRAINED and m not in clean), key=str)
            if unclean:
                raise InputError(f"exam rows for runs that did not finish 30/30 cleanly: {unclean}")   # [P0.15]
        self.models = models
        self.primary_vendors = [v for v in design.vendors if all((v, s) in models for s in design.seeds)]
        self.secondary_vendors = [v for v in design.vendors if v not in self.primary_vendors
                                  and any((v, s) in models for s in design.seeds)]
        self.cells = [(a, s, c) for (a, s) in sorted(models, key=lambda m: (str(m[0]), m[1] or 0))
                      for c in self.conditions]
        self.rows = by_cell
        self.correct = {v: {} for v in self.variants}
        self.missing = {}
        for cell in self.cells:
            rs = by_cell.get(cell, [])
            self.missing[cell] = sum(design.per_dataset.values()) - len(rs)   # [D1] counted not correct
            for v in self.variants:
                idx = {d: [] for d in design.datasets}
                for r in rs:
                    if correct(r, v):
                        idx[qd[r["question_id"]]].append(pos[qd[r["question_id"]]][r["question_id"]])
                self.correct[v][cell] = idx

    def cell_acc(self, variant, weights):
        """Accuracy per scope ('pooled' and each dataset) and cell, under question weights (counts)."""
        ds = self.design.datasets
        tot = {d: sum(weights[d]) for d in ds}
        out = {"pooled": {}, **{d: {} for d in ds}}
        for cell, idx in self.correct[variant].items():
            num_all = den_all = 0
            for d in ds:
                w = weights[d]
                num = sum(map(w.__getitem__, idx[d]))
                out[d][cell] = num / tot[d] if tot[d] else None
                num_all += num
                den_all += tot[d]
            out["pooled"][cell] = num_all / den_all if den_all else None
        return out

    def vectors(self, variant):
        """{cell: {dataset: [0/1 per question in list order]}}"""
        out = {}
        for cell, idx in self.correct[variant].items():
            v = {}
            for d in self.design.datasets:
                y = [0] * len(self.questions[d])
                for i in idx[d]:
                    y[i] = 1
                v[d] = y
            out[cell] = v
        return out


# ----------------------------------------------------------------------------------------------------------- stats
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _sub(a, b):
    return None if a is None or b is None else a - b


def compute_stats(design, acc, models, seed_draw, primary=None):
    """All named statistics for one scope. `seed_draw` is the seed multiset (bootstrap) or design.seeds (point).
    `primary`: the vendors in the primary test [P0.15]; default all vendors with models."""
    S = {}
    U = UNTRAINED
    conds = design.conditions
    u = {t: acc.get((U, None, t)) for t in conds}

    def seeds_of(arm):
        return [s for s in seed_draw if (arm, s) in models]

    A = {}                                                              # [D4] arm accuracy, mean over seeds
    for arm in design.arms:
        ss = seeds_of(arm)
        if ss:
            for t in conds:
                A[(arm, t)] = _mean([acc[(arm, s, t)] for s in ss])
    for t in conds:
        A[(U, t)] = u[t]
    present = [a for a in design.arms if (a, conds[0]) in A]
    for arm in present + [U]:
        for t in conds:
            S[f"acc|{arm}|{t}"] = A[(arm, t)]
            if arm != U:
                S[f"gain|{arm}|{t}"] = _sub(A[(arm, t)], u[t])          # [D5]
    other_gain = {}
    for arm in present + [U]:                                          # Table 1 [P5.1]
        own, others = design.own(arm), design.others(arm)
        S[f"t1|{arm}|other_acc"] = _mean([A[(arm, t)] for t in others])
        if own is not None:
            S[f"t1|{arm}|own_acc"] = A[(arm, own)]
        if arm != U:
            other_gain[arm] = _mean([_sub(A[(arm, t)], u[t]) for t in others])   # [D8]
            S[f"t1|{arm}|other_gain"] = other_gain[arm]
            if own is not None:
                S[f"t1|{arm}|own_gain"] = _sub(A[(arm, own)], u[own])            # [D9]
    vend = [v for v in design.vendors if v in other_gain]
    prim = [v for v in (primary if primary is not None else design.vendors) if v in other_gain]
    for a, b in combinations(vend, 2):                                 # [P2.5] [P6.1]; secondary vendors [P6.9]
        S[f"pair|{a}|{b}"] = _sub(other_gain[a], other_gain[b])
    S["sens|vendor_vs_untrained"] = _mean([other_gain[v] for v in prim])         # [P3.1]
    for c in design.controls:                                          # [P3.3]
        per_v = []
        for v in prim:
            xs = [_mean([_sub(acc[(v, s, t)], acc[(c, s, t)]) for t in design.others(v)])
                  for s in seed_draw if (v, s) in models and (c, s) in models]
            per_v.append(_mean(xs))
        S[f"sens|vendor_vs_{c}"] = _mean(per_v)
    if len(prim) >= MIN_PRIMARY_VENDORS:                                # [P6.3] home advantage, primary vendors
        G = {(v, t): _sub(A[(v, t)], u[t]) for v in prim for t in prim}
        if all(x is not None for x in G.values()):
            row = {v: _mean([G[(v, t)] for t in prim]) for v in prim}
            col = {t: _mean([G[(v, t)] for v in prim]) for t in prim}
            grand = _mean(list(G.values()))
            for v in prim:
                S[f"home|{v}"] = G[(v, v)] - row[v] - col[v] + grand
            S["home|mean"] = _mean([S[f"home|{v}"] for v in prim])
    for t in conds:                                                    # [P6.2] all-models mean
        S[f"allmodels|{t}"] = _mean([acc[(U, None, t)]] + [acc[(a, s, t)] for a in design.arms for s in seeds_of(a)])
    return S


def percentile(sorted_vals, q):
    """Linear interpolation between order statistics (Hyndman-Fan type 7)."""
    n = len(sorted_vals)
    h = (n - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def draw_weights(rng, grid):
    weights = {}
    for d in grid.design.datasets:
        n = len(grid.questions[d])
        w = [0] * n
        for i in rng.choices(range(n), k=n):
            w[i] += 1
        weights[d] = w
    return weights


def bootstrap(grid, variants, scopes, n_boot, rng_seed, stats_fn=compute_stats, primary=None):
    """[P2.8] Each draw: per dataset (config order) n_d question indices with replacement; then len(seeds) seeds with
    replacement, shared by every arm. Returns {(variant, scope): {stat: [values]}}."""
    design = grid.design
    rng = random.Random(rng_seed)
    out = {(v, sc): defaultdict(list) for v in variants for sc in scopes}
    for _ in range(n_boot):
        weights = draw_weights(rng, grid)
        seed_draw = rng.choices(design.seeds, k=len(design.seeds))
        for v in variants:
            acc = grid.cell_acc(v, weights)
            for sc in scopes:
                kw = {} if stats_fn is not compute_stats else {"primary": primary}
                for k, x in stats_fn(design, acc[sc], grid.models, seed_draw, **kw).items():
                    if x is not None:
                        out[(v, sc)][k].append(x)
    return out


def interval(values, level=1 - ALPHA):
    if not values:
        return None, None
    s = sorted(values)
    a = (1 - level) / 2
    return percentile(s, a), percentile(s, 1 - a)


def boot_p(values):
    """Two-sided bootstrap p-value for 'value = 0' (used only for the Holm ordering) [P6.1]."""
    n = len(values)
    le = sum(1 for x in values if x <= 0)
    ge = sum(1 for x in values if x >= 0)
    return min(1.0, 2 * (min(le, ge) + 1) / (n + 1))


def holm(pairs, draws):
    """[P6.1] Holm step-down over the primary vendor pairs. Pair at Holm rank i (ascending p) gets a percentile
    interval at level 1 - ALPHA/(m-i+1) while every earlier pair was rejected; from the first non-rejected rank i* on,
    every pair gets level 1 - ALPHA/(m-i*+1). Adjusted p: running max of min(1, (m-j+1) p_(j))."""
    m = len(pairs)
    ps = sorted(((boot_p(draws[k]), k) for k in pairs), key=lambda x: (x[0], x[1]))
    out, running, stop_level = {}, 0.0, None
    for i, (p, k) in enumerate(ps, 1):
        running = max(running, min(1.0, (m - i + 1) * p))
        level = stop_level if stop_level is not None else 1 - ALPHA / (m - i + 1)
        rejected = stop_level is None and p <= ALPHA / (m - i + 1)
        if stop_level is None and not rejected:
            stop_level = level
        lo, hi = interval(draws[k], level)
        out[k] = {"p": p, "p_holm": running, "rank": i, "level": level, "lo": lo, "hi": hi,
                  "rejected": running <= ALPHA}
    return out


def permutation_test(design, acc, models, n_perm, rng_seed, seeds=None, vendors=None):
    """[P2.3-2.4] Within each seed, shuffle the labels of the primary vendors among that seed's models of those
    vendors; a label's other-tools score uses the label's other tools. Statistic: max - min over vendors of the mean
    over seeds."""
    seeds = list(seeds or design.seeds)
    vendors = list(vendors if vendors is not None else design.vendors)
    U = UNTRAINED
    present = {s: [v for v in vendors if (v, s) in models] for s in seeds}
    score = {}
    for s in seeds:
        for m in present[s]:
            g = {t: acc[(m, s, t)] - acc[(U, None, t)] for t in design.live}
            for lab in present[s]:
                score[(lab, m, s)] = sum(g[t] for t in design.others(lab)) / len(design.others(lab))

    def spread(assign):
        vals = []
        for v in vendors:
            xs = [score[(v, assign[s][v], s)] for s in seeds if v in assign[s]]
            if xs:
                vals.append(sum(xs) / len(xs))
        return max(vals) - min(vals) if len(vals) > 1 else None

    real = spread({s: {v: v for v in present[s]} for s in seeds})
    if real is None:
        return {"real_spread": None, "n_perm": n_perm, "fraction_below": None, "p": None, "matters": None}
    rng = random.Random(rng_seed)
    below = at_or_above = 0
    for _ in range(n_perm):
        assign = {}
        for s in seeds:
            labs = present[s]
            ms = labs[:]
            rng.shuffle(ms)
            assign[s] = dict(zip(labs, ms))
        x = spread(assign)
        if x < real - TOL:
            below += 1
        else:
            at_or_above += 1
    frac = below / n_perm
    return {"real_spread": real, "n_perm": n_perm, "fraction_below": frac, "p": (1 + at_or_above) / (1 + n_perm),
            "matters": frac > MATTERS_FRACTION, "vendors": [v for v in vendors if any(v in present[s] for s in seeds)],
            "models_per_seed": {str(s): present[s] for s in seeds}}


def verdict(perm, pair_ci):
    """[P2.4-2.7] 'matters' is checked first; then 'no meaningful difference'; else inconclusive."""
    if perm.get("matters"):
        return VERDICT_MATTERS
    if pair_ci and all(lo is not None and -EQUIV_MARGIN - TOL <= lo and hi <= EQUIV_MARGIN + TOL
                       for lo, hi in pair_ci.values()):
        return VERDICT_NODIFF
    return VERDICT_INCONCLUSIVE


def reported_verdict(computed, sensitivity_includes_zero):
    """[P3.2] (user, C2): the sensitivity rule applies only when the computed verdict is not 'matters'."""
    if computed in (VERDICT_MATTERS, VERDICT_EXPLORATORY):
        return computed
    return VERDICT_UNINFORMATIVE if sensitivity_includes_zero else computed


# ----------------------------------------------------------------------------------------------------------- seed spread
def _var(xs):
    """Sample variance (n-1), float arithmetic."""
    n = len(xs)
    m = sum(xs) / n
    return sum((x - m) ** 2 for x in xs) / (n - 1)


def _var_of_mean(diffs_by_dataset):
    """Variance of the pooled mean of per-question differences, stratified by dataset (sample variances)."""
    n_tot = sum(len(x) for x in diffs_by_dataset.values())
    v = 0.0
    for d, xs in diffs_by_dataset.items():
        n = len(xs)
        if n > 1:
            v += (n / n_tot) ** 2 * _var(xs) / n
    return v


def spread_stats(scores):
    """[P7.6] [P4.2] Seed-to-seed spread for one arm. `scores`: {seed: {dataset: [per-question score]}}, same
    questions for every seed. raw_sd: sample SD (n-1) across seeds of the pooled accuracy. tau_hat: the same with
    answer-level noise removed (method of moments): tau_hat^2 = raw_var - mean over seed pairs of Var(diff)/2,
    floored at 0. tau_hat is the quantity called tau in section 11."""
    seeds = sorted(scores)
    if len(seeds) < 2:
        return {"seeds": len(seeds), "raw_sd": None, "tau_hat": None}
    ds = list(scores[seeds[0]])
    n_tot = sum(len(scores[seeds[0]][d]) for d in ds)
    acc = {s: sum(sum(scores[s][d]) for d in ds) / n_tot for s in seeds}
    raw_var = _var(list(acc.values()))
    noise = _mean([_var_of_mean({d: [a - b for a, b in zip(scores[i][d], scores[j][d])] for d in ds})
                   for i, j in combinations(seeds, 2)])
    tau2 = max(0.0, raw_var - noise / 2)
    return {"seeds": len(seeds), "raw_sd": math.sqrt(raw_var), "tau_hat": math.sqrt(tau2),
            "noise_sd_per_seed": math.sqrt(noise / 2)}


def resample_scores(scores, idx):
    return {s: {d: [v[d][i] for i in idx[d]] for d in v} for s, v in scores.items()}


def arm_scores(grid, variant, arm, tools):
    """{seed: {dataset: [mean over `tools` of 0/1 per question]}}"""
    vec = grid.vectors(variant)
    out = {}
    for s in grid.design.seeds:
        if (arm, s) not in grid.models:
            continue
        out[s] = {d: [sum(vec[(arm, s, t)][d][i] for t in tools) / len(tools) for i in range(len(grid.questions[d]))]
                  for d in grid.design.datasets}
    return out


def seed_spread_block(grid, variant, groups, n_boot, rng_seed):
    """groups: {name: (arm, tools)}. Point values and question-bootstrap intervals (seeds fixed: the spread is among
    the seeds that exist)."""
    rng = random.Random(rng_seed)
    sc = {k: arm_scores(grid, variant, a, t) for k, (a, t) in groups.items()}
    out = {k: spread_stats(v) for k, v in sc.items()}
    draws = {k: {"raw_sd": [], "tau_hat": []} for k in sc}
    ns = {d: len(grid.questions[d]) for d in grid.design.datasets}
    for _ in range(n_boot):
        idx = {d: rng.choices(range(n), k=n) for d, n in ns.items()}
        for k, v in sc.items():
            if len(v) < 2:
                continue
            r = spread_stats(resample_scores(v, idx))
            draws[k]["raw_sd"].append(r["raw_sd"])
            draws[k]["tau_hat"].append(r["tau_hat"])
    for k in out:
        for f in ("raw_sd", "tau_hat"):
            out[k][f + "_lo"], out[k][f + "_hi"] = interval(draws[k][f])
    return out


# ----------------------------------------------------------------------------------------------------------- descriptive
def agreement(rows):
    """[P7.2] Judge agreement on exam answers that both judges graded."""
    out = {}

    def binary(r, g):
        return (r.get("exact_match") is True) if g == "exact_match" else (r.get(g) == "correct")

    def graded(r, g):
        return r.get(g) is not None

    for a, b in (("codex", "jev"), ("codex", "exact_match"), ("jev", "exact_match")):
        both = [r for r in rows if graded(r, a) and graded(r, b)]
        agree_bin = sum(binary(r, a) == binary(r, b) for r in both)
        rec = {"n": len(both), "agree_correct_vs_not": agree_bin,
               "rate_correct_vs_not": agree_bin / len(both) if both else None}
        if b == "jev":
            agree3 = sum(r[a] == r[b] for r in both)
            rec.update({"agree_three_way": agree3, "rate_three_way": agree3 / len(both) if both else None})
        out[f"{a}_vs_{b}"] = rec
    return out


def efficiency(grid):
    """[P6.5] exam searches and generated tokens per question, per arm x condition (rows present)."""
    out = {}
    for (a, s, c), rs in grid.rows.items():
        key = f"{a}|{c}"
        e = out.setdefault(key, {"answers": 0, "searches": 0, "generated_tokens": 0, "search_failures": 0})
        e["answers"] += len(rs)
        e["searches"] += sum(r.get("searches") or 0 for r in rs)
        e["generated_tokens"] += sum(r.get("generated_tokens") or 0 for r in rs)
        e["search_failures"] += sum(r.get("search_failures") or 0 for r in rs)
    for e in out.values():
        n = e["answers"]
        e["searches_per_question"] = e["searches"] / n if n else None
        e["tokens_per_question"] = e["generated_tokens"] / n if n else None
        e["search_failure_rate"] = e["search_failures"] / e["searches"] if e["searches"] else None
    return out


def search_failures_by_condition(grid):
    """[P7.4] exam search failure rate per vendor (exam condition), all models."""
    out = {}
    for (a, s, c), rs in grid.rows.items():
        e = out.setdefault(c, {"searches": 0, "failures": 0, "blocked_results": 0})
        e["searches"] += sum(r.get("searches") or 0 for r in rs)
        e["failures"] += sum(r.get("search_failures") or 0 for r in rs)
        e["blocked_results"] += sum(r.get("blocked_results") or 0 for r in rs)
    for e in out.values():
        e["rate"] = e["failures"] / e["searches"] if e["searches"] else None
    return out


def exam_search_ledger(ledger_rows, design):
    """[P6.2] [P6.8] From the exam search_call ledger (rlo/search/wrapper.py ledger rows, stage 'exam'): characters
    delivered per result, per vendor (successful calls), and blocked hits per vendor split by tier (fields blocked_a,
    blocked_b; every call)."""
    out = {}
    for r in ledger_rows:
        if r.get("kind", "search_call") != "search_call" or r.get("stage", "exam") != "exam":
            continue
        v = r.get("vendor")
        if v not in design.live:
            continue
        e = out.setdefault(v, {"calls": 0, "ok_calls": 0, "results": 0, "chars_delivered": 0, "blocked": 0,
                               "blocked_a": 0, "blocked_b": 0, "tier_missing_calls": 0})
        e["calls"] += 1
        e["blocked"] += int(r.get("blocked") or 0)
        if r.get("blocked_a") is None or r.get("blocked_b") is None:
            e["tier_missing_calls"] += 1
        e["blocked_a"] += int(r.get("blocked_a") or 0)
        e["blocked_b"] += int(r.get("blocked_b") or 0)
        if r.get("ok", True):
            e["ok_calls"] += 1
            e["results"] += int(r.get("results") or 0)
            e["chars_delivered"] += int(r.get("chars_delivered") or 0)
    for e in out.values():
        e["chars_per_result"] = e["chars_delivered"] / e["results"] if e["results"] else None
        e["blocked_untiered"] = e["blocked"] - e["blocked_a"] - e["blocked_b"]
    return out


def load_runs(path, training_path=None):
    """[P0.15] The clean-run list. Accepts the training session's manifest (private/reports/clean_runs.json: a dict
    with "runs" and "excluded_attempts") or a plain list of run records. `training_path` (collect-training output)
    adds training metrics by (arm, seed); the clean list alone decides status. Returns (runs, excluded_attempts)."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        if not isinstance(data.get("runs"), list):
            raise InputError("clean-run file: expected a list or a dict with a 'runs' list")
        runs, excluded = [dict(r) for r in data["runs"]], list(data.get("excluded_attempts") or [])
    elif isinstance(data, list):
        runs, excluded = [dict(r) for r in data], []
    else:
        raise InputError("clean-run file: expected a list or a dict with a 'runs' list")
    keys = [(r["arm"], int(r["seed"])) for r in runs]
    if len(keys) != len(set(keys)):
        raise InputError("clean-run file: two records for one (arm, seed)")
    if training_path:
        extra = {(t["arm"], int(t["seed"])): t for t in json.loads(Path(training_path).read_text())}
        for r in runs:
            t = extra.get((r["arm"], int(r["seed"])), {})
            for k, v in t.items():
                r.setdefault(k, v)
    return runs, excluded


def training_summaries(runs, design, excluded=None):
    """[P6.5] searches per attempt across training; [P6.6] learning = mean reward of the last five updates minus the
    first five (non-null updates); [P7.3] incomplete runs, missing runs, skipped vendors, training failure rates."""
    per_run, incomplete = [], []
    for r in runs:
        rew = r.get("mean_raw_reward_per_update") or []
        first = [x for x in rew[:5] if x is not None]
        last = [x for x in rew[-5:] if x is not None] if len(rew) >= 10 else []
        rec = {"arm": r["arm"], "seed": r["seed"], "status": r.get("status"), "updates": r.get("updates"),
               "searches_per_attempt": r.get("searches_per_attempt"),
               "search_calls": r.get("search_calls"), "search_failures": r.get("search_failures"),
               "search_failure_rate": (r["search_failures"] / r["search_calls"]) if r.get("search_calls") else None,
               "needs_review_total": r.get("needs_review_total"),
               "learning_last5_minus_first5": (_mean(last) - _mean(first)) if first and last else None}
        per_run.append(rec)
        if r.get("status") != "complete":
            incomplete.append(rec)
    complete = clean_models(runs)
    expected = [(a, s) for a in design.arms for s in design.seeds]
    return {"per_run": per_run, "incomplete_or_failed": incomplete, "excluded_attempts": list(excluded or []),
            "missing_runs": [f"{a}-s{s}" for a, s in expected if (a, s) not in complete],
            "skipped_vendors": [v for v in design.vendors if not any((v, s) in complete for s in design.seeds)]}


# ----------------------------------------------------------------------------------------------------------- main analysis
def summarize(draws, point, keys):
    out = {}
    for k in keys:
        lo, hi = interval(draws.get(k, []))
        out[k] = {"point": point.get(k), "lo": lo, "hi": hi, "n_draws": len(draws.get(k, []))}
    return out


def pair_vendors(k):
    _, a, b = k.split("|")
    return a, b


def primary_block(grid, variant, n_boot, n_perm, boot_seed, perm_seed, boot=None):
    """Primary test for one grading variant (pooled scope), primary vendors only [P0.15]."""
    d = grid.design
    prim = grid.primary_vendors
    ones = {ds: [1] * len(grid.questions[ds]) for ds in d.datasets}
    acc = grid.cell_acc(variant, ones)["pooled"]
    point = compute_stats(d, acc, grid.models, d.seeds, primary=prim)
    if boot is None:
        boot = bootstrap(grid, [variant], ["pooled"], n_boot, boot_seed, primary=prim)[(variant, "pooled")]
    pair_keys = [k for k in point if k.startswith("pair|") and all(v in prim for v in pair_vendors(k))]
    pairs = summarize(boot, point, pair_keys)
    sens = summarize(boot, point, [k for k in point if k.startswith("sens|")])
    s0 = sens.get("sens|vendor_vs_untrained", {})
    gate = s0.get("lo") is None or (s0["lo"] <= 0 <= s0["hi"])               # [P3.2]
    if len(prim) < MIN_PRIMARY_VENDORS:
        perm = {"real_spread": None, "n_perm": 0, "fraction_below": None, "p": None, "matters": None,
                "vendors": prim}
        v = VERDICT_EXPLORATORY
    else:
        perm = permutation_test(d, acc, grid.models, n_perm, perm_seed, vendors=prim)
        v = verdict(perm, {k: (p["lo"], p["hi"]) for k, p in pairs.items()})
    return {"variant": variant, "primary_vendors": prim, "permutation": perm, "pairs": pairs,
            "verdict_computed": v, "sensitivity": sens, "sensitivity_includes_zero": gate,
            "verdict_reported": reported_verdict(v, gate), "point": point, "boot": boot}


def analyze(rows, questions, design, *, models=None, runs=None, excluded_runs=None, exam_searches=None, n_boot=N_BOOT,
            n_perm=N_PERM, boot_seed=BOOT_SEED, perm_seed=PERM_SEED, checkpoint_decision=None):
    clean = clean_models(runs) if runs is not None else None
    grid = Grid(rows, questions, design, models=models, clean=clean)
    prim = grid.primary_vendors
    scopes = ["pooled"] + design.datasets
    boots = bootstrap(grid, [PRIMARY], scopes, n_boot, boot_seed, primary=prim)
    rob_boots = bootstrap(grid, [v for v in VARIANTS if v != PRIMARY], ["pooled"], n_boot, boot_seed, primary=prim)
    ones = {ds: [1] * len(questions[ds]) for ds in design.datasets}
    res = {"design": {"vendors": design.vendors, "controls": design.controls, "live": design.live,
                      "conditions": design.conditions, "seeds": design.seeds, "datasets": design.per_dataset,
                      "models": sorted([f"{a}" if s is None else f"{a}-s{s}" for a, s in grid.models]),
                      "primary_vendors": prim, "secondary_vendors": grid.secondary_vendors,
                      "clean_runs_checked": clean is not None},
           "settings": {"n_boot": n_boot, "n_perm": n_perm, "boot_seed": boot_seed, "perm_seed": perm_seed,
                        "alpha": ALPHA, "equivalence_margin": EQUIV_MARGIN,
                        "min_primary_vendors": MIN_PRIMARY_VENDORS},
           "checkpoint_decision": checkpoint_decision,
           "scopes": {}}
    for sc in scopes:
        acc = grid.cell_acc(PRIMARY, ones)[sc]
        point = compute_stats(design, acc, grid.models, design.seeds, primary=prim)
        res["scopes"][sc] = summarize(boots[(PRIMARY, sc)], point, list(point))
    pb = primary_block(grid, PRIMARY, n_boot, n_perm, boot_seed, perm_seed, boot=boots[(PRIMARY, "pooled")])
    pb["holm"] = holm(list(pb["pairs"]), boots[(PRIMARY, "pooled")]) if pb["pairs"] else {}
    res["primary"] = {k: v for k, v in pb.items() if k not in ("point", "boot")}
    sec_keys = [k for k in res["scopes"]["pooled"] if k.startswith("pair|")
                and any(v in grid.secondary_vendors for v in pair_vendors(k))]
    res["secondary_vendors"] = {                                              # [P6.9]
        "vendors": {v: [s for s in design.seeds if (v, s) in grid.models] for v in grid.secondary_vendors},
        "other_tools_score": {v: res["scopes"]["pooled"].get(f"t1|{v}|other_gain") for v in grid.secondary_vendors},
        "pairs": {k: res["scopes"]["pooled"][k] for k in sec_keys}}
    res["robustness"] = {}
    for v in VARIANTS:
        if v == PRIMARY:
            continue
        b = primary_block(grid, v, n_boot, n_perm, boot_seed, perm_seed, boot=rob_boots[(v, "pooled")])
        res["robustness"][v] = {"verdict_computed": b["verdict_computed"], "verdict_reported": b["verdict_reported"],
                                "verdict_changes": b["verdict_reported"] != pb["verdict_reported"],
                                "permutation": b["permutation"], "pairs": b["pairs"],
                                "sensitivity": b["sensitivity"]}
    groups = {a: (a, design.others(a)) for a in design.arms if sum((a, s) in grid.models for s in design.seeds) >= 2}
    res["seed_spread"] = seed_spread_block(grid, PRIMARY, groups, n_boot, boot_seed + 1)     # [P7.6]
    tau2 = [res["seed_spread"][v]["tau_hat"] ** 2 for v in prim if res["seed_spread"].get(v, {}).get("tau_hat") is not None]
    res["seed_spread_primary_vendors_rms_tau_hat"] = math.sqrt(_mean(tau2)) if tau2 else None
    all_rows = [r for rs in grid.rows.values() for r in rs]
    res["judge_agreement"] = agreement(all_rows)
    res["judge_agreement_by_condition"] = {c: agreement([r for r in all_rows if r["condition"] == c])
                                           for c in design.conditions}
    res["needs_review_counts"] = {g: sum(r.get(g) == "needs_review" for r in all_rows) for g in ("codex", "jev")}
    res["missing_answers"] = {f"{a}|{s}|{c}": n for (a, s, c), n in grid.missing.items() if n}
    res["efficiency_exam"] = efficiency(grid)
    res["search_failures_exam"] = search_failures_by_condition(grid)
    res["exam_search_ledger"] = exam_search_ledger(exam_searches or [], design)
    res["training"] = training_summaries(runs or [], design, excluded_runs) if runs is not None else None
    res["per_seed_cells"] = per_seed_cells(grid)
    return res


def per_seed_cells(grid):
    """[P7.5] per-seed value of every cell, every grading variant and scope."""
    ones = {ds: [1] * len(grid.questions[ds]) for ds in grid.design.datasets}
    out = []
    for v in grid.variants:
        accs = grid.cell_acc(v, ones)
        for sc, cells in accs.items():
            for (a, s, c), x in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0, kv[0][2])):
                out.append({"variant": v, "scope": sc, "arm": a, "seed": s, "condition": c, "accuracy": x,
                            "missing_answers": grid.missing[(a, s, c)]})
    return out


# ----------------------------------------------------------------------------------------------------------- checkpoint
def checkpoint_cells(design):
    return {(UNTRAINED, None, c) for c in CHECKPOINT_CONDITIONS} | \
           {(CHECKPOINT_ARM, s, c) for s in design.seeds for c in CHECKPOINT_CONDITIONS}


def checkpoint(rows, questions, design, *, runs=None, n_boot=N_BOOT, boot_seed=BOOT_SEED):
    """[P4] Pre-exam checkpoint: Keenable-trained models (3 seeds) and the untrained model, keenable and no_search
    conditions, Codex. Reported: accuracy per seed, the seed-to-seed spread, and the gain over the untrained model,
    each with its interval. Nothing compares vendors: any other arm or condition is refused."""
    for r in rows:
        if r["arm"] not in (CHECKPOINT_ARM, UNTRAINED) or r["condition"] not in CHECKPOINT_CONDITIONS:
            raise InputError(f"checkpoint takes only {CHECKPOINT_ARM}-trained and untrained models on "
                             f"{CHECKPOINT_CONDITIONS}; got {r['arm']} on {r['condition']}")
    clean = clean_models(runs) if runs is not None else None
    grid = Grid(rows, questions, design, conditions=CHECKPOINT_CONDITIONS, clean=clean, variants=(PRIMARY,))
    need = {(CHECKPOINT_ARM, s) for s in design.seeds} | {(UNTRAINED, None)}
    if need - grid.models:
        raise InputError(f"checkpoint needs all of {sorted(need, key=str)}; missing "
                         f"{sorted(need - grid.models, key=str)}")
    seeds, conds, U, K = design.seeds, CHECKPOINT_CONDITIONS, UNTRAINED, CHECKPOINT_ARM
    scopes = ["pooled"] + design.datasets

    def stats(acc, seed_draw):
        S = {}
        for sc in scopes:
            a = acc[sc]
            for c in conds:
                for s in seeds:
                    S[f"{sc}|{c}|acc|{s}"] = a[(K, s, c)]
                    S[f"{sc}|{c}|gain|{s}"] = a[(K, s, c)] - a[(U, None, c)]
                S[f"{sc}|{c}|acc|untrained"] = a[(U, None, c)]
                S[f"{sc}|{c}|acc|mean"] = _mean([a[(K, s, c)] for s in seed_draw])
                S[f"{sc}|{c}|gain|mean"] = S[f"{sc}|{c}|acc|mean"] - a[(U, None, c)]
        return S

    ones = {d: [1] * len(questions[d]) for d in design.datasets}
    point = stats(grid.cell_acc(PRIMARY, ones), seeds)
    rng = random.Random(boot_seed)
    fixed, mean_draws = defaultdict(list), defaultdict(list)
    for _ in range(n_boot):
        w = draw_weights(rng, grid)
        seed_draw = rng.choices(seeds, k=len(seeds))
        acc = grid.cell_acc(PRIMARY, w)
        for k, x in stats(acc, seed_draw).items():
            (mean_draws if k.endswith("|mean") else fixed)[k].append(x)
    out = {"conditions": list(conds), "seeds": seeds, "grader": PRIMARY, "n_boot": n_boot, "boot_seed": boot_seed,
           "interval_note": "per-seed values: questions resampled within dataset, seeds fixed; means over seeds: "
                            "questions and seeds resampled (rule 2.8)",
           "values": summarize({**fixed, **mean_draws}, point, list(point))}
    groups = {}
    for c in conds:
        groups[c] = (K, [c])
    spread = seed_spread_block(grid, PRIMARY, groups, n_boot, boot_seed + 1)
    out["seed_spread"] = spread                                                   # [P4.2]
    head = spread[CHECKPOINT_CONDITIONS[0]]
    out["spread_flag"] = {"quantity": f"tau_hat, {CHECKPOINT_CONDITIONS[0]} condition, pooled",
                          "value": head["tau_hat"], "threshold": CHECKPOINT_SPREAD_FLAG,
                          "above": head["tau_hat"] is not None and head["tau_hat"] > CHECKPOINT_SPREAD_FLAG,
                          "statement": "a seed-to-seed spread above 2 points means the design is unlikely to detect "
                                       "a vendor spread under 8 points (plan section 11)",
                          "guide": "the 2-point line is a guide for the user's decision, not a rule; read it with the "
                                   "raw SD beside it and the gain over the untrained model with its interval. On "
                                   "simulated data with no true spread, tau_hat was above 2 points in 17% of "
                                   "replicates and the raw SD in 45%; three seeds give two degrees of freedom. This "
                                   "is an early reading (one arm, its own tool plus no_search), not the same "
                                   "quantity as section 11's spread (plan 4.3)"}
    out["needs_review_codex"] = sum(r.get("codex") == "needs_review" for rs in grid.rows.values() for r in rs)
    out["missing_answers"] = {f"{a}|{s}|{c}": n for (a, s, c), n in grid.missing.items() if n}
    return out


def md_checkpoint(cp, design):
    L = ["# RLO-252 pre-exam checkpoint (Codex)", "",
         f"Keenable-trained models (seeds {cp['seeds']}) and the untrained model; conditions {cp['conditions']}. "
         "Nothing here compares vendors. Percentage points [95% interval].", ""]
    V = cp["values"]
    for sc in ["pooled"] + design.datasets:
        L += [f"## {sc}", "", "| Condition | Model | Accuracy | Gain over untrained |", "|---|---|---|---|"]
        for c in cp["conditions"]:
            L.append(f"| {c} | untrained | {ci_text(V[f'{sc}|{c}|acc|untrained'])} | — |")
            for s in cp["seeds"]:
                L.append(f"| {c} | keenable-s{s} | {ci_text(V[f'{sc}|{c}|acc|{s}'])} | {ci_text(V[f'{sc}|{c}|gain|{s}'])} |")
            L.append(f"| {c} | keenable, mean of seeds | {ci_text(V[f'{sc}|{c}|acc|mean'])} | "
                     f"{ci_text(V[f'{sc}|{c}|gain|mean'])} |")
        L.append("")
    L += ["## Seed-to-seed spread (pooled)", "", "| Condition | Raw SD across seeds | tau_hat (noise removed) |",
          "|---|---|---|"]
    for c, s in cp["seed_spread"].items():
        L.append(f"| {c} | {ci_text({'point': s['raw_sd'], 'lo': s['raw_sd_lo'], 'hi': s['raw_sd_hi']})} | "
                 f"{ci_text({'point': s['tau_hat'], 'lo': s['tau_hat_lo'], 'hi': s['tau_hat_hi']})} |")
    f = cp["spread_flag"]
    L += ["", f"Spread flag ({f['quantity']}): {pts(f['value'])} points; above 2 points: {f['above']}. "
          f"Plan: {f['statement']}.", "", f"Note: {f['guide']}.", "",
          f"Codex needs_review: {cp['needs_review_codex']}. Missing answers: {sum(cp['missing_answers'].values())}.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------- output
def pts(x):
    return "" if x is None else f"{100 * x:.1f}"


def ci_text(rec):
    if rec is None or rec.get("point") is None:
        return "—"
    if rec.get("lo") is None:
        return f"{pts(rec['point'])}"
    return f"{pts(rec['point'])} [{pts(rec['lo'])}, {pts(rec['hi'])}]"


T1_COLS = ("own_acc", "other_acc", "own_gain", "other_gain")


def table1(res, design, scope="pooled"):
    S = res["scopes"][scope]
    prim = res["design"]["primary_vendors"]
    rows = []
    for arm in design.row_order():
        role = ("primary" if arm in prim else "secondary") if arm in design.vendors else ""
        rec = {"arm": arm, "own_tool": design.own(arm) or "", "vendor_role": role}
        for c in T1_COLS:
            k = f"t1|{arm}|{c}"
            v = S.get(k)
            rec[c] = v["point"] if v else None
            rec[c + "_lo"] = v["lo"] if v else None
            rec[c + "_hi"] = v["hi"] if v else None
        rows.append(rec)
    return rows


def table2(res, design, scope="pooled"):
    S = res["scopes"][scope]
    rows = []
    for arm in design.row_order():
        for t in design.conditions:
            a = S.get(f"acc|{arm}|{t}")
            g = S.get(f"gain|{arm}|{t}")
            rows.append({"trained_on": arm, "tested_with": t, "own_tool": design.own(arm) == t,
                         "accuracy": a["point"] if a else None, "accuracy_lo": a["lo"] if a else None,
                         "accuracy_hi": a["hi"] if a else None, "gain": g["point"] if g else None,
                         "gain_lo": g["lo"] if g else None, "gain_hi": g["hi"] if g else None})
    return rows


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else (round(v, 6) if isinstance(v, float) else v)) for k, v in r.items()})


def md_table1(rows, title):
    L = [f"### {title}", "", "Percentage points; 95% bootstrap intervals in brackets; — = no own tool or no model.", "",
         "| Training arm | Own tool | Own-tool accuracy | Other-tools accuracy | Own-tool gain | Other-tools gain |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [ci_text({"point": r[c], "lo": r[c + "_lo"], "hi": r[c + "_hi"]}) for c in T1_COLS]
        if r["arm"] == UNTRAINED:
            cells[2] = cells[3] = "0 (reference)"
        name = r["arm"] + (" (secondary: fewer than 3 clean seeds)" if r["vendor_role"] == "secondary" else "")
        L.append(f"| {name} | {r['own_tool'] or '—'} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def md_table2(rows, design, title, field):
    L = [f"### {title}", "", "Rows: trained on. Columns: tested with. **Bold** = own-tool cell. Percentage points [95% interval].",
         "", "| Trained on | " + " | ".join(design.conditions) + " |", "|---|" + "---|" * len(design.conditions)]
    by = {(r["trained_on"], r["tested_with"]): r for r in rows}
    for arm in design.row_order():
        if field == "gain" and arm == UNTRAINED:
            continue
        cells = []
        for t in design.conditions:
            r = by[(arm, t)]
            txt = ci_text({"point": r[field], "lo": r[field + "_lo"], "hi": r[field + "_hi"]})
            cells.append(f"**{txt}**" if r["own_tool"] else txt)
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def _f(x, fmt):
    return "" if x is None else format(x, fmt)


def md_report(res, design):
    P = res["primary"]
    cd = res.get("checkpoint_decision") or {}
    L = ["# RLO-252 analysis output", "",
         f"Grader of record: Codex. Bootstrap {res['settings']['n_boot']} (seed {res['settings']['boot_seed']}); "
         f"permutations {res['settings']['n_perm']} (seed {res['settings']['perm_seed']}). "
         f"Seeds: {design.seeds}. Models: {len(res['design']['models'])}. "
         f"Primary vendors: {res['design']['primary_vendors']}; secondary: {res['design']['secondary_vendors']}.", "",
         "The answers of the Keenable-trained models and the untrained model under the keenable and no_search "
         "conditions were produced first, for the pre-exam checkpoint [P4], and are part of this exam; they were not "
         f"regenerated. Checkpoint decision: {cd.get('decision')} ({cd.get('date')}): {cd.get('reason')}", ""]
    L += ["## Table 1", "", md_table1(table1(res, design), "Table 1 (pooled, 252 questions)"), ""]
    L += ["## Table 2", "", md_table2(table2(res, design), design, "Table 2a: accuracy (pooled)", "accuracy"), "",
          md_table2(table2(res, design), design, "Table 2b: gain over the untrained model (pooled)", "gain"), ""]
    L += ["## Sensitivity check (reported before the primary test) [P3]", "", "| Comparison | Points [95%] |", "|---|---|"]
    for k, v in P["sensitivity"].items():
        L.append(f"| {k.split('|')[1]} | {ci_text(v)} |")
    L += ["", f"Pooled interval includes zero: {P['sensitivity_includes_zero']}", ""]
    perm = P["permutation"]
    L += ["## Primary test (confirmatory) [P2]", "",
          f"- Vendors in the test: {P['primary_vendors']}",
          f"- Real spread (max − min other-tools score): {pts(perm['real_spread'])} points",
          f"- Fraction of {perm['n_perm']} shuffled spreads below the real spread: {perm['fraction_below']}",
          f"- Permutation p: {perm['p']}",
          f"- Verdict (computed): {P['verdict_computed']}",
          f"- Verdict (reported, after the sensitivity rule [P3.2]): {P['verdict_reported']}",
          "- Equivalence bound ±4 points (rule 2.5). Section 11.6: reachable only when the seed-to-seed spread is "
          "at most about 1 point (55% of null replicates at 0, 14% at 1, 0% at 2 or more).", "",
          "| Vendor pair (a − b) | Other-tools score difference, points [95%] | Within ±4 |", "|---|---|---|"]
    for k, v in P["pairs"].items():
        a, b = pair_vendors(k)
        within = v["lo"] is not None and v["lo"] >= -EQUIV_MARGIN - TOL and v["hi"] <= EQUIV_MARGIN + TOL
        L.append(f"| {a} − {b} | {ci_text(v)} | {within} |")
    L += ["", "## Secondary (labelled secondary) [P6]", "", "### Vendor pairs, Holm-corrected intervals [P6.1]", "",
          "| Pair | Points | Holm interval | Level | p | Holm p |", "|---|---|---|---|---|---|"]
    for k, h in sorted(P["holm"].items(), key=lambda kv: kv[1]["rank"]):
        a, b = pair_vendors(k)
        L.append(f"| {a} − {b} | {pts(P['pairs'][k]['point'])} | [{pts(h['lo'])}, {pts(h['hi'])}] | "
                 f"{h['level']:.4f} | {h['p']:.4f} | {h['p_holm']:.4f} |")
    SV = res["secondary_vendors"]
    L += ["", "### Vendors with fewer than 3 clean seeds [P6.9]", "",
          f"Vendors and seeds: {SV['vendors'] or 'none'}", ""]
    if SV["pairs"]:
        L += ["| Pair | Points [95%] |", "|---|---|"] + [f"| {pair_vendors(k)[0]} − {pair_vendors(k)[1]} | {ci_text(v)} |"
                                                       for k, v in SV["pairs"].items()]
    S = res["scopes"]["pooled"]
    led = res["exam_search_ledger"]
    L += ["", "### Test-time effect [P6.2]", "", "| Exam tool | Untrained accuracy | All-models mean accuracy | Chars per result |",
          "|---|---|---|---|"]
    for t in design.conditions:
        cpr = led.get(t, {}).get("chars_per_result")
        L.append(f"| {t} | {ci_text(S.get(f'acc|{UNTRAINED}|{t}'))} | {ci_text(S.get(f'allmodels|{t}'))} | "
                 f"{_f(cpr, '.0f')} |")
    L += ["", "### Home advantage, primary vendors [P6.3]", "", "| Vendor | Points [95%] |", "|---|---|"]
    for v in res["design"]["primary_vendors"] + ["mean"]:
        L.append(f"| {v} | {ci_text(S.get(f'home|{v}'))} |")
    for d in design.datasets:
        L += ["", f"### {d} only [P6.4]", "", md_table1(table1(res, design, d), f"Table 1, {d}")]
        L += ["", "| Vendor pair | Points [95%] |", "|---|---|"]
        for k in P["pairs"]:
            L.append(f"| {pair_vendors(k)[0]} − {pair_vendors(k)[1]} | {ci_text(res['scopes'][d].get(k))} |")
    L += ["", "### Efficiency, descriptive only [P6.5]", "", "| Arm | Exam tool | Searches/question | Tokens/question |",
          "|---|---|---|---|"]
    for k, e in sorted(res["efficiency_exam"].items()):
        a, t = k.split("|")
        L.append(f"| {a} | {t} | {_f(e['searches_per_question'], '.2f')} | {_f(e['tokens_per_question'], '.0f')} |")
    tr = res.get("training")
    if tr:
        L += ["", "| Run | Status | Searches/attempt (training) | Learning: last 5 − first 5 updates, mean reward |",
              "|---|---|---|---|"]
        for r in tr["per_run"]:
            L.append(f"| {r['arm']}-s{r['seed']} | {r['status']} | {_f(r['searches_per_attempt'], '.3f')} | "
                     f"{_f(r['learning_last5_minus_first5'], '+.3f')} |")
    L += ["", "### Blocked hits per backend, by tier [P6.8]", "", "| Backend | Calls | Blocked | Tier A | Tier B | Untiered | Calls without tier fields |",
          "|---|---|---|---|---|---|---|"]
    for v, e in led.items():
        L.append(f"| {v} | {e['calls']} | {e['blocked']} | {e['blocked_a']} | {e['blocked_b']} | "
                 f"{e['blocked_untiered']} | {e['tier_missing_calls']} |")
    L += ["", "## Robustness (always reported) [P7]", "", "| Grading | Verdict (reported) | Changes vs Codex | Spread | Fraction below |",
          "|---|---|---|---|---|"]
    for v, b in res["robustness"].items():
        L.append(f"| {v} | {b['verdict_reported']} | {b['verdict_changes']} | {pts(b['permutation']['real_spread'])} | "
                 f"{b['permutation']['fraction_below']} |")
    L += ["", "| Judges | n | Agree (correct vs not) | Agree (3-way) |", "|---|---|---|---|"]
    for k, a in res["judge_agreement"].items():
        L.append(f"| {k} | {a['n']} | {_f(a['rate_correct_vs_not'], '.3f')} | {_f(a.get('rate_three_way'), '.3f')} |")
    L += ["", f"Needs_review counts: {res['needs_review_counts']}",
          f"Missing exam answers (counted not correct): {sum(res['missing_answers'].values())} in {len(res['missing_answers'])} cells",
          "", "| Exam tool | Searches | Failed | Failure rate | Blocked results |", "|---|---|---|---|---|"]
    for c, e in res["search_failures_exam"].items():
        L.append(f"| {c} | {e['searches']} | {e['failures']} | {_f(e['rate'], '.4f')} | {e['blocked_results']} |")
    if tr:
        bad = ["{}-s{} ({})".format(r["arm"], r["seed"], r["status"]) for r in tr["incomplete_or_failed"]]
        L += ["", f"Incomplete or failed runs: {bad}",
              f"Missing runs: {tr['missing_runs']}", f"Skipped vendors: {tr['skipped_vendors']}"]
        for x in tr.get("excluded_attempts") or []:
            L.append(f"- Excluded attempt {x.get('run')}: {x.get('reason')}; replaced by {x.get('replaced_by')}")
    L += ["", "### Seed-to-seed spread [P7.6] (other-tools accuracy; controls: all live tools; Codex, pooled)", "",
          "The bootstrap intervals resample 3 seeds with replacement, so they under-cover once the seed-to-seed "
          "spread reaches about 2 points (section 11.7). The permutation test does not depend on this.", "",
          "| Arm | Seeds | Raw SD [95%] | tau_hat [95%] |", "|---|---|---|---|"]
    for a, s in res["seed_spread"].items():
        L.append(f"| {a} | {s['seeds']} | {ci_text({'point': s['raw_sd'], 'lo': s['raw_sd_lo'], 'hi': s['raw_sd_hi']})} | "
                 f"{ci_text({'point': s['tau_hat'], 'lo': s['tau_hat_lo'], 'hi': s['tau_hat_hi']})} |")
    L += ["", f"Primary vendors, root mean square tau_hat: {pts(res['seed_spread_primary_vendors_rms_tau_hat'])} points",
          "", "Per-seed values for every cell: per_seed_cells.csv", "", "## Exploratory [P8]", "", "None computed by this script."]
    return "\n".join(L) + "\n"


def write_outputs(res, design, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t1 = [dict(scope=sc, **r) for sc in ["pooled"] + design.datasets for r in table1(res, design, sc)]
    t2 = [dict(scope=sc, **r) for sc in ["pooled"] + design.datasets for r in table2(res, design, sc)]
    write_csv(out / "table1.csv", t1)
    write_csv(out / "table2.csv", t2)
    (out / "table1.md").write_text(md_table1(table1(res, design), "Table 1 (pooled, 252 questions)") + "\n")
    (out / "table2.md").write_text(md_table2(table2(res, design), design, "Table 2a: accuracy (pooled)", "accuracy")
                                   + "\n\n" + md_table2(table2(res, design), design,
                                                        "Table 2b: gain over the untrained model (pooled)", "gain") + "\n")
    write_csv(out / "per_seed_cells.csv", res["per_seed_cells"])
    pairs = [{"pair": k, **{kk: vv for kk, vv in v.items()}, **{f"holm_{kk}": vv for kk, vv in
             res["primary"]["holm"].get(k, {}).items()}} for k, v in res["primary"]["pairs"].items()]
    write_csv(out / "pairs.csv", pairs)
    slim = {k: v for k, v in res.items() if k != "per_seed_cells"}
    (out / "results.json").write_text(json.dumps(slim, indent=1, sort_keys=True, default=str) + "\n")
    (out / "report.md").write_text(md_report(res, design))


# ----------------------------------------------------------------------------------------------------------- training collector
RUN_NAME = re.compile(r"^(?P<arm>[a-z_]+)-s(?P<seed>\d+)$")


def collect_training(runs_root):
    """Read-only. One record per run directory named <arm>-s<seed> directly under runs_root (archived failures,
    named <arm>-s<seed>.attempt<k> under failed/, do not match): status.json, trace.jsonl (update_completed,
    rollout_ungraded), ledger.jsonl (search_call), training_summary.json (in the run dir or its arm/ subdir).
    NOT YET RUN ON REAL FILES (runs/ was not opened while drafting). Preferred input: the clean-run manifest of the
    exam-side list, item 9."""
    out = []
    for d in sorted(Path(runs_root).iterdir()):
        m = RUN_NAME.match(d.name)
        if not d.is_dir() or not m:
            continue
        status = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        summ = None
        for p in (d / "training_summary.json", d / "arm" / "training_summary.json"):
            if p.exists():
                summ = json.loads(p.read_text())
        trace = read_jsonl([d / "trace.jsonl"]) if (d / "trace.jsonl").exists() else []
        ledger = read_jsonl([d / "ledger.jsonl"]) if (d / "ledger.jsonl").exists() else []
        updates = {r["optimizer_step"] for r in trace if r.get("event") == "update_completed"}
        rollouts = {r["attempt_id"]: r for r in trace if r.get("event") == "rollout_ungraded"}
        calls = [r for r in ledger if r.get("kind") == "search_call"]
        n_updates = len(updates)
        complete = bool(summ) and summ.get("optimizer_steps") == 30 and n_updates >= 30
        out.append({"arm": m["arm"], "seed": int(m["seed"]),
                    "status": "complete" if complete else (status.get("state") or "incomplete"),
                    "updates": n_updates,
                    "mean_raw_reward_per_update": (summ or {}).get("mean_raw_reward_per_update"),
                    "needs_review_total": (summ or {}).get("needs_review_total"),
                    "searches_per_attempt": (sum(r.get("searches", 0) for r in rollouts.values()) / len(rollouts))
                    if rollouts else None,
                    "search_calls": len(calls), "search_failures": sum(1 for r in calls if not r.get("ok"))})
    return out


# ----------------------------------------------------------------------------------------------------------- CLI
def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_decision(path):
    """[P4.4] the user's dated checkpoint decision: {"date": "YYYY-MM-DD", "decision": ..., "reason": ...}."""
    d = json.loads(Path(path).read_text())
    if not (isinstance(d.get("date"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["date"])
            and d.get("decision") and d.get("reason")):
        raise InputError("checkpoint decision record needs date (YYYY-MM-DD), decision and reason")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "checkpoint"):
        r = sub.add_parser(name)
        r.add_argument("--config", required=True)
        r.add_argument("--questions", required=True)
        r.add_argument("--exam", required=True, nargs="+")
        r.add_argument("--runs", required=True, help="clean-run list (status 'complete' = 30/30 clean) [P0.15]: "
                       "private/reports/clean_runs.json or a plain list")
        r.add_argument("--training", help="collect-training output: training metrics per run [P6.5, 6.6, 7.4]")
        r.add_argument("--out", required=True)
        r.add_argument("--n-boot", type=int, default=N_BOOT)
        if name == "run":
            r.add_argument("--models")
            r.add_argument("--exam-searches", nargs="*")
            r.add_argument("--checkpoint-decision", required=True)
            r.add_argument("--n-perm", type=int, default=N_PERM)
    c = sub.add_parser("collect-training")
    c.add_argument("--runs-root", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "collect-training":
        Path(a.out).write_text(json.dumps(collect_training(a.runs_root), indent=1) + "\n")
        return 0
    config = json.loads(Path(a.config).read_text())
    design = Design(config)
    questions = load_questions(a.questions, design)
    rows = read_jsonl(a.exam)
    runs, excluded = load_runs(a.runs, a.training)
    inputs = {"config_sha256": sha256_file(a.config), "questions_sha256": sha256_file(a.questions),
              "exam_rows": len(rows), "script_sha256": sha256_file(__file__)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "checkpoint":
        cp = checkpoint(rows, questions, design, runs=runs, n_boot=a.n_boot)
        cp["inputs"] = inputs
        (out / "checkpoint.json").write_text(json.dumps(cp, indent=1, sort_keys=True, default=str) + "\n")
        (out / "checkpoint.md").write_text(md_checkpoint(cp, design))
        print(json.dumps({"spread_flag_above": cp["spread_flag"]["above"], "out": str(out)}))
        return 0
    decision = load_decision(a.checkpoint_decision)
    models = json.loads(Path(a.models).read_text()) if a.models else None
    searches = read_jsonl(a.exam_searches) if a.exam_searches else None
    res = analyze(rows, questions, design, models=models, runs=runs, excluded_runs=excluded, exam_searches=searches,
                  n_boot=a.n_boot,
                  n_perm=a.n_perm, checkpoint_decision=decision)
    res["inputs"] = inputs
    write_outputs(res, design, out)
    print(json.dumps({"verdict_reported": res["primary"]["verdict_reported"], "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
