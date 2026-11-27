"""Simulated RLO-252 exam data with a known answer (tests, demo tables, precision estimate). Stdlib only.

Generative model, one answer per (model, condition, question):
    p = clip(p_q + a_{q,t} + b_{q,m} + offset_m + effect(arm, t) + home(arm, t) + cond_offset_t, 0, 1);  y ~ Bernoulli(p)
p_q ~ Beta (mean `base[dataset]`, sd `sd_q`); a_{q,t} ~ N(0, sd_qt) shared by all models on tool t;
b_{q,m} ~ N(0, sd_qm) per model; offset_m = train_gain + N(0, tau) for trained models (tau = seed-to-seed spread),
0 for the untrained model. All quantities are proportions (0.01 = 1 point).
"""
from __future__ import annotations

import math
import random

from analyze import UNTRAINED


def beta_draw(rng, mean, sd):
    var = sd * sd
    if var <= 0:
        return mean
    common = mean * (1 - mean) / var - 1
    if common <= 0:
        raise ValueError("sd_q too large for the mean")
    return rng.betavariate(mean * common, (1 - mean) * common)


def default_models(design, conditions=None):
    return [(UNTRAINED, None)] + [(a, s) for a in design.arms for s in design.seeds]


def simulate_exam(design, *, seed, base=None, sd_q=0.30, sd_qt=0.10, sd_qm=0.08, tau=0.0, train_gain=0.03,
                  effect=None, home=None, cond_offset=None, models=None, conditions=None,
                  needs_review_rate=0.0, jev_flip=0.03, em_keep=0.55, missing_rate=0.0, questions=None):
    rng = random.Random(seed)
    base = base or {"hotpotqa": 0.50, "musique": 0.30}
    cond_offset = {"no_search": -0.25, **(cond_offset or {})}
    effect = effect or {}
    home = home or {}
    conditions = conditions or design.conditions
    if questions is None:
        questions = {d: [f"{d}-{i:03d}" for i in range(n)] for d, n in design.per_dataset.items()}
    models = models or default_models(design)
    per = lambda x, d: x[d] if isinstance(x, dict) else x          # noqa: E731  float or {dataset: float}
    pq = {(d, q): beta_draw(rng, base[d], per(sd_q, d)) for d, ids in questions.items() for q in ids}
    a = {(q, t): rng.gauss(0, per(sd_qt, d)) for (d, q) in pq for t in conditions}
    rows = []
    for (arm, s) in models:
        off = 0.0 if arm == UNTRAINED else train_gain + (rng.gauss(0, tau) if tau else 0.0)
        for (d, q), p0 in pq.items():
            b = rng.gauss(0, per(sd_qm, d)) if per(sd_qm, d) else 0.0
            for t in conditions:
                e = effect(arm, t) if callable(effect) else effect.get(arm, 0.0)
                p = p0 + a[(q, t)] + b + off + e + (home.get(arm, 0.0) if t == arm else 0.0) + cond_offset.get(t, 0.0)
                p = min(1.0, max(0.0, p))
                y = rng.random() < p
                u_nr, u_j, u_em, u_miss = rng.random(), rng.random(), rng.random(), rng.random()
                if u_miss < missing_rate:
                    continue
                codex = "needs_review" if u_nr < needs_review_rate else ("correct" if y else "incorrect")
                jev = codex if u_j >= jev_flip else ("incorrect" if codex == "correct" else "correct")
                searches = 0 if t == "no_search" else 1 + int(rng.random() * 3)
                rows.append({"question_id": q, "dataset": d, "arm": arm, "seed": s, "condition": t,
                             "status": "answered", "codex": codex, "jev": jev,
                             "exact_match": bool(y and u_em < em_keep), "searches": searches,
                             "search_failures": int(searches and rng.random() < 0.01),
                             "generated_tokens": 150 + int(rng.random() * 600)})
    return rows, questions


CHARS = {"exa": 776, "serper": 140, "perplexity": 940, "keenable": 801, "parallel": 1537}   # Stage 2 probe means


def simulate_exam_searches(design, *, seed, calls_per_vendor=200):
    rng = random.Random(seed)
    out = []
    for v in design.live:
        for _ in range(calls_per_vendor):
            n = 5 - int(rng.random() < 0.1)
            ba, bb = int(rng.random() < 0.05), int(rng.random() < 0.02)
            out.append({"kind": "search_call", "stage": "exam", "vendor": v, "ok": True, "results": n,
                        "blocked": ba + bb, "blocked_a": ba, "blocked_b": bb,
                        "chars_delivered": int(n * CHARS.get(v, 1000) * (0.8 + 0.4 * rng.random()))})
    return out


def simulate_runs(design, *, seed, incomplete=()):
    rng = random.Random(seed)
    out = []
    for a in design.arms:
        for s in design.seeds:
            start = 0.35 + 0.1 * rng.random()
            rew = [min(1.0, start + 0.004 * u + rng.gauss(0, 0.03)) for u in range(30)]
            bad = (a, s) in incomplete
            out.append({"arm": a, "seed": s, "status": "stopped_vendor_guard" if bad else "complete",
                        "updates": 17 if bad else 30, "mean_raw_reward_per_update": rew[:17] if bad else rew,
                        "needs_review_total": int(rng.random() * 4),
                        "searches_per_attempt": 0.0 if a == "no_search" else 0.9 + 0.3 * rng.random(),
                        "search_calls": 0 if a == "no_search" else 1800, "search_failures": 0 if a == "no_search" else 3})
    return out



def simulate_exam_latent(design, *, seed, latent, slope, tau=0.0, train_gain=0.03, effect=None, models=None,
                         conditions=None, questions=None):
    """Threshold (probit) version: y = 1[L_q + A_qt + B_qm + shift_m + e > 0], e ~ N(0, 1).
    latent[d] = {"mu", "sd_q", "sd_qt", "sd_qm"} on the latent scale; effects, train_gain and tau are given in
    accuracy proportions and converted with slope[d] (accuracy per unit latent shift near the dataset mean)."""
    rng = random.Random(seed)
    effect = effect or {}
    conditions = conditions or design.conditions
    if questions is None:
        questions = {d: [f"{d}-{i:03d}" for i in range(n)] for d, n in design.per_dataset.items()}
    models = models or default_models(design)
    L = {(d, q): latent[d]["mu"] + rng.gauss(0, latent[d]["sd_q"]) for d, ids in questions.items() for q in ids}
    Aq = {(q, t): rng.gauss(0, latent[d]["sd_qt"]) for (d, q) in L for t in conditions}
    rows = []
    for (arm, s) in models:
        off = 0.0 if arm == UNTRAINED else train_gain + (rng.gauss(0, tau) if tau else 0.0)
        for (d, q), l0 in L.items():
            b = rng.gauss(0, latent[d]["sd_qm"])
            for t in conditions:
                e = effect(arm, t) if callable(effect) else effect.get(arm, 0.0)
                y = l0 + Aq[(q, t)] + b + (off + e) / slope[d] + rng.gauss(0, 1) > 0
                rows.append({"question_id": q, "dataset": d, "arm": arm, "seed": s, "condition": t,
                             "status": "answered", "codex": "correct" if y else "incorrect",
                             "jev": "correct" if y else "incorrect", "exact_match": bool(y), "searches": 1,
                             "search_failures": 0, "generated_tokens": 300})
    return rows, questions
