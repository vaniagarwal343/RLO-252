#!/usr/bin/env python3
"""Precision estimate for the RLO-252 vendor comparison, from September's exam answers only. Stdlib only.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python analysis/precision_estimate.py --out private/drafts/precision_estimate

Reads (read-only) September formal-v2-001 exam verdicts: 5 checkpoints x {keenable, valyu} x 150 questions
(September's grader of record, Claude; needs_review and null count as not correct). Estimates per-dataset variance
components (question, question x tool, question x model, residual) by two-way-with-interaction ANOVA, then simulates
the RLO-252 design (5 vendors x 3 seeds + untrained, 5 live tools, 126 + 126 questions) with no true vendor difference
and runs the analysis script's own bootstrap (questions within dataset and seeds together) to get the expected 95%
interval width of a vendor-pair difference in other-tools score, for seed-to-seed spreads tau = 0, 1, 2, 3 points.
Then the power of the primary permutation test for given true spreads.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "config" / "rlo.draft.json").exists())   # repo root
sys.path.insert(0, str(HERE))

import analyze as A  # noqa: E402
import simulate as S  # noqa: E402

LIVE_SEPT = ("keenable", "valyu")


def september_matrix(sept_root):
    path = Path(sept_root) / "results/environment_private/formal-v2-001/retrieval/received/results/evaluation_results.jsonl"
    y = defaultdict(dict)       # (dataset, qid) -> {(checkpoint, provider): 0/1}
    with path.open() as h:
        for line in h:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["split"] != "exam" or r["provider"] not in LIVE_SEPT:
                continue
            g = r.get("grading") or {}
            y[(r["dataset"], r["question_id"])][(r["checkpoint"], r["provider"])] = int(g.get("verdict") == "correct")
    return y, str(path)


def anova_components(table):
    """table: list over questions of dict {(m, t): y}, complete. Returns variance components and mean squares."""
    ms = sorted({m for row in table for (m, _) in row})
    ts = sorted({t for row in table for (_, t) in row})
    nq, nm, nt = len(table), len(ms), len(ts)
    Y = [[[row[(m, t)] for t in ts] for m in ms] for row in table]
    g = sum(Y[q][m][t] for q in range(nq) for m in range(nm) for t in range(nt)) / (nq * nm * nt)
    yq = [sum(Y[q][m][t] for m in range(nm) for t in range(nt)) / (nm * nt) for q in range(nq)]
    ym = [sum(Y[q][m][t] for q in range(nq) for t in range(nt)) / (nq * nt) for m in range(nm)]
    yt = [sum(Y[q][m][t] for q in range(nq) for m in range(nm)) / (nq * nm) for t in range(nt)]
    yqm = [[sum(Y[q][m]) / nt for m in range(nm)] for q in range(nq)]
    yqt = [[sum(Y[q][m][t] for m in range(nm)) / nm for t in range(nt)] for q in range(nq)]
    ymt = [[sum(Y[q][m][t] for q in range(nq)) / nq for t in range(nt)] for m in range(nm)]
    ss_q = nm * nt * sum((yq[q] - g) ** 2 for q in range(nq))
    ss_qm = nt * sum((yqm[q][m] - yq[q] - ym[m] + g) ** 2 for q in range(nq) for m in range(nm))
    ss_qt = nm * sum((yqt[q][t] - yq[q] - yt[t] + g) ** 2 for q in range(nq) for t in range(nt))
    ss_e = sum((Y[q][m][t] - yqm[q][m] - yqt[q][t] - ymt[m][t] + yq[q] + ym[m] + yt[t] - g) ** 2
               for q in range(nq) for m in range(nm) for t in range(nt))
    ms_q = ss_q / (nq - 1)
    ms_qm = ss_qm / ((nq - 1) * (nm - 1))
    ms_qt = ss_qt / ((nq - 1) * (nt - 1))
    ms_e = ss_e / ((nq - 1) * (nm - 1) * (nt - 1))
    var_qm = max(0.0, (ms_qm - ms_e) / nt)
    var_qt = max(0.0, (ms_qt - ms_e) / nm)
    var_q = max(0.0, (ms_q - ms_e - nt * var_qm - nm * var_qt) / (nm * nt))
    return {"n_questions": nq, "n_models": nm, "n_tools": nt, "mean": g,
            "ms_q": ms_q, "ms_qm": ms_qm, "ms_qt": ms_qt, "ms_e": ms_e,
            "sd_q": var_q ** 0.5, "sd_qm": var_qm ** 0.5, "sd_qt": var_qt ** 0.5, "sd_e": ms_e ** 0.5}


def small_design(config, arms):
    c = json.loads(json.dumps(config))
    c["arms"] = list(arms)
    c["exam"]["conditions"] = [t for t in c["exam"]["conditions"] if t in c["live_search_backends"]]
    return A.Design(c)


def _crn(nq, reps, seed, nm=5, nt=2):
    rng = random.Random(seed)
    return [([rng.gauss(0, 1) for _ in range(nq)], [[rng.gauss(0, 1) for _ in range(nt)] for _ in range(nq)],
             [[rng.gauss(0, 1) for _ in range(nm)] for _ in range(nq)],
             [[[rng.gauss(0, 1) for _ in range(nt)] for _ in range(nm)] for _ in range(nq)]) for _ in range(reps)]


def latent_moments(theta, crn):
    mu, sq, sqt, sqm = theta
    acc = defaultdict(list)
    for zl, za, zb, ze in crn:
        table = []
        for q in range(len(zl)):
            table.append({(m, t): int(mu + sq * zl[q] + sqt * za[q][t] + sqm * zb[q][m] + ze[q][m][t] > 0)
                          for m in range(len(zb[q])) for t in range(len(za[q]))})
        c = anova_components(table)
        for k in ("mean", "ms_q", "ms_qt", "ms_qm", "ms_e"):
            acc[k].append(c[k])
    return {k: statistics.fmean(v) for k, v in acc.items()}


FIT_KEYS = ("mean", "ms_q", "ms_qt", "ms_qm")


def nelder_mead(f, x0, step=0.3, iters=250, tol=1e-7):
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (step if j == i else 0) for j in range(n)] for i in range(n)]
    vals = [f(x) for x in pts]
    for _ in range(iters):
        order = sorted(range(n + 1), key=vals.__getitem__)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[j] + 2 * (cen[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (pts[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [[pts[0][j] + 0.5 * (p[j] - pts[0][j]) for j in range(n)] for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = min(range(n + 1), key=vals.__getitem__)
    return pts[i], vals[i]


def fit_latent(target, nq, seed, reps=40):
    """Method of moments by simulation with common random numbers: latent mu and three SDs matched to September's
    mean, MS_Q, MS_QT, MS_QM; MS_E is left out of the fit and used as the check."""
    crn = _crn(nq, reps, seed)

    def obj(x):
        th = (x[0], abs(x[1]), abs(x[2]), abs(x[3]))
        m = latent_moments(th, crn)
        return sum(((m[k] - target[k]) / target[k]) ** 2 for k in FIT_KEYS)

    x, v = nelder_mead(obj, [0.0, 1.5, 1.0, 0.5])
    th = (x[0], abs(x[1]), abs(x[2]), abs(x[3]))
    m = latent_moments(th, _crn(nq, reps, seed + 1))      # fresh draws for the check
    return {"mu": th[0], "sd_q": th[1], "sd_qt": th[2], "sd_qm": th[3], "objective": v,
            "check": {k: {"september": target[k], "fitted_model": m[k]} for k in ("mean", "ms_q", "ms_qt", "ms_qm", "ms_e")}}


def latent_slope(lat, seed, n=200000):
    """Accuracy change per unit latent shift at the dataset's mean (central difference, common random numbers)."""
    rng = random.Random(seed)
    sd = (lat["sd_q"] ** 2 + lat["sd_qt"] ** 2 + lat["sd_qm"] ** 2 + 1) ** 0.5
    zs = [lat["mu"] + sd * rng.gauss(0, 1) for _ in range(n)]
    h = 0.05
    return (sum(z + h > 0 for z in zs) - sum(z - h > 0 for z in zs)) / (2 * h * n)


def pair_stats(design, acc, models, seed_draw):
    U = A.UNTRAINED
    og = {}
    for v in design.vendors:
        ss = [s for s in seed_draw if (v, s) in models]
        og[v] = sum(sum(acc[(v, s, t)] - acc[(U, None, t)] for t in design.others(v)) / len(design.others(v))
                    for s in ss) / len(ss)
    return {f"pair|{a}|{b}": og[a] - og[b] for a, b in combinations(design.vendors, 2)}


def sim_params(lat, slope, design):
    return {"latent": {d: lat[d] for d in design.datasets}, "slope": {d: slope[d] for d in design.datasets}}


def width_study(design, params, taus, reps, n_boot, seed):
    out = {}
    models = [(A.UNTRAINED, None)] + [(v, s) for v in design.vendors for s in design.seeds]
    for tau in taus:
        widths, covered, all_within, sds = [], 0, 0, []
        t0 = time.time()
        for r in range(reps):
            rows, qs = S.simulate_exam_latent(design, seed=seed + 1000 * r + int(tau * 1e4), tau=tau / 100,
                                              train_gain=0.03, models=models, **params)
            grid = A.Grid(rows, qs, design, variants=("codex",))
            boot = A.bootstrap(grid, ["codex"], ["pooled"], n_boot, seed + r, stats_fn=pair_stats)[("codex", "pooled")]
            within = True
            for k, vals in boot.items():
                lo, hi = A.interval(vals)
                widths.append(hi - lo)
                sds.append(statistics.pstdev(vals))
                covered += lo <= 0 <= hi
                within &= (lo >= -A.EQUIV_MARGIN and hi <= A.EQUIV_MARGIN)
            all_within += within
        n_int = len(widths)
        out[tau] = {"reps": reps, "n_boot": n_boot, "mean_width_points": 100 * statistics.fmean(widths),
                    "median_width_points": 100 * statistics.median(widths),
                    "mean_boot_sd_points": 100 * statistics.fmean(sds),
                    "coverage_of_true_zero": covered / n_int,
                    "p_all_ten_within_pm4": all_within / reps,
                    "pair_mde80_points_approx": 100 * 2.80 * statistics.fmean(widths) / 3.92,
                    "seconds": round(time.time() - t0, 1)}
        print(f"tau={tau}: {out[tau]}", flush=True)
    return out


def power_study(design, params, taus, deltas, reps, n_perm, seed):
    models = [(A.UNTRAINED, None)] + [(v, s) for v in design.vendors for s in design.seeds]
    vend = design.vendors
    scenarios = {"one_vendor_apart": lambda D: {vend[0]: D},
                 "evenly_spread": lambda D: {v: D * i / (len(vend) - 1) for i, v in enumerate(vend)}}
    out = {}
    ones = {d: [1] * n for d, n in design.per_dataset.items()}
    for name, mk in scenarios.items():
        for tau in taus:
            for D in deltas:
                hits = 0
                for r in range(reps):
                    rows, qs = S.simulate_exam_latent(design, seed=seed + 7919 * r + int(1e4 * tau) + int(1e6 * D),
                                                      tau=tau / 100, train_gain=0.03, effect=mk(D / 100),
                                                      models=models, **params)
                    grid = A.Grid(rows, qs, design, variants=("codex",))
                    acc = grid.cell_acc("codex", ones)["pooled"]
                    perm = A.permutation_test(design, acc, grid.models, n_perm, seed + r)
                    hits += bool(perm["matters"])
                out[f"{name}|tau={tau}|delta={D}"] = hits / reps
                print(f"{name} tau={tau} delta={D}: power {hits / reps:.2f}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "rlo.draft.json"))
    ap.add_argument("--out", required=True, help="output path stem (writes .json and .md)")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--power-reps", type=int, default=60)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args(argv)
    config = json.loads(Path(a.config).read_text())
    sept_root = (ROOT / json.loads((ROOT / "private" / "local_paths.json").read_text())["september_root"]).resolve()
    y, src = september_matrix(sept_root)
    comp = {}
    for d in ("hotpotqa", "musique"):
        table = [cells for (ds, q), cells in sorted(y.items()) if ds == d and len(cells) == 10]
        comp[d] = anova_components(table)
    design = small_design(config, [v for v in config["arms"] if v in config["live_search_backends"]])
    lat, slope = {}, {}
    for k, d in enumerate(design.datasets):
        f = fit_latent(comp[d], comp[d]["n_questions"], a.seed + 17 * k)
        lat[d] = {x: f[x] for x in ("mu", "sd_q", "sd_qt", "sd_qm")}
        slope[d] = latent_slope(lat[d], a.seed + 31 * k)
        comp[d]["latent_fit"] = f
        comp[d]["slope_accuracy_per_latent_unit"] = slope[d]
        print(d, json.dumps(f), "slope", slope[d], flush=True)
    params = sim_params(lat, slope, design)
    check = {d: comp[d]["latent_fit"]["check"] for d in design.datasets}
    taus = [0, 1, 2, 3]
    widths = width_study(design, params, taus, a.reps, a.n_boot, a.seed)
    power = power_study(design, params, taus, [0, 2, 4, 6, 8, 10], a.power_reps, a.n_perm, a.seed + 99)
    res = {"source": src, "grader": "September Claude verdicts (needs_review/null = not correct)",
           "september_cells": "5 checkpoints x {keenable, valyu} x 75 questions per dataset", "components": comp,
           "generative_check": check, "design": {"vendors": design.vendors, "seeds": design.seeds,
                                                 "live": design.live, "per_dataset": design.per_dataset},
           "settings": vars(a), "widths": widths, "power": power}
    Path(a.out + ".json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
