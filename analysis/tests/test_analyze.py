"""Tests for analyze.py (private/drafts/analysis_next) on simulated data with known answers.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider private/drafts/analysis_next/tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "config" / "rlo.draft.json").exists())   # repo root
sys.path.insert(0, str(HERE.parent))

import analyze as A  # noqa: E402
import simulate as S  # noqa: E402

CONFIG = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
N = 126


@pytest.fixture(scope="module")
def design():
    return A.Design(CONFIG)


def det_rows(design, count, models=None, verdict_fn=None):
    """Deterministic data: in each (model, condition, dataset) the first `count(...)` questions are correct."""
    qs = {d: [f"{d}-{i:03d}" for i in range(n)] for d, n in design.per_dataset.items()}
    models = models or S.default_models(design)
    rows = []
    for arm, s in models:
        for t in design.conditions:
            for d, ids in qs.items():
                k = count(arm, s, t, d)
                for i, q in enumerate(ids):
                    y = i < k
                    v = verdict_fn(arm, s, t, d, i, y) if verdict_fn else ("correct" if y else "incorrect")
                    rows.append({"question_id": q, "dataset": d, "arm": arm, "seed": s, "condition": t,
                                 "status": "answered", "codex": v, "jev": "correct" if y else "incorrect",
                                 "exact_match": y, "searches": 0 if t == "no_search" else 2, "search_failures": 0,
                                 "generated_tokens": 400})
    return rows, qs


def count_a(design):
    def count(arm, s, t, d):
        if t == "no_search":
            return {"no_search": 25}.get(arm, 20)
        if arm == A.UNTRAINED:
            return 50
        if arm == "no_search":
            return 45
        if arm == "offline_pool":
            return 52
        return 50 + 10 * (arm == "exa") + 6 * (t == arm) + design.seeds.index(s)
    return count


def point_stats(design, rows, qs, variant="codex", scope="pooled"):
    g = A.Grid(rows, qs, design)
    ones = {d: [1] * len(qs[d]) for d in design.datasets}
    return A.compute_stats(design, g.cell_acc(variant, ones)[scope], g.models, design.seeds)


# ------------------------------------------------------------------------------------------------ known answers
def test_design_comes_from_config(design):
    assert design.vendors == ["exa", "serper", "perplexity", "keenable", "parallel"]
    assert design.controls == ["no_search", "offline_pool"]
    assert design.live == design.vendors
    assert design.conditions[-1] == "no_search" and "offline_pool" not in design.conditions
    assert design.seeds == [20261121, 20261122, 20261123]
    assert design.per_dataset == {"hotpotqa": 126, "musique": 126}
    assert design.own("no_search") == "no_search" and design.own("offline_pool") is None
    assert design.others("exa") == ["serper", "perplexity", "keenable", "parallel"]
    assert design.others("offline_pool") == design.live


def test_exact_values_table1_pairs_sensitivity_home(design):
    rows, qs = det_rows(design, count_a(design))
    S_ = point_stats(design, rows, qs)
    f = lambda x: x / N  # noqa: E731
    exp = {
        "t1|exa|own_acc": f(67), "t1|exa|other_acc": f(61), "t1|exa|own_gain": f(17), "t1|exa|other_gain": f(11),
        "t1|serper|own_acc": f(57), "t1|serper|other_acc": f(51), "t1|serper|own_gain": f(7),
        "t1|serper|other_gain": f(1),
        "t1|no_search|own_acc": f(25), "t1|no_search|own_gain": f(5), "t1|no_search|other_acc": f(45),
        "t1|no_search|other_gain": f(-5),
        "t1|offline_pool|other_acc": f(52), "t1|offline_pool|other_gain": f(2),
        "t1|untrained|other_acc": f(50),
        "pair|exa|serper": f(10), "pair|exa|parallel": f(10), "pair|serper|perplexity": 0.0,
        "sens|vendor_vs_untrained": f(3), "sens|vendor_vs_no_search": f(8), "sens|vendor_vs_offline_pool": f(1),
        "home|exa": f(4.8), "home|parallel": f(4.8), "home|mean": f(4.8),
        "allmodels|exa": f(1154 / 22), "gain|exa|serper": f(11), "acc|untrained|no_search": f(20),
    }
    for k, v in exp.items():
        assert S_[k] == pytest.approx(v, abs=1e-12), k
    assert "t1|offline_pool|own_acc" not in S_ and "t1|untrained|own_gain" not in S_
    assert sum(k.startswith("pair|") for k in S_) == 10


def test_per_dataset_scope(design):
    def count(arm, s, t, d):
        return count_a(design)(arm, s, t, d) + (12 if (d == "musique" and arm == "exa" and t != "no_search") else 0)
    rows, qs = det_rows(design, count)
    assert point_stats(design, rows, qs, scope="hotpotqa")["pair|exa|serper"] == pytest.approx(10 / N)
    assert point_stats(design, rows, qs, scope="musique")["pair|exa|serper"] == pytest.approx(22 / N)
    assert point_stats(design, rows, qs, scope="pooled")["pair|exa|serper"] == pytest.approx(16 / N)


def test_needs_review_missing_and_failed_count_as_not_correct(design):
    def verdict(arm, s, t, d, i, y):
        if arm == "exa" and t == "serper" and i < 10:
            return "needs_review"
        if arm == "exa" and t == "perplexity" and i < 10:
            return None                                   # failed attempt: no verdict
        return "correct" if y else "incorrect"
    rows, qs = det_rows(design, lambda *a: 60, verdict_fn=verdict)
    rows = [r for r in rows if not (r["arm"] == "exa" and r["condition"] == "keenable" and r["question_id"].endswith(("000", "001")))]
    g = A.Grid(rows, qs, design)
    ones = {d: [1] * N for d in design.datasets}
    s0 = design.seeds[0]
    acc = g.cell_acc("codex", ones)["pooled"]
    assert acc[("exa", s0, "exa")] == pytest.approx(60 / N)
    assert acc[("exa", s0, "serper")] == pytest.approx(50 / N)           # needs_review = not correct
    assert acc[("exa", s0, "perplexity")] == pytest.approx(50 / N)       # no verdict = not correct
    assert acc[("exa", s0, "keenable")] == pytest.approx(58 / N)         # missing rows = not correct
    assert g.missing[("exa", s0, "keenable")] == 4
    upper = g.cell_acc("codex_needs_review_correct", ones)["pooled"]
    assert upper[("exa", s0, "serper")] == pytest.approx(60 / N)          # robustness: needs_review counted correct
    assert upper[("exa", s0, "perplexity")] == pytest.approx(50 / N)      # a null stays not correct
    assert upper[("exa", s0, "keenable")] == pytest.approx(58 / N)
    assert g.cell_acc("jev", ones)["pooled"][("exa", s0, "serper")] == pytest.approx(60 / N)


def test_identical_vendors_no_training_effect_is_uninformative(design):
    rows, qs = det_rows(design, lambda *a: 50)
    res = A.analyze(rows, qs, design, n_boot=200, n_perm=2000)
    P = res["primary"]
    assert P["permutation"]["real_spread"] == pytest.approx(0)
    assert P["permutation"]["fraction_below"] == 0 and not P["permutation"]["matters"]
    assert all(p["lo"] == pytest.approx(0) and p["hi"] == pytest.approx(0) for p in P["pairs"].values())
    assert P["verdict_computed"] == A.VERDICT_NODIFF
    assert P["sensitivity_includes_zero"] is True
    assert P["verdict_reported"] == A.VERDICT_UNINFORMATIVE                # never "no difference" [P3.2]


def test_identical_vendors_with_training_effect_is_no_difference(design):
    rows, qs = det_rows(design, lambda arm, s, t, d: 50 if arm == A.UNTRAINED else 58)
    res = A.analyze(rows, qs, design, n_boot=300, n_perm=2000)
    P = res["primary"]
    assert P["sensitivity"]["sens|vendor_vs_untrained"]["lo"] > 0
    assert P["verdict_reported"] == A.VERDICT_NODIFF
    assert "seed_extension_triggered" not in P


def test_one_vendor_apart_matters_known_fraction(design):
    """exa models +12 on every tool in every seed, nothing else differs. A shuffle ties the real spread only when the
    three exa models land under one label: probability 5 * (1/5)^3 = 1/25, so fraction below = 0.96 exactly in
    expectation."""
    rows, qs = det_rows(design, lambda arm, s, t, d: 50 if arm == A.UNTRAINED else (70 if arm == "exa" else 58))
    g = A.Grid(rows, qs, design)
    acc = g.cell_acc("codex", {d: [1] * N for d in design.datasets})["pooled"]
    perm = A.permutation_test(design, acc, g.models, 10_000, A.PERM_SEED)
    assert perm["real_spread"] == pytest.approx(12 / N)
    assert perm["fraction_below"] == pytest.approx(0.96, abs=0.01)
    assert perm["matters"] is True


def test_permutation_single_seed_never_matters(design):
    """With one seed every label holds one model, so every shuffle ties the real spread (exact answer: 0 below)."""
    d1 = A.Design(CONFIG, seeds=[20261121])
    rows, qs = det_rows(d1, lambda arm, s, t, d: 50 if arm == A.UNTRAINED else (90 if arm == "exa" else 58),
                        models=S.default_models(d1))
    g = A.Grid(rows, qs, d1)
    acc = g.cell_acc("codex", {d: [1] * N for d in d1.datasets})["pooled"]
    perm = A.permutation_test(d1, acc, g.models, 2000, 1)
    assert perm["fraction_below"] == 0 and perm["matters"] is False


def test_permutation_monte_carlo_matches_exhaustive_two_seeds(design):
    """Two seeds, noisy simulated data: the Monte Carlo fraction is within 0.015 of the exact one over all 120^2."""
    from itertools import permutations
    d2 = A.Design(CONFIG, seeds=[20261121, 20261122])
    rows, qs = S.simulate_exam(d2, seed=5, effect={"exa": 0.03, "serper": 0.015}, models=S.default_models(d2))
    g = A.Grid(rows, qs, d2)
    acc = g.cell_acc("codex", {d: [1] * N for d in d2.datasets})["pooled"]
    mc = A.permutation_test(d2, acc, g.models, 10_000, 3)
    real = mc["real_spread"]
    V = d2.vendors
    sc = {}
    for s in d2.seeds:
        for m in V:
            gn = {t: acc[(m, s, t)] - acc[(A.UNTRAINED, None, t)] for t in d2.live}
            for lab in V:
                sc[(lab, m, s)] = sum(gn[t] for t in d2.others(lab)) / 4
    perms = list(permutations(V))
    below = 0
    for p1 in perms:
        for p2 in perms:
            vals = [(sc[(V[i], p1[i], d2.seeds[0])] + sc[(V[i], p2[i], d2.seeds[1])]) / 2 for i in range(5)]
            below += (max(vals) - min(vals)) < real - A.TOL
    exact = below / len(perms) ** 2
    assert mc["fraction_below"] == pytest.approx(exact, abs=0.015)


def test_strong_simulated_effect_detected_and_null_not(design):
    rows, qs = S.simulate_exam(design, seed=11, tau=0.005, effect={"exa": 0.15})
    res = A.analyze(rows, qs, design, n_boot=400, n_perm=3000)
    P = res["primary"]
    assert P["verdict_computed"] == A.VERDICT_MATTERS
    for v in design.vendors[1:]:
        assert P["pairs"][f"pair|exa|{v}"]["lo"] > 0
    rows0, qs0 = S.simulate_exam(design, seed=12, tau=0.0)
    P0 = A.analyze(rows0, qs0, design, n_boot=300, n_perm=3000)["primary"]
    assert P0["verdict_computed"] != A.VERDICT_MATTERS


def test_bootstrap_reproducible_and_seed_sensitive(design):
    rows, qs = S.simulate_exam(design, seed=21, tau=0.01)
    g = A.Grid(rows, qs, design, variants=("codex",))
    b1 = A.bootstrap(g, ["codex"], ["pooled"], 100, 7)[("codex", "pooled")]
    b2 = A.bootstrap(g, ["codex"], ["pooled"], 100, 7)[("codex", "pooled")]
    b3 = A.bootstrap(g, ["codex"], ["pooled"], 100, 8)[("codex", "pooled")]
    assert b1["pair|exa|serper"] == b2["pair|exa|serper"]
    assert b1["pair|exa|serper"] != b3["pair|exa|serper"]


def test_bootstrap_resamples_seeds_together(design):
    """Seed-only differences: exa better than serper in seed 1 only. exa - serper is exactly 0 in a draw iff seed 1
    is not drawn (or none of the 12 differing questions per dataset is drawn, chance ~e^-24): (2/3)^3 = 0.296."""
    s1 = design.seeds[0]
    rows, qs = det_rows(design, lambda arm, s, t, d: 50 if arm == A.UNTRAINED else (70 if (arm == "exa" and s == s1) else 58))
    g = A.Grid(rows, qs, design, variants=("codex",))
    b = A.bootstrap(g, ["codex"], ["pooled"], 2000, 3)[("codex", "pooled")]["pair|exa|serper"]
    zero = sum(abs(x) < 1e-12 for x in b) / len(b)
    assert zero == pytest.approx(8 / 27, abs=0.04)
    assert min(b) >= -1e-12


def test_holm(design):
    rows, qs = S.simulate_exam(design, seed=31, effect={"exa": 0.10, "serper": 0.05})
    g = A.Grid(rows, qs, design, variants=("codex",))
    b = A.bootstrap(g, ["codex"], ["pooled"], 1000, 9)[("codex", "pooled")]
    keys = [k for k in b if k.startswith("pair|")]
    h = A.holm(keys, b)
    ranks = sorted(h.values(), key=lambda x: x["rank"])
    assert [r["rank"] for r in ranks] == list(range(1, 11))
    assert all(ranks[i]["p_holm"] <= ranks[i + 1]["p_holm"] + 1e-15 for i in range(9))
    assert ranks[0]["level"] == pytest.approx(1 - 0.05 / 10)
    for k in keys:
        lo, hi = A.interval(b[k])
        assert h[k]["lo"] <= lo + 1e-12 and h[k]["hi"] >= hi - 1e-12     # never narrower than uncorrected


def test_vendor_with_no_clean_run(design):
    """[P0.15] parallel has no model at all: four vendors in the primary test, home advantage on those four."""
    models = [m for m in S.default_models(design) if m[0] != "parallel"]
    rows, qs = S.simulate_exam(design, seed=41, models=models)
    res = A.analyze(rows, qs, design, n_boot=200, n_perm=1000)
    P = res["primary"]
    assert P["primary_vendors"] == ["exa", "serper", "perplexity", "keenable"]
    assert len(P["pairs"]) == 6 and len(P["holm"]) == 6
    assert "parallel" not in P["permutation"]["vendors"]
    assert "home|exa" in res["scopes"]["pooled"] and "home|parallel" not in res["scopes"]["pooled"]
    assert res["secondary_vendors"]["vendors"] == {}


def test_vendor_short_of_three_seeds_is_secondary(design):
    """[P0.15] parallel has 2 clean seeds: out of the primary test, reported as secondary."""
    s3 = design.seeds[2]
    models = [m for m in S.default_models(design) if m != ("parallel", s3)]
    rows, qs = S.simulate_exam(design, seed=43, models=models)
    res = A.analyze(rows, qs, design, n_boot=200, n_perm=1000)
    P = res["primary"]
    assert "parallel" not in P["primary_vendors"] and len(P["pairs"]) == 6
    assert all("parallel" not in k for k in P["pairs"])
    assert res["design"]["secondary_vendors"] == ["parallel"]
    sv = res["secondary_vendors"]
    assert sv["vendors"] == {"parallel": design.seeds[:2]}
    assert sorted(sv["pairs"]) == sorted(f"pair|{v}|parallel" for v in ["exa", "serper", "perplexity", "keenable"])
    assert sv["other_tools_score"]["parallel"]["point"] is not None
    assert "home|parallel" not in res["scopes"]["pooled"]
    t1 = {r["arm"]: r for r in A.table1(res, design)}
    assert t1["parallel"]["vendor_role"] == "secondary" and t1["exa"]["vendor_role"] == "primary"


def test_fewer_than_three_primary_vendors_is_exploratory(design):
    s3 = design.seeds[2]
    models = [m for m in S.default_models(design) if not (m[0] in ("perplexity", "keenable", "parallel") and m[1] == s3)]
    rows, qs = S.simulate_exam(design, seed=44, models=models, effect={"exa": 0.15})
    res = A.analyze(rows, qs, design, n_boot=100, n_perm=500)
    P = res["primary"]
    assert P["primary_vendors"] == ["exa", "serper"]
    assert P["verdict_computed"] == A.VERDICT_EXPLORATORY == P["verdict_reported"]
    assert P["permutation"]["real_spread"] is None
    assert "home|mean" not in res["scopes"]["pooled"]
    assert all(b["verdict_reported"] == A.VERDICT_EXPLORATORY for b in res["robustness"].values())


def test_only_clean_runs_are_examined(design):
    rows, qs = det_rows(design, lambda *a: 50)
    runs = S.simulate_runs(design, seed=1, incomplete={("serper", design.seeds[1])})
    with pytest.raises(A.InputError, match="30/30 cleanly"):
        A.Grid(rows, qs, design, clean=A.clean_models(runs))
    kept = [r for r in rows if not (r["arm"] == "serper" and r["seed"] == design.seeds[1])]
    g = A.Grid(kept, qs, design, clean=A.clean_models(runs))
    assert "serper" in g.secondary_vendors
    retried = runs + [{"arm": "serper", "seed": design.seeds[1], "status": "complete"}]   # a clean retry counts
    assert "serper" in A.Grid(rows, qs, design, clean=A.clean_models(retried)).primary_vendors


def test_sensitivity_rule_applies_only_when_not_matters():
    """[P3.2] user decision C2."""
    for computed in (A.VERDICT_INCONCLUSIVE, A.VERDICT_NODIFF):
        assert A.reported_verdict(computed, True) == A.VERDICT_UNINFORMATIVE
        assert A.reported_verdict(computed, False) == computed
    assert A.reported_verdict(A.VERDICT_MATTERS, True) == A.VERDICT_MATTERS
    assert A.reported_verdict(A.VERDICT_EXPLORATORY, True) == A.VERDICT_EXPLORATORY


def test_matters_survives_zero_pooled_effect(design):
    """Vendors help and hurt so the pooled training effect is ~0, but the vendor spread is large: reported 'matters'."""
    eff = {"exa": 0.12, "serper": 0.06, "perplexity": 0.0, "keenable": -0.06, "parallel": -0.12}
    rows, qs = S.simulate_exam(design, seed=45, tau=0.0, train_gain=0.0, effect=eff)
    P = A.analyze(rows, qs, design, n_boot=300, n_perm=2000)["primary"]
    assert P["sensitivity_includes_zero"] is True
    assert P["verdict_computed"] == A.VERDICT_MATTERS == P["verdict_reported"]


def test_spread_stats_formula_and_unbiasedness():
    import random
    sc = {1: {"h": [1, 1, 0, 0], "m": [1, 0]}, 2: {"h": [1, 0, 0, 0], "m": [1, 0]}, 3: {"h": [1, 1, 1, 0], "m": [0, 0]}}
    r = A.spread_stats(sc)
    accs = [3 / 6, 2 / 6, 3 / 6]
    m = sum(accs) / 3
    raw_var = sum((a - m) ** 2 for a in accs) / 2
    assert r["raw_sd"] == pytest.approx(raw_var ** 0.5)
    def vom(i, j):
        tot = 0.0
        for d, n in (("h", 4), ("m", 2)):
            xs = [a - b for a, b in zip(sc[i][d], sc[j][d])]
            mu = sum(xs) / n
            tot += (n / 6) ** 2 * (sum((x - mu) ** 2 for x in xs) / (n - 1)) / n
        return tot
    noise = (vom(1, 2) + vom(1, 3) + vom(2, 3)) / 3
    assert r["tau_hat"] == pytest.approx(max(0.0, raw_var - noise / 2) ** 0.5)
    assert A.spread_stats({1: sc[1], 2: sc[1]})["raw_sd"] == 0 and A.spread_stats({1: sc[1]})["raw_sd"] is None
    rng = random.Random(7)
    p = {d: [rng.random() for _ in range(126)] for d in ("h", "m")}
    for tau in (0.0, 0.04):
        est = []
        for _ in range(300):
            off = {s: rng.gauss(0, tau) for s in (1, 2, 3)}
            x = {s: {d: [int(rng.random() < min(1, max(0, q + off[s]))) for q in p[d]] for d in p} for s in off}
            r = A.spread_stats(x)
            est.append(r["raw_sd"] ** 2 - r["noise_sd_per_seed"] ** 2)       # unfloored tau^2 estimate
        assert sum(est) / len(est) == pytest.approx(tau ** 2, abs=0.0005)


def test_seed_spread_reported(design):
    rows, qs = S.simulate_exam(design, seed=46, tau=0.0)
    res = A.analyze(rows, qs, design, n_boot=50, n_perm=200)
    sp = res["seed_spread"]
    assert set(sp) == set(design.arms)
    assert all(s["seeds"] == 3 and s["raw_sd"] is not None and s["tau_hat_lo"] is not None for s in sp.values())
    assert res["seed_spread_primary_vendors_rms_tau_hat"] is not None


def test_input_validation(design):
    rows, qs = det_rows(design, lambda *a: 50)
    with pytest.raises(A.InputError, match="duplicate"):
        A.Grid(rows + rows[:1], qs, design)
    bad = dict(rows[0], question_id="not-an-exam-question")
    with pytest.raises(A.InputError, match="not in the exam question list"):
        A.Grid(rows + [bad], qs, design)
    bad = dict(rows[100], seed=1, arm="exa")
    with pytest.raises(A.InputError, match="seed"):
        A.Grid(rows + [bad], qs, design)
    with pytest.raises(A.InputError, match="untrained"):
        A.Grid([r for r in rows if r["arm"] != A.UNTRAINED], qs, design)
    with pytest.raises(A.InputError):
        A.check_questions({"hotpotqa": qs["hotpotqa"][:-1], "musique": qs["musique"]}, design)


def test_agreement_and_training_summaries(design):
    rows = [{"codex": "correct", "jev": "correct", "exact_match": True},
            {"codex": "correct", "jev": "needs_review", "exact_match": False},
            {"codex": "incorrect", "jev": "incorrect", "exact_match": False},
            {"codex": None, "jev": "correct", "exact_match": None}]
    ag = A.agreement(rows)
    assert ag["codex_vs_jev"]["n"] == 3 and ag["codex_vs_jev"]["agree_three_way"] == 2
    assert ag["codex_vs_jev"]["agree_correct_vs_not"] == 2
    assert ag["codex_vs_exact_match"]["agree_correct_vs_not"] == 2
    runs = [{"arm": "exa", "seed": design.seeds[0], "status": "complete", "updates": 30,
             "mean_raw_reward_per_update": [0.2] * 5 + [0.3] * 20 + [0.5] * 5, "search_calls": 100, "search_failures": 4},
            {"arm": "serper", "seed": design.seeds[0], "status": "stopped_vendor_guard", "updates": 12,
             "mean_raw_reward_per_update": [0.2] * 12}]
    tr = A.training_summaries(runs, design)
    assert tr["per_run"][0]["learning_last5_minus_first5"] == pytest.approx(0.3)
    assert tr["per_run"][0]["search_failure_rate"] == pytest.approx(0.04)
    assert [r["arm"] for r in tr["incomplete_or_failed"]] == ["serper"]
    assert "serper" in tr["skipped_vendors"] and "exa" not in tr["skipped_vendors"]


def test_collect_training_reads_run_dirs(tmp_path):
    run = tmp_path / "exa-s20261121"
    (run / "arm").mkdir(parents=True)
    (run / "arm" / "training_summary.json").write_text(json.dumps(
        {"optimizer_steps": 30, "mean_raw_reward_per_update": [0.1] * 30, "needs_review_total": 2}))
    trace = [{"event": "update_completed", "optimizer_step": i} for i in range(1, 31)]
    trace += [{"event": "rollout_ungraded", "attempt_id": f"a{i}", "searches": i % 3} for i in range(9)]
    (run / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in trace) + "\n")
    (run / "ledger.jsonl").write_text("\n".join(json.dumps({"kind": "search_call", "ok": i != 0}) for i in range(5)) + "\n")
    (tmp_path / "not-a-run").mkdir()
    out = A.collect_training(tmp_path)
    assert out == [{"arm": "exa", "seed": 20261121, "status": "complete", "updates": 30,
                    "mean_raw_reward_per_update": [0.1] * 30, "needs_review_total": 2,
                    "searches_per_attempt": pytest.approx(1.0), "search_calls": 5, "search_failures": 1}]


def test_end_to_end_cli(design, tmp_path):
    s3 = design.seeds[2]
    rows, qs = S.simulate_exam(design, seed=61, tau=0.01, effect={"exa": 0.04}, needs_review_rate=0.01,
                               missing_rate=0.002)
    rows = [r for r in rows if not (r["arm"] == "serper" and r["seed"] == s3)]      # serper s3 not clean
    qf = tmp_path / "questions.jsonl"
    qf.write_text("".join(json.dumps({"id": q, "dataset": d}) + "\n" for d, ids in qs.items() for q in ids))
    ef = tmp_path / "exam"
    ef.mkdir()
    (ef / "graded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rf = tmp_path / "runs.json"
    rf.write_text(json.dumps(S.simulate_runs(design, seed=62, incomplete={("serper", s3)})))
    lf = tmp_path / "searches.jsonl"
    lf.write_text("".join(json.dumps(r) + "\n" for r in S.simulate_exam_searches(design, seed=63)))
    dec = tmp_path / "decision.json"
    dec.write_text(json.dumps({"date": "2026-12-01", "decision": "run the rest of the exam", "reason": "SIMULATED"}))
    out = tmp_path / "out"
    base = ["run", "--config", str(ROOT / "config" / "rlo.draft.json"), "--questions", str(qf), "--exam", str(ef),
            "--runs", str(rf), "--exam-searches", str(lf), "--out", str(out), "--n-boot", "300", "--n-perm", "1000"]
    with pytest.raises(SystemExit):                                  # no checkpoint decision record: refused
        A.main(base)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"decision": "go"}))
    with pytest.raises(A.InputError, match="date"):
        A.main(base + ["--checkpoint-decision", str(bad)])
    assert A.main(base + ["--checkpoint-decision", str(dec)]) == 0
    for f in ("table1.csv", "table1.md", "table2.csv", "table2.md", "pairs.csv", "per_seed_cells.csv",
              "results.json", "report.md"):
        assert (out / f).stat().st_size > 0, f
    t1 = (out / "table1.csv").read_text().splitlines()
    assert len(t1) == 1 + 3 * 8
    t2 = (out / "table2.csv").read_text().splitlines()
    assert len(t2) == 1 + 3 * 8 * 6
    res = json.loads((out / "results.json").read_text())
    assert res["training"]["incomplete_or_failed"][0]["arm"] == "serper"
    assert res["design"]["secondary_vendors"] == ["serper"] and len(res["primary"]["pairs"]) == 6
    led = res["exam_search_ledger"]
    assert led["serper"]["chars_per_result"] < led["parallel"]["chars_per_result"]
    assert all(e["tier_missing_calls"] == 0 and e["blocked"] == e["blocked_a"] + e["blocked_b"] for e in led.values())
    assert set(res["robustness"]) == {"jev", "exact_match", "codex_needs_review_correct"}
    assert res["checkpoint_decision"]["date"] == "2026-12-01"
    rep = (out / "report.md").read_text()
    assert rep.index("## Table 1") < rep.index("## Table 2") < rep.index("## Sensitivity") < rep.index("## Primary")
    assert "produced first, for the pre-exam checkpoint" in rep and "Seed-to-seed spread" in rep
    assert "Seed extension" not in rep
    cells = (out / "per_seed_cells.csv").read_text().splitlines()
    assert len(cells) == 1 + 4 * 3 * 21 * 6
