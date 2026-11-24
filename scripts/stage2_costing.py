"""Stage 2 costing: every projected number with its formula and the measured inputs it uses.

    .venv/bin/python -B scripts/stage2_costing.py > private/reports/stage2_costing.json
Private output: it carries a dashboard price and credit balances.

Low = measured means from the Stage 2 probe (base model). High = every attempt uses the caps (3 searches,
4 turns). Training-time generation is the probe's generation time scaled by the training/probe ratio measured on
offline_pool; exam generation with a frozen adapter is scaled by the adapter/base ratio measured on no_search.
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POD = ROOT / "runs" / "stage2" / "pod"
J = ROOT / "runs" / "stage2" / "judging"
LIVE = ("exa", "serper", "perplexity", "keenable", "parallel")
ARMS = LIVE + ("no_search", "offline_pool")
EXAM_CONDITIONS = LIVE + ("no_search",)
RUNS_PER_ARM, UPDATES, ATTEMPTS_PER_UPDATE = 3, 30, 64
ATTEMPTS_PER_RUN = UPDATES * ATTEMPTS_PER_UPDATE            # 1,920
EXAM_MODELS, ADAPTER_MODELS, EXAM_Q = 22, 21, 252   # RLO-252: 126 HotpotQA + 126 MuSiQue
CAP_SEARCHES, CAP_TURNS = 3, 4
A40_MIB = 46068
VOLUME_GB = 100
READ = "2026-11-22"
PRICES = {
    "exa": (7.0, "https://exa.ai/docs/admin/pricing.md", READ, "/search auto: $7 per 1k requests, up to 10 results; highlights are not billed extra"),
    "serper": (None, "user's Serper dashboard (private): read at run time from private/accounts.json", None, "web search"),
    "perplexity": (5.0, "https://docs.perplexity.ai/docs/getting-started/pricing.md", READ, "Search API, $5 per 1k requests"),
    "keenable": (4.0, "https://docs.keenable.ai/credits.md", READ, "$4 per 1k after 100,000 free requests a month"),
    "parallel": (5.0, "https://docs.parallel.ai/getting-started/pricing.md", READ, "basic/advanced mode, $5 per 1k (default mode advanced)"),
}
JEV_USD_PER_MTOK = (0.042, "https://docs.typesafe.ai/models.md", READ)
A40_USD_H = (0.59, "https://www.runpod.io/pricing (A40 Secure Cloud; page 'Updated November 12, 2026'); equals the pod's cost field", READ)
VOLUME_USD_GB_MONTH = (0.14, "https://www.runpod.io/pricing (Network Storage, High-Performance)", READ)


def rows(path):
    return [json.loads(l) for l in Path(path).open()] if Path(path).exists() else []


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def r4(x):
    return round(x, 4) if isinstance(x, float) else x


def ledger_rows():
    files = [ROOT / "ledger" / "cost_ledger.jsonl", *sorted(POD.glob("*/ledger.jsonl"))]
    return [r for f in files for r in rows(f)]


def update_trace(path):
    tr = rows(path)
    g = next(e for e in tr if e.get("event") == "training_group_summary")
    u = next(e for e in tr if e.get("event") == "update_completed")
    return g["generation_seconds"], u["elapsed_seconds"]


def main():
    M, L = {}, []

    def line(section, name, formula, inputs, low, high=None, unit=""):
        L.append({"section": section, "line": name, "formula": formula, "inputs": {k: r4(v) for k, v in inputs.items()},
                  "low": r4(low), "high": r4(low if high is None else high), "unit": unit})
        return low, (low if high is None else high)

    # ---------------- measured: probe (base model, 20 questions x 2 attempts per backend)
    probe = rows(POD / "probe" / "rows.jsonl")
    trace = [e for e in rows(POD / "probe" / "trace.jsonl") if e.get("event") == "search_call"]
    per = {}
    for b in LIVE + ("offline_pool",):
        pr = [r for r in probe if r["arm"] == b]
        calls = [e for e in trace if e.get("backend") == b]
        res = [d for c in calls for _, d in (c.get("result_chars") or [])]
        per[b] = {"attempts": len(pr), "searches_per_attempt": mean([r["searches"] for r in pr]),
                  "search_calls": len(calls), "search_failures": sum(1 for c in calls if not c["ok"]),
                  "search_latency_s": mean([c["latency_s"] for c in calls]),
                  "results_per_search": mean([len(c.get("delivered") or []) for c in calls]),
                  "chars_per_result_mean": mean(res), "chars_per_result_median": st.median(res) if res else None,
                  "blocked_tier_a": sum(1 for c in calls for x in c.get("blocked") or [] if x.get("tier") == "A"),
                  "blocked_tier_b": sum(1 for c in calls for x in c.get("blocked") or [] if x.get("tier") == "B"),
                  "generated_tokens": mean([r["generated_tokens"] for r in pr]),
                  "environment_tokens": mean([r["environment_tokens"] for r in pr]),
                  "generation_s": mean([r["generation_seconds"] for r in pr]),
                  "search_wait_s": mean([r["tool_seconds"] for r in pr]),
                  "seconds": mean([r["seconds"] for r in pr]),
                  "answered": sum(1 for r in pr if r["status"] == "answered")}
    ns = rows(POD / "compare" / "no_search_sequential.jsonl")
    per["no_search"] = {"attempts": len(ns), "searches_per_attempt": 0.0, "search_latency_s": 0.0,
                        "generated_tokens": mean([r["generated_tokens"] for r in ns]),
                        "environment_tokens": mean([r["environment_tokens"] for r in ns]),
                        "generation_s": mean([r["generation_seconds"] for r in ns]), "search_wait_s": 0.0,
                        "seconds": mean([r["seconds"] for r in ns]), "answered": sum(1 for r in ns if r["status"] == "answered"),
                        "source": "compare phase, no_search sequential, 50 questions"}
    for b, p in per.items():
        p["gpu_idle_share_probe"] = p["search_wait_s"] / p["seconds"] if p["seconds"] else None
    M["probe_base_model"] = per

    # ---------------- measured: one training update (offline_pool, 64 rollouts) and the 2-at-once check
    gen_total, elapsed = update_trace(POD / "update" / "trace.jsonl")
    usum = json.loads((POD / "update" / "summary.json").read_text())
    jev_s = usum["jev_grade_seconds_per_update"][0]
    rollout_pa = (gen_total - jev_s) / ATTEMPTS_PER_UPDATE
    opt_s = elapsed - gen_total
    k_train = (rollout_pa - per["offline_pool"]["search_wait_s"]) / per["offline_pool"]["generation_s"]
    M["training_update"] = {"rollouts_plus_jev_s": gen_total, "jev_s": jev_s, "rollout_s_per_attempt": rollout_pa,
                            "optimizer_and_checkpoint_s": opt_s, "update_elapsed_s": elapsed,
                            "wall_s_including_model_load": usum["wall_seconds"], "peak_gb": usum["peak_gb_allocated_reserved"],
                            "checkpoint_gb_on_volume": round(sum(p.stat().st_size for p in (POD / "update" / "offline_pool-s20261121").rglob("*") if p.is_file()) / 1e9, 3),
                            "k_train_generation_vs_probe": k_train}
    par = []
    for k in (0, 1):
        d = POD / f"update_par2_{k}"
        if (d / "trace.jsonl").exists():
            g2, e2 = update_trace(d / "trace.jsonl")
            s2 = json.loads((d / "summary.json").read_text())
            par.append({"rollouts_plus_jev_s": g2, "update_elapsed_s": e2, "peak_gb": s2.get("peak_gb_allocated_reserved"),
                        "jev_s": (s2.get("jev_grade_seconds_per_update") or [None])[0]})
    gpu_log = POD / "update_par2_gpu.csv"
    util, mem = [], []
    if gpu_log.exists():
        for row in csv.reader(gpu_log.open()):
            if len(row) >= 3:
                try:
                    util.append(float(row[1].strip().split()[0])); mem.append(float(row[2].strip().split()[0]))
                except ValueError:
                    pass
    slow2 = mean([p["update_elapsed_s"] for p in par]) / elapsed if len(par) == 2 else None
    M["two_updates_sharing_one_gpu"] = {"runs": par, "slowdown_per_update_vs_alone": slow2,
                                        "throughput_vs_one_at_a_time": (2 / slow2) if slow2 else None,
                                        "gpu_util_pct_mean": mean(util), "gpu_mem_used_mib_max": max(mem) if mem else None,
                                        "a40_mib": A40_MIB}

    # ---------------- measured: exam modes and the frozen adapter
    ct = json.loads((POD / "compare" / "timing.json").read_text())
    at = json.loads((POD / "adapter_exam" / "timing.json").read_text()) if (POD / "adapter_exam" / "timing.json").exists() else {}
    k_eval = at["no_search_sequential"] / ct["no_search_sequential"] if at else None
    M["exam_modes"] = {"base_no_search_sequential_s_50": ct["no_search_sequential"], "base_no_search_batched_s_50": ct["no_search_batched"],
                       "base_keenable_sequential_s_25": ct["keenable_sequential"], "base_keenable_batched_s_25": ct["keenable_batched"],
                       "adapter_no_search_sequential_s_50": at.get("no_search_sequential"), "adapter_no_search_batched_s_50": at.get("no_search_batched"),
                       "k_eval_adapter_vs_base_sequential": k_eval,
                       "speedup_batched_no_search_base": ct["no_search_sequential"] / ct["no_search_batched"],
                       "speedup_batched_no_search_adapter": (at["no_search_sequential"] / at["no_search_batched"]) if at else None,
                       "keenable_batched_http_429": "13 of 26 searches (sequential: 0 of 26)",
                       "peak_gb_batched_inference": ct["peak_gb_allocated_reserved"]}

    # ---------------- measured: judges
    jev = rows(J / "jev.jsonl")
    tok = [g["jev"]["input_tokens"] for g in jev if g.get("jev") and "input_tokens" in g["jev"]]
    calls = rows(J / "codex_calls.jsonl")
    batched_calls = [c for c in calls if c.get("ok") and (c.get("n_cases") or 0) > 1]
    single_calls = [c for c in calls if c.get("ok") and c.get("n_cases") == 1]
    M["judges"] = {"jev_grades": len(tok), "jev_input_tokens_per_grade": mean(tok),
                   "jev_latency_s": mean([g["jev"]["latency_s"] for g in jev if g.get("jev") and "latency_s" in g["jev"]]),
                   "codex_batched_calls": len(batched_calls), "codex_s_per_batched_call": mean([c["seconds"] for c in batched_calls]),
                   "codex_cases_per_batched_call": mean([c["n_cases"] for c in batched_calls]),
                   "codex_s_per_single_call": mean([c["seconds"] for c in single_calls]),
                   "codex_input_tokens_per_batched_call": mean([(c.get("usage") or {}).get("input_tokens") for c in batched_calls]),
                   "codex_rate_limit_info_in_cli_output": "none (exec --json events carry token usage only)"}
    acct = json.loads((ROOT / "private" / "accounts.json").read_text())
    PRICES["serper"] = (acct["serper"]["usd_per_1000"], PRICES["serper"][1], acct["serper"]["source"], "web search")
    led = ledger_rows()
    serper_used = sum(r.get("vendor_credits") or 0 for r in led if r.get("vendor") == "serper")
    keen = sorted((r for r in led if r.get("vendor") == "keenable" and r.get("vendor_credits_remaining") is not None),
                  key=lambda r: r["ts"])
    keenable_free_left = keen[-1]["vendor_credits_remaining"] if keen else None

    # ---------------- search calls and dollars per vendor
    S = {"low": 0.0, "high": 0.0}
    for v in LIVE:
        spa = per[v]["searches_per_attempt"]
        price, url, date, item = PRICES[v]
        tr = line("search", f"{v}: training searches (3 runs)", "3 runs x 1,920 attempts x searches per attempt",
                  {"searches_per_attempt_low": spa, "searches_per_attempt_high": CAP_SEARCHES},
                  RUNS_PER_ARM * ATTEMPTS_PER_RUN * spa, RUNS_PER_ARM * ATTEMPTS_PER_RUN * CAP_SEARCHES, "searches")
        ex = line("search", f"{v}: exam searches (22 models x {EXAM_Q})", f"22 x {EXAM_Q} x searches per attempt",
                  {"searches_per_attempt_low": spa, "searches_per_attempt_high": CAP_SEARCHES},
                  EXAM_MODELS * EXAM_Q * spa, EXAM_MODELS * EXAM_Q * CAP_SEARCHES, "searches")
        lo, hi = (tr[0] + ex[0]), (tr[1] + ex[1])
        usd_lo, usd_hi = lo * price / 1000, hi * price / 1000
        if v == "keenable":   # free allowance: 100,000 requests a month (docs); list price kept in the high case
            line("search", "keenable: cost", "low: within the free 100,000/month allowance = $0; high: searches x list price",
                 {"usd_per_1000": price, "source": f"{url} ({date})", "free_credits_remaining_api": keenable_free_left}, 0.0, usd_hi, "USD")
            usd_lo = 0.0
        else:
            line("search", f"{v}: cost", "(training + exam searches) x price per search",
                 {"usd_per_1000": price, "source": f"{url} ({date})", "item": item}, usd_lo, usd_hi, "USD")
        S["low"] += usd_lo
        S["high"] += usd_hi
        if v == "serper":
            used = serper_used   # credits recorded in our ledgers since the dashboard read
            line("search", "serper: credits left after the benchmark", "credits on hand - credits used in Stage 2 - projected searches",
                 {"credits_on_hand": acct["serper"]["credits_on_hand"], "used_stage2": used, "warn_if_projected_above": acct["serper"]["warn_if_projected_above"]},
                 acct["serper"]["credits_on_hand"] - used - lo, acct["serper"]["credits_on_hand"] - used - hi, "credits")
            M["serper_warning"] = {"projected_low": lo, "projected_high": hi, "threshold": 30000,
                                   "exceeds_low": lo > 30000, "exceeds_high": hi > 30000}

    # ---------------- GPU: training, per arm (3 runs each)
    T = {"low": 0.0, "high": 0.0}
    run_h = {}
    base_tokens = per["offline_pool"]["generated_tokens"] + per["offline_pool"]["environment_tokens"]
    prompt_tokens = per["no_search"]["environment_tokens"]
    for a in ARMS:
        p = per[a]
        spa = p["searches_per_attempt"]
        t_lo = k_train * p["generation_s"] + p["search_wait_s"]
        if a == "no_search":
            t_hi, tok_hi = t_lo, p["generated_tokens"] + p["environment_tokens"]
        else:
            t_hi = k_train * p["generation_s"] / (spa + 1) * CAP_TURNS + CAP_SEARCHES * p["search_latency_s"]
            tok_hi = (p["generated_tokens"] / (spa + 1) * CAP_TURNS
                      + prompt_tokens + (p["environment_tokens"] - prompt_tokens) / max(spa, 1e-9) * CAP_SEARCHES)
        opt_hi = opt_s * max(1.0, tok_hi / base_tokens)
        u_lo = ATTEMPTS_PER_UPDATE * t_lo + jev_s + opt_s
        u_hi = ATTEMPTS_PER_UPDATE * t_hi + jev_s + opt_hi
        h = line("gpu_training", f"{a}: GPU hours per run",
                 "30 x (64 x s/attempt + Jev s/update + optimizer and checkpoint s); s/attempt = k_train x generation s + search wait s "
                 "(high: generation per turn x 4 turns, 3 searches x latency; optimizer scaled by tokens)",
                 {"generation_s_probe": p["generation_s"], "search_wait_s_probe": p["search_wait_s"], "k_train": k_train,
                  "s_per_attempt_low": t_lo, "s_per_attempt_high": t_hi, "jev_s": jev_s, "optimizer_s_low": opt_s, "optimizer_s_high": opt_hi},
                 UPDATES * u_lo / 3600, UPDATES * u_hi / 3600, "hours")
        run_h[a] = h
        c = line("gpu_training", f"{a}: GPU cost, 3 runs", "3 x hours per run x A40 rate",
                 {"usd_per_hour": A40_USD_H[0]}, RUNS_PER_ARM * h[0] * A40_USD_H[0], RUNS_PER_ARM * h[1] * A40_USD_H[0], "USD")
        line("gpu_training", f"{a}: generation vs search wait per attempt (training)", "k_train x generation s | search wait s",
             {"generation_s": k_train * p["generation_s"], "search_wait_s": p["search_wait_s"],
              "gpu_idle_share": p["search_wait_s"] / t_lo if t_lo else 0.0}, t_lo, t_hi, "s/attempt")
        T["low"] += c[0]
        T["high"] += c[1]
    train_h_lo = sum(RUNS_PER_ARM * v[0] for v in run_h.values())
    train_h_hi = sum(RUNS_PER_ARM * v[1] for v in run_h.values())
    line("gpu_training", "all 21 runs: GPU hours", "sum over arms of 3 x hours per run", {}, train_h_lo, train_h_hi, "hours")

    # ---------------- GPU: exam
    def exam_seconds_per_model(adapter, high):
        total = 0.0
        for c in EXAM_CONDITIONS:
            p = per[c]
            kk = (k_eval or 1.0) if adapter else 1.0
            spa = p["searches_per_attempt"]
            if high and c != "no_search":
                t = kk * p["generation_s"] / (spa + 1) * CAP_TURNS + CAP_SEARCHES * p["search_latency_s"]
            else:
                t = kk * p["generation_s"] + p["search_wait_s"]
            if not high and c == "no_search":   # low: no_search batched at the measured speed-up
                t /= (M["exam_modes"]["speedup_batched_no_search_adapter"] if adapter and at else M["exam_modes"]["speedup_batched_no_search_base"])
            total += EXAM_Q * t
        return total
    ex_lo = (exam_seconds_per_model(False, False) + ADAPTER_MODELS * exam_seconds_per_model(True, False)) / 3600
    ex_hi = (exam_seconds_per_model(False, True) + ADAPTER_MODELS * exam_seconds_per_model(True, True)) / 3600
    line("gpu_exam", f"exam GPU hours (22 models x 6 conditions x {EXAM_Q})",
         f"sum over models and conditions of {EXAM_Q} x s/attempt; adapters: generation x k_eval; low: no_search batched, live sequential; "
         "high: all sequential at the caps",
         {"k_eval": k_eval, "adapter_models": ADAPTER_MODELS, "base_models": 1}, ex_lo, ex_hi, "hours")
    E = line("gpu_exam", "exam GPU cost", "hours x A40 rate", {"usd_per_hour": A40_USD_H[0]}, ex_lo * A40_USD_H[0], ex_hi * A40_USD_H[0], "USD")

    # ---------------- judges
    tpg = M["judges"]["jev_input_tokens_per_grade"]
    grades = RUNS_PER_ARM * len(ARMS) * ATTEMPTS_PER_RUN + EXAM_MODELS * len(EXAM_CONDITIONS) * EXAM_Q
    line("judges", "Jev grades (upper bound: every attempt answered)", f"21 runs x 1,920 + 22 x 6 x {EXAM_Q}", {}, grades, grades, "grades")
    JV = line("judges", "Jev cost", "grades x input tokens per grade x $0.042 per million",
              {"input_tokens_per_grade": tpg, "source": f"{JEV_USD_PER_MTOK[1]} ({JEV_USD_PER_MTOK[2]})"},
              grades * tpg * JEV_USD_PER_MTOK[0] / 1e6, grades * tpg * JEV_USD_PER_MTOK[0] / 1e6, "USD")
    cg = EXAM_MODELS * len(EXAM_CONDITIONS) * EXAM_Q + 300
    line("judges", "Codex grades", f"{EXAM_MODELS * len(EXAM_CONDITIONS) * EXAM_Q:,} exam answers + 300 calibration", {}, cg, cg, "grades")
    calls_n = math.ceil(EXAM_MODELS * len(EXAM_CONDITIONS) * EXAM_Q / 10) + 30
    line("judges", "Codex messages (calls) at 10 answers per call", f"ceil({EXAM_MODELS * len(EXAM_CONDITIONS) * EXAM_Q:,} / 10) + 30 calibration calls", {}, calls_n, calls_n, "calls")
    cs = M["judges"]["codex_s_per_batched_call"]
    CX = line("judges", "Codex serial hours", "calls x measured seconds per 10-answer call (one call at a time)",
              {"s_per_call": cs}, calls_n * cs / 3600, calls_n * cs / 3600, "hours")
    line("judges", "Codex days at plan limits", "not estimated (user, 2026-11-22): pause at a limit, resume at reset",
         {}, None, None, "days")

    # ---------------- wall-clock (one pod; and two runs sharing one pod)
    slow = slow2 or 1.0
    kh = run_h["keenable"]
    line("wall_clock", "pilot: 3 keenable runs, one at a time", "3 x hours per keenable run", {}, 3 * kh[0], 3 * kh[1], "hours")
    if slow2:
        line("wall_clock", "pilot: 2 runs at once, then 1", "(slowdown x 1 run) + 1 run",
             {"slowdown_two_at_once": slow2}, slow * kh[0] + kh[0], slow * kh[1] + kh[1], "hours")
    codex_tail = math.ceil(EXAM_Q / 10) * cs / 3600   # grading the last cell (EXAM_Q answers, 10 per call) after the exam ends
    whole_lo, whole_hi = train_h_lo + max(ex_lo, CX[0]) + codex_tail, train_h_hi + max(ex_hi, CX[1]) + codex_tail
    line("wall_clock", "whole benchmark, one pod, one job at a time",
         "training hours + max(exam hours, Codex serial hours) + grading of the last cell", {"codex_tail_h": codex_tail},
         whole_lo, whole_hi, "hours")
    if slow2:
        line("wall_clock", "whole benchmark, one pod, two training runs at once",
             "training hours x slowdown / 2 + max(exam hours, Codex hours) + tail", {"slowdown_two_at_once": slow2},
             train_h_lo * slow / 2 + max(ex_lo, CX[0]) + codex_tail, train_h_hi * slow / 2 + max(ex_hi, CX[1]) + codex_tail, "hours")
    days_lo, days_hi = whole_lo / 24, whole_hi / 24
    V = line("storage", "network volume while the benchmark runs", "100 GB x $0.14 per GB-month x days / 30.4",
             {"usd_per_gb_month": VOLUME_USD_GB_MONTH[0], "source": f"{VOLUME_USD_GB_MONTH[1]} ({READ})", "days_low": days_lo, "days_high": days_hi},
             VOLUME_GB * VOLUME_USD_GB_MONTH[0] * days_lo / 30.4, VOLUME_GB * VOLUME_USD_GB_MONTH[0] * days_hi / 30.4, "USD")

    # ---------------- totals
    tot_lo = S["low"] + T["low"] + E[0] + JV[0] + V[0]
    tot_hi = S["high"] + T["high"] + E[1] + JV[1] + V[1]
    line("total", "total cash cost", "search + GPU training + GPU exam + Jev + volume (Codex is inside the subscription)",
         {"search_low": S["low"], "search_high": S["high"], "gpu_training_low": T["low"], "gpu_training_high": T["high"],
          "gpu_exam_low": E[0], "gpu_exam_high": E[1], "jev": JV[0], "volume_low": V[0], "volume_high": V[1]},
         tot_lo, tot_hi, "USD")
    M["prices"] = {**{v: {"usd_per_1000": p[0], "source": p[1], "read_on": p[2], "item": p[3]} for v, p in PRICES.items()},
                   "jev": {"usd_per_million_input_tokens": JEV_USD_PER_MTOK[0], "source": JEV_USD_PER_MTOK[1], "read_on": READ},
                   "a40": {"usd_per_hour": A40_USD_H[0], "source": A40_USD_H[1], "read_on": READ},
                   "volume": {"usd_per_gb_month": VOLUME_USD_GB_MONTH[0], "source": VOLUME_USD_GB_MONTH[1], "read_on": READ}}
    print(json.dumps({"measured": M, "lines": L}, indent=1, default=str))


if __name__ == "__main__":
    main()
