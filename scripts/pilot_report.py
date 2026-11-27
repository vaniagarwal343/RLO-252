"""RLO-252 pilot: operations report (no reward or accuracy numbers) plus a sealed reward file.

    python scripts/pilot_report.py [pilot_dir]      # default runs/pilot

Reads the copied-off runs (runs/pilot/pod/<arm>-s<seed>/), the laptop outcome and private/runpod/pilot_state.json.
Writes private/reports/pilot_operations.{json,md} (shown to the user) and private/reports/pilot_sealed_rewards.json
(reward means and group outcome counts: saved, never printed; the user reads them only after the analysis plan is
fixed). Nothing in the operations report is derived from reward values except the count of updates and groups
with no learning signal and the null-reward counts, which the user asked for.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "private" / "reports"
SEALED_STATS = ("raw_mean_reward", "all_correct", "all_wrong", "mixed")


def read_jsonl(path):
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _epoch(ts):
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def run_intervals(run_dir, per_update):
    """When the run was occupying the GPU: training_start to its last event (status ended_utc when present)."""
    trace = read_jsonl(run_dir / "trace.jsonl")
    times = [_epoch(r.get("time")) for r in trace if r.get("time")]
    times = [t for t in times if t is not None]
    return (min(times), max(times)) if times else None


def pairing(runs_updates, intervals):
    """Each update is 'paired' if another run was active for its whole duration, 'unpaired' if no other run was
    active at any point during it, otherwise 'partly paired'. Returns {run: [label per update]}."""
    out = {}
    for name, ups in runs_updates.items():
        labels = []
        for u in ups:
            s, e = u.get("start_epoch"), u.get("end_epoch")
            if s is None or e is None or e <= s:
                labels.append("unknown")
                continue
            covered = 0.0
            for other, iv in intervals.items():
                if other == name or iv is None:
                    continue
                covered = max(covered, max(0.0, min(e, iv[1]) - max(s, iv[0])))
            frac = covered / (e - s)
            labels.append("paired" if frac >= 0.99 else "unpaired" if frac <= 0.0 else "partly paired")
        out[name] = labels
    return out


def summarize(values):
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return None
    return {"n": len(vals), "mean": round(statistics.fmean(vals), 3), "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3), "max": round(max(vals), 3)}


def run_metrics(run_dir):
    trace = read_jsonl(run_dir / "trace.jsonl")
    ledger = read_jsonl(run_dir / "ledger.jsonl")
    status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    updates = {}       # optimizer_step -> row (last wins: a resumed update replaces a discarded one)
    groups = {}        # batch_index -> training_group_summary
    rollouts = {}      # attempt_id -> rollout_ungraded (last wins)
    for r in trace:
        ev = r.get("event")
        if ev == "update_completed":
            updates[r["optimizer_step"]] = r
        elif ev == "training_group_summary":
            groups[r["batch_index"]] = r
        elif ev == "rollout_ungraded":
            rollouts[r["attempt_id"]] = r
    per_update, sealed = [], []
    for step in sorted(updates):
        u = updates[step]
        g = groups.get(step - 1, {})
        ids = g.get("attempt_ids", [])
        searches = [rollouts[a]["searches"] for a in ids if a in rollouts]
        fails = [rollouts[a]["search_failures"] for a in ids if a in rollouts]
        raw = g.get("raw_rewards", [])
        grad = u.get("gradient_norm_after_clip")
        end = _epoch(u.get("time"))
        per_update.append({
            "update": step,
            "seconds": round(u["elapsed_seconds"], 1),
            "start_epoch": None if end is None else end - u["elapsed_seconds"],
            "end_epoch": end,
            "rollout_and_judge_seconds": round(g.get("generation_seconds", 0.0), 1) if g else None,
            "searches_per_attempt": round(sum(searches) / len(searches), 3) if searches else None,
            "search_failures": sum(fails),
            "null_rewards": sum(v is None for v in raw),
            "null_failed": sum(x.get("status") == "failed" for x in g.get("gradings", [])),
            "null_needs_review": sum(x.get("status") == "pending" for x in g.get("gradings", [])),  # before 2026-11-23
            "needs_review": sum(x.get("verdict") == "needs_review" for x in g.get("gradings", [])),
            "unanswered_attempts": g.get("unanswered_attempts"),
            "zero_signal_groups": u["stats"].get("zero_signal_groups"),
            "no_learning_signal": (grad == 0.0) if grad is not None else None,
            "peak_gpu_memory": u.get("peak_gpu_memory"),
        })
        sealed.append({"update": step, **{k: u["stats"].get(k) for k in SEALED_STATS}})
    search_rows = [r for r in ledger if r.get("kind") == "search_call"]
    jev_rows = [r for r in ledger if r.get("kind") == "judge_call"]
    errors = {}
    for r in search_rows:
        if not r.get("ok"):
            key = f"{r.get('error')} (HTTP {r.get('http_status')})"
            errors[key] = errors.get(key, 0) + 1
    paid = 0
    remaining = None
    for r in search_rows:
        u = r.get("vendor_usage") or "{}"
        try:
            u = json.loads(u) if isinstance(u, str) else u
        except ValueError:
            u = {}
        if not isinstance(u, dict):   # some vendors report usage as a list (seen 2026-11-26); only Keenable's has "paid"
            u = {}
        paid += int(u.get("paid") is True)
        if isinstance(r.get("vendor_credits_remaining"), (int, float)):
            remaining = r["vendor_credits_remaining"]
    all_searches = [r["searches"] for a, r in rollouts.items()]
    stat = {k: v for k, v in status.items() if k not in ("traceback", "pid", "final_adapter_sha256")}
    return {
        "status": stat,
        "updates_completed": len(updates),
        "seconds_per_update": summarize([u["seconds"] for u in per_update]),
        "searches_per_attempt_all": round(sum(all_searches) / len(all_searches), 3) if all_searches else None,
        "searches_per_attempt_first5_last5": [
            round(statistics.fmean(x), 3) if (x := [u["searches_per_attempt"] for u in part
                                                     if u["searches_per_attempt"] is not None]) else None
            for part in (per_update[:5], per_update[-5:])],
        "attempts": len(rollouts),
        "search_calls": len(search_rows),
        "search_failures": sum(errors.values()),
        "search_errors": errors,
        "keenable_paid_calls": paid,
        "keenable_credits_remaining_last": remaining,
        "jev_calls": len(jev_rows),
        "jev_failed_calls": sum(1 for r in jev_rows if not r.get("ok")),
        "jev_input_tokens": sum(r.get("tokens_in") or 0 for r in jev_rows if r.get("ok")),
        "null_rewards_total": sum(u["null_rewards"] for u in per_update),
        "null_rewards_max_in_one_update": max((u["null_rewards"] for u in per_update), default=0),
        "needs_review_total": sum(u["needs_review"] for u in per_update),
        "updates_with_no_learning_signal": sum(1 for u in per_update if u["no_learning_signal"]),
        "zero_signal_groups_total": sum(u["zero_signal_groups"] or 0 for u in per_update),
        "peak_gpu_reserved_gib_max": max((u["peak_gpu_memory"]["reserved_gib"] for u in per_update
                                          if u["peak_gpu_memory"]), default=None),
        "peak_gpu_allocated_gib_max": max((u["peak_gpu_memory"]["allocated_gib"] for u in per_update
                                           if u["peak_gpu_memory"]), default=None),
        "per_update": per_update,
        "paused_batches": sorted(p.name for p in (run_dir / "arm" / "paused").glob("batch-*.json"))
        if (run_dir / "arm" / "paused").exists() else [],
    }, sealed


def _state(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def pod_time(state_path):
    """Pod hours per session from RUNNING to EXITED confirmed, each at its own pod's rate."""
    if not state_path.exists():
        return None
    ps = json.loads(state_path.read_text())
    sessions = []
    for s in ps.get("sessions", []):
        start, end = s.get("running_epoch"), s.get("exited_confirmed_epoch")
        hours = round((end - start) / 3600, 3) if start and end else (0.0 if not start else None)
        rate = s.get("cost_usd_per_hour")
        sessions.append({"name": s["name"], "gpu": s.get("gpu"), "rate_usd_per_hour": rate, "hours": hours,
                         "usd": round(hours * rate, 2) if hours is not None and rate else 0.0,
                         "stop_reason": re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b", "<ip>", str(s.get("stop_reason"))),
                         "exited_confirmed": end is not None})
    return {"sessions": sessions, "hours_total": round(sum(s["hours"] or 0 for s in sessions), 3),
            "usd_total": round(sum(s["usd"] for s in sessions), 2),
            "created_pods": [{"gpu": c.get("gpu"), "cost_field": c.get("cost_field")} for c in ps.get("created_pods", [])],
            "original_pod_terminated": bool(ps.get("original_pod_terminated")),
            "a6000_fitcheck": ps.get("a6000_fitcheck")}


_FAILED_EVENT = re.compile(r"^(\S+) (\S+) failed \((.*)\); archived as (\S+)$")
_RETRY_EVENT = re.compile(r"^(\S+) (\S+) ((?:not )?retried: .*)$")


def queue_history(pod_dir, clean_runs=()):
    """Failures and retry decisions over the WHOLE queue, every supervisor session, from supervisor_events.log
    (supervisor_done.json holds only the last session). A failed run that finished cleanly in a later session is
    listed as trained again after a restart."""
    log = Path(pod_dir) / "supervisor_events.log"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    session, failures, retries = 0, [], []
    for line in lines:
        if " start queue " in line:
            session += 1
        if m := _FAILED_EVENT.match(line):
            failures.append({"utc": m[1], "run": m[2], "detail": m[3], "archived_as": m[4], "session": session})
        elif m := _RETRY_EVENT.match(line):
            retries.append({"utc": m[1], "run": m[2], "decision": m[3], "session": session})
    trained_again = sorted({f["run"] for f in failures} & set(clean_runs))
    return {"sessions": session, "failures": failures, "retries": retries, "trained_again_after_restart": trained_again}


def main(pilot_dir):
    pilot_dir = Path(pilot_dir)
    pod_dir = pilot_dir / "pod"
    runs, sealed = {}, {}
    for d in sorted(pod_dir.glob("*-s*")) if pod_dir.exists() else []:
        if d.is_dir():
            runs[d.name], sealed[d.name] = run_metrics(d)
    attempts = {}   # archived failed or stopped attempts (runs/pilot/failed/<run>.attempt<k>), never counted
    for d in sorted((pod_dir / "failed").glob("*.attempt*")) if (pod_dir / "failed").exists() else []:
        if d.is_dir():
            m, sealed[f"failed/{d.name}"] = run_metrics(d)
            arch = d / "archived.json"
            m["archived"] = json.loads(arch.read_text()) if arch.exists() else None
            attempts[d.name] = m
    outcome = json.loads((pilot_dir / "outcome.json").read_text()) if (pilot_dir / "outcome.json").exists() else {}
    sup = pod_dir / "supervisor_done.json"
    supervisor = json.loads(sup.read_text()) if sup.exists() else None
    if supervisor:
        for r in supervisor.get("runs", {}).values():
            r.pop("final_adapter_sha256", None)
            r.pop("jev_grade_seconds_per_update", None)
    intervals = {}
    for d in sorted(pod_dir.glob("*-s*")) if pod_dir.exists() else []:
        if d.is_dir() and d.name in runs:
            intervals[d.name] = run_intervals(d, runs[d.name]["per_update"])
    labels = pairing({n: r["per_update"] for n, r in runs.items()}, intervals)
    pairing_summary = {}
    for n, r in runs.items():
        for u, lab in zip(r["per_update"], labels[n]):
            u["pairing"] = lab
        r["seconds_per_update_by_pairing"] = {lab: summarize([u["seconds"] for u in r["per_update"] if u["pairing"] == lab])
                                              for lab in ("paired", "partly paired", "unpaired", "unknown")
                                              if any(u["pairing"] == lab for u in r["per_update"])}
        for u in r["per_update"]:
            pairing_summary.setdefault((r["status"].get("gpu") or "unknown", u["pairing"]), []).append(u["seconds"])
    pod = pod_time(ROOT / "private" / "runpod" / "pilot_state.json")
    by_gpu = {}
    for r in runs.values():
        by_gpu.setdefault(r["status"].get("gpu") or "unknown", []).extend(u["seconds"] for u in r["per_update"])
    jev_tokens = sum(r["jev_input_tokens"] for r in runs.values())
    report = {
        "outcome": outcome, "supervisor": supervisor, "runs": runs, "archived_attempts": attempts, "pod": pod,
        "queue_history": queue_history(pod_dir, [n for n, r in runs.items() if r["status"].get("state") == "finished"]),
        "fitcheck": _state(ROOT / "private" / "runpod" / "pilot_state.json").get("fitcheck"),
        "restarts": _state(ROOT / "private" / "runpod" / "pilot_state.json").get("restart_skips", []),
        "seconds_per_update_by_gpu": {g: summarize(v) for g, v in by_gpu.items()},
        "seconds_per_update_by_gpu_and_pairing": {f"{g} / {lab}": summarize(v) for (g, lab), v in pairing_summary.items()},
        "cost": {"pod_usd": pod["usd_total"] if pod else None,
                 "jev_usd": round(jev_tokens * 0.042 / 1e6, 4),
                 "keenable_usd": 0.0 if all(r["keenable_paid_calls"] == 0 for r in runs.values()) else "PAID CALLS: see runs",
                 "network_volume": "billed monthly ($14.00/month), not included"},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "pilot_operations.json").write_text(json.dumps(report, indent=1, default=str))
    (REPORTS / "pilot_sealed_rewards.json").write_text(json.dumps(
        {"note": "SEALED: reward numbers; not shown to the user until the analysis plan is fixed", "runs": sealed},
        indent=1))
    (REPORTS / "pilot_operations.md").write_text(markdown(report))
    print(f"wrote {REPORTS / 'pilot_operations.md'} (reward numbers sealed in pilot_sealed_rewards.json)")


def markdown(rep):
    L = ["# RLO-252 training queue: operations report", "",
         "Reward and accuracy numbers are not in this report. They are saved in `private/reports/pilot_sealed_rewards.json`.", ""]
    o = rep["outcome"]
    L += [f"Outcome: ok={o.get('ok')}; {o.get('reason')}; pod status via the API at the end: {o.get('pod_final_status')}; "
          f"copied off: {o.get('copied_off')}", ""]
    L += ["| Run | GPU | State | Updates | s/update mean (min-max) | Searches/attempt (all; first 5 / last 5 updates) | "
          "Search failures | Null rewards (max in one update) | Jev needs_review | Updates with no learning signal | Zero-signal groups | Jev failed calls | "
          "Peak GPU GiB (reserved / allocated, max over updates) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = list(rep["runs"].items()) + [(f"failed/{n}", r) for n, r in rep.get("archived_attempts", {}).items()]
    for name, r in rows:
        s = r["seconds_per_update"] or {}
        f5, l5 = r["searches_per_attempt_first5_last5"]
        L.append(f"| {name} | {r['status'].get('gpu')} | {r['status'].get('state')}{' (incomplete)' if r['status'].get('state') != 'finished' else ''} | {r['updates_completed']}/30 | "
                 f"{s.get('mean')} ({s.get('min')}-{s.get('max')}) | {r['searches_per_attempt_all']}; {f5} / {l5} | "
                 f"{r['search_failures']} {r['search_errors'] or ''} | {r['null_rewards_total']} ({r['null_rewards_max_in_one_update']}) | "
                 f"{r['needs_review_total']} | {r['updates_with_no_learning_signal']} | {r['zero_signal_groups_total']} of {8 * r['updates_completed']} | "
                 f"{r['jev_failed_calls']} of {r['jev_calls']} | "
                 f"{r['peak_gpu_reserved_gib_max']} / {r['peak_gpu_allocated_gib_max']} |")
    L += ["", "Keenable: " + "; ".join(f"{n}: {r['search_calls']} calls, paid={r['keenable_paid_calls']}, "
                                         f"credits_remaining last seen {r['keenable_credits_remaining_last']}"
                                         for n, r in rep["runs"].items() if n.startswith("keenable-")), ""]
    L += ["Search calls per run (all arms): " + "; ".join(f"{n}: {r['search_calls']}" for n, r in rep["runs"].items()),
          ""]
    sup = rep.get("supervisor") or {}
    qh = rep.get("queue_history") or {}
    L += [f"Failed runs (archived, never counted; whole queue, {qh.get('sessions', 0)} supervisor session(s)): " + ("; ".join(
        f"{f['run']} (session {f['session']}, {f['utc']}): {f['detail']} -> {f['archived_as']}"
        for f in qh.get("failures", [])) or "none"), ""]
    L += ["Retries (whole queue): " + ("; ".join(
        f"{r['run']} (session {r['session']}, {r['utc']}): {r['decision']}" for r in qh.get("retries", [])) or "none")
          + "; trained again from update 0 after a restart: " + (", ".join(qh.get("trained_again_after_restart", []))
                                                                   or "none"), ""]
    if sup.get("finished_earlier") or sup.get("archived_leftovers") or rep.get("restarts"):
        L += [f"Restart: finished earlier and not trained again: {sup.get('finished_earlier')}; leftovers archived: "
              f"{sup.get('archived_leftovers')}; skip lists written: {rep.get('restarts')}", ""]
    nots = {n: r.get("state") for n, r in sup.get("runs", {}).items() if str(r.get("state", "")).startswith("not_started")}
    if nots:
        L += ["Not started: " + "; ".join(f"{n} ({v})" for n, v in nots.items()), ""]
    fc = rep.get("fitcheck") or {}
    if fc:
        L += [f"Fit check: gate {fc.get('tokens')} tokens fits={fc.get('fits')} (results {fc.get('results')}); "
              "information only: " + ("; ".join(f"{r.get('tokens')}: ok={r.get('ok')} spare {r.get('spare_gib')} GiB"
                                               for r in fc.get("info", [])) or "not run")
              + f"; largest completed {fc.get('largest_completed_tokens')}, largest with the minimum spare "
                f"{fc.get('largest_with_min_spare_tokens')}", ""]
    if sup.get("skipped_vendors"):
        L += ["Skipped vendors: " + "; ".join(f"{k}: {v}" for k, v in sup["skipped_vendors"].items()), ""]
    L += ["Seconds per update by GPU: " + "; ".join(f"{g}: {v}" for g, v in rep["seconds_per_update_by_gpu"].items()), ""]
    L += ["Seconds per update by GPU and pairing (paired = another run active for the whole update; unpaired = no other "
          "run active at any point; partly paired = in between):", ""]
    L += [f"- {k}: {v}" for k, v in sorted(rep.get("seconds_per_update_by_gpu_and_pairing", {}).items())] + [""]
    L += ["Per run: " + "; ".join(f"{n}: {r.get('seconds_per_update_by_pairing')}" for n, r in rep["runs"].items()), ""]
    p = rep["pod"] or {}
    L += ["Pod sessions: " + "; ".join(f"{s['name']} on {s['gpu']} {s['hours']} h at ${s['rate_usd_per_hour']}/h "
                                       f"({s['stop_reason']})" for s in p.get("sessions", [])),
          f"Pods created: {p.get('created_pods')}; original pod terminated: {p.get('original_pod_terminated')}; "
          f"A6000 fit check: {p.get('a6000_fitcheck')}",
          f"Pod hours total: {p.get('hours_total')}; pod cost ${rep['cost']['pod_usd']}; Jev ${rep['cost']['jev_usd']}; "
          f"Keenable {rep['cost']['keenable_usd']}; network volume billed monthly, not included", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs" / "pilot")
