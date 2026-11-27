"""Laptop-side exam driver (generation on a pod via scripts/pod_exam.py; grading here).

    .venv/bin/python -B scripts/exam.py smoke <scratch_dir>      # pod: volume check + 2 models x 6 conditions x 5 training questions
    .venv/bin/python -B scripts/exam.py grade <scratch_dir>      # Jev + Codex + exact match over the pulled rows
    .venv/bin/python -B scripts/exam.py regrade_codex <scratch_dir>
    .venv/bin/python -B scripts/exam.py keep_ledger <scratch_dir>  # pod ledger rows -> ledger/cost_ledger.jsonl
    caffeinate -dims .venv/bin/python -B scripts/exam.py stage checkpoint|full   # exam stages (exam questions)

Exam stages (`stage`): checkpoint first (config exam.checkpoint: keenable-s20261121/2/3 + untrained, keenable and
no_search), then full (every other cell: the 21 clean runs + untrained x 6 conditions, minus the checkpoint's cells,
which are kept and never regenerated). Both refuse to start without analysis/analysis.sha256.json; full also needs
analysis/checkpoint_decision.json (date, decision, reason; analysis plan 4.4). Outputs: a new append-only folder
<exam.outputs.volume_root>/<stage> on the network volume; the same command run again resumes it (every answer already
written is skipped) and doubles as the copy-off session. Each stage is copied to runs/exam/<stage>/ and checked
against a pod-written hash manifest. Cap (caps.exam): pod-hours RUNNING to EXITED summed over the stage's sessions
(private/runpod/exam_<stage>_state.json); the pod watchdog stops the pod 10 min before the cap even if the laptop
dies, pod_exam stops new answers 40 min before it; a stage whose estimate from measured speed is above 70% of the
pod-hours left is refused and the user decides. While the stage runs, nothing on the laptop stops the pod except the
end of the stage: lost polls are retried; the pod's watchdog stops it after the stage ends (grace) or at the cap.

Pod rules (config compute): A40 first, RTX A6000 only if no A40 starts, CA-MTL-1, at most the rate ceiling; the
pod's own watchdog stops it at the stage's hard deadline even if the laptop dies; whatever happens after the pod
starts, the finally path stops it and confirms EXITED via the API. Nothing is written to the network volume: code,
venv, plan and outputs live on the container disk (/root); models and trained adapters are only read.
The smoke stage answers TRAINING questions only (exam.smoke_test); it never touches an exam question.
Exam stages refuse to start until analysis/analysis.sha256.json exists (rlo.rl.exam gate, also on the pod).
"""
from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

import pilot as PL  # noqa: E402  (pod start checks, SSH attach, container tools)
import stage2_pod as S  # noqa: E402
from rlo.compute.ssh import rsync_argv, ssh_base, verify_manifest  # noqa: E402
from rlo.rl.exam import analysis_hash_ok, model_label  # noqa: E402

POD_CODE = "/root/code"
POD_OUT = "/root/exam_out/smoke"   # smoke: container disk (scratch); exam stages: config exam.outputs.volume_root
POD_CTL = "/root/exam_ctl"
PY = f"cd {POD_CODE} && PYTHONPATH={POD_CODE} PYTHONDONTWRITEBYTECODE=1 /root/venv/bin/python"
VENDOR_KEYS = ("EXA_API_KEY", "SERPER_API_KEY", "PERPLEXITY_API_KEY", "KEENABLE_API_KEY", "PARALLEL_API_KEY")
CODEX_BIN = ROOT / "private" / "tools" / "codex" / "node_modules" / ".bin" / "codex"


def cfg():
    return json.loads((ROOT / "config" / "rlo.draft.json").read_text())


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def use_scratch(scratch):
    """Route the reused pilot helpers' event log and env records into this stage's scratch folder."""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    PL.LOCAL_OUT = scratch
    PL.EVENTS = scratch / "events.log"
    PL.PILOT_STATE = scratch / "pod_state.json"
    return scratch


def clean_runs():
    return {r["run"]: r for r in json.loads((ROOT / "private" / "reports" / "clean_runs.json").read_text())["runs"]}


# ---------------------------------------------------------------- pod lifecycle

def create_pod(name):
    """A40 first, then RTX A6000; CA-MTL-1; same image digest and volume. Returns the RUNNING pod (rate-checked)."""
    c, s = S.client(), S.state()
    pods = c._call("GET", "/v2/pods")["pods"]
    if any(p.get("status") != "EXITED" for p in pods):
        raise SystemExit("a pod on the account is not EXITED; refusing to start another")
    for gpu in cfg()["compute"]["gpu_types"]:
        try:
            pod = c.create_pod(PL._spec(gpu), name=name, volume_id=s["volume_id"])
        except BaseException as exc:  # noqa: BLE001
            PL.log(f"create {gpu}: {exc!r} {str(getattr(exc, 'detail', '') or '')[:200]}")
            continue
        s["pod_id"] = pod["id"]
        S.save(s)
        PL.log(f"pod created: {gpu}, cost field {pod.get('cost')}")
        try:
            running = c.wait_for(pod["id"], "RUNNING", timeout_s=1200, poll_s=10)
        except BaseException as exc:  # noqa: BLE001
            PL.log(f"pod did not reach RUNNING: {exc!r}")
            return None
        PL._check_running_pod(running, name)
        return running
    return None


def stop_confirmed(reason):
    try:
        S.ssh("shred -u /dev/shm/rlo-env 2>/dev/null || rm -f /dev/shm/rlo-env", check=False, timeout=60)
    except BaseException:  # noqa: BLE001
        pass
    c, pod_id = S.client(), S.state()["pod_id"]
    for attempt in range(5):
        try:
            if (c.get_pod(pod_id) or {}).get("status") == "EXITED":
                break
            c.stop(pod_id)
            c.wait_for(pod_id, "EXITED", timeout_s=600, poll_s=10)
            break
        except BaseException as exc:  # noqa: BLE001
            PL.log(f"stop attempt {attempt + 1} failed: {exc!r}")
            time.sleep(30)
    status = (c.get_pod(pod_id) or {}).get("status")
    PL.log(f"pod status via API: {status} ({reason})")
    return status


def push_code():
    s = S.state()
    argv, target = ssh_base(s["ssh_host"], s["ssh_port"], S.KNOWN_HOSTS)
    shell = " ".join(shlex.quote(a) for a in argv)
    S.ssh(f"mkdir -p {POD_CODE} {POD_CTL}", timeout=60)
    extra = ["--include=rlo/***", "--include=scripts/***", "--include=config/***", "--include=pyproject.toml"]
    if (ROOT / "analysis" / "analysis.sha256.json").exists():
        extra += ["--include=analysis/", "--include=analysis/analysis.sha256.json"]
    p = subprocess.run(["rsync", "-rlt", "--checksum", "--exclude=__pycache__", *extra, "--exclude=*", "-e", shell,
                        f"{ROOT}/", f"{target}:{POD_CODE}/"], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"push failed: {p.stderr[-800:]}")
    PL.log("code pushed to the container disk")


def secrets():
    env = S.env_values()
    body = "".join(f"{k}={env[k]}\n" for k in VENDOR_KEYS)
    S.ssh("umask 077 && cat > /dev/shm/rlo-env && chmod 600 /dev/shm/rlo-env", input_text=body)
    PL.log("search keys written to pod RAM: " + ", ".join(VENDOR_KEYS))


def venv():
    """Fresh venv on the container disk from the pinned lock; installed set must equal the lock exactly."""
    lockfile = f"{POD_CODE}/config/september/requirements-linux-py311-cu128.pip.txt"
    S.ssh(f"rm -rf /root/venv && python3.11 -m venv /root/venv && /root/venv/bin/pip install --quiet --no-deps "
          f"--require-hashes -r {lockfile} && /root/venv/bin/pip check", timeout=3600)
    lock = (ROOT / "config/september/requirements-linux-py311-cu128.pip.txt").read_text()
    want = {}
    for line in lock.splitlines():
        line = line.strip().rstrip("\\").strip()
        if "==" in line and not line.startswith(("#", "--")):
            name, ver = line.split("==", 1)
            want[name.strip().lower().replace("_", "-")] = ver.split(";")[0].strip()
    freeze = S.ssh("/root/venv/bin/python -m pip freeze --all | LC_ALL=C sort", timeout=300).stdout
    got = {}
    for line in freeze.splitlines():
        if "==" in line:
            name, ver = line.split("==", 1)
            got[name.strip().lower().replace("_", "-")] = ver.strip()
    extra = {k: v for k, v in got.items() if k not in want and k not in ("pip", "setuptools", "wheel")}
    wrong = {k: (want[k], got.get(k)) for k in want if got.get(k) != want[k]}
    PL.log(f"venv: {len(got)} installed, lock {len(want)}; mismatched {len(wrong)}, extra {sorted(extra)}; "
           f"pip freeze sha256 {hashlib.sha256(freeze.encode()).hexdigest()}")
    if wrong or extra:
        raise SystemExit(f"installed packages differ from the lock: {wrong} {extra}")


def pod_watchdog(hard_deadline, grace):
    S.ssh(f"mkdir -p {POD_CTL} && (nohup python3 {POD_CODE}/scripts/pod_watchdog.py {POD_CTL} {hard_deadline:.0f} "
          f"{grace:.0f} > {POD_CTL}/watchdog.out 2>&1 < /dev/null &)", timeout=60)
    PL.log(f"pod watchdog started: hard stop {datetime.fromtimestamp(hard_deadline, timezone.utc):%H:%M:%S}Z, "
           f"grace {grace:.0f} s")


def pull(scratch, out_root):
    """Copy a stage folder (and the control folder) to the laptop and check the stage folder against a hash
    manifest that the pod writes to the control folder, never into the append-only stage folder."""
    S.ssh(f"{PY} scripts/pod_exam.py manifest {out_root} {POD_CTL}/stage_manifest.json", timeout=900)
    s = S.state()
    scratch = Path(scratch)
    for src, dst in ((out_root, scratch / "pod"), (POD_CTL, scratch / "ctl")):
        dst.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(rsync_argv(s["ssh_host"], s["ssh_port"], S.KNOWN_HOSTS, src, dst),
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"pull failed: {p.stderr[-800:]}")
    (scratch / "pod_manifest.json").write_text((scratch / "ctl" / "stage_manifest.json").read_text())
    got = verify_manifest(scratch / "pod", manifest_name="../pod_manifest.json")
    PL.log(f"copied off and checked against the pod manifest: {got}")
    return scratch / "pod"


def wait_done(timeout_s):
    end = time.time() + timeout_s
    while time.time() < end:
        out = S.ssh(f"cat {POD_CTL}/supervisor_done.json 2>/dev/null | head -c 400", check=False, timeout=60).stdout
        if out.strip():
            return json.loads(S.ssh(f"cat {POD_CTL}/supervisor_done.json", timeout=60).stdout)
        time.sleep(30)
    raise SystemExit("pod_exam did not finish before the laptop's wait ended")


# ---------------------------------------------------------------- smoke stage

def smoke_plan(c, deadline_epoch):
    from rlo.data.sampler import training_order
    st = c["exam"]["smoke_test"]
    rows = [json.loads(l) for l in (ROOT / "private/data/questions/train.jsonl").read_text().splitlines() if l.strip()]
    by_id = {r["id"]: r for r in rows}
    picked = [by_id[i] for i in training_order(rows, c["exam"]["seed"])][: st["questions"]]
    runs = clean_runs()
    cells = []
    for label in st["models"]:
        sha = None if label == model_label() else runs[label]["final_adapter_file_sha256"]
        cells += [{"model_label": label, "condition": cond, "adapter_sha256": sha} for cond in c["exam"]["conditions"]]
    return {"stage": "smoke", "ledger_stage": "preflight", "question_set": "train",
            "questions_path": "/workspace/rlo-252/private/data/questions/train.jsonl",
            "question_keys": [[r["dataset"], r["id"]] for r in picked], "cells": cells, "out_root": POD_OUT,
            "control_dir": POD_CTL, "deadline_epoch": deadline_epoch}


def smoke(scratch):
    scratch = use_scratch(scratch)
    c = cfg()
    cap_h = c["exam"]["smoke_test"]["pod_hours"]
    PL.log(f"smoke stage: cap {cap_h} pod-h; stock {PL.stock()}")
    pod = create_pod("rlo-252-exam-smoke")
    if not pod:
        raise SystemExit("no A40 or RTX A6000 started")
    running = time.time()
    hard = running + cap_h * 3600 - 300
    result = {"running_epoch": running, "gpu": pod["gpu"]["id"], "cost": pod.get("cost")}
    try:
        PL.attach_robust()
        PL.prepare_container()
        push_code()
        pod_watchdog(hard, 1800)
        secrets()
        venv()
        vc = S.ssh(f"{PY} scripts/pod_exam.py volume_check {POD_CTL}/volume_check.json", timeout=1800).stdout
        PL.log(f"volume check: {vc.strip().splitlines()[-1]}")
        trainv = S.ssh(f"cd {POD_CODE} && PYTHONPATH={POD_CODE} /root/venv/bin/python -c \"import sys; "
                       f"sys.path.insert(0,'scripts'); import pod_pilot; pod_pilot.verify_train()\"", timeout=300).stdout
        PL.log(f"train.jsonl on the volume: {trainv.strip().splitlines()[-1]}")
        plan = smoke_plan(c, hard - 600)
        (scratch / "plan.json").write_text(json.dumps(plan, indent=1))
        S.ssh(f"cat > {POD_CTL}/plan.json", input_text=json.dumps(plan))
        S.ssh(f"(nohup sh -c {shlex.quote(PY + ' scripts/pod_exam.py run ' + POD_CTL + '/plan.json')} "
              f"> {POD_CTL}/stdout.log 2>&1 < /dev/null &)", timeout=60)
        PL.log(f"pod_exam started: {len(plan['cells'])} cells x {len(plan['question_keys'])} training questions")
        done = wait_done(max(60, hard - 600 - time.time() + 300))
        PL.log(f"pod_exam done: ok={done['ok']} exit={done.get('exit')} reason={str(done.get('reason'))[:300]}")
        if done["ok"]:   # resume check: the same plan again must write nothing (every answer already written)
            S.ssh(f"mv {POD_CTL}/supervisor_done.json {POD_CTL}/supervisor_done.first.json && "
                  f"(nohup sh -c {shlex.quote(PY + ' scripts/pod_exam.py run ' + POD_CTL + '/plan.json')} "
                  f"> {POD_CTL}/stdout.resume.log 2>&1 < /dev/null &)", timeout=60)
            again = wait_done(max(60, hard - 300 - time.time()))
            PL.log(f"resume run: ok={again['ok']} exit={again.get('exit')}")
            result["resume_done"] = again
        pull(scratch, POD_OUT)
        result["done"] = done
    finally:
        result["final_status"] = stop_confirmed("smoke stage end")
        result["exited_epoch"] = time.time()
        result["pod_hours"] = round((result["exited_epoch"] - running) / 3600, 4)
        (scratch / "pod_result.json").write_text(json.dumps(result, indent=1, default=str))
        PL.log(f"smoke pod: {result['pod_hours']} pod-h, status {result['final_status']}")


# ---------------------------------------------------------------- exam stages (checkpoint, full)

STAGES = ("checkpoint", "full")
DECISION = ROOT / "analysis" / "checkpoint_decision.json"
# Seconds per answer measured in the smoke test (2026-11-27, A40, 2 models x 5 questions per condition)
MEASURED_S_PER_ANSWER = {"exa": 3.64, "serper": 3.75, "perplexity": 3.08, "keenable": 3.25, "parallel": 4.47,
                         "no_search": 0.14}
SETUP_HOURS = 0.15
STAGE_WATCHDOG_GRACE_S = 2700


def stage_cells(c, stage, runs):
    """Pure: the (model_label, condition, adapter_sha256) cells of a stage."""
    ex = c["exam"]
    ck = ex["checkpoint"]
    sha = {label: r["final_adapter_file_sha256"] for label, r in runs.items()}
    if stage == "checkpoint":
        pairs = [(m, cond) for m in ck["models"] for cond in ck["conditions"]]
    elif stage == "full":
        done = {(m, cond) for m in ck["models"] for cond in ck["conditions"]}
        pairs = [(m, cond) for m in [model_label(), *sorted(runs)] for cond in ex["conditions"] if (m, cond) not in done]
    else:
        raise ValueError("stage must be checkpoint or full")
    return [{"model_label": m, "condition": cond, "adapter_sha256": None if m == model_label() else sha[m]}
            for m, cond in pairs]


def stage_cap_hours(c, stage):
    return c["caps"]["exam"]["checkpoint_pod_hours" if stage == "checkpoint" else "full_exam_pod_hours"]


def hours_used(state):
    return sum(x["exited_epoch"] - x["running_epoch"] for x in state.get("sessions", [])
               if "exited_epoch" in x and "running_epoch" in x) / 3600


def estimate_hours(cells, n_questions, answered):
    """Pure: pod-hours for the answers not yet written (answered: {(label, condition): count}) plus setup."""
    left = sum(max(0, n_questions - answered.get((x["model_label"], x["condition"]), 0)) * MEASURED_S_PER_ANSWER[x["condition"]]
               for x in cells)
    return SETUP_HOURS + left / 3600


def stage_preconditions(stage, root=ROOT):
    """Pure-ish: problems that refuse a stage before any pod starts."""
    problems = []
    if stage not in STAGES:
        problems.append("stage must be checkpoint or full")
    if not analysis_hash_ok(root):
        problems.append("analysis/analysis.sha256.json missing or invalid: exam questions refused")
    if stage == "full":
        d = Path(root) / "analysis" / "checkpoint_decision.json"
        try:
            rec = json.loads(d.read_text())
            if not all(isinstance(rec.get(k), str) and rec[k].strip() for k in ("date", "decision", "reason")):
                problems.append("checkpoint_decision.json lacks date, decision or reason")
        except (OSError, ValueError):
            problems.append("analysis/checkpoint_decision.json missing: no further exam answer before the decision")
    return problems


def local_answered(local_dir):
    out = {}
    for f in Path(local_dir).glob("*/*.jsonl"):
        out[(f.parent.name, f.stem)] = len(__import__("rlo.rl.exam", fromlist=["done_ids"]).done_ids(f))
    return out


def upload_exam_questions(keys):
    """Question text only (dataset, id, question; no gold) to the container disk; returns its path on the pod."""
    q = question_lookup("exam")
    body = "".join(json.dumps({"dataset": d, "id": i, "question": q[(d, i)]["question"]}, ensure_ascii=False) + "\n"
                   for d, i in keys)
    path = "/root/exam_questions.jsonl"
    S.ssh(f"umask 077 && cat > {path}", input_text=body)
    return path


def stage(stage_name):
    c = cfg()
    problems = stage_preconditions(stage_name)
    if problems:
        raise SystemExit("stage refused: " + "; ".join(problems))
    local = ROOT / "runs" / "exam" / stage_name
    use_scratch(ROOT / "private" / "exam_copies" / f"{stage_name}_driver")
    state_path = ROOT / "private" / "runpod" / f"exam_{stage_name}_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"sessions": []}
    cap = stage_cap_hours(c, stage_name)
    left = cap - hours_used(state)
    runs = clean_runs()
    cells = stage_cells(c, stage_name, runs)
    exam_keys = [[q["dataset"], q["id"]] for q in json.loads((ROOT / "config/questions.manifest.json").read_text())["exam"]]
    est = estimate_hours(cells, len(exam_keys), local_answered(local / "pod"))
    PL.log(f"stage {stage_name}: {len(cells)} cells x {len(exam_keys)} questions; cap {cap} pod-h, left {left:.2f}; "
           f"estimate {est:.2f} pod-h")
    if est > 0.7 * left:
        raise SystemExit(f"estimate {est:.2f} pod-h is above 70% of the {left:.2f} pod-h left: the user decides")
    pod = create_pod(f"rlo-252-exam-{stage_name}")
    if not pod:
        raise SystemExit("no A40 or RTX A6000 started")
    running = time.time()
    sess = {"running_epoch": running, "gpu": pod["gpu"]["id"], "cost": pod.get("cost")}
    state["sessions"].append(sess)
    state_path.write_text(json.dumps(state, indent=1))
    hard = running + left * 3600 - 600
    try:
        PL.attach_robust()
        PL.prepare_container()
        push_code()
        pod_watchdog(hard, STAGE_WATCHDOG_GRACE_S)
        secrets()
        venv()
        qpath = upload_exam_questions(exam_keys)
        out_root = c["exam"]["outputs"]["volume_root"].rstrip("/") + "/" + stage_name
        plan = {"stage": stage_name, "ledger_stage": "exam", "question_set": "exam", "questions_path": qpath,
                "question_keys": exam_keys, "cells": cells, "out_root": out_root, "control_dir": POD_CTL,
                "deadline_epoch": running + left * 3600 - 2400}
        S.ssh(f"cat > {POD_CTL}/plan.json", input_text=json.dumps(plan))
        S.ssh(f"(nohup sh -c {shlex.quote(PY + ' scripts/pod_exam.py run ' + POD_CTL + '/plan.json')} "
              f"> {POD_CTL}/stdout.log 2>&1 < /dev/null &)", timeout=60)
        PL.log(f"pod_exam started: stage {stage_name} -> {out_root}")
        done = watch_done(hard)
        PL.log(f"pod_exam done: ok={done.get('ok')} exit={done.get('exit')} reason={str(done.get('reason'))[:300]}")
        copy = ROOT / "private" / "exam_copies" / f"{stage_name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
        pull(copy, out_root)
        merge_copy(copy / "pod", local / "pod")
        if not (local / "plan.json").exists():
            (local / "plan.json").write_text(json.dumps({k: v for k, v in plan.items() if k != "deadline_epoch"}, indent=1))
        sess["done"] = done
    finally:
        sess["final_status"] = stop_confirmed(f"exam stage {stage_name} end")
        sess["exited_epoch"] = time.time()
        state_path.write_text(json.dumps(state, indent=1, default=str))
        PL.log(f"stage {stage_name}: session {(sess['exited_epoch'] - running) / 3600:.3f} pod-h, "
               f"used {hours_used(state):.3f} of {cap}; pod {sess['final_status']}")


def watch_done(hard):
    """Wait for supervisor_done.json; failed polls (laptop asleep or offline) are retried, never acted on."""
    while time.time() < hard + 600:
        try:
            out = S.ssh(f"cat {POD_CTL}/supervisor_done.json 2>/dev/null", check=False, timeout=120).stdout
            if out.strip():
                return json.loads(out)
        except Exception as exc:  # noqa: BLE001
            PL.log(f"poll failed ({exc!r}); retrying")
        time.sleep(300)
    raise SystemExit("stage still running at the cap; the pod watchdog stops it")


def merge_copy(src, dst):
    """Append-only copy into runs/exam/<stage>/pod: a file already there must be a prefix of the new copy (the
    stage folder only grows) and only the new bytes are appended; otherwise stop, touching nothing."""
    src, dst = Path(src), Path(dst)
    files = sorted(x for x in src.rglob("*") if x.is_file())
    for f in files:                                   # check every file first
        target = dst / f.relative_to(src)
        if target.exists() and not f.read_bytes().startswith(target.read_bytes()):
            raise SystemExit(f"{target} is not a prefix of the new copy: refusing to overwrite")
    for f in files:
        target, new = dst / f.relative_to(src), f.read_bytes()
        if target.exists():
            old_len = target.stat().st_size
            if old_len < len(new):
                with target.open("ab") as h:
                    h.write(new[old_len:])
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as h:
            h.write(new)
    PL.log(f"stage copy merged into {dst}")


# ---------------------------------------------------------------- grading (laptop)

def judges(stage, logdir):
    from rlo.jsonlog import JsonlLog
    from rlo.judges.codex import CodexJudge
    from rlo.judges.jev import JevClient
    from rlo.ledger import CostLedger
    from rlo.search.http import HttpsJsonTransport
    c = cfg()
    ledger = CostLedger(ROOT / c["ledger"]["path"])
    env = S.env_values()
    jev = JevClient(HttpsJsonTransport(timeout_s=30), log=JsonlLog(Path(logdir) / "jev_calls.jsonl"),
                    ledger=ledger, stage=stage, key_lookup=env.get,
                    max_attempts=1 + c["judges"]["jev"]["retries"]["max_retries"])
    cx = c["judges"]["codex"]
    codex = CodexJudge(codex_bin=CODEX_BIN, model=cx["model_id"], reasoning_effort=cx["reasoning_effort"],
                       auth_master=Path.home() / ".rlo-codex" / "auth.json",
                       log=JsonlLog(Path(logdir) / "codex_calls.jsonl"), ledger=ledger, stage=stage,
                       timeout_s=900, work_root=ROOT / "private" / "codex_runs", path_prefix="/opt/homebrew/bin")
    return jev, codex


def question_lookup(question_set):
    name = {"train": "train.jsonl", "exam": "exam.jsonl"}[question_set]
    rows = [json.loads(l) for l in (ROOT / "private/data/questions" / name).read_text().splitlines() if l.strip()]
    return {(r["dataset"], r["id"]): r for r in rows}


def exam_rows(pod_dir):
    rows = []
    for f in sorted(Path(pod_dir).glob("*/*.jsonl")):
        if f.name in ("trace.jsonl", "ledger.jsonl"):
            continue
        rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return rows


def grade(scratch):
    from rlo.rl.exam_grading import grade_rows
    scratch = Path(scratch)
    plan = json.loads((scratch / "plan.json").read_text())
    c = cfg()
    jev, codex = judges(plan["ledger_stage"], scratch)
    rows = exam_rows(scratch / "pod")
    graded, summary = grade_rows(rows, question_lookup(plan["question_set"]), jev=jev, codex=codex,
                                 codex_batch_size=c["judges"]["codex"]["batch_size"], shuffle_seed=c["exam"]["seed"],
                                 batch_prefix=f"{plan['stage']}-{utc()}")
    (scratch / "graded.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded))
    print(json.dumps(summary))


def regrade_codex(scratch):
    from rlo.rl.exam_grading import regrade_codex as rg
    scratch = Path(scratch)
    plan = json.loads((scratch / "plan.json").read_text())
    c = cfg()
    _, codex = judges(plan["ledger_stage"], scratch)
    graded = [json.loads(l) for l in (scratch / "graded.jsonl").read_text().splitlines() if l.strip()]
    graded, n = rg(graded, question_lookup(plan["question_set"]), codex, batch_size=c["judges"]["codex"]["batch_size"],
                   shuffle_seed=c["exam"]["seed"] + 1, batch_prefix=f"{plan['stage']}-re-{utc()}")
    (scratch / "graded.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded))
    print(json.dumps({"filled": n, "missing": sum(1 for g in graded if not g.get("codex"))}))


def keep_ledger(scratch):
    """Append the pod's search and GPU ledger rows (already validated by CostLedger on the pod) to the central
    ledger unchanged, so they are kept after the scratch output is deleted. Refuses rows of another stage."""
    import fcntl
    import os
    plan = json.loads((Path(scratch) / "plan.json").read_text())
    lines = [l for l in (Path(scratch) / "pod" / "ledger.jsonl").read_text().splitlines() if l.strip()]
    stages = {json.loads(l)["stage"] for l in lines}
    if stages - {plan["ledger_stage"]}:
        raise SystemExit(f"pod ledger holds stages {stages}, expected only {plan['ledger_stage']}")
    fd = os.open(ROOT / cfg()["ledger"]["path"], os.O_WRONLY | os.O_APPEND)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, "".join(l + "\n" for l in lines).encode("utf-8"))
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    print(json.dumps({"appended": len(lines), "stage": plan["ledger_stage"]}))


if __name__ == "__main__":
    {"smoke": smoke, "grade": grade, "regrade_codex": regrade_codex, "keep_ledger": keep_ledger, "stage": stage}[sys.argv[1]](sys.argv[2])
