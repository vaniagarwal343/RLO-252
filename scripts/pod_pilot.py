"""RLO-252 pilot work that runs ON the pod (A40): training runs of one arm, a supervisor, a dummy job.

    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_pilot.py train <seed>
    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_pilot.py supervise <deadline_epoch>
    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_pilot.py fitcheck
    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_pilot.py dummy <seconds>
    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_pilot.py verify_train
    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_pilot.py manifest

Settings come from config/rlo.draft.json ("pilot" and "training"). Secrets are read from /dev/shm/rlo-env.
Outputs: /workspace/rlo-252/runs/pilot/<arm>-s<seed>/ (trace, ledger, checkpoints, adapters, status.json) and
/workspace/rlo-252/runs/pilot/supervisor_*.json. Training only: nothing here answers exam questions.

Exit codes of `train`: 0 finished, 3 null-reward pause, 4 vendor stop (payment error, search cap, Keenable
allowance, vendor unavailable), 1 any other failure.
The supervisor runs one run at a time (config queue.concurrency). A failed run (anything but a clean
finish or a vendor stop) is archived under failed/ and the queue goes on; two failed runs in a row stop the queue;
a vendor stop skips that vendor's remaining runs; exa, serper, perplexity and parallel wait until one run has
finished cleanly; each failed run is retried once from update 0 at the end if the time left allows; a restart skips
the runs named in queue_skip.json (config queue.failure_policy, user, 2026-11-24). It stops everything at the
deadline and writes supervisor_done.json last; the pod watchdog (scripts/pod_watchdog.py) keys on that file.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
WS = Path("/workspace/rlo-252")
OUT = WS / "runs" / "pilot"
MODEL_DIR = WS / "models" / "Qwen3-4B-Instruct-2507"
EXIT_OOM = 5


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0)
EXIT_OK, EXIT_FAIL, EXIT_PAUSE, EXIT_GUARD = 0, 1, 3, 4
COPY_SKIP_DIRS = ("checkpoints",)
COPY_KEEP_IN_CHECKPOINTS = ("recovery_state.json", "trainer_state.json")


def cfg():
    return json.loads((CODE / "config" / "rlo.draft.json").read_text())


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    os.replace(tmp, path)


class StoppedBySignal(BaseException):
    """SIGTERM from the supervisor (another run paused or failed, or the deadline)."""


def _on_sigterm(signum, frame):
    raise StoppedBySignal("SIGTERM from the supervisor")


class VendorStop(RuntimeError):
    """A vendor-specific stop: payment error, per-run search cap, Keenable leaving its free allowance, or the
    vendor's API failing on every request. The run ends (exit 4) before the next request is sent."""


KeenableAllowanceReached = VendorStop   # older name

VENDOR_ARMS = ("exa", "serper", "perplexity", "parallel", "keenable")
PAYMENT_WORDS = ("credit", "balance", "billing", "payment", "insufficient", "top up", "top-up", "quota", "budget")
PAYMENT_WORDS_429 = ("credit", "balance", "billing", "payment", "insufficient")


def is_payment_error(http_status, error_code, error_text):
    """HTTP 402 from any vendor; or 400/401/403 whose body mentions credits, balance, billing, payment, quota or
    budget (e.g. Serper's 'Not enough credits'); or 429 whose body mentions credits/balance/billing/payment
    (a plain rate limit is not a payment error)."""
    if http_status == 402 or error_code == "http_402":
        return True
    text = (error_text or "").lower()
    if http_status in (400, 401, 403) and any(w in text for w in PAYMENT_WORDS):
        return True
    return http_status == 429 and any(w in text for w in PAYMENT_WORDS_429)


class VendorGuard:
    """Shared by every search tool of one run. Trips on any payment error, at the per-run search cap, after
    `max_consecutive_failures` failed searches in a row (the vendor's API is down for this run), and for Keenable
    on `paid: true` or credits_remaining at or below the floor. Once tripped, the next search raises VendorStop
    before any request is sent."""

    def __init__(self, *, arm="keenable", max_calls, credits_floor=None, max_consecutive_failures=50):
        self.arm, self.max_calls = arm, int(max_calls)
        self.credits_floor = None if credits_floor is None else float(credits_floor)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.calls, self.consecutive_failures, self.tripped = 0, 0, None
        self.first_credits_remaining = None

    def before(self):
        if self.tripped:
            raise VendorStop(self.tripped)
        if self.calls >= self.max_calls:
            self.tripped = f"per-run search cap {self.max_calls} reached"
            raise VendorStop(self.tripped)

    def after(self, outcome, http_status=None):
        self.calls += 1
        error_code = getattr(outcome, "error_code", None)
        ok = getattr(outcome, "ok", error_code is None)
        status = http_status if http_status is not None else getattr(outcome, "http_status", None)
        self.consecutive_failures = 0 if ok else self.consecutive_failures + 1
        if not ok and is_payment_error(status, error_code, getattr(outcome, "error_text", None)):
            self.tripped = f"{self.arm} payment error ({error_code})"
        if self.arm == "keenable":
            usage = getattr(outcome, "usage", None) or {}
            raw = usage.get("vendor_usage")
            parsed = {}
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = {}
            if parsed.get("paid") is True:
                self.tripped = "Keenable reported paid=true (free allowance used up)"
            remaining = usage.get("vendor_credits_remaining")
            if isinstance(remaining, (int, float)):
                if self.first_credits_remaining is None:
                    self.first_credits_remaining = remaining
                if self.credits_floor is not None and remaining <= self.credits_floor:
                    self.tripped = f"Keenable credits_remaining {remaining} <= floor {self.credits_floor}"
        if self.consecutive_failures >= self.max_consecutive_failures and not self.tripped:
            self.tripped = (f"{self.arm}: {self.consecutive_failures} failed searches in a row "
                            f"(last {error_code}); vendor treated as unavailable")


def AllowanceGuard(*, max_calls, credits_floor):   # older name, Keenable rules
    return VendorGuard(arm="keenable", max_calls=max_calls, credits_floor=credits_floor)


class GuardedTool:
    """Wraps a SearchTool; same `search`/`name` interface as the rollout uses."""

    def __init__(self, tool, guard):
        self._tool, self._guard = tool, guard

    @property
    def name(self):
        return self._tool.name

    def search(self, query, *, attempt_id=None):
        self._guard.before()
        outcome = self._tool.search(query, attempt_id=attempt_id)
        self._guard.after(outcome)
        return outcome


def secrets():
    out = {}
    for line in Path("/dev/shm/rlo-env").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_rows():
    rows = [json.loads(l) for l in (WS / "private" / "data" / "questions" / "train.jsonl").open()]
    for r in rows:
        r["reference_answer"], r["reference_aliases"] = r["answer"], list(r["aliases"])
    return rows


def verify_train():
    """train.jsonl on the volume vs config/questions.manifest.json: same (dataset, id) list in the same order and
    every question_sha256 recomputed with the sampler's normalization. Prints the file SHA-256."""
    from rlo.data.sampler import digest, normalize_question
    man = json.loads((CODE / "config" / "questions.manifest.json").read_text())
    path = WS / "private" / "data" / "questions" / "train.jsonl"
    data = path.read_bytes()
    rows = [json.loads(l) for l in data.decode("utf-8").splitlines() if l.strip()]
    want = [(r["dataset"], r["id"]) for r in man["train"]]
    got = [(r["dataset"], r["id"]) for r in rows]
    qh = {(r["dataset"], r["id"]): r["question_sha256"] for r in man["train"]}
    q_ok = sum(digest(normalize_question(r["question"]).encode("utf-8")) == qh.get((r["dataset"], r["id"]))
               for r in rows)
    result = {"file_sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows), "manifest_rows": len(want),
              "ids_in_manifest_order": got == want, "question_sha256_match": q_ok,
              "manifest_status": man.get("status"), "manifest_sha256": man.get("manifest_sha256")}
    print(json.dumps(result))
    if not (got == want and q_ok == len(want) == 240):
        raise SystemExit("train.jsonl does not match the manifest")


def model(seed):
    from rlo.rl.model import LoRASettings, ModelSpec, load_local_model
    c = cfg()
    lim, lora = c["training"]["limits"], c["training"]["lora"]
    spec = ModelSpec(local_path=str(MODEL_DIR / c["policy"]["revision"]), revision=c["policy"]["revision"],
                     chat_template_sha256=c["policy"]["chat_template_sha256"], context_limit=lim["context_tokens"],
                     manifest_sha256=c["policy"]["manifest_sha256"])
    return load_local_model(spec, guard=lambda: None,
                            lora=LoRASettings(rank=lora["rank"], alpha=lora["alpha"], seed=seed),
                            temperature=c["training"]["temperature"])


def queue_cfg():
    return cfg()["queue"]


def make_tool_factory(arm, c, keys, log, ledger, run_id, seed, stage="train"):
    """(tool_factory, guard) for one run: vendors through the guarded HTTP tool, offline_pool through BM25 over
    the question's own paragraphs, no_search with no tool."""
    from rlo.search.blocklist import Blocklist
    from rlo.search.http import HttpsJsonTransport
    from rlo.search.offline_pool import OfflinePoolBackend
    from rlo.search.wrapper import HttpVendorBackend, SearchTool
    g = c["queue"]["per_run_guard"]
    if arm in VENDOR_ARMS:
        vendors = json.loads((CODE / "config" / "vendors.draft.json").read_text())
        blocklist = Blocklist.from_file(CODE / "config" / "blocklist.draft.json")
        transport = HttpsJsonTransport(timeout_s=vendors["common"]["timeout_seconds"])
        guard = VendorGuard(arm=arm, max_calls=g["max_searches"],
                            credits_floor=(c["pilot"]["keenable_guard"]["credits_remaining_floor"]
                                           if arm == "keenable" else None),
                            max_consecutive_failures=g["max_consecutive_failed_searches"])

        def factory(attempt_id, row):
            backend = HttpVendorBackend(arm, vendors["options"][arm], transport, key_lookup=keys.get)
            tool = SearchTool(backend, blocklist=blocklist, log=log, ledger=ledger, arm=arm, stage=stage,
                              run_id=run_id, seed=seed)
            return GuardedTool(tool, guard)
        return factory, guard
    if arm == "offline_pool":
        blocklist = Blocklist.from_file(CODE / "config" / "blocklist.draft.json")

        def factory(attempt_id, row):
            return SearchTool(OfflinePoolBackend(row["paragraphs"]), blocklist=blocklist, log=log, ledger=ledger,
                              arm=arm, stage=stage, run_id=run_id, seed=seed)
        return factory, None
    if arm == "no_search":
        return None, None
    raise SystemExit(f"unknown arm {arm}")


PREFLIGHT_SEED = 1   # scratch seed for the launch check; never a registered training seed
RUN_LOG = "stdout.log"   # written into the run folder by spawn_run before train starts


def run_root():
    """Where `train` writes. The real queue: OUT. The launch check sets RLO_PREFLIGHT_ROOT to a scratch folder;
    nothing else differs between the two."""
    root = os.environ.get("RLO_PREFLIGHT_ROOT")
    return Path(root) if root else OUT


def foreign_files(run_dir):
    """Files in a run folder other than the supervisor's own stdout.log."""
    return sorted(p.name for p in Path(run_dir).iterdir() if p.name != RUN_LOG) if Path(run_dir).exists() else []


def train(arm, seed):
    """One training run of `arm` with `seed`, from update 0. Exit 0 finished, 3 null-reward pause (judge
    failures), 4 vendor stop (payment error, search cap, Keenable allowance, vendor unavailable), 1 anything else."""
    from rlo.data.sampler import training_order
    from rlo.judges.jev import JevClient
    from rlo.jsonlog import JsonlLog
    from rlo.ledger import CostLedger
    from rlo.rl.jev_judge import JevTrainingJudge
    from rlo.rl.rollout import RolloutRunner
    from rlo.rl.trainer import PauseRun, train_arm
    from rlo.search.http import HttpsJsonTransport

    c = cfg()
    q, t = c["queue"], c["training"]
    if arm not in q["arms"]:
        raise SystemExit(f"arm {arm} is not in the queue")
    root = run_root()
    preflight = root != OUT
    stage = "preflight" if preflight else "train"
    if seed not in c["seeds"]["values"] and not (preflight and seed == PREFLIGHT_SEED):
        raise SystemExit(f"seed {seed} is not a registered seed")
    if preflight and seed != PREFLIGHT_SEED:
        raise SystemExit("the launch check uses only the scratch seed")
    run_dir = root / f"{arm}-s{seed}"
    if foreign_files(run_dir):
        # every run starts from update 0; nothing is resumed or reused (user, 2026-11-23). The supervisor's own
        # stdout.log is not a sign of an earlier run.
        raise SystemExit(f"REFUSED: {run_dir} already holds files {foreign_files(run_dir)[:5]}; nothing is resumed")
    run_dir.mkdir(parents=True, exist_ok=True)
    status = {"arm": arm, "seed": seed, "state": "running", "started_utc": now(), "pid": os.getpid(),
              "gpu": gpu_name()}
    write_json(run_dir / "status.json", status)
    signal.signal(signal.SIGTERM, _on_sigterm)
    guard = None
    try:
        keys, log, ledger = secrets(), JsonlLog(run_dir / "trace.jsonl"), CostLedger(run_dir / "ledger.jsonl")
        run_id = f"{arm}-s{seed}"
        factory, guard = make_tool_factory(arm, c, keys, log, ledger, run_id, seed, stage=stage)
        rows = load_rows()
        by_id = {r["id"]: r for r in rows}
        questions = [by_id[i] for i in training_order(rows, seed)]
        jev = JevClient(HttpsJsonTransport(timeout_s=30), log=log, ledger=ledger, stage=stage,
                        key_lookup=keys.get, max_attempts=1 + c["judges"]["jev"]["retries"]["max_retries"])
        judge = JevTrainingJudge(jev, arm=arm, run_id=run_id, seed=seed, concurrency=8)
        plan = {"run_id": run_id, "limits": dict(t["limits"]),
                "training": {"questions_per_batch": t["questions_per_update"],
                             "generations_per_question": t["attempts_per_question"],
                             "updates_per_arm": t["updates_per_run"], "learning_rate": t["learning_rate"],
                             "temperature": t["temperature"],
                             "max_null_rewards_per_update": t["max_null_rewards_per_update"]}}
        started = time.monotonic()
        with ledger.gpu_timer(arm=arm, stage=stage, phase="train:total", gpu_type=status["gpu"], seed=seed):
            summary = train_arm(plan=plan, provider=arm, questions=questions,
                                model_factory=lambda adapter_path=None, trainable=True: model(seed),
                                rollout_factory=lambda provider, label: RolloutRunner(
                                    arm=arm, tool_factory=factory, log=log, limits=t["limits"]),
                                judge=judge, ledger=None, log=log, checkpoint_dir=run_dir / "arm",
                                seed=seed, seed_registry_dir=root / "seeds")
        status.update(state="finished", exit=EXIT_OK, wall_seconds=time.monotonic() - started,
                      jev_grade_seconds_per_update=judge.grade_seconds,
                      needs_review_total=summary.get("needs_review_total"),
                      final_adapter_sha256=summary.get("final_adapter_sha256"))
        code = EXIT_OK
    except PauseRun as exc:
        status.update(state="paused_null_rewards", exit=EXIT_PAUSE, error=str(exc))
        code = EXIT_PAUSE
    except VendorStop as exc:
        status.update(state="stopped_vendor_guard", exit=EXIT_GUARD, error=str(exc))
        code = EXIT_GUARD
    except StoppedBySignal as exc:
        status.update(state="stopped_by_supervisor", exit=EXIT_FAIL, error=str(exc))
        code = EXIT_FAIL
    except BaseException as exc:  # noqa: BLE001 - every failure is recorded, then the supervisor decides
        status.update(state="failed", exit=EXIT_FAIL, error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc()[-6000:])
        code = EXIT_FAIL
    if guard is not None:
        status.update(search_calls=guard.calls, first_credits_remaining=guard.first_credits_remaining)
    status["ended_utc"] = now()
    write_json(run_dir / "status.json", status)
    return code


# ------------------------------------------------------------------ supervisor

def plan_launches(seeds, running, finished, halted, concurrency):
    """Pure scheduling rule: which seeds to start now."""
    if halted:
        return []
    waiting = [s for s in seeds if s not in running and s not in finished]
    return waiting[: max(0, concurrency - len(running))]


def stop_children(procs, log, grace_s=90):
    for seed, proc in procs.items():
        if proc.poll() is None:
            log(f"SIGTERM run {seed} (pid {proc.pid})")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    end = time.monotonic() + grace_s
    while time.monotonic() < end and any(p.poll() is None for p in procs.values()):
        time.sleep(2)
    for seed, proc in procs.items():
        if proc.poll() is None:
            log(f"SIGKILL run {seed} (pid {proc.pid})")
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def queue_plan(q, seeds):
    """Pure: the stages in order (one run at a time). Keenable first (all seeds in order), then for
    each seed in order one stage per arm in queue.per_seed_order.
    Returns [{"stage": "keenable"|"run", "runs": [(arm, seed), ...]}]."""
    stages = [{"stage": "keenable", "runs": [(q["first"]["arm"], s) for s in seeds]}]
    for s in seeds:
        for arm in q["per_seed_order"]:
            stages.append({"stage": "run", "runs": [(arm, s)]})
    return stages


GATED_ARMS = ("exa", "serper", "perplexity", "parallel")   # wait for a first clean run (user, 2026-11-24)


def classify_exit(arm, code, state=None):
    """Pure: what a run's end means (user, 2026-11-24).
    "ok": finished all updates cleanly. "vendor_stop": exit 4 of a vendor arm (payment error, search cap, Keenable
    allowance, vendor unavailable): that vendor's remaining runs are skipped and the queue goes on; not a failed
    run. "stopped": ended by the supervisor (deadline or halt request); not a failed run. "failed": anything else
    (crash, out of memory, null-reward pause, ...): archived, the queue goes on; retried once at the end."""
    if code == EXIT_OK:
        return "ok"
    if code == EXIT_GUARD and arm in VENDOR_ARMS:
        return "vendor_stop"
    if state == "stopped_by_supervisor":
        return "stopped"
    return "failed"


def next_runnable(pending, clean_finishes):
    """Pure: index of the next run in queue order. Until at least one run has finished cleanly, exa, serper,
    perplexity and parallel runs wait in place and the next other run goes first. None if nothing may start."""
    for i, (_stage, arm, _seed) in enumerate(pending):
        if clean_finishes > 0 or arm not in GATED_ARMS:
            return i
    return None


def retry_time_needed(clean_wall_seconds, fallback_hours):
    """Pure: seconds a retry needs before the supervisor deadline: the longest clean run of this session, or the
    configured fallback when no run has finished cleanly yet."""
    return max(clean_wall_seconds) if clean_wall_seconds else float(fallback_hours) * 3600


def write_run_manifest(run_dir):
    files = {}
    for rel in copy_set(run_dir):
        data = (Path(run_dir) / rel).read_bytes()
        files[rel.as_posix()] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    write_json(Path(run_dir) / "MANIFEST.sha256.json", {"files": files})
    return len(files)


def spawn_run(arm, seed, root=None, extra_env=None):
    """The one way a run is started (the queue and the launch check): create the run folder, open its stdout.log,
    start `pod_pilot.py train <arm> <seed>` in its own session."""
    root = Path(root) if root is not None else OUT
    run_dir = root / f"{arm}-s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out = (run_dir / RUN_LOG).open("a")
    return subprocess.Popen(
        [sys.executable, str(CODE / "scripts" / "pod_pilot.py"), "train", arm, str(seed)], cwd=str(CODE),
        stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        env={**os.environ, "PYTHONPATH": str(CODE), "PYTHONDONTWRITEBYTECODE": "1", **(extra_env or {})})


LIVE = {}   # name -> Popen of runs started by the supervisor and not yet reaped (for the crash path)


def supervise_safe(deadline_epoch):
    """If the supervisor itself crashes: stop its runs, write supervisor_done.json (ok=False), exit 1."""
    try:
        return supervise(deadline_epoch)
    except BaseException as exc:  # noqa: BLE001
        events = (OUT / "supervisor_events.log").open("a")

        def log(msg):
            events.write(f"{now()} {msg}\n")
            events.flush()
        log(f"SUPERVISOR CRASH: {exc!r}\n{traceback.format_exc()[-3000:]}")
        stop_children(dict(LIVE), log)
        write_json(OUT / "supervisor_done.json", {"ok": False, "reason": f"supervisor crash: {exc!r}",
                                                  "ended_utc": now(), "ended_epoch": time.time(), "runs": {},
                                                  "halted": "supervisor crash"})
        return 1


def archive_attempt(name, reason):
    """Move OUT/<name> to OUT/failed/<name>.attempt<k> (never deleted, never resumed, never counted), with an
    archived.json and its own SHA-256 manifest. Returns the archive's path relative to OUT."""
    src = OUT / name
    dst_root = OUT / "failed"
    dst_root.mkdir(parents=True, exist_ok=True)
    k = 1 + sum(1 for p in dst_root.iterdir() if p.name.startswith(name + ".attempt"))
    write_json(src / "archived.json", {"run": name, "attempt": k, "reason": reason, "archived_utc": now()})
    write_run_manifest(src)
    rel = f"failed/{name}.attempt{k}"
    os.replace(src, OUT / rel)
    return rel


def supervise(deadline_epoch):
    """The whole training queue on this pod (config "queue"), one run at a time. Writes supervisor_done.json at the
    end (for the watchdog and the laptop), completed_runs.json (folders, relative to OUT, ready to be copied off:
    clean runs and archived attempts) and queue_state.json with progress.
    Failure rules (user, 2026-11-24): a failed run is archived and the queue goes on; two failed runs in a row stop
    the queue; exa, serper, perplexity and parallel wait for a first clean run; failed runs are retried once from
    update 0 at the end if the time left allows. Restart: runs named in OUT/queue_skip.json (finished cleanly,
    copied off and hash-checked, written by the laptop) are not trained again; any other run folder left on the
    volume is archived first."""
    c = cfg()
    q = c["queue"]
    seeds = list(q["seeds"])
    concurrency = int(q["concurrency"])
    if concurrency != 1 or int(q["first"]["concurrency"]) != 1:
        raise SystemExit("the queue runs one run at a time (queue.concurrency 1)")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "supervisor_done.json").unlink(missing_ok=True)
    write_json(OUT / "supervisor.pid.json", {"pid": os.getpid(), "started_utc": now(), "seeds": seeds,
                                             "deadline_epoch": deadline_epoch})
    events = (OUT / "supervisor_events.log").open("a")

    def log(msg):
        events.write(f"{now()} {msg}\n")
        events.flush()

    skip_file = OUT / "queue_skip.json"
    skip = set(json.loads(skip_file.read_text()).get("runs", [])) if skip_file.exists() else set()
    prior = OUT / "completed_runs.json"
    completed = json.loads(prior.read_text()) if prior.exists() else []
    st = {"runs": {}, "skipped_vendors": {}, "completed": completed, "halted": None, "concurrency": concurrency,
          "balance": {}, "failures": [], "retries": {}, "consecutive_failures": 0, "clean_finishes": 0,
          "finished_earlier": sorted(skip), "archived": []}
    clean_wall = []

    def save():
        write_json(OUT / "queue_state.json", st)
        write_json(OUT / "completed_runs.json", st["completed"])

    order = [(stage["stage"], arm, seed) for stage in queue_plan(q, seeds) for arm, seed in stage["runs"]]
    names = [f"{a}-s{s}" for _, a, s in order]
    for name in names:
        if name in skip:
            st["runs"][name] = {"state": "finished_earlier", "incomplete": False}
            st["clean_finishes"] += 1
        elif foreign_files(OUT / name):
            rel = archive_attempt(name, "left on the volume by an earlier session; not finished-and-copied")
            st["archived"].append(rel)
            st["completed"].append(rel)
            log(f"archived leftover {name} -> {rel}")
        elif (OUT / name).exists():
            __import__("shutil").rmtree(OUT / name)   # only the supervisor's own empty stdout.log
    pending = [x for x in order if f"{x[1]}-s{x[2]}" not in skip]

    def run_one(arm, seed, attempt):
        """Start one run, wait for it; returns the classify_exit verdict."""
        name = f"{arm}-s{seed}"
        proc = spawn_run(arm, seed)
        LIVE[name] = proc
        st["runs"][name] = {"arm": arm, "seed": seed, "state": "running", "pid": proc.pid, "attempt": attempt}
        save()
        log(f"launched {name} (attempt {attempt}) pid {proc.pid}")
        while proc.poll() is None:
            time.sleep(10)
            if not st["halted"] and time.time() >= deadline_epoch:
                st["halted"] = "pod-time cap: supervisor deadline reached"
            if not st["halted"] and (OUT / "halt_request").exists():
                st["halted"] = "halt requested from the laptop"
            if st["halted"]:
                log(f"HALT: {st['halted']}")
                stop_children({name: proc}, log)
        LIVE.pop(name, None)
        code = proc.returncode
        run_dir = OUT / name
        status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
        status.pop("traceback", None)
        verdict = classify_exit(arm, code, status.get("state"))
        rec = {"arm": arm, "seed": seed, "exit": code, "state": status.get("state"), "attempt": attempt,
               "verdict": verdict, "incomplete": verdict != "ok", "error": status.get("error")}
        if verdict == "ok":
            n = write_run_manifest(run_dir)
            st["completed"].append(name)
            st["clean_finishes"] += 1
            st["consecutive_failures"] = 0
            if isinstance(status.get("wall_seconds"), (int, float)):
                clean_wall.append(float(status["wall_seconds"]))
            log(f"{name} finished cleanly (exit 0); manifest {n} files")
        else:
            rel = archive_attempt(name, f"{verdict}: exit {code}, state {status.get('state')}")
            rec["archived_as"] = rel
            st["completed"].append(rel)
            log(f"{name} {verdict} (exit {code}, {status.get('state')}); archived as {rel}")
            if verdict == "failed":
                st["consecutive_failures"] += 1
                st["failures"].append({"run": name, "attempt": attempt, "exit": code, "state": status.get("state"),
                                       "error": status.get("error"), "archived_as": rel, "utc": now()})
                if st["consecutive_failures"] >= 2 and not st["halted"]:
                    st["halted"] = f"two failed runs in a row (last {name}, exit {code})"
                    log(f"HALT: {st['halted']}")
            elif verdict == "vendor_stop":
                st["skipped_vendors"][arm] = f"vendor stop in {name}: {status.get('error')}"
                log(f"SKIP VENDOR {arm} for the rest of the queue: {st['skipped_vendors'][arm]}")
        st["runs"][name] = rec
        save()
        return verdict

    log(f"start queue seeds={seeds} concurrency={concurrency} deadline_epoch={deadline_epoch} "
        f"finished_earlier={sorted(skip)}")
    save()
    seen_vendors = set()
    failed_names = []
    while pending and not st["halted"]:
        i = next_runnable(pending, st["clean_finishes"])
        if i is None:
            break
        _stage, arm, seed = pending.pop(i)
        name = f"{arm}-s{seed}"
        if arm in st["skipped_vendors"]:
            st["runs"][name] = {"arm": arm, "seed": seed, "state": "skipped_vendor", "incomplete": True,
                                "error": st["skipped_vendors"][arm]}
            log(f"skip {name}: {st['skipped_vendors'][arm]}")
            save()
            continue
        if arm in VENDOR_ARMS and arm not in seen_vendors:
            seen_vendors.add(arm)
            st["balance"][arm] = q["balance_check"].get(arm, "not readable")
            log(f"balance check {arm}: {st['balance'][arm]}")
        if run_one(arm, seed, 1) == "failed":
            failed_names.append((arm, seed))
    for _stage, arm, seed in pending:
        st["runs"][f"{arm}-s{seed}"] = {"arm": arm, "seed": seed, "incomplete": True,
                                        "state": "not_started" if st["halted"] else "not_started_no_clean_run"}
    save()
    # retry each failed run once, from update 0 in a fresh folder, if the time left before the deadline allows
    fallback = q["failure_policy"]["retry"]["fallback_hours_if_no_clean_run"]
    for arm, seed in failed_names:
        name = f"{arm}-s{seed}"
        if st["halted"]:
            st["retries"][name] = f"not retried: queue stopped ({st['halted']})"
        elif arm in st["skipped_vendors"]:
            st["retries"][name] = f"not retried: {st['skipped_vendors'][arm]}"
        elif arm in GATED_ARMS and st["clean_finishes"] == 0:
            st["retries"][name] = "not retried: no run has finished cleanly"
        elif deadline_epoch - time.time() < retry_time_needed(clean_wall, fallback):
            st["retries"][name] = (f"not retried: {(deadline_epoch - time.time()) / 3600:.1f} h left before the "
                                   f"supervisor deadline, {retry_time_needed(clean_wall, fallback) / 3600:.1f} h needed")
        else:
            log(f"RETRY {name} from update 0")
            st["retries"][name] = f"retried: {run_one(arm, seed, 2)}"
            continue
        log(f"{name} {st['retries'][name]}")
        save()
    save()
    ok = (not st["halted"] and not st["skipped_vendors"]
          and all(f"{a}-s{s}" in skip or st["runs"].get(f"{a}-s{s}", {}).get("verdict") == "ok" for _, a, s in order))
    reason = st["halted"] or ("queue finished" + ("" if ok else "; some runs failed, skipped or not started"))
    log(f"done ok={ok} reason={reason}")
    save()
    write_json(OUT / "supervisor_done.json", {"ok": ok, "reason": reason, "ended_utc": now(),
                                              "ended_epoch": time.time(), "runs": st["runs"],
                                              "skipped_vendors": st["skipped_vendors"], "halted": st["halted"],
                                              "failures": st["failures"], "retries": st["retries"],
                                              "finished_earlier": st["finished_earlier"],
                                              "archived_leftovers": st["archived"]})
    return 0 if ok else 1


def launchcheck(timeout_s=900):
    """Launch check: before the real queue, start each arm through spawn_run (the queue's own launch path) in a
    scratch folder with the scratch seed, wait for its first completed attempt (a `rollout_ungraded` trace event),
    stop it, keep its ledger rows (stage "preflight") under OUT/preflight/, and delete the scratch output.
    Prints one JSON line; exit 0 only if every arm got there."""
    import shutil
    q = queue_cfg()
    scratch = WS / "runs" / "preflight_scratch"
    keep = OUT / "preflight"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    keep.mkdir(parents=True, exist_ok=True)
    results = {}
    for arm in q["arms"]:
        started = time.monotonic()
        proc = spawn_run(arm, PREFLIGHT_SEED, scratch, {"RLO_PREFLIGHT_ROOT": str(scratch)})
        run_dir = scratch / f"{arm}-s{PREFLIGHT_SEED}"
        reached = False
        while time.monotonic() - started < timeout_s:
            trace = run_dir / "trace.jsonl"
            if trace.exists() and '"rollout_ungraded"' in trace.read_text(errors="replace"):
                reached = True
                break
            if proc.poll() is not None:
                break
            time.sleep(5)
        code = proc.poll()
        stop_children({arm: proc}, lambda m: None, grace_s=60)
        ledger = run_dir / "ledger.jsonl"
        rows = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()] if ledger.exists() else []
        if ledger.exists():
            shutil.copy2(ledger, keep / f"{arm}.ledger.jsonl")
        tail = (run_dir / RUN_LOG).read_text(errors="replace").splitlines()[-15:] if (run_dir / RUN_LOG).exists() else []
        results[arm] = {"ok": reached, "seconds": round(time.monotonic() - started, 1),
                        "exited_before_first_attempt": None if reached else code,
                        "search_calls": sum(r.get("kind") == "search_call" for r in rows),
                        "search_failures": sum(r.get("kind") == "search_call" and not r.get("ok") for r in rows),
                        "judge_calls": sum(r.get("kind") == "judge_call" for r in rows),
                        "stages": sorted({r.get("stage") for r in rows}),
                        "log_tail": None if reached else tail}
        shutil.rmtree(run_dir, ignore_errors=True)
    shutil.rmtree(scratch, ignore_errors=True)
    verdict = {"all_ok": all(r["ok"] for r in results.values()), "utc": now(), "results": results}
    write_json(keep / "launchcheck.json", verdict)
    print(json.dumps(verdict))
    return 0 if verdict["all_ok"] else 1


def fitcheck_one(k, n, barrier, tokens=None):
    """One of n processes: load the policy with LoRA as in training, wait at a shared barrier, then one forward and
    backward pass with float32 cross-entropy over `tokens` tokens (default queue.fit_check.tokens). Exit 0 ok, 5 on
    CUDA out-of-memory."""
    import torch
    c = cfg()
    ctx = int(tokens or c["queue"]["fit_check"]["tokens"])   # gate 8,192 (training context stays 16,384)
    barrier = Path(barrier)
    try:
        m = model(c["pilot"]["seeds"][0])
        m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.model.train()
        torch.cuda.synchronize()
        free0, total = torch.cuda.mem_get_info()
        non_torch = (total - free0) - torch.cuda.memory_reserved()   # CUDA context etc. (only process on the GPU)
        (barrier / f"ready-{k}").write_text("1")
        end = time.time() + 600
        while len(list(barrier.glob("ready-*"))) < n:
            if time.time() > end:
                raise RuntimeError("barrier timeout")
            time.sleep(1)
        ids = torch.randint(0, 150000, (1, ctx), device="cuda:0")
        out = m.model(input_ids=ids, use_cache=False)
        loss = torch.nn.functional.cross_entropy(out.logits[0].float(), ids[0])
        loss.backward()
        torch.cuda.synchronize()
        gib = 2 ** 30
        peak_reserved = torch.cuda.max_memory_reserved()
        print(json.dumps({"k": k, "ok": True, "context": ctx,
                          "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                          "peak_reserved_gb": round(peak_reserved / 1e9, 2),
                          "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
                          "peak_reserved_gib": round(peak_reserved / gib, 2),
                          "non_torch_gib": round(non_torch / gib, 2),
                          "total_gib": round(total / gib, 2),
                          "spare_gib": round((total - peak_reserved - non_torch) / gib, 2)}))
        return EXIT_OK
    except torch.cuda.OutOfMemoryError as exc:
        print(json.dumps({"k": k, "ok": False, "error": f"OOM: {str(exc)[:300]}"}))
        return EXIT_OOM
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"k": k, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}))
        return EXIT_FAIL


def _fit_processes(root, n, tokens):
    import shutil
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    procs = [subprocess.Popen([sys.executable, str(CODE / "scripts" / "pod_pilot.py"), "fitcheck_one", str(k), str(n),
                               str(root), str(tokens)], cwd=str(CODE), stdout=subprocess.PIPE,
                              stderr=(root / f"stderr-{k}.log").open("w"), text=True,
                              env={**os.environ, "PYTHONPATH": str(CODE), "PYTHONDONTWRITEBYTECODE": "1"})
             for k in range(n)]
    results = []
    for p in procs:
        out, _ = p.communicate(timeout=1800)
        line = (out or "").strip().splitlines()[-1:] or ['{"ok": false, "error": "no output"}']
        try:
            results.append({**json.loads(line[0]), "exit": p.returncode})
        except ValueError:
            results.append({"ok": False, "error": line[0][:300], "exit": p.returncode})
    return results


def fitcheck():
    """The gate: pilot.concurrent_runs (one) fitcheck_one processes over queue.fit_check.tokens (8,192);
    fits only if every process finished and kept at least queue.fit_check.min_spare_gib spare. In the same step,
    for information only (user, 2026-11-24), one process at each of queue.fit_check.info_tokens (10,240, 12,288,
    14,336), each in a fresh process; the largest length that completed, and the largest with the minimum spare, are
    reported. The information lengths never change the verdict. Prints one JSON line."""
    fc = queue_cfg()["fit_check"]
    n = int(cfg()["pilot"]["concurrent_runs"])
    root = WS / "runs" / "pilot_fitcheck"
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    results = _fit_processes(root / "gate", n, int(fc["tokens"]))
    need = float(fc["min_spare_gib"])
    fits = fit_verdict(results, need)
    info = []
    if fits:
        for tokens in fc.get("info_tokens", []):
            r = _fit_processes(root / f"info-{tokens}", 1, int(tokens))[0]
            info.append({**r, "tokens": int(tokens)})
    verdict = {"gpu": smi, "processes": n, "fits": fits, "min_spare_gib": need, "concurrency": n if fits else 0,
               "tokens": int(fc["tokens"]), "results": results, "info": info, **largest_fitting(
                   int(fc["tokens"]), results, info, need), "utc": now()}
    write_json(root / "fitcheck.json", verdict)
    print(json.dumps(verdict))
    return 0


def largest_fitting(gate_tokens, gate_results, info, min_spare_gib):
    """Pure: the largest token count whose pass completed, and the largest that also kept min_spare_gib spare,
    over the gate and the information lengths (None if none)."""
    rows = [(gate_tokens, r) for r in gate_results] + [(r["tokens"], r) for r in info]
    done = [t for t, r in rows if r.get("ok")]
    spare = [t for t, r in rows if r.get("ok") and isinstance(r.get("spare_gib"), (int, float))
             and r["spare_gib"] >= min_spare_gib]
    return {"largest_completed_tokens": max(done) if done else None,
            "largest_with_min_spare_tokens": max(spare) if spare else None}


def fit_verdict(results, min_spare_gib):
    """Pure: every process finished its pass and kept at least min_spare_gib GiB of the GPU free."""
    return bool(results) and all(r.get("ok") and isinstance(r.get("spare_gib"), (int, float))
                                 and r["spare_gib"] >= min_spare_gib for r in results)


def dummy(seconds):
    """Two-minute stand-in for the supervisor, used to test the watchdog: same done-file contract, own folder
    (runs/pilot_watchdog_test)."""
    root = WS / "runs" / "pilot_watchdog_test"
    root.mkdir(parents=True, exist_ok=True)
    (root / "supervisor_done.json").unlink(missing_ok=True)
    write_json(root / "supervisor.pid.json", {"pid": os.getpid(), "started_utc": now(), "dummy": True})
    time.sleep(seconds)
    write_json(root / "supervisor_done.json", {"ok": True, "reason": f"dummy job slept {seconds} s",
                                              "ended_utc": now(), "ended_epoch": time.time(), "dummy": True})


def copy_set(root):
    """Files copied off: everything except checkpoint contents (only their small JSON state files)."""
    root = Path(root)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root)
        if rel.name == "MANIFEST.sha256.json" or rel.suffix == ".tmp":
            continue
        if any(part in COPY_SKIP_DIRS for part in rel.parts[:-1]) and rel.name not in COPY_KEEP_IN_CHECKPOINTS:
            continue
        yield rel


def manifest():
    files = {}
    for rel in copy_set(OUT):
        data = (OUT / rel).read_bytes()
        files[rel.as_posix()] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    write_json(OUT / "MANIFEST.sha256.json", {"files": files})
    print(len(files))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        sys.exit(train(sys.argv[2], int(sys.argv[3])))
    elif cmd == "supervise":
        sys.exit(supervise_safe(float(sys.argv[2])))
    elif cmd == "fitcheck_one":
        sys.exit(fitcheck_one(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4],
                              int(sys.argv[5]) if len(sys.argv) > 5 else None))
    elif cmd == "launchcheck":
        sys.exit(launchcheck())
    elif cmd == "fitcheck":
        sys.exit(fitcheck())
    elif cmd == "dummy":
        dummy(int(sys.argv[2]))
    elif cmd == "verify_train":
        verify_train()
    elif cmd == "manifest":
        manifest()
    else:
        raise SystemExit(f"unknown command {cmd}")
