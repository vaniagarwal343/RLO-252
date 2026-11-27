"""Laptop-side driver for the RLO-252 training queue (config "queue": three Keenable runs, then the other six arms
per seed, one run at a time; training only). Run under caffeinate:

    caffeinate -dims .venv/bin/python scripts/pilot.py night

Steps (settings in config/rlo.draft.json "pilot"):
  0. preflight: settings hash equals config/settings.sha256.json, git tree clean, A40 listed in CA-MTL-1, pod EXITED
  1. start the existing pod; first on the pod: mv /workspace/rlo-300 -> /workspace/rlo-252; push code and
     train.jsonl; check train.jsonl against the manifest; secrets to RAM; setup (venv, model hashes)
  2. watchdog test: a 120 s dummy job plus the watchdog with 60 s grace; the pod must stop itself (EXITED via the API)
  3. restart the pod; secrets; setup; check train.jsonl again; fit check (one process, queue.fit_check.tokens tokens, at least
     queue.fit_check.min_spare_gib GiB spare, else stop); launch check of all seven arms; start the queue
     supervisor and the watchdog
  4. poll every 5 min, copying each ended run (and each archived failed attempt) off and checking it against its own
     manifest; at the end (or on a halt or the cap): copy everything off, check the hashes, stop the pod, confirm
     EXITED
  5. write the operations report (scripts/pilot_report.py); reward numbers go to a sealed file, never printed
Whatever happens after the pod starts, the `finally` path stops the pod and confirms EXITED via the API.

The laptop may sleep (lid closed) while the queue runs: the supervisor and the watchdog on the pod need nothing from
it. If the pod stopped itself while the laptop slept, the driver, on waking, starts a copy-off session (same GPU
rules, no GPU work, its own pod watchdog) to copy everything off, then stops the pod and confirms EXITED.

Restart (config queue.failure_policy.restart): run `night` again under the same settings hash with the same
private/runpod/pilot_state.json. The driver does not move runs/pilot aside; it copies off and checks every ended run,
writes runs/pilot/queue_skip.json (runs finished cleanly and verified on the laptop), and the supervisor trains only
the others. The pod-hour cap continues from the hours already used.
Private state: private/runpod/pilot_state.json (pod id, times). Events: runs/pilot/laptop_events.log.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.dont_write_bytecode = True

import stage2_pod as S  # noqa: E402  (pod helpers: client, ssh, attach, push, secrets, setup)
from rlo.ledger import CostLedger  # noqa: E402
from settings_hash import settings_hash  # noqa: E402

REMOTE = S.REMOTE
PILOT_STATE = ROOT / "private" / "runpod" / "pilot_state.json"
LOCAL_OUT = ROOT / "runs" / "pilot"
EVENTS = LOCAL_OUT / "laptop_events.log"
# rsync filter for copy-off, applied by the pod's rsync (the sender). It keeps what the pod's manifest keeps
# (scripts/pod_pilot.py COPY_KEEP_IN_CHECKPOINTS): recovery_state.json and trainer_state.json at any depth under
# checkpoints/, including checkpoints/trainer_state.json itself; checkpoint tensors stay on the volume.
COPY_FILTER = ("-m", "--include=*/",
               "--include=checkpoints/recovery_state.json", "--include=checkpoints/trainer_state.json",
               "--include=checkpoints/**/recovery_state.json", "--include=checkpoints/**/trainer_state.json",
               "--exclude=checkpoints/**", "--exclude=*.tmp", "--include=*")
PY = f"cd {REMOTE}/code && PYTHONPATH={REMOTE}/code PYTHONDONTWRITEBYTECODE=1 /root/venv/bin/python"


def log(msg):
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    with EVENTS.open("a") as h:
        h.write(line + "\n")
    print(line, flush=True)


INVOCATION = {"restart": False, "cap_set": False}   # this driver process: a restart? cap computed yet?
# True while the laptop only watches a running queue: then nothing the laptop does (network loss, an error, a crash)
# halts the queue or stops the pod; the pod's supervisor and watchdog finish and stop it on their own
WATCHING = {"on": False}


def pod_hours_used(ps):
    """Pod seconds RUNNING to EXITED, summed over the sessions recorded so far."""
    return sum(sess["exited_confirmed_epoch"] - sess["running_epoch"] for sess in ps.get("sessions", [])
               if "exited_confirmed_epoch" in sess and "running_epoch" in sess)


def cap_epoch_for(ps, t, cap_hours, restart):
    """Pure: the cap for this driver process. Fresh: cap_hours from this first RUNNING. Restart: what is left of
    cap_hours (pod time used so far, summed over the sessions) from this first RUNNING. Otherwise unchanged."""
    if "cap_epoch" not in ps:
        return t + cap_hours * 3600
    if restart:
        return t + max(0.0, cap_hours * 3600 - pod_hours_used(ps))
    return ps["cap_epoch"]


def pstate():
    return json.loads(PILOT_STATE.read_text()) if PILOT_STATE.exists() else {}


def psave(s):
    PILOT_STATE.write_text(json.dumps(s, indent=1))
    PILOT_STATE.chmod(0o600)


def cfg():
    return json.loads((ROOT / "config" / "rlo.draft.json").read_text())


def pod_status():
    return (S.client().get_pod(S.state()["pod_id"]) or {}).get("status")


def preflight():
    committed = json.loads((ROOT / "config" / "settings.sha256.json").read_text())["sha256"]
    current = settings_hash(ROOT)["sha256"]
    if current != committed:
        raise SystemExit("settings hash differs from the committed one")
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = [l for l in dirty.splitlines() if not l[3:].startswith(("runs/", "private/", "ledger/"))]
    if dirty:
        raise SystemExit(f"git tree not clean: {dirty[:5]}")
    status = pod_status()
    if status != "EXITED":
        raise SystemExit(f"pod is {status}, expected EXITED")
    log(f"preflight ok: settings {current[:16]}..., pod EXITED, stock now: {stock()}")
    return current


CAPACITY_WORDS = ("not enough free gpus", "no longer any instances", "no instances", "not available",
                  "insufficient", "capacity")
def rate_ceiling():
    return float(cfg()["compute"]["gpu_rule"]["rate_ceiling_usd_per_hour"])


def stock():
    cm = cfg()["compute"]
    try:
        dc = next(d for d in S.client().datacenter_catalog()["dataCenters"] if d["id"] == cm["data_center"])
        return {g["id"]: g.get("availability") for g in dc.get("gpuAvailability", []) if g.get("id") in cm["gpu_types"]}
    except BaseException as exc:  # noqa: BLE001
        return f"unread ({exc!r})"


def is_capacity_error(exc):
    return any(w in str(getattr(exc, "detail", "") or "").lower() for w in CAPACITY_WORDS)


class RateTooHigh(SystemExit):
    pass


def _check_running_pod(pod, origin):
    """Spec and rate checks on a RUNNING pod; record the GPU type. Above the ceiling: stop the pod and raise."""
    cm = cfg()["compute"]
    gpu = (pod.get("gpu") or {}).get("id")
    cost = pod.get("cost")
    problems = []
    if gpu not in cm["gpu_types"]:
        problems.append(f"GPU {gpu} not allowed")
    if pod.get("dataCenterId") != cm["data_center"]:
        problems.append(f"data center {pod.get('dataCenterId')}")
    if not isinstance(cost, (int, float)) or cost > rate_ceiling():
        problems.append(f"rate {cost} above ${rate_ceiling():.2f}/h")
    if problems:
        log(f"pod check FAILED ({origin}): {problems}; stopping it")
        try:
            S.client().stop(pod["id"])
            S.client().wait_for(pod["id"], "EXITED", timeout_s=600, poll_s=10)
        except BaseException as exc:  # noqa: BLE001
            log(f"stop after failed check: {exc!r}")
        raise RateTooHigh("; ".join(problems))
    return gpu, cost


def _try_start_existing(c, s):
    try:
        c.action(s["pod_id"], "start")
    except BaseException as exc:  # noqa: BLE001
        log(f"start of the existing pod failed: {exc!r} {str(getattr(exc, 'detail', ''))[:200]}")
        return None
    try:
        return c.wait_for(s["pod_id"], "RUNNING", timeout_s=900, poll_s=10)
    except BaseException as exc:  # noqa: BLE001
        log(f"existing pod did not reach RUNNING: {exc!r}; stopping it")
        try:
            c.stop(s["pod_id"])
            c.wait_for(s["pod_id"], "EXITED", timeout_s=600, poll_s=10)
        except BaseException as exc2:  # noqa: BLE001
            log(f"stop failed: {exc2!r}")
        return None


def _spec(gpu):
    cm = cfg()["compute"]
    return {"cloud": "SECURE", "image_repo": cm["image"].split(":")[0], "image_digest": cm["image_digest"],
            "data_center": cm["data_center"], "gpu_type_id": gpu, "container_disk_gb": cm["container_disk_gb"],
            "env": {"PUBLIC_KEY": Path(S.os.path.expanduser("~/.ssh/id_ed25519.pub")).read_text().strip()}}


def _try_create(c, s, gpu):
    """Create a new pod of `gpu` on the same volume. Only called while the current pod is EXITED (one pod running
    at a time). If the volume will not attach while the old pod exists, terminate the old (original) pod once,
    which has only a container disk (nothing needed), and retry."""
    ps = pstate()
    n = len(ps.get("created_pods", [])) + 1
    for attempt in (1, 2):
        try:
            pod = c.create_pod(_spec(gpu), name=f"rlo-252-pilot-{n}", volume_id=s["volume_id"])
        except BaseException as exc:  # noqa: BLE001
            detail = str(getattr(exc, "detail", "") or "")
            log(f"create {gpu}: {exc!r} {detail[:200]}")
            if attempt == 1 and "volume" in detail.lower() and not is_capacity_error(exc) \
                    and not ps.get("original_pod_terminated"):
                old = s.get("original_pod_id", s["pod_id"])
                if (c.get_pod(old) or {}).get("status") == "EXITED":
                    log("volume will not attach while the old pod exists: terminating the old pod "
                        "(container disk only, nothing needed on it)")
                    c.action(old, "terminate")
                    ps = pstate()
                    ps["original_pod_terminated"] = {"pod_id": old, "epoch": time.time(), "reason": detail[:300]}
                    psave(ps)
                    continue
            return None
        ps = pstate()
        ps.setdefault("created_pods", []).append({"pod_id": pod["id"], "gpu": gpu, "cost_field": pod.get("cost"),
                                                  "created_epoch": time.time(), "previous_pod_id": s["pod_id"]})
        psave(ps)
        s.setdefault("original_pod_id", s["pod_id"])
        s["pod_id"] = pod["id"]
        S.save(s)
        log(f"NEW POD created: {gpu}, same image digest and volume; cost field {pod.get('cost')} (recorded)")
        if isinstance(pod.get("cost"), (int, float)) and pod["cost"] > rate_ceiling():
            _check_running_pod({**pod, "id": pod["id"]}, "create")
        try:
            return c.wait_for(pod["id"], "RUNNING", timeout_s=1200, poll_s=10)
        except BaseException as exc:  # noqa: BLE001
            log(f"new pod did not reach RUNNING: {exc!r}; stopping it")
            try:
                c.stop(pod["id"])
                c.wait_for(pod["id"], "EXITED", timeout_s=600, poll_s=10)
            except BaseException as exc2:  # noqa: BLE001
                log(f"stop failed: {exc2!r}")
            return None
    return None


def acquire_once():
    """Existing pod first (if it is an allowed GPU type), then a new A40, then a new RTX A6000."""
    c, s = S.client(), S.state()
    cm = cfg()["compute"]
    current = c.get_pod(s["pod_id"]) or {}
    if current.get("status") != "EXITED":
        raise SystemExit(f"current pod is {current.get('status')}; refusing to start another")
    order = cm["gpu_types"]
    cur_gpu = (current.get("gpu") or {}).get("id")
    for gpu in order:
        if cur_gpu == gpu:
            pod = _try_start_existing(c, s)
            if pod:
                return pod
        pod = _try_create(c, S.state(), gpu)
        if pod:
            return pod
    return None


def start_pod(session):
    ps = pstate()
    wait = cfg()["pilot"]["gpu_wait"]
    ps["wait_started_epoch"] = None   # each pod start gets its own wait window (a stale one ended a restart, 2026-11-26)
    ps.setdefault("sessions", []).append({"name": session, "start_request_epoch": time.time()})
    psave(ps)
    while True:
        pod = acquire_once()
        if pod:
            break
        ps = pstate()
        if ps["wait_started_epoch"] is None:
            ps["wait_started_epoch"] = time.time()
            psave(ps)
            log(f"no A40 or RTX A6000 would start; checking every {wait['interval_minutes']} min "
                f"for up to {wait['max_hours']} h")
        if time.time() - ps["wait_started_epoch"] >= wait["max_hours"] * 3600:
            raise SystemExit(f"no A40 or RTX A6000 started within {wait['max_hours']} hours")
        time.sleep(wait["interval_minutes"] * 60)
        log(f"retrying; stock now: {stock()}")
    gpu, cost = _check_running_pod(pod, session)
    ps = pstate()
    t = time.time()
    if not INVOCATION["cap_set"]:
        if "cap_epoch" not in ps:
            ps["first_running_epoch"] = t
        elif INVOCATION["restart"]:
            ps.setdefault("restarts", []).append({"running_epoch": t, "pod_seconds_used_before": pod_hours_used(ps)})
        ps["cap_epoch"] = cap_epoch_for(ps, t, cfg()["pilot"]["caps"]["pod_hours"], INVOCATION["restart"])
        INVOCATION["cap_set"] = True
    sess = ps["sessions"][-1]
    sess.update({"running_epoch": t, "gpu": gpu, "cost_usd_per_hour": cost, "pod_id": pod["id"]})
    psave(ps)
    log(f"pod RUNNING ({session}): {gpu} at ${cost}/h; cap {cfg()['pilot']['caps']['pod_hours']} pod-h, "
        f"cap time {datetime.fromtimestamp(ps['cap_epoch'], timezone.utc):%Y-%m-%d %H:%M}Z")
    attach_robust()
    return gpu


def attach_robust(timeout_s=1200):
    """Right after a restart the API can still report the previous SSH port (seen 2026-11-22: the old port kept
    for 10 min while the pod listened on a new one). Re-read the address from the API until a login works, then
    attach."""
    c = S.client()
    end = time.time() + timeout_s
    last = None
    while time.time() < end:
        s = S.state()
        direct = ((c.get_pod(s["pod_id"]) or {}).get("ssh") or {}).get("direct") or {}
        if direct.get("host") and direct.get("port"):
            addr = (direct["host"], int(direct["port"]))
            if addr != last:
                log(f"SSH address from the API: port {addr[1]}")
                last = addr
            s.update({"ssh_host": addr[0], "ssh_port": addr[1]})
            S.save(s)
            scan = subprocess.run(["ssh-keyscan", "-T", "10", "-t", "ed25519", "-p", str(addr[1]), addr[0]],
                                  capture_output=True, text=True)
            if scan.stdout.strip():
                S.KNOWN_HOSTS.write_text(scan.stdout)
                if S.ssh("true", check=False, timeout=60).returncode == 0:
                    S.attach()
                    return
        time.sleep(15)
    raise SystemExit(f"no SSH login within {timeout_s} s (last address from the API: port {last and last[1]})")


def record_stop(session_name, reason):
    ps = pstate()
    for sess in ps.get("sessions", []):
        if sess["name"] == session_name and "exited_confirmed_epoch" not in sess:
            sess["exited_confirmed_epoch"] = time.time()
            sess["stop_reason"] = reason
    psave(ps)


def stop_pod_confirmed(session_name, reason):
    try:
        S.ssh("shred -u /dev/shm/rlo-env 2>/dev/null || rm -f /dev/shm/rlo-env", check=False, timeout=60)
    except BaseException:  # noqa: BLE001 - stopping matters more than this cleanup
        pass
    c = S.client()
    pod_id = S.state()["pod_id"]
    for attempt in range(5):
        try:
            if pod_status() == "EXITED":
                break
            c.stop(pod_id)
            c.wait_for(pod_id, "EXITED", timeout_s=600, poll_s=10)
            break
        except BaseException as exc:  # noqa: BLE001
            log(f"stop attempt {attempt + 1} failed: {exc!r}")
            time.sleep(30)
    status = pod_status()
    log(f"pod status via API: {status} ({reason})")
    if status == "EXITED":
        record_stop(session_name, reason)
    return status


def archive_previous_pilot():
    """Move any earlier pilot output on the volume aside (never deleted), so tonight's runs start from update 0
    with an empty run root and seed registry. The pod-side trainer also refuses a non-empty run directory."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = S.ssh(f"cd {REMOTE}/runs && if [ -e pilot ]; then mv pilot pilot_before_{stamp} && echo moved-to-pilot_before_{stamp}; "
                f"else echo nothing-to-move; fi; ls {REMOTE}/runs", timeout=300).stdout
    log(f"earlier pilot output on the volume: {' '.join(out.split())}")


def first_on_pod():
    out = S.ssh("set -e; if [ -d /workspace/rlo-300 ] && [ ! -e /workspace/rlo-252 ]; then "
                "mv /workspace/rlo-300 /workspace/rlo-252 && echo moved; "
                "elif [ -d /workspace/rlo-252 ] && [ ! -e /workspace/rlo-300 ]; then echo already-moved; "
                "else echo UNEXPECTED; fi; ls /workspace", timeout=600).stdout
    log(f"rename: {' '.join(out.split())}")
    if "UNEXPECTED" in out:
        raise SystemExit("/workspace holds neither or both of rlo-300 and rlo-252")


# Every program the driver (over SSH) and the pod scripts call on the pod, with its Ubuntu package.
# tmux, git and uv are not used (the driver detaches with nohup). runpodctl is optional: the watchdog falls back
# to the REST API with the pod's own key; its presence is logged. nvidia-smi comes from the host driver.
POD_TOOLS = {"bash": "bash", "sh": "dash", "nohup": "coreutils", "cat": "coreutils", "mkdir": "coreutils",
             "rm": "coreutils", "mv": "coreutils", "cp": "coreutils", "ls": "coreutils", "head": "coreutils",
             "tail": "coreutils", "touch": "coreutils", "chmod": "coreutils", "df": "coreutils",
             "shred": "coreutils", "test": "coreutils", "grep": "grep", "ps": "procps", "rsync": "rsync",
             "curl": "curl", "python3": "python3", "python3.11": "python3.11", "nvidia-smi": None}
TOOLS_SCRIPT = r"""
set -u
missing=""; pkgs=""
for spec in __SPECS__; do t=${spec%%:*}; p=${spec#*:}
  command -v "$t" >/dev/null 2>&1 || { missing="$missing $t"; [ "$p" != "-" ] && pkgs="$pkgs $p"; }
done
python3.11 -c "import venv, ensurepip" 2>/dev/null || { missing="$missing python3.11-venv"; pkgs="$pkgs python3.11-venv"; }
echo "MISSING:${missing:- none}"
if [ -n "$pkgs" ]; then export DEBIAN_FRONTEND=noninteractive; apt-get update -qq >/dev/null && apt-get install -y -qq $pkgs >/dev/null 2>&1; echo "APT_EXIT:$?"; fi
still=""
for spec in __SPECS__; do t=${spec%%:*}; command -v "$t" >/dev/null 2>&1 || still="$still $t"; done
python3.11 -c "import venv, ensurepip" 2>/dev/null || still="$still python3.11-venv"
echo "STILL_MISSING:${still:- none}"
echo "V bash: $(bash --version | head -1)"; echo "V coreutils: $(cat --version | head -1)"
echo "V grep: $(grep --version | head -1)"; echo "V ps: $(ps --version 2>&1 | head -1)"
echo "V rsync: $(rsync --version 2>/dev/null | head -1)"; echo "V curl: $(curl --version 2>/dev/null | head -1)"
echo "V python3: $(python3 --version 2>&1)"; echo "V python3.11: $(python3.11 --version 2>&1)"
echo "V nvidia-smi: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -1)"
echo "V runpodctl: $(command -v runpodctl >/dev/null && runpodctl version 2>&1 | head -1 || echo absent: watchdog uses REST)"
tr '\0' '\n' < /proc/1/environ | grep -q '^RUNPOD_POD_ID=' && echo "ENV RUNPOD_POD_ID: present" || echo "ENV RUNPOD_POD_ID: ABSENT"
tr '\0' '\n' < /proc/1/environ | grep -q '^RUNPOD_API_KEY=' && echo "ENV RUNPOD_API_KEY: present" || echo "ENV RUNPOD_API_KEY: ABSENT"
"""


def prepare_container():
    """One step right after each pod start: check every pod-side program, install what is missing, log versions."""
    specs = " ".join(f"{t}:{p or '-'}" for t, p in POD_TOOLS.items())
    out = S.ssh(f"bash -c {shlex.quote(TOOLS_SCRIPT.replace('__SPECS__', specs))}", timeout=1200).stdout
    for line in out.strip().splitlines():
        log(f"tools: {line}")
    still = next((l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("STILL_MISSING:")), "?")
    if still != "none":
        raise SystemExit(f"pod programs still missing after install: {still}")
    if "RUNPOD_POD_ID: ABSENT" in out:
        raise SystemExit("RUNPOD_POD_ID absent: the watchdog could not stop the pod")


def fresh_env(label):
    """Build the venv from the lock on this container from scratch (never reuse one left on a disk), then check
    the installed set equals the lock exactly and log a SHA-256 of the sorted `pip freeze --all`."""
    S.ssh("rm -rf /root/venv", timeout=300)
    S.setup()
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
    digest = __import__("hashlib").sha256(freeze.encode()).hexdigest()
    env_dir = LOCAL_OUT / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    pod_id = S.state()["pod_id"]
    (env_dir / f"{label}.freeze.txt").write_text(freeze)
    ps = pstate()
    ps.setdefault("env_hashes", []).append({"label": label, "pod_id": pod_id, "freeze_sha256": digest,
                                            "packages": len(got), "lock_packages": len(want),
                                            "mismatched": wrong, "extra": extra, "epoch": time.time()})
    psave(ps)
    log(f"python env ({label}): built fresh from the lock; {len(got)} installed, lock {len(want)}; "
        f"mismatched {len(wrong)}, extra {sorted(extra)}; pip freeze sha256 {digest}")
    if wrong or extra:
        raise SystemExit(f"installed packages differ from the lock: mismatched {wrong}, extra {extra}")


def verify_train():
    out = S.ssh(f"{PY} scripts/pod_pilot.py verify_train", timeout=300).stdout.strip().splitlines()[-1]
    got = json.loads(out)
    local = __import__("hashlib").sha256((ROOT / "private/data/questions/train.jsonl").read_bytes()).hexdigest()
    ok = (got["ids_in_manifest_order"] and got["question_sha256_match"] == 240 and got["file_sha256"] == local)
    log(f"train.jsonl on pod: sha256 {got['file_sha256'][:16]}... (laptop {local[:16]}...), "
        f"ids in manifest order {got['ids_in_manifest_order']}, question hashes {got['question_sha256_match']}/240")
    if not ok:
        raise SystemExit("train.jsonl check failed")
    return got


def launch(cmd_inner, logfile):
    S.ssh(f"mkdir -p {REMOTE}/runs/pilot {REMOTE}/runs/pilot_watchdog_test; "
          f"(nohup sh -c {shlex.quote(cmd_inner)} > {logfile} 2>&1 < /dev/null &)", timeout=60)


SETUP_ROOT = f"{REMOTE}/runs/pilot_setup_watchdog"


def setup_watchdog():
    """A pod watchdog for the setup steps of a session (no supervisor yet): it stops the pod at
    queue.setup_watchdog_hours from now even if the laptop sleeps or dies; released just before the next watchdog."""
    hours = cfg()["queue"]["setup_watchdog_hours"]
    S.ssh(f"mkdir -p {SETUP_ROOT} && rm -f {SETUP_ROOT}/release {SETUP_ROOT}/supervisor.pid.json", timeout=60)
    launch(f"python3 {REMOTE}/code/scripts/pod_watchdog.py {SETUP_ROOT} {time.time() + hours * 3600:.0f} "
           f"{hours * 3600:.0f}", f"{SETUP_ROOT}/watchdog.out")
    log(f"setup watchdog started on the pod (stops the pod {hours} h from now unless released)")


def release_setup_watchdog():
    S.ssh(f"touch {SETUP_ROOT}/release", timeout=60)
    for _ in range(12):
        time.sleep(10)
        if "released" in S.ssh(f"tail -n 1 {SETUP_ROOT}/watchdog.log", check=False, timeout=60).stdout:
            log("setup watchdog released")
            return
    raise SystemExit("setup watchdog did not confirm its release")


def watchdog_test():
    ps = pstate()
    root = f"{REMOTE}/runs/pilot_watchdog_test"
    S.ssh(f"rm -f {root}/supervisor_done.json {root}/supervisor.pid.json", timeout=60)
    launch(f"{PY} scripts/pod_pilot.py dummy 120", f"{root}/dummy.out")
    time.sleep(5)
    hard = ps["cap_epoch"] - cfg()["pilot"]["watchdog"]["hard_stop_before_cap_minutes"] * 60
    launch(f"python3 {REMOTE}/code/scripts/pod_watchdog.py {root} {hard:.0f} 60", f"{root}/watchdog.out")
    t0 = time.time()
    log("watchdog test: dummy job (120 s) and watchdog (grace 60 s) started; waiting for the pod to stop itself")
    while time.time() - t0 < 900:
        time.sleep(20)
        status = pod_status()
        if status == "EXITED":
            log(f"watchdog test PASSED: pod EXITED via the API {time.time() - t0:.0f} s after launch "
                "(no stop call from the laptop)")
            record_stop("setup_and_watchdog_test", "watchdog test (pod stopped itself)")
            return True
    log("watchdog test FAILED: pod still running after 900 s")
    return False


def pull():
    # the manifest step needs only the standard library: a copy-off session has no venv
    S.ssh(f"cd {REMOTE}/code && if [ -x /root/venv/bin/python ]; then PYB=/root/venv/bin/python; else PYB=python3; fi; "
          f"PYTHONPATH={REMOTE}/code PYTHONDONTWRITEBYTECODE=1 $PYB scripts/pod_pilot.py manifest", timeout=1800)
    s = S.state()
    argv, target = S.ssh_base(s["ssh_host"], s["ssh_port"], S.KNOWN_HOSTS)
    shell = " ".join(f"'{a}'" if " " in a else a for a in argv)
    LOCAL_OUT.joinpath("pod").mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["rsync", "-rlt", "--partial", "--checksum", "--timeout=300", *COPY_FILTER, "-e", shell,
                        f"{target}:{REMOTE}/runs/pilot/", str(LOCAL_OUT / "pod") + "/"],
                       capture_output=True, text=True, timeout=7200)
    if p.returncode != 0:
        raise SystemExit(f"rsync failed: {p.stderr[-800:]}")
    res = S.verify_manifest(LOCAL_OUT / "pod")
    log(f"copied off and checked against the pod's SHA-256 manifest: {res['files']} files, {res['bytes']} bytes")
    return res


def pull_run(name):
    """Copy one ended run off (its folder, checkpoint tensors excluded) and check it against the run's own
    manifest, written by the pod supervisor when the run ended."""
    s = S.state()
    argv, target = S.ssh_base(s["ssh_host"], s["ssh_port"], S.KNOWN_HOSTS)
    shell = " ".join(f"'{a}'" if " " in a else a for a in argv)
    dst = LOCAL_OUT / "pod" / name
    dst.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["rsync", "-rlt", "--partial", "--checksum", "--timeout=300", *COPY_FILTER, "-e", shell,
                        f"{target}:{REMOTE}/runs/pilot/{name}/", str(dst) + "/"],
                       capture_output=True, text=True, timeout=3600)
    if p.returncode != 0:
        raise RuntimeError(f"rsync of {name} failed: {p.stderr[-500:]}")
    res = S.verify_manifest(dst)
    ps = pstate()
    ps.setdefault("pulled_runs", {})[name] = {"files": res["files"], "bytes": res["bytes"], "epoch": time.time()}
    psave(ps)
    log(f"copied off {name}; checked against its SHA-256 manifest: {res['files']} files, {res['bytes']} bytes")


def pull_completed():
    p = S.ssh(f"cat {REMOTE}/runs/pilot/completed_runs.json 2>/dev/null || echo []", check=False, timeout=120)
    try:
        names = json.loads(p.stdout.strip() or "[]")
    except ValueError:
        return
    done = set(pstate().get("pulled_runs", {}))
    for name in names:
        if name not in done:
            try:
                pull_run(name)
            except BaseException as exc:  # noqa: BLE001 - retried at the next poll and in the final copy-off
                log(f"copy-off of {name} failed (will retry): {exc!r}")


def pull_watchdog_test():
    s = S.state()
    argv, target = S.ssh_base(s["ssh_host"], s["ssh_port"], S.KNOWN_HOSTS)
    shell = " ".join(f"'{a}'" if " " in a else a for a in argv)
    dst = LOCAL_OUT / "watchdog_test"
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-rlt", "-e", shell, f"{target}:{REMOTE}/runs/pilot_watchdog_test/", str(dst) + "/"],
                   capture_output=True, text=True, timeout=600)
    wl = (dst / "watchdog.log")
    log("watchdog test log: " + (" | ".join(wl.read_text().splitlines()[-6:]) if wl.exists() else "missing"))


def verified_clean_runs():
    """Runs copied off whose local folder matches its own SHA-256 manifest and whose status is finished."""
    ok = []
    for name in pstate().get("pulled_runs", {}):
        d = LOCAL_OUT / "pod" / name
        if "/" in name or not (d / "status.json").exists():
            continue
        try:
            S.verify_manifest(d)
        except BaseException:  # noqa: BLE001 - not verified: trained again
            continue
        if json.loads((d / "status.json").read_text()).get("state") == "finished":
            ok.append(name)
    return sorted(ok)


def write_queue_skip(settings_sha256):
    """Restart: copy off every ended run first, then tell the supervisor which runs it must not train again."""
    pull_completed()
    names = verified_clean_runs()
    payload = json.dumps({"settings_sha256": settings_sha256, "runs": names, "written_utc":
                          datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    S.ssh(f"cat > {REMOTE}/runs/pilot/queue_skip.json", input_text=payload, timeout=120)
    ps = pstate()
    ps.setdefault("restart_skips", []).append({"epoch": time.time(), "runs": names})
    psave(ps)
    log(f"restart: {len(names)} runs finished cleanly and verified on the laptop, not trained again: {names}")


def copy_off_session():
    """The pod stopped itself (queue end, cap, or two failures) while the laptop was asleep: start it again for a
    copy-off only (same GPU rules; no GPU work). A pod watchdog with no supervisor stops it after
    queue.failure_policy.copy_off_session_watchdog_seconds even if the laptop sleeps again."""
    session = "copy_off"
    start_pod(session)
    prepare_container()
    root = f"{REMOTE}/runs/pilot_copyoff"
    grace = cfg()["queue"]["failure_policy"]["copy_off_session_watchdog_seconds"]
    S.ssh(f"mkdir -p {root} && rm -f {root}/supervisor.pid.json {root}/supervisor_done.json", timeout=60)
    launch(f"python3 {REMOTE}/code/scripts/pod_watchdog.py {root} {time.time() + grace + 600:.0f} {grace}",
           f"{root}/watchdog.out")
    log(f"copy-off session: pod watchdog started (stops the pod after {grace} s)")
    return session


def watchdog_stop_epoch(log_path):
    """Pure-ish: epoch of the last 'STOPPING POD' line in a copied-off watchdog.log, or None."""
    p = Path(log_path)
    if not p.exists():
        return None
    stamps = [l.split(" ", 1)[0] for l in p.read_text(errors="replace").splitlines() if "STOPPING POD" in l]
    if not stamps:
        return None
    return datetime.strptime(stamps[-1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def correct_self_stop(session_name):
    """The pod stopped itself while the laptop slept: use the watchdog's own stop time (plus 60 s for the stop to
    land) instead of the time the laptop noticed, when it is earlier."""
    t = watchdog_stop_epoch(LOCAL_OUT / "pod" / "watchdog.log")
    if t is None:
        return
    ps = pstate()
    for sess in ps.get("sessions", []):
        if sess["name"] == session_name and sess.get("exited_confirmed_epoch", 0) > t + 60 >= sess.get("running_epoch", 0):
            sess["exited_noticed_epoch"] = sess["exited_confirmed_epoch"]
            sess["exited_confirmed_epoch"] = t + 60
            sess["exited_from"] = "pod watchdog log (laptop asleep)"
    psave(ps)


def local_done():
    f = LOCAL_OUT / "pod" / "supervisor_done.json"
    return json.loads(f.read_text()) if f.exists() else None


def poll_runs():
    ps = pstate()
    sup_deadline = ps["cap_epoch"] - cfg()["pilot"]["supervisor_stop_before_cap_minutes"] * 60
    laptop_deadline = ps["cap_epoch"] - cfg()["pilot"]["watchdog"]["hard_stop_before_cap_minutes"] * 60 - 300
    last = ""
    ssh_failures = 0
    api_failures = 0
    while True:
        time.sleep(300)
        try:
            status = pod_status()
        except Exception as exc:  # noqa: BLE001 - a network blip (seen 2026-11-25 after a laptop wake) is not a stop
            api_failures += 1
            log(f"pod status check failed ({api_failures}): {exc!r}")
            if api_failures % 6 == 0:
                log("RunPod API unreachable for 30 min; still waiting (the pod's watchdog stops the pod on its own)")
            continue
        api_failures = 0
        if status != "RUNNING":
            log(f"pod is {status} while runs were in progress (watchdog or external stop)")
            return {"ok": False, "reason": f"pod {status} during runs", "pod_already_stopped": True}
        if time.time() >= laptop_deadline:
            log("laptop deadline before the pod-time cap reached")
            return {"ok": False, "reason": "pod-time cap (laptop deadline)"}
        try:
            p = S.ssh(f"cat {REMOTE}/runs/pilot/supervisor_done.json 2>/dev/null; echo ===; "
                      f"tail -n 3 {REMOTE}/runs/pilot/supervisor_events.log; "
                      f"for d in {REMOTE}/runs/pilot/*-s2*; do echo $d $(grep -c update_completed $d/trace.jsonl 2>/dev/null); done",
                      check=False, timeout=120)
        except subprocess.TimeoutExpired:  # a hung ssh (seen 2026-11-26) counts as a failed poll, not a driver error
            p = None
        if p is None or p.returncode != 0:
            ssh_failures += 1
            log(f"ssh poll failed ({ssh_failures})")
            if ssh_failures % 6 == 0:
                log("pod unreachable over SSH for 30 min; still waiting (the pod's watchdog stops the pod on its own)")
            continue
        ssh_failures = 0
        done_txt, _, rest = p.stdout.partition("===")
        progress = " ".join(rest.split())
        if progress != last:
            log("progress: " + progress.replace(f"{REMOTE}/runs/pilot/", ""))
            last = progress
        pull_completed()
        if done_txt.strip():
            done = json.loads(done_txt)
            log(f"supervisor done: ok={done['ok']} reason={done['reason']}")
            return done
        _ = sup_deadline  # the supervisor enforces its own deadline on the pod


def finish_queue(session, root, outcome=None):
    """Poll the running queue to its end, then copy everything off. Returns (outcome, session). With `outcome` given
    (attach found the pod already stopped), polling is skipped."""
    if outcome is None:
        WATCHING["on"] = True
        outcome = poll_runs()
        WATCHING["on"] = False
    if outcome.get("pod_already_stopped"):
        # the pod stopped itself (watchdog) while the laptop slept or was away: copy-off session
        record_stop(session, outcome.get("reason", ""))
        session = copy_off_session()
        try:
            pull()
            outcome["copied_off"] = True
        except BaseException as exc:  # noqa: BLE001
            log(f"copy-off FAILED: {exc!r}")
            outcome["copied_off"] = False
        correct_self_stop("runs")
        done = local_done()
        if done:
            outcome = {**outcome, "ok": done.get("ok"), "reason": done.get("reason"), "runs": done.get("runs")}
    else:
        if not outcome.get("runs"):
            S.ssh(f"touch {root}/halt_request", check=False, timeout=60)
            for _ in range(20):
                time.sleep(15)
                if S.ssh(f"test -f {root}/supervisor_done.json", check=False, timeout=60).returncode == 0:
                    break
        try:
            pull()
            outcome["copied_off"] = True
        except BaseException as exc:  # noqa: BLE001
            log(f"copy-off FAILED: {exc!r}")
            outcome["copied_off"] = False
    return outcome, session


def driver_error(exc, session, outcome):
    log(f"ERROR: {exc!r}\n{traceback.format_exc()[-3000:]}")
    outcome = {**outcome, "ok": False, "reason": f"laptop driver error: {exc!r}"}
    if WATCHING["on"]:
        # the queue runs on the pod without the laptop: leave it; the pod's watchdog stops the pod at the end
        log("laptop driver error while watching the queue: the pod keeps training and stops itself at the end; "
            "run `scripts/pilot.py attach` to resume watching and copy off")
        return {**outcome, "left_running": True}
    if session == "runs":
        try:
            S.ssh(f"touch {REMOTE}/runs/pilot/halt_request", check=False, timeout=60)
            time.sleep(120)
            pull()
            outcome["copied_off"] = True
        except BaseException as exc2:  # noqa: BLE001
            log(f"copy-off after error FAILED: {exc2!r}")
    return outcome


def driver_end(session, outcome):
    if outcome.get("left_running"):
        (LOCAL_OUT / "outcome.json").write_text(json.dumps(outcome, indent=1, default=str))
        log("laptop driver exits; the pod was left training under its own supervisor and watchdog")
        return
    if session is not None:
        try:
            final = stop_pod_confirmed(session, outcome.get("reason", ""))
        except BaseException as exc:  # noqa: BLE001
            final = f"unknown ({exc!r})"
        outcome["pod_final_status"] = final
    record_pod_seconds()
    (LOCAL_OUT / "outcome.json").write_text(json.dumps(outcome, indent=1, default=str))
    log(f"outcome: ok={outcome.get('ok')} reason={outcome.get('reason')} pod={outcome.get('pod_final_status')}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "pilot_report.py")], cwd=ROOT)


def night():
    session = None
    outcome = {"ok": False, "reason": "not started"}
    try:
        h = preflight()
        pilot = cfg()["pilot"]
        ps = pstate()
        if ps.get("settings_sha256") not in (None, h):
            raise SystemExit("private/runpod/pilot_state.json belongs to another settings hash; archive it first")
        INVOCATION["restart"] = bool(ps.get("queue_started_epoch"))
        ps["settings_sha256"] = h
        psave(ps)
        log("RESTART of the queue under the same settings hash" if INVOCATION["restart"] else "fresh queue start")
        session = "setup_and_watchdog_test"
        start_pod(session)
        prepare_container()
        first_on_pod()
        if not INVOCATION["restart"]:
            archive_previous_pilot()
        S.push()
        setup_watchdog()
        S.secrets()
        fresh_env("watchdog_test_session")
        verify_train()
        release_setup_watchdog()
        if not watchdog_test():
            outcome = {"ok": False, "reason": "watchdog test failed; real runs not started"}
            return
        session = "runs"
        gpu = start_pod(session)
        prepare_container()
        setup_watchdog()
        pull_watchdog_test()
        S.secrets()
        fresh_env("runs_session")
        verify_train()
        ps = pstate()
        sup_deadline = ps["cap_epoch"] - pilot["supervisor_stop_before_cap_minutes"] * 60
        hard = ps["cap_epoch"] - pilot["watchdog"]["hard_stop_before_cap_minutes"] * 60
        root = f"{REMOTE}/runs/pilot"
        S.ssh(f"mkdir -p {root} && rm -f {root}/supervisor_done.json {root}/halt_request", timeout=60)
        # fit check: one process, a forward and backward pass over queue.fit_check.tokens (8,192); at least
        # queue.fit_check.min_spare_gib GiB must stay free, otherwise no real run starts
        need = cfg()["queue"]["fit_check"]["min_spare_gib"]
        p = S.ssh(f"{PY} scripts/pod_pilot.py fitcheck", check=False, timeout=7200)
        try:
            fit = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            fit = {"fits": False, "results": [], "error": (p.stderr or "")[-500:]}
        ps = pstate()
        ps["fitcheck"] = fit
        psave(ps)
        log(f"fit check on {gpu} (one process, {cfg()['queue']['fit_check']['tokens']} tokens): "
            f"fits={fit.get('fits')} (need >= {need} GiB spare); "
            + "; ".join(f"peak reserved {r.get('peak_reserved_gib')} GiB, peak allocated {r.get('peak_allocated_gib')} "
                        f"GiB, non-PyTorch {r.get('non_torch_gib')} GiB, total {r.get('total_gib')} GiB, spare "
                        f"{r.get('spare_gib')} GiB{', error ' + str(r.get('error')) if r.get('error') else ''}"
                        for r in fit.get("results", [])) + (f" {fit.get('error')}" if fit.get("error") else ""))
        log("fit check, information only (one fresh process per length): "
            + ("; ".join(f"{r.get('tokens')} tokens: " + (f"completed, peak reserved {r.get('peak_reserved_gib')} GiB, "
                                                         f"spare {r.get('spare_gib')} GiB" if r.get("ok")
                                                         else f"did not complete ({str(r.get('error'))[:120]})")
                         for r in fit.get("info", [])) or "not run")
            + f"; largest that completed: {fit.get('largest_completed_tokens')} tokens; largest with >= {need} GiB "
              f"spare: {fit.get('largest_with_min_spare_tokens')} tokens")
        if not fit.get("fits"):
            outcome = {"ok": False, "reason": f"fit check failed (less than {need} GiB spare or no result); "
                                              "no real run started", "fitcheck": fit}
            log(outcome["reason"])
            return
        # launch check: every arm must launch through the real path and complete one attempt (scratch folder,
        # scratch seed, output discarded) before any real run starts
        p = S.ssh(f"{PY} scripts/pod_pilot.py launchcheck", check=False, timeout=7200)
        try:
            lc = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            lc = {"all_ok": False, "results": {}, "error": (p.stderr or "")[-500:]}
        ps = pstate()
        ps["launchcheck"] = lc
        psave(ps)
        for arm, r in lc.get("results", {}).items():
            log(f"launch check {arm}: {'OK' if r['ok'] else 'FAILED'} in {r['seconds']} s; preflight search calls "
                f"{r['search_calls']} (failed {r['search_failures']}), judge calls {r['judge_calls']}"
                + ("" if r["ok"] else f"; exit {r['exited_before_first_attempt']}; log tail: "
                   + " | ".join((r.get("log_tail") or [])[-4:])[:600]))
        if not lc.get("all_ok"):
            failed = [a for a, r in lc.get("results", {}).items() if not r["ok"]] or [lc.get("error", "no result")]
            outcome = {"ok": False, "reason": f"launch check failed for {failed}; no real run started"}
            log(outcome["reason"])
            try:
                pull()
                outcome["copied_off"] = True
            except BaseException as exc:  # noqa: BLE001
                log(f"copy-off after the launch check FAILED: {exc!r}")
            return
        log("launch check passed for all seven arms; starting the real queue")
        if INVOCATION["restart"]:
            write_queue_skip(h)
        else:
            S.ssh(f"rm -f {root}/queue_skip.json", timeout=60)
        ps = pstate()
        ps["queue_started_epoch"] = time.time()
        psave(ps)
        seeds = " ".join(str(x) for x in pilot["seeds"])
        release_setup_watchdog()
        launch(f"{PY} scripts/pod_pilot.py supervise {sup_deadline:.0f}", f"{root}/supervisor.out")
        time.sleep(15)
        launch(f"python3 {REMOTE}/code/scripts/pod_watchdog.py {root} {hard:.0f} "
               f"{pilot['watchdog']['grace_after_runs_end_seconds']}", f"{root}/watchdog.out")
        log(f"training queue started on {gpu} (settings {h[:16]}...): Keenable seeds {seeds}, then the other six arms "
            f"per seed, one run at a time; supervisor deadline "
            f"{datetime.fromtimestamp(sup_deadline, timezone.utc):%Y-%m-%d %H:%M}Z, watchdog hard stop "
            f"{datetime.fromtimestamp(hard, timezone.utc):%Y-%m-%d %H:%M}Z")
        time.sleep(30)
        ps_out = S.ssh("ps -eo pid,ppid,sid,tty,args | grep -E 'pod_pilot|pod_watchdog' | grep -v grep", check=False,
                       timeout=60).stdout
        log("detach check (tty must be ?):\n" + ps_out.strip())
        outcome, session = finish_queue(session, root)
    except BaseException as exc:  # noqa: BLE001 - recorded, then the pod is stopped below (unless only watching)
        outcome = driver_error(exc, session, outcome)
    finally:
        driver_end(session, outcome)


def attach():
    """Reattach to the queue on the current runs pod (the laptop was off or the driver died): no new supervisor.
    Pod RUNNING: poll and copy off as night() does; at the end copy off, stop the pod, confirm EXITED, write the
    report. Pod EXITED (it stopped itself): a copy-off session, then the same end steps."""
    session = None
    outcome = {"ok": False, "reason": "not attached"}
    root = f"{REMOTE}/runs/pilot"
    try:
        committed = json.loads((ROOT / "config" / "settings.sha256.json").read_text())["sha256"]
        if settings_hash(ROOT)["sha256"] != committed:
            raise SystemExit("settings hash differs from the committed one")
        ps = pstate()
        if ps.get("settings_sha256") != committed or not ps.get("queue_started_epoch"):
            raise SystemExit("no queue under this settings hash was started; nothing to attach to")
        INVOCATION["cap_set"] = True
        status = pod_status()
        session = "runs"
        if status == "EXITED":
            # the pod stopped itself (watchdog) while the laptop was off: copy-off session, then the report
            log("ATTACH: pod already EXITED (stopped itself); starting a copy-off session")
            outcome, session = finish_queue(session, root, {"ok": False, "reason": "pod EXITED before attach",
                                                            "pod_already_stopped": True})
            return
        if status != "RUNNING":
            session = None
            raise SystemExit(f"pod is {status}; expected RUNNING or EXITED")
        p = S.ssh(f"pgrep -f 'pod_pilot.py supervise' >/dev/null && echo SUP; test -f {root}/supervisor_done.json "
                  "&& echo DONE", check=False, timeout=120)
        log(f"ATTACH to the running queue: supervisor {'running' if 'SUP' in p.stdout else 'NOT running'}"
            f"{', supervisor done' if 'DONE' in p.stdout else ''}")
        outcome, session = finish_queue(session, root)
    except BaseException as exc:  # noqa: BLE001 - recorded, then the pod is stopped below (unless only watching)
        outcome = driver_error(exc, session, outcome)
    finally:
        driver_end(session, outcome)


def record_pod_seconds():
    """Ledger row for the pod time not yet recorded (a restart adds only its own sessions)."""
    ps = pstate()
    total = pod_hours_used(ps)
    new = total - float(ps.get("ledger_seconds_written", 0.0))
    if new > 0:
        gpus = sorted({sess.get("gpu") for sess in ps.get("sessions", []) if sess.get("gpu")})
        CostLedger(ROOT / "ledger" / "cost_ledger.jsonl").record(
            kind="gpu_seconds", vendor="runpod", arm="none", stage="train", phase="pod_running_to_exited",
            gpu_seconds=new, gpu_type=",".join(gpus) or "unknown")
        ps["ledger_seconds_written"] = total
    ps["pod_seconds_running_to_exited"] = total
    psave(ps)


if __name__ == "__main__":
    {"night": night, "attach": attach, "preflight": preflight}[sys.argv[1]]()
