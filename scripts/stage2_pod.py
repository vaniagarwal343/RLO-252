"""Laptop-side driver for Stage 2 on Runpod (A40, CA-MTL-1, network volume). Subcommands run in order:

    up        check A40 stock, create the 100 GB network volume once, create the pod, wait, pin the host key
    push      copy code + training questions to /workspace/rlo-252
    secrets   write the needed API keys to /dev/shm/rlo-env on the pod (RAM; never the volume)
    setup     venv on the container disk, pinned packages, model download + manifest check (volume)
    run P     run pod phase P (probe | compare | update) and wait for it
    pull      hash manifest on the pod, rsync results back, verify
    down      delete /dev/shm secrets, stop the pod, wait for EXITED, record pod wall time
Private state (pod id, address, volume id, rate) lives in private/runpod/stage2_state.json.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from rlo.compute.runpod import RunpodClient, RunpodError  # noqa: E402
from rlo.compute.ssh import ssh_base, verify_manifest  # noqa: E402
from rlo.jsonlog import JsonlLog  # noqa: E402
from rlo.ledger import CostLedger  # noqa: E402

STATE = ROOT / "private" / "runpod" / "stage2_state.json"
KNOWN_HOSTS = ROOT / "private" / "runpod" / "known_hosts"
POD_ENV_KEYS = ("EXA_API_KEY", "SERPER_API_KEY", "PERPLEXITY_API_KEY", "KEENABLE_API_KEY", "PARALLEL_API_KEY",
                "TYPESAFE_API_KEY", "HF_TOKEN")
REMOTE = "/workspace/rlo-252"


def env_values():
    return {k.strip(): v.strip().strip('"').strip("'") for k, v in
            (l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))}


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(s):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))
    os.chmod(STATE, 0o600)


def client():
    env = env_values()
    return RunpodClient(log=JsonlLog(ROOT / "runs" / "stage2" / "runpod" / "api_calls.jsonl"), key_lookup=env.get)


def ssh(cmd, *, input_text=None, timeout=3600, check=True):
    s = state()
    argv, target = ssh_base(s["ssh_host"], s["ssh_port"], KNOWN_HOSTS)
    p = subprocess.run(argv + [target, cmd], input=input_text, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise SystemExit(f"remote command failed ({p.returncode}): {p.stderr[-1500:]}")
    return p


def up():
    cfg = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    cm = cfg["compute"]
    c = client()
    s = state()
    dcs = c.datacenter_catalog()["dataCenters"]
    dc = next(d for d in dcs if d["id"] == cm["data_center"])
    a40 = [g for g in dc["gpuAvailability"] if g.get("id") == cm["gpu_types"][0]]
    if not a40:
        raise SystemExit("A40 not in stock in CA-MTL-1: waiting, per the user's rule (never switch cards)")
    if not s.get("volume_id"):
        vol = c._call("POST", "/v2/network-volumes", {"name": "rlo-252", "size": cm["network_volume"]["size_gb"],
                                                      "dataCenter": cm["data_center"], "type": cm["network_volume"]["type"]})
        s["volume_id"] = vol["id"]
        save(s)
    spec = {"cloud": "SECURE", "image_repo": cm["image"].split(":")[0], "image_digest": cm["image_digest"],
            "data_center": cm["data_center"], "gpu_type_id": cm["gpu_type"], "container_disk_gb": cm["container_disk_gb"],
            "env": {"PUBLIC_KEY": Path(os.path.expanduser("~/.ssh/id_ed25519.pub")).read_text().strip()}}
    pod = c.create_pod(spec, name="rlo-252-stage2", volume_id=s["volume_id"])
    s.update({"pod_id": pod["id"], "created_request_utc": datetime.now(timezone.utc).isoformat()})
    save(s)
    c.wait_for(pod["id"], "RUNNING", timeout_s=1200, poll_s=10)
    attach()


def attach():
    """Idempotent: wait for the direct SSH address, record it, pin the host key, test login."""
    c, s = client(), state()
    for _ in range(60):
        pod = c.get_pod(s["pod_id"])
        if (pod.get("ssh") or {}).get("direct"):
            break
        time.sleep(10)
    direct = pod["ssh"]["direct"]
    s.update({"ssh_host": direct["host"], "ssh_port": int(direct["port"]), "hourly_cost_usd": pod.get("cost"),
              "pod_created_at": pod.get("createdAt"), "pod_started_at": pod.get("startedAt"),
              "gpu": pod.get("gpu"), "image": pod.get("image"), "data_center": pod.get("dataCenterId")})
    save(s)
    for _ in range(30):
        scan = subprocess.run(["ssh-keyscan", "-T", "10", "-t", "ed25519", "-p", str(s["ssh_port"]), s["ssh_host"]],
                              capture_output=True, text=True)
        if scan.stdout.strip():
            break
        time.sleep(10)
    KNOWN_HOSTS.write_text(scan.stdout)
    fp = subprocess.run(["ssh-keygen", "-lf", str(KNOWN_HOSTS)], capture_output=True, text=True).stdout.split()
    s["host_key_sha256"] = fp[1] if len(fp) > 1 else None
    save(s)
    for _ in range(30):
        if ssh("true", check=False, timeout=60).returncode == 0:
            break
        time.sleep(10)
    gpu = ssh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python3 --version; df -h /workspace | tail -1").stdout.strip()
    print(json.dumps({"pod": "RUNNING", "hourly_cost_usd": s["hourly_cost_usd"], "data_center": s["data_center"],
                      "gpu_seen": gpu.splitlines()}, indent=1))


def push():
    s = state()
    argv, target = ssh_base(s["ssh_host"], s["ssh_port"], KNOWN_HOSTS)
    shell = " ".join(shlex.quote(a) for a in argv)
    ssh(f"mkdir -p {REMOTE}/code {REMOTE}/private/data/questions {REMOTE}/runs/stage2")
    for local, remote, extra in (
            (f"{ROOT}/", f"{REMOTE}/code/", ["--include=rlo/***", "--include=scripts/***", "--include=config/***",
                                             "--include=pyproject.toml", "--exclude=*"]),
            (f"{ROOT}/private/data/questions/train.jsonl", f"{REMOTE}/private/data/questions/train.jsonl", [])):
        p = subprocess.run(["rsync", "-rlt", "--checksum", "--exclude=__pycache__", *extra, "-e", shell, local,
                            f"{target}:{remote}"], capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"push failed: {p.stderr[-800:]}")
    print("pushed")


def secrets():
    env = env_values()
    body = "".join(f"{k}={env[k]}\n" for k in POD_ENV_KEYS)
    ssh("umask 077 && cat > /dev/shm/rlo-env && chmod 600 /dev/shm/rlo-env", input_text=body)
    print("secrets written to pod RAM:", ", ".join(POD_ENV_KEYS))


SETUP = r'''
set -euo pipefail
cd /workspace/rlo-252
if [ ! -x /root/venv/bin/python ]; then python3.11 -m venv /root/venv; fi
/root/venv/bin/pip install --quiet --no-deps --require-hashes -r code/config/september/requirements-linux-py311-cu128.pip.txt
/root/venv/bin/pip check
REV=$(python3 -c "import json;print(json.load(open('code/config/september/pod-model-manifest.json'))['revision'])")
DIR=/workspace/rlo-252/models/Qwen3-4B-Instruct-2507/$REV
mkdir -p "$DIR"
cp code/config/september/pod-model-manifest.json "$DIR/model_manifest.json"
python3 - "$DIR" "$REV" <<'PY'
import hashlib, json, subprocess, sys
d, rev = sys.argv[1], sys.argv[2]
tok = next(l.split("=", 1)[1].strip() for l in open("/dev/shm/rlo-env") if l.startswith("HF_TOKEN="))
files = json.load(open(f"{d}/model_manifest.json"))["files"]
def ok(path, want):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest() == want
    except FileNotFoundError:
        return False
for name, want in sorted(files.items()):
    path = f"{d}/{name}"
    if not ok(path, want):
        url = f"https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/{rev}/{name}"
        cfg = f'header = "Authorization: Bearer {tok}"\n'
        subprocess.run(["curl", "-sSfL", "-K", "-", "-o", path, url], input=cfg.encode(), check=True)
        if not ok(path, want):
            raise SystemExit(f"hash mismatch: {name}")
print(f"model files verified: {len(files)}")
PY'''


def setup():
    t0 = time.monotonic()
    p = ssh(f"bash -c {shlex.quote(SETUP)}", timeout=3600)
    print(p.stdout.strip()[-600:], f"\nsetup seconds: {time.monotonic() - t0:.0f}")


def run(phase):
    t0 = time.monotonic()
    d = f"{REMOTE}/runs/stage2/{phase}"
    inner = (f"cd {REMOTE}/code && PYTHONPATH={REMOTE}/code PYTHONDONTWRITEBYTECODE=1 "
             f"/root/venv/bin/python scripts/pod_stage2.py {phase} > {d}/stdout.log 2>&1; echo $? > {d}/exit_code")
    # only the job itself goes to the background, in a subshell, with no SSH stdio attached
    ssh(f"mkdir -p {d} && rm -f {d}/exit_code; (nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null &)",
        timeout=60)
    wait(phase, t0)


def par(n):
    """Timing check: n copies of the one-update offline_pool phase at once on one GPU, with a 1 s GPU log."""
    t0 = time.monotonic()
    gpu_log = f"{REMOTE}/runs/stage2/update_par{n}_gpu.csv"
    ssh(f"(nohup nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 1 "
        f"> {gpu_log} 2>&1 < /dev/null &)", timeout=60)
    for k in range(n):
        d = f"{REMOTE}/runs/stage2/update_par{n}_{k}"
        inner = (f"cd {REMOTE}/code && PYTHONPATH={REMOTE}/code PYTHONDONTWRITEBYTECODE=1 "
                 f"/root/venv/bin/python scripts/pod_stage2.py update_par {n} {k} > {d}/stdout.log 2>&1; "
                 f"echo $? > {d}/exit_code")
        ssh(f"mkdir -p {d} && rm -f {d}/exit_code; (nohup sh -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null &)",
            timeout=60)
    try:
        for k in range(n):
            wait(f"update_par{n}_{k}", t0)
    finally:
        ssh("pkill -x nvidia-smi", check=False, timeout=60)


def wait(phase, t0=None):
    """Poll a phase already running on the pod until its exit_code file appears."""
    t0 = t0 or time.monotonic()
    d = f"{REMOTE}/runs/stage2/{phase}"
    while True:
        time.sleep(30)
        p = ssh(f"cat {d}/exit_code 2>/dev/null; cat {d}/progress.json 2>/dev/null | head -c 300", check=False, timeout=60)
        lines = p.stdout.strip().splitlines()
        if lines and lines[0].strip().isdigit():
            break
    tail = ssh(f"tail -c 2500 {d}/stdout.log", check=False).stdout
    print(f"{phase}: exit {lines[0].strip()} after {time.monotonic() - t0:.0f} s\n--- log tail ---\n{tail}")
    if lines[0].strip() != "0":
        raise SystemExit(f"{phase} failed on the pod")


def status():
    p = ssh(f"ls {REMOTE}/runs/stage2; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
            check=False, timeout=60)
    print(p.stdout)


def pull():
    ssh(f"cd {REMOTE}/code && PYTHONPATH={REMOTE}/code /root/venv/bin/python -c "
        f"\"from rlo.compute.ssh import write_manifest; print(write_manifest('{REMOTE}/runs/stage2'))\"")
    s = state()
    from rlo.compute.ssh import rsync_argv
    local = ROOT / "runs" / "stage2" / "pod"
    local.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(rsync_argv(s["ssh_host"], s["ssh_port"], KNOWN_HOSTS, f"{REMOTE}/runs/stage2", local),
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"pull failed: {p.stderr[-800:]}")
    print(json.dumps(verify_manifest(local)))


def down():
    s = state()
    try:
        ssh("shred -u /dev/shm/rlo-env 2>/dev/null || rm -f /dev/shm/rlo-env", check=False, timeout=60)
    except Exception:  # noqa: BLE001 - stopping the pod matters more than the cleanup call
        pass
    c = client()
    c.stop(s["pod_id"])
    pod = c.wait_for(s["pod_id"], "EXITED", timeout_s=600, poll_s=10)
    stopped = datetime.now(timezone.utc)
    s["stopped_at_utc"] = stopped.isoformat()
    created = datetime.fromisoformat(str(s.get("pod_created_at")).replace("Z", "+00:00")) if s.get("pod_created_at") else None
    if created:
        s["pod_wall_hours"] = round((stopped - created).total_seconds() / 3600, 4)
        CostLedger(ROOT / "ledger" / "cost_ledger.jsonl").record(
            kind="gpu_seconds", vendor="runpod", arm="base", stage="stage2_probe", phase="pod_wall_created_to_stopped",
            gpu_seconds=(stopped - created).total_seconds(), gpu_type="NVIDIA A40")
    save(s)
    print(json.dumps({"pod": pod.get("status"), "pod_wall_hours": s.get("pod_wall_hours"),
                      "hourly_cost_usd": s.get("hourly_cost_usd")}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "wait":
        wait(sys.argv[2])
    elif cmd == "par":
        par(int(sys.argv[2]))
    else:
        {"up": up, "attach": attach, "push": push, "secrets": secrets, "setup": setup, "pull": pull, "down": down,
         "status": status}.get(cmd, lambda: run(sys.argv[2]))()
