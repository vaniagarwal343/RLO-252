"""Pod-side watchdog for unattended RLO-252 runs (stdlib only; runs with the image's python3).

    python3 scripts/pod_watchdog.py <run_root> <hard_deadline_epoch> <grace_seconds>

Every 30 s it decides (see `decide`):
  - stop now when the hard deadline (the pod-time cap) is reached;
  - stop `grace_seconds` after <run_root>/supervisor_done.json appears (the laptop normally copies results off
    and stops the pod first; the grace period leaves it room to do that);
  - stop `grace_seconds` after the supervisor process is gone without writing supervisor_done.json.
Stopping: `runpodctl stop pod $RUNPOD_POD_ID` if runpodctl exists, otherwise the REST call the laptop uses
(POST https://api.runpod.io/v2/pods/{id}/action {"action": "stop"}), with the pod's own RUNPOD_API_KEY and
RUNPOD_POD_ID read from /proc/1/environ (SSH sessions do not inherit them). The key is never printed or logged.
It retries every 60 s until the pod goes down. Every decision is appended to <run_root>/watchdog.log.
If <run_root>/release exists (the setup watchdog, released by the laptop just before the queue's own watchdog
starts), it exits without stopping the pod.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def decide(*, now, hard_deadline, grace, done_epoch, supervisor_alive, supervisor_gone_since):
    """Pure rule. Returns (stop: bool, reason: str)."""
    if now >= hard_deadline:
        return True, "hard deadline (pod-time cap) reached"
    if done_epoch is not None:
        if now - done_epoch >= grace:
            return True, f"runs finished {now - done_epoch:.0f} s ago (grace {grace:.0f} s)"
        return False, "runs finished; inside grace period"
    if not supervisor_alive and supervisor_gone_since is not None and now - supervisor_gone_since >= grace:
        return True, f"supervisor gone without a done file for {now - supervisor_gone_since:.0f} s"
    return False, "waiting"


def pod_env():
    raw = Path("/proc/1/environ").read_bytes().split(b"\0")
    env = dict(item.decode("utf-8", "replace").split("=", 1) for item in raw if b"=" in item)
    merged = {**env, **{k: v for k, v in os.environ.items() if k.startswith("RUNPOD_")}}
    return merged.get("RUNPOD_POD_ID"), merged.get("RUNPOD_API_KEY")


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


def stop_pod(log):
    pod_id, key = pod_env()
    if not pod_id:
        log("cannot stop: RUNPOD_POD_ID not found")
        return False
    ctl = shutil.which("runpodctl")
    if ctl and key:
        env = {**os.environ, "RUNPOD_API_KEY": key}
        p = subprocess.run([ctl, "stop", "pod", pod_id], capture_output=True, text=True, env=env, timeout=60)
        log(f"runpodctl stop pod: exit {p.returncode} {p.stdout.strip()[:200]} {p.stderr.strip()[:200]}")
        if p.returncode == 0:
            return True
    if not key:
        log("cannot stop via REST: RUNPOD_API_KEY not found")
        return False
    req = urllib.request.Request(f"https://api.runpod.io/v2/pods/{pod_id}/action",
                                 data=json.dumps({"action": "stop"}).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                          "Accept": "application/json", "User-Agent": "rlo-runner/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            log(f"REST stop: HTTP {resp.status}")
            return 200 <= resp.status < 300
    except Exception as exc:  # noqa: BLE001 - logged; retried in a minute
        log(f"REST stop failed: {type(exc).__name__} {str(exc)[:200]}")
        return False


def main(run_root, hard_deadline, grace):
    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=True)
    logf = (root / "watchdog.log").open("a")

    def log(msg):
        logf.write(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg + "\n")
        logf.flush()

    pod_id, key = pod_env()
    log(f"start: deadline_epoch={hard_deadline:.0f} grace={grace:.0f}s pod_id_found={bool(pod_id)} "
        f"key_found={bool(key)} runpodctl={bool(shutil.which('runpodctl'))} pid={os.getpid()}")
    gone_since, last_reason = None, None
    while True:
        if (root / "release").exists():
            log("released by the laptop; exiting without a stop")
            return
        done = root / "supervisor_done.json"
        done_epoch = None
        if done.exists():
            try:
                done_epoch = float(json.loads(done.read_text()).get("ended_epoch") or done.stat().st_mtime)
            except (ValueError, OSError):
                done_epoch = done.stat().st_mtime
        pidfile = root / "supervisor.pid.json"
        alive = False
        if pidfile.exists():
            try:
                alive = pid_alive(json.loads(pidfile.read_text())["pid"])
            except (ValueError, KeyError, OSError):
                alive = False
        now = time.time()
        gone_since = None if alive else (gone_since or now)
        stop, reason = decide(now=now, hard_deadline=hard_deadline, grace=grace, done_epoch=done_epoch,
                              supervisor_alive=alive, supervisor_gone_since=gone_since)
        if reason != last_reason:
            log(reason)
            last_reason = reason
        if stop:
            log(f"STOPPING POD: {reason}")
            ok = stop_pod(log)
            log(f"stop request {'accepted' if ok else 'FAILED; retrying in 60 s'}")
            time.sleep(60)
            continue
        time.sleep(30)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
