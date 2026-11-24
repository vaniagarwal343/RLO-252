"""SSH copy-off for run results (decision 13: copy results off RunPod by SSH).

Host keys are pinned (StrictHostKeyChecking=yes with a run-specific known_hosts file), the user's ~/.ssh/config
is ignored (-F /dev/null), and every copied file is checked against the SHA-256 manifest the pod wrote next to
it. Nothing here deletes anything on the pod.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


def ssh_base(host, port, known_hosts, identity=None):
    argv = ["ssh", "-F", "/dev/null", "-o", "StrictHostKeyChecking=yes", "-o", f'UserKnownHostsFile="{known_hosts}"',   # quoted: ssh splits unquoted values on spaces
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
            # a dead connection (laptop asleep, lid closed) fails within about 2 min instead of hanging
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-p", str(int(port))]
    if identity:
        argv += ["-i", str(identity), "-o", "IdentitiesOnly=yes"]
    return argv, f"root@{host}"


def rsync_argv(host, port, known_hosts, remote_dir, local_dir, identity=None):
    ssh, target = ssh_base(host, port, known_hosts, identity)
    remote_shell = " ".join(f"'{part}'" if " " in part else part for part in ssh)
    return ["rsync", "-rlt", "--partial", "--checksum", "-e", remote_shell, f"{target}:{remote_dir.rstrip('/')}/",
            str(local_dir).rstrip("/") + "/"]


def copy_off(host, port, known_hosts, remote_dir, local_dir, *, identity=None, run=subprocess.run, timeout_s=7200):
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    proc = run(rsync_argv(host, port, known_hosts, remote_dir, local_dir, identity), capture_output=True, text=True,
               timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"rsync failed with exit {proc.returncode}")
    return verify_manifest(local_dir)


def verify_manifest(local_dir, manifest_name="MANIFEST.sha256.json"):
    """Check every file listed in the pod-written manifest; return counts. Missing or changed files raise."""
    local_dir = Path(local_dir)
    manifest = json.loads((local_dir / manifest_name).read_text())
    bad = []
    for rel, info in manifest["files"].items():
        path = local_dir / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"{len(bad)} copied files are missing or differ from the manifest")
    return {"files": len(manifest["files"]), "bytes": sum(i["size"] for i in manifest["files"].values())}


def write_manifest(root, manifest_name="MANIFEST.sha256.json"):
    """Run on the pod: hash every file under root (except the manifest) before copy-off."""
    root = Path(root)
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != manifest_name):
        data = path.read_bytes()
        files[path.relative_to(root).as_posix()] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    (root / manifest_name).write_text(json.dumps({"files": files}, indent=1))
    return len(files)
