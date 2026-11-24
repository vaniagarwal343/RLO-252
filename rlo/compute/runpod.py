"""Runpod REST v2 client for RLO-252 (docs read 2026-11-21:
https://docs.runpod.io/api-reference-v2/pods/create-a-pod.md, .../trigger-a-pod-state-transition.md,
.../get-a-pod.md, .../terminate-a-pod.md, https://docs.runpod.io/api-reference-v2/network-volumes/create-a-network-volume.md).

One HTTP request per method, no retries. The pod spec is fixed by config: Secure Cloud, on-demand (Runpod's
docs list no other Pod rental type), one GPU type, the image pinned by digest, the network volume mounted at
/workspace. Nothing here prints or logs the API key; responses are logged without the Authorization header.
Pod IDs, IPs and volume IDs are private run metadata and never leave runs/ (see the export allowlist).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

API = "https://api.runpod.io"
KEY_ENV = "RUNPOD_API_KEY"
USER_AGENT = "rlo-runner/0.1"          # Cloudflare rejected Python's default agent in September
IMAGE_PINNED = re.compile(r"^[a-z0-9./_-]+@sha256:[0-9a-f]{64}$")
STATUSES = ("PROVISIONING", "STARTING", "RUNNING", "EXITED", "TERMINATED")


class RunpodError(RuntimeError):
    def __init__(self, code, *, status=None, detail=None):
        super().__init__(code)
        self.code, self.status, self.detail = code, status, detail


def pod_request(spec, *, name, volume_id):
    """Build the create-pod body from the frozen compute spec."""
    if spec.get("cloud") != "SECURE":
        raise RunpodError("cloud_must_be_secure")
    image = f'{spec["image_repo"]}@{spec["image_digest"]}'
    if not IMAGE_PINNED.match(image):
        raise RunpodError("image_must_be_pinned_by_digest")
    if not spec.get("data_center"):
        raise RunpodError("data_center_required_for_network_volume")
    if not volume_id:
        raise RunpodError("network_volume_required")
    return {"name": name, "cloud": "SECURE", "dataCenterIds": [spec["data_center"]],
            "gpu": {"id": spec["gpu_type_id"], "count": 1}, "image": image, "disk": int(spec["container_disk_gb"]),
            "ports": ["22/tcp"], "env": dict(spec.get("env", {})),
            "mounts": {"network": [{"volumeId": volume_id, "path": "/workspace"}]}}


class RunpodClient:
    def __init__(self, *, log, key_lookup=None, opener=None, timeout_s=30, clock=time.monotonic):
        self.log = log
        self._key_lookup = key_lookup or (lambda name: os.environ.get(name, ""))
        self._open = opener or urllib.request.urlopen
        self.timeout_s, self._clock = timeout_s, clock

    def _call(self, method, path, body=None):
        key = (self._key_lookup(KEY_ENV) or "").strip()
        if not key or any(c in key for c in "\r\n\t "):
            raise RunpodError("missing_credential")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(API + path, data=data, method=method, headers={
            "Authorization": "Bearer " + key, "Accept": "application/json", "User-Agent": USER_AGENT,
            **({"Content-Type": "application/json"} if data is not None else {})})
        started = self._clock()
        try:
            with self._open(req, timeout=self.timeout_s) as resp:
                status, raw = resp.status, resp.read(2_000_000)
        except urllib.error.HTTPError as exc:
            detail = exc.read(65_536).decode("utf-8", "replace")
            self.log.write("runpod_call", method=method, path=path, status=exc.code, ok=False,
                           seconds=self._clock() - started, detail=detail[:2000])
            raise RunpodError(f"http_{exc.code}", status=exc.code, detail=detail[:2000]) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            self.log.write("runpod_call", method=method, path=path, ok=False, error="connection_error",
                           seconds=self._clock() - started)
            raise RunpodError("connection_error") from None
        payload = json.loads(raw.decode()) if raw else None
        self.log.write("runpod_call", method=method, path=path, status=status, ok=True,
                       seconds=self._clock() - started, response=payload)
        return payload

    # read-only
    def gpu_catalog(self):
        return self._call("GET", "/v2/catalog/gpus?include=AVAILABILITY&product=POD")

    def datacenter_catalog(self):
        return self._call("GET", "/v2/catalog/datacenters?include=GPU_AVAILABILITY")

    def get_pod(self, pod_id):
        return self._call("GET", f"/v2/pods/{pod_id}")

    # spending actions: callers must hold the user's approval for the stage
    def create_network_volume(self, *, name, size_gb, data_center):
        return self._call("POST", "/v2/network-volumes", {"name": name, "size": int(size_gb), "dataCenter": data_center})

    def create_pod(self, spec, *, name, volume_id):
        return self._call("POST", "/v2/pods", pod_request(spec, name=name, volume_id=volume_id))

    def action(self, pod_id, action):
        if action not in ("start", "stop", "restart", "terminate"):
            raise RunpodError("unknown_action")
        return self._call("POST", f"/v2/pods/{pod_id}/action", {"action": action})

    def stop(self, pod_id):
        return self.action(pod_id, "stop")

    def wait_for(self, pod_id, wanted, *, timeout_s=900, poll_s=10, sleep=time.sleep):
        deadline = self._clock() + timeout_s
        while True:
            pod = self.get_pod(pod_id)
            status = (pod or {}).get("status")
            if status == wanted:
                return pod
            if status == "TERMINATED" and wanted != "TERMINATED":
                raise RunpodError("pod_terminated")
            if self._clock() >= deadline:
                raise RunpodError("wait_timeout", detail=str(status))
            sleep(poll_s)


def a6000_capacity(datacenters_payload, gpu_name="RTX A6000"):
    """From GET /v2/catalog/datacenters?include=GPU_AVAILABILITY: {data_center_id: [stock entries for the GPU]}."""
    out = {}
    rows = datacenters_payload if isinstance(datacenters_payload, list) else (datacenters_payload or {}).get("data", [])
    for dc in rows if isinstance(rows, list) else []:
        gpus = dc.get("gpuAvailability") or dc.get("gpus") or []
        hits = [g for g in gpus if gpu_name.lower() in json.dumps(g).lower()]
        if hits:
            out[dc.get("id") or dc.get("name")] = hits
    return out
