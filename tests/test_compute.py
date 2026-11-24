import io
import json
import urllib.error

import pytest

from rlo.compute import runpod as R
from rlo.compute import ssh as S
from rlo.jsonlog import MemoryLog

SPEC = {"cloud": "SECURE", "image_repo": "runpod/pytorch",
        "image_digest": "sha256:cb154fcca15d1d6ce858cfa672b76505e30861ef981d28ec94bd44168767d853",
        "data_center": "EU-SE-1", "gpu_type_id": "NVIDIA RTX A6000", "container_disk_gb": 100}
KEY = "rpa_TEST_never_logged_123"


class Resp(io.BytesIO):
    def __init__(self, status, body):
        super().__init__(json.dumps(body).encode() if body is not None else b"")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Opener:
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, req, timeout):
        self.requests.append(req)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def client(opener, log=None, key=KEY):
    return R.RunpodClient(log=log or MemoryLog(), key_lookup=lambda n: key, opener=opener)


def test_pod_request_is_secure_pinned_with_network_volume():
    body = R.pod_request(SPEC, name="rlo-probe", volume_id="vol_1")
    assert body["cloud"] == "SECURE" and body["image"].endswith(SPEC["image_digest"])
    assert body["mounts"] == {"network": [{"volumeId": "vol_1", "path": "/workspace"}]}
    assert body["gpu"] == {"id": "NVIDIA RTX A6000", "count": 1} and body["ports"] == ["22/tcp"]
    for bad in ({**SPEC, "cloud": "COMMUNITY"}, {**SPEC, "image_digest": "latest"}, {**SPEC, "data_center": ""}):
        with pytest.raises(R.RunpodError):
            R.pod_request(bad, name="x", volume_id="vol_1")
    with pytest.raises(R.RunpodError):
        R.pod_request(SPEC, name="x", volume_id="")


def test_calls_headers_and_no_key_in_log():
    op = Opener(Resp(201, {"id": "pod1", "status": "PROVISIONING"}))
    log = MemoryLog()
    pod = client(op, log).create_pod(SPEC, name="rlo-probe", volume_id="vol_1")
    req = op.requests[0]
    assert pod["id"] == "pod1" and req.full_url == "https://api.runpod.io/v2/pods" and req.get_method() == "POST"
    assert req.get_header("Authorization") == "Bearer " + KEY and req.get_header("User-agent") == R.USER_AGENT
    assert KEY not in json.dumps(log.rows)


def test_missing_key_and_http_errors():
    op = Opener()
    with pytest.raises(R.RunpodError) as e:
        client(op, key="").get_pod("p")
    assert e.value.code == "missing_credential" and op.requests == []
    err = urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b'{"detail":"no capacity"}'))
    with pytest.raises(R.RunpodError) as e:
        client(Opener(err)).create_pod(SPEC, name="x", volume_id="v")
    assert e.value.code == "http_400" and "no capacity" in e.value.detail


def test_actions_and_wait():
    op = Opener(Resp(200, {"status": "EXITED"}))
    c = client(op)
    c.stop("pod1")
    assert op.requests[0].full_url.endswith("/v2/pods/pod1/action") and json.loads(op.requests[0].data) == {"action": "stop"}
    with pytest.raises(R.RunpodError):
        c.action("pod1", "explode")
    op = Opener(Resp(200, {"status": "PROVISIONING"}), Resp(200, {"status": "RUNNING", "id": "p"}))
    assert client(op).wait_for("p", "RUNNING", sleep=lambda s: None)["id"] == "p"
    op = Opener(Resp(200, {"status": "TERMINATED"}))
    with pytest.raises(R.RunpodError):
        client(op).wait_for("p", "RUNNING", sleep=lambda s: None)


def test_capacity_parser():
    payload = [{"id": "EU-SE-1", "gpuAvailability": [{"gpuTypeId": "NVIDIA RTX A6000", "stockStatus": "Low"}]},
               {"id": "US-TX-3", "gpuAvailability": [{"gpuTypeId": "NVIDIA A40", "stockStatus": "High"}]}]
    assert list(R.a6000_capacity(payload)) == ["EU-SE-1"]


def test_ssh_argv_pins_host_key(tmp_path):
    argv = S.rsync_argv("pod.example.invalid", 22022, tmp_path / "known_hosts", "/workspace/rlo/runs/x", tmp_path / "out")
    remote_shell = argv[argv.index("-e") + 1]
    assert "StrictHostKeyChecking=yes" in remote_shell and "-F /dev/null" in remote_shell and "-p 22022" in remote_shell
    assert argv[-2] == "root@pod.example.invalid:/workspace/rlo/runs/x/"


def test_manifest_detects_missing_or_changed(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.json").write_text("1")
    (tmp_path / "y.bin").write_bytes(b"\0" * 10)
    assert S.write_manifest(tmp_path) == 2
    assert S.verify_manifest(tmp_path) == {"files": 2, "bytes": 11}
    (tmp_path / "y.bin").write_bytes(b"\1" * 10)
    with pytest.raises(RuntimeError):
        S.verify_manifest(tmp_path)
