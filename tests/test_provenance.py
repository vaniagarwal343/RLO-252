import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_verbatim_copies_unchanged():
    prov = json.loads((ROOT / "config" / "september_sources.json").read_text())
    for dst, info in prov["copied_verbatim"].items():
        assert hashlib.sha256((ROOT / dst).read_bytes()).hexdigest() == info["sha256"], dst


def test_model_module_imports_without_gpu_stack():
    from rlo.rl import model
    assert {"ModelSpec", "LoRASettings", "LocalQwenModel", "load_local_model"} <= set(dir(model))


def test_manifest_pin_matches_config():
    cfg = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    manifest = (ROOT / "config" / "september" / "pod-model-manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == cfg["policy"]["manifest_sha256"]
