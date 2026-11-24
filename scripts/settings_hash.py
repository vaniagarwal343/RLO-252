"""One SHA-256 over the RLO-252 settings (scope set by the user, 2026-11-23).

    python scripts/settings_hash.py          # print
    python scripts/settings_hash.py --write  # also write config/settings.sha256.json

Files:
  - config: config/rlo.draft.json, config/vendors.draft.json, config/blocklist.draft.json,
    config/september/* (the pod's package lock and model manifest)
  - the question manifest: config/questions.manifest.json
  - every prompt file: config/screen/*.txt (the policy, Jev and Codex prompts live in rlo/, covered below)
  - the whole rlo/ package: rlo/**/*.py
  - every script that runs on the pod: scripts/pod_*.py
Not covered: laptop-only scripts, tests, config/settings.sha256.json itself, config/prices.observed.json,
config/september_sources.json, config/requirements-local-dev.lock.txt, config/AMENDMENTS.md.
Combined hash = SHA-256 of the lines "<file sha256>  <path>\\n", sorted by path (the `sha256sum` format).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED = ["config/rlo.draft.json", "config/vendors.draft.json", "config/blocklist.draft.json",
         "config/questions.manifest.json"]
GLOBS = ["config/september/*", "config/screen/*.txt", "rlo/**/*.py", "scripts/pod_*.py"]


def settings_files(root=ROOT):
    root = Path(root)
    found = {p.relative_to(root).as_posix() for g in GLOBS for p in root.glob(g)
             if p.is_file() and "__pycache__" not in p.parts}
    return sorted(set(FIXED) | found)


def settings_hash(root=ROOT):
    root = Path(root)
    files = {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in settings_files(root)}
    listing = "".join(f"{files[rel]}  {rel}\n" for rel in sorted(files))
    return {"sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(), "files": files,
            "method": "sha256 of sorted '<sha256>  <path>' lines"}


if __name__ == "__main__":
    out = settings_hash()
    if "--write" in sys.argv:
        (ROOT / "config" / "settings.sha256.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["sha256"])
