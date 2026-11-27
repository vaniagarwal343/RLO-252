"""RLO-252 exam work that runs ON the pod: answer generation for a plan of exam cells, and a read-only volume check.

    PYTHONPATH=<code> python scripts/pod_exam.py run <plan.json>
    PYTHONPATH=<code> python scripts/pod_exam.py volume_check <out.json>
    PYTHONPATH=<code> python scripts/pod_exam.py manifest <stage folder> <out.json>

Settings come from config/rlo.draft.json "exam" (seed, generation, sampling, limits, caps, guards). Secrets are
read from /dev/shm/rlo-env. Grading happens on the laptop (rlo/rl/exam_grading.py); no judge runs here.

Plan (written by the laptop driver, scripts/exam.py):
    {"stage": "smoke" | "checkpoint" | "full", "ledger_stage": "preflight" | "exam",
     "question_set": "train" | "exam", "questions_path": <JSONL>, "question_keys": [[dataset, id], ...],
     "cells": [{"model_label": "untrained" | "<arm>-s<seed>", "condition": <exam condition>,
                "adapter_sha256": <sha256 of final_adapter/adapter_model.safetensors> | null}],
     "out_root": <stage folder>, "control_dir": <container-disk dir>, "deadline_epoch": <float>}
Rules checked before the model loads: every model label is "untrained" or a config arm-seed; every condition is an
exam condition; a "train" plan holds only training questions (none from the manifest's exam list); an "exam" plan
holds only exam questions and needs analysis/analysis.sha256.json (rlo.rl.exam gate, checked again per cell); each
trained adapter's file hash matches the plan before it is loaded (frozen, PEFT, from the network volume, read only).
Searches: every live condition's tool is guarded (pod_pilot.VendorGuard: a payment error stops before the next
request; Keenable also stops on paid=true or credits_remaining <= exam.keenable_guard floor); a tripped guard ends
the stage (exit 4). Search ledger rows go to <out_root>/ledger.jsonl with the plan's ledger_stage, run_id = model
label, seed = exam seed; blocked_a / blocked_b per call come from rlo/search/wrapper.py.
Order: conditions in config order. Each live condition runs question by question across all its models, the model
order shuffled per question from the exam seed (rlo.rl.exam.model_order), so an outage or rate limit hits every model
alike; no_search runs batched, one model at a time. One base model holds all the stage's adapters (MultiAdapter).
Output folder (out_root; exam stages: a new folder on the network volume): append-only. Fresh, it must not exist;
stage.json fixes the plan's identity; a restart with the same plan resumes and skips every answer already written
(never regenerated); any other plan is refused. Files: <label>/<condition>.jsonl (exam.py rows), events.jsonl,
trace.jsonl, ledger.jsonl, all appended. Control files (supervisor.pid.json, supervisor_done.json, read by
scripts/pod_watchdog.py) go to control_dir on the container disk.
Exit codes: 0 done, 4 vendor guard tripped, 6 deadline reached, 1 anything else.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
WS = Path("/workspace/rlo-252")
MODEL_DIR = WS / "models" / "Qwen3-4B-Instruct-2507"
ADAPTERS = WS / "runs" / "pilot"
EXIT_OK, EXIT_FAIL, EXIT_GUARD, EXIT_DEADLINE = 0, 1, 4, 6
SPLIT = {"exam": "exam", "train": "training"}   # the split in the per-answer seed (rlo.rl.exam.exam_attempt_seed)


class DeadlineReached(RuntimeError):
    pass


def cfg():
    return json.loads((CODE / "config" / "rlo.draft.json").read_text())


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    os.replace(tmp, path)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_dir(label):
    return ADAPTERS / label / "arm" / "final_adapter"


def check_plan(plan, c, manifest, analysis_ok):
    """Pure: the list of problems with a plan (empty = runnable)."""
    from rlo.rl.exam import parse_model_label
    problems = []
    ex = c["exam"]
    if plan.get("question_set") not in ("train", "exam"):
        problems.append("question_set must be train or exam")
    if plan.get("ledger_stage") not in ("preflight", "exam"):
        problems.append("ledger_stage must be preflight or exam")
    if plan.get("question_set") == "train" and plan.get("ledger_stage") != "preflight":
        problems.append("training questions are a preflight, never exam ledger rows")
    keys = [tuple(k) for k in plan.get("question_keys", [])]
    if not keys or len(set(keys)) != len(keys):
        problems.append("question_keys empty or duplicated")
    train = {(q["dataset"], q["id"]) for q in manifest["train"]}
    exam = {(q["dataset"], q["id"]) for q in manifest["exam"]}
    if plan.get("question_set") == "train" and any(k not in train or k in exam for k in keys):
        problems.append("a train plan may hold training questions only")
    if plan.get("question_set") == "exam":
        if any(k not in exam for k in keys):
            problems.append("an exam plan may hold exam questions only")
        if not analysis_ok:
            problems.append("analysis/analysis.sha256.json missing or invalid: exam questions refused")
    cells = plan.get("cells") or []
    if not cells or len({(x["model_label"], x["condition"]) for x in cells}) != len(cells):
        problems.append("cells empty or duplicated")
    for x in cells:
        try:
            arm, _ = parse_model_label(x["model_label"], arms=c["arms"], seeds=c["seeds"]["values"])
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if x["condition"] not in ex["conditions"]:
            problems.append(f"unknown exam condition {x['condition']!r}")
        if (arm is None) != (x.get("adapter_sha256") is None):
            problems.append(f"{x['model_label']}: adapter hash must be given for a trained model only")
    root = str(plan.get("out_root") or "")
    volume_root = ex["outputs"]["volume_root"].rstrip("/") + "/"
    if plan.get("ledger_stage") == "exam" and not root.startswith(volume_root):
        problems.append(f"exam outputs must go to a new folder under {volume_root}")
    if not (root.startswith(volume_root) or root.startswith("/root/")) or ".." in root.split("/"):
        problems.append("out_root must be under the exam output folder on the volume or on the container disk")
    if not str(plan.get("control_dir") or "").startswith("/root/"):
        problems.append("control_dir must be on the container disk")
    if not isinstance(plan.get("deadline_epoch"), (int, float)):
        problems.append("deadline_epoch missing")
    return problems


def secrets():
    out = {}
    for line in Path("/dev/shm/rlo-env").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_model(c, adapter_path=None):
    from rlo.rl.model import ModelSpec, load_local_model
    spec = ModelSpec(local_path=str(MODEL_DIR / c["policy"]["revision"]), revision=c["policy"]["revision"],
                     chat_template_sha256=c["policy"]["chat_template_sha256"],
                     context_limit=c["training"]["limits"]["context_tokens"], manifest_sha256=c["policy"]["manifest_sha256"])
    return load_local_model(spec, guard=lambda: None, adapter_path=adapter_path,
                            temperature=c["exam"]["sampling"]["temperature"])


def tool_factory_for(condition, c, keys, log, ledger, label, ledger_stage, shared_guard=None):
    """(factory, guard) for one model under one live condition; (None, None) for no_search. One guard per condition
    is shared by every model (a vendor stop is about the vendor), passed back in as shared_guard."""
    if condition == "no_search":
        return None, None
    from pod_pilot import GuardedTool, VendorGuard
    from rlo.search.blocklist import Blocklist
    from rlo.search.http import HttpsJsonTransport
    from rlo.search.wrapper import HttpVendorBackend, SearchTool
    ex = c["exam"]
    vendors = json.loads((CODE / "config" / "vendors.draft.json").read_text())
    blocklist = Blocklist.from_file(CODE / "config" / "blocklist.draft.json")
    transport = HttpsJsonTransport(timeout_s=vendors["common"]["timeout_seconds"])
    g = ex["search_guard"]
    guard = shared_guard or VendorGuard(arm=condition, max_calls=g["max_searches_per_condition"],
                        credits_floor=(ex["keenable_guard"]["credits_remaining_floor"] if condition == "keenable" else None),
                        max_consecutive_failures=g["max_consecutive_failed_searches"])

    def factory(attempt_id, row):
        backend = HttpVendorBackend(condition, vendors["options"][condition], transport, key_lookup=keys.get)
        tool = SearchTool(backend, blocklist=blocklist, log=log, ledger=ledger, arm=condition, stage=ledger_stage,
                          run_id=label, seed=ex["seed"])
        return GuardedTool(tool, guard)
    return factory, guard


class MultiAdapter:
    """One frozen base model holding every trained adapter of a stage (PEFT, loaded from the network volume, read
    only). view(label) returns the model adapter interface with that adapter active: 'untrained' disables the LoRA
    layers (the base model's own weights), any other label enables its adapter alone. Generation seeds every call
    itself (rlo/rl/model.py), so the order in which models answer does not change any answer."""

    def __init__(self, c, labels_with_adapters):
        self.labels = list(labels_with_adapters)
        first = self.labels[0] if self.labels else None
        self.qwen = load_model(c, adapter_path=None if first is None else str(adapter_dir(first)))
        self.names = {}
        if first is not None:
            self.names[first] = "default"
            for label in self.labels[1:]:
                self.qwen.model.load_adapter(str(adapter_dir(label)), adapter_name=label, is_trainable=False)
                self.names[label] = label
            for prm in self.qwen.model.parameters():
                prm.requires_grad_(False)
        self.active = None

    def activate(self, label):
        if label == self.active:
            return self.qwen
        if label in self.names:
            self.qwen.model.base_model.enable_adapter_layers()
            self.qwen.model.set_adapter(self.names[label])
        elif label == "untrained":
            if self.names:
                self.qwen.model.base_model.disable_adapter_layers()
        else:
            raise ValueError(f"model {label} not loaded")
        self.active = label
        return self.qwen


def append_event(out, **fields):
    from rlo.rl.exam import append_row
    append_row(Path(out) / "events.jsonl", {"utc": now(), **fields})


def stage_identity(plan):
    return {k: plan[k] for k in ("stage", "ledger_stage", "question_set", "question_keys", "cells")}


def open_stage_folder(out, plan):
    """Append-only stage folder. Fresh: it must not exist; stage.json is created once (O_EXCL). Resume: stage.json
    must equal this plan's identity exactly, else refuse (never mix two plans in one folder)."""
    out = Path(out)
    ident = json.dumps(stage_identity(plan), sort_keys=True)
    f = out / "stage.json"
    if out.exists():
        if not f.is_file() or json.dumps(json.loads(f.read_text()), sort_keys=True) != ident:
            raise SystemExit(f"{out} exists and is not this stage's folder: refusing to touch it")
        return "resume"
    out.mkdir(parents=True)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, (json.dumps(stage_identity(plan), indent=1) + "\n").encode())
    finally:
        os.close(fd)
    return "fresh"


def run(plan_path):
    from pod_pilot import VendorStop, gpu_name
    from rlo.jsonlog import JsonlLog
    from rlo.ledger import CostLedger
    from rlo.rl.batched import generate_batch_with_model
    from rlo.rl.exam import ExamGateClosed, analysis_hash_ok, run_exam_cell, run_exam_interleaved
    plan = json.loads(Path(plan_path).read_text())
    c = cfg()
    ex = c["exam"]
    ctl = Path(plan["control_dir"])
    ctl.mkdir(parents=True, exist_ok=True)
    write_json(ctl / "supervisor.pid.json", {"pid": os.getpid(), "started_utc": now()})
    manifest = json.loads((CODE / "config" / "questions.manifest.json").read_text())
    done = {"ok": False, "reason": None, "started_utc": now()}
    code = EXIT_FAIL
    out = Path(plan["out_root"])
    try:
        problems = check_plan(plan, c, manifest, analysis_hash_ok(CODE))
        if problems:
            raise SystemExit("plan refused: " + "; ".join(problems))
        session = open_stage_folder(out, plan)
        append_event(out, event="session_start", session=session, pid=os.getpid())
        by_key = {}
        for line in Path(plan["questions_path"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_key[(r["dataset"], r["id"])] = {"id": r["id"], "dataset": r["dataset"], "question": r["question"]}
        questions = [by_key[tuple(k)] for k in plan["question_keys"]]   # question text only: no gold on the pod
        keys, log, ledger = secrets(), JsonlLog(out / "trace.jsonl"), CostLedger(out / "ledger.jsonl")
        gpu = gpu_name()
        deadline = float(plan["deadline_epoch"])

        def deadline_guard():
            if time.time() >= deadline:
                raise DeadlineReached(f"stage deadline {deadline:.0f} reached")
        trained = []
        for x in plan["cells"]:
            if x["adapter_sha256"] and x["model_label"] not in trained:
                got = file_sha256(adapter_dir(x["model_label"]) / "adapter_model.safetensors")
                if got != x["adapter_sha256"]:
                    raise SystemExit(f"{x['model_label']}: adapter file hash {got} differs from the plan")
                trained.append(x["model_label"])
        deadline_guard()
        t0 = time.monotonic()
        mm = MultiAdapter(c, trained)
        append_event(out, event="models_loaded", trained=trained, seconds=time.monotonic() - t0, gpu=gpu)
        for cond in ex["conditions"]:
            labels = [x["model_label"] for x in plan["cells"] if x["condition"] == cond]
            if not labels:
                continue
            deadline_guard()
            started = time.monotonic()
            append_event(out, event="condition_start", condition=cond, models=labels)
            if cond == "no_search":
                res = {"condition": cond, "cells": []}
                for label in labels:
                    m = mm.activate(label)
                    res["cells"].append(run_exam_cell(
                        model_label=label, condition=cond, questions=questions, model_adapter=m, tool_factory=None,
                        log=log, limits=c["training"]["limits"], out_path=out / label / f"{cond}.jsonl", seed=ex["seed"],
                        mode=ex["generation"]["no_search"], batch_size=ex["batched_batch_size"],
                        generate_batch=partial(generate_batch_with_model, m), root=CODE, split=SPLIT[plan["question_set"]]))
                    deadline_guard()
            else:
                guards = {}

                def factory_for(label, cond=cond, guards=guards):
                    f, g = tool_factory_for(cond, c, keys, log, ledger, label, plan["ledger_stage"],
                                            shared_guard=guards.get("g"))
                    guards["g"] = g
                    return f
                with ledger.gpu_timer(arm=cond, stage=plan["ledger_stage"], phase=f"exam:{plan['stage']}:{cond}",
                                      gpu_type=gpu, seed=ex["seed"]):
                    res = run_exam_interleaved(
                        condition=cond, questions=questions, models={lb: partial(mm.activate, lb) for lb in labels},
                        tool_factory_for=factory_for, log=log, limits=c["training"]["limits"], out_dir=out,
                        seed=ex["seed"], guard=deadline_guard, root=CODE, split=SPLIT[plan["question_set"]])
                g = guards.get("g")
                res.update({"searches_this_session": g.calls if g else None, "guard_tripped": g.tripped if g else None})
            append_event(out, event="condition_done", seconds=time.monotonic() - started, **res)
        done.update({"ok": True, "reason": "all cells done"})
        code = EXIT_OK
    except VendorStop as exc:
        done["reason"], code = f"vendor guard: {exc}", EXIT_GUARD
    except DeadlineReached as exc:
        done["reason"], code = str(exc), EXIT_DEADLINE
    except ExamGateClosed as exc:
        done["reason"], code = f"exam gate: {exc}", EXIT_FAIL
    except SystemExit as exc:
        done["reason"], code = str(exc), EXIT_FAIL
    except BaseException as exc:  # noqa: BLE001 - recorded, then the exit code says it failed
        import traceback
        done["reason"], code = f"error: {exc!r}\n{traceback.format_exc()[-3000:]}", EXIT_FAIL
    done.update({"ended_utc": now(), "ended_epoch": time.time(), "exit": code})
    if (out / "stage.json").is_file():
        append_event(out, event="session_end", ok=done["ok"], exit=code, reason=str(done["reason"])[:3000])
    write_json(ctl / "supervisor_done.json", done)
    return code


def volume_check(out_path):
    """Read-only: SHA-256 of every final adapter file under runs/pilot on the network volume, the run folders seen,
    the settings hash of the code copy on the volume (the last training push), and the volume's disk use."""
    import shutil
    from settings_hash import settings_hash
    runs = sorted(p.name for p in ADAPTERS.iterdir() if p.is_dir()) if ADAPTERS.exists() else []
    adapters = {}
    for name in runs:
        f = adapter_dir(name) / "adapter_model.safetensors"
        if f.is_file():
            adapters[name] = {"sha256": file_sha256(f), "size": f.stat().st_size}
    failed = sorted(p.name for p in (ADAPTERS / "failed").iterdir()) if (ADAPTERS / "failed").exists() else []
    vol_code = WS / "code"
    res = {"runs_pilot_entries": runs, "final_adapters": adapters, "failed_attempts": failed,
           "volume_code_settings_sha256": settings_hash(vol_code)["sha256"] if vol_code.exists() else None,
           "workspace_entries": sorted(p.name for p in WS.iterdir()),
           "disk": dict(zip(("total", "used", "free"), shutil.disk_usage("/workspace")))}
    write_json(out_path, res)
    print(json.dumps({"adapters": len(adapters), "volume_code_settings_sha256": res["volume_code_settings_sha256"]}))


def manifest(root, out_path):
    """Read-only over root: {"files": {relative path: {sha256, size}}}, written to out_path (outside root)."""
    root = Path(root)
    files = {}
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        files[p.relative_to(root).as_posix()] = {"sha256": file_sha256(p), "size": p.stat().st_size}
    write_json(out_path, {"files": files})
    print(len(files))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        manifest(sys.argv[2], sys.argv[3])
        sys.exit(0)
    if cmd == "run":
        sys.exit(run(sys.argv[2]))
    if cmd == "volume_check":
        volume_check(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
