"""Stage 2 work that runs ON the pod (A40). Phases: probe, compare, update.

    PYTHONPATH=/workspace/rlo-252/code python scripts/pod_stage2.py <phase>
Secrets are read from /dev/shm/rlo-env (RAM only) into memory; never written to the network volume.
Outputs go to /workspace/rlo-252/runs/stage2/<phase>/ and are copied off by SSH afterwards.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
WS = Path("/workspace/rlo-252")
OUT = WS / "runs" / "stage2"
MODEL_DIR = WS / "models" / "Qwen3-4B-Instruct-2507"
SEED = 20261121
LIMITS = {"physical_requests_per_attempt": 3, "max_assistant_turns": 4, "generated_tokens_per_turn": 1024,
          "generated_tokens_per_attempt": 4096, "context_tokens": 16384}
BACKENDS = ("offline_pool", "exa", "serper", "perplexity", "keenable", "parallel")
GPU = "NVIDIA A40"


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


def model(trainable=False, seed=SEED, adapter_path=None):
    from rlo.rl.model import LoRASettings, ModelSpec, load_local_model
    cfg = json.loads((CODE / "config" / "rlo.draft.json").read_text())
    spec = ModelSpec(local_path=str(MODEL_DIR / cfg["policy"]["revision"]), revision=cfg["policy"]["revision"],
                     chat_template_sha256=cfg["policy"]["chat_template_sha256"], context_limit=16384,
                     manifest_sha256=cfg["policy"]["manifest_sha256"])
    lora = LoRASettings(rank=32, alpha=64, seed=seed) if trainable else None
    return load_local_model(spec, guard=lambda: None, lora=lora, adapter_path=adapter_path, temperature=1.0)


def tools(log, ledger, keys, stage, arm):
    from rlo.search.blocklist import Blocklist
    from rlo.search.http import HttpsJsonTransport
    from rlo.search.offline_pool import OfflinePoolBackend
    from rlo.search.wrapper import HttpVendorBackend, SearchTool
    vendors = json.loads((CODE / "config" / "vendors.draft.json").read_text())
    blocklist = Blocklist.from_file(CODE / "config" / "blocklist.draft.json")
    transport = HttpsJsonTransport(timeout_s=vendors["common"]["timeout_seconds"])

    def factory_for(backend):
        def factory(attempt_id, row):
            backend_obj = (OfflinePoolBackend(row["paragraphs"]) if backend == "offline_pool" else
                           HttpVendorBackend(backend, vendors["options"][backend], transport, key_lookup=keys.get))
            return SearchTool(backend_obj, blocklist=blocklist, log=log, ledger=ledger, arm=arm, stage=stage,
                              seed=SEED)
        return factory
    return factory_for


def peak_gb():
    import torch
    return round(torch.cuda.max_memory_allocated() / 1e9, 3), round(torch.cuda.max_memory_reserved() / 1e9, 3)


def write_rows(path, rows):
    with path.open("a", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps({k: v for k, v in r.items() if k not in ("prompt_ids", "completion_ids", "action_mask")},
                               ensure_ascii=False) + "\n")


def probe():
    from rlo.data.sampler import probe_questions
    from rlo.jsonlog import JsonlLog
    from rlo.ledger import CostLedger
    from rlo.rl.rollout import RolloutRunner
    from rlo.rl.trainer import attempt_seed
    out = OUT / "probe"
    out.mkdir(parents=True, exist_ok=True)
    keys, log, ledger = secrets(), JsonlLog(out / "trace.jsonl"), CostLedger(out / "ledger.jsonl")
    rows = load_rows()
    chosen = set(probe_questions(rows, SEED, per_dataset=10))
    probe_rows = [r for r in rows if (r["dataset"], r["id"]) in chosen]
    t0 = time.monotonic()
    m = model()
    load_s = time.monotonic() - t0
    factory_for = tools(log, ledger, keys, "stage2_probe", "base")
    timing = {"model_load_seconds": load_s, "backends": {}}
    for backend in BACKENDS:
        runner = RolloutRunner(arm=backend, tool_factory=factory_for(backend), log=log, limits=LIMITS)
        started = time.monotonic()
        with ledger.gpu_timer(arm="base", stage="stage2_probe", phase=f"probe:{backend}", gpu_type=GPU):
            results = [runner(r, m, f"probe:{backend}:{r['id']}:{k}", attempt_seed(SEED, 0, r["id"], k))
                       for r in probe_rows for k in (0, 1)]
        timing["backends"][backend] = {"wall_seconds": time.monotonic() - started, "attempts": len(results)}
        write_rows(out / "rows.jsonl", results)
        (out / "progress.json").write_text(json.dumps({"done": backend, "timing": timing}))
    timing["peak_gb_allocated_reserved"] = peak_gb()
    (out / "timing.json").write_text(json.dumps(timing, indent=1))


def compare():
    from functools import partial

    from rlo.jsonlog import JsonlLog
    from rlo.ledger import CostLedger
    from rlo.data.sampler import probe_questions, training_order
    from rlo.rl.batched import generate_batch_with_model
    from rlo.rl.exam import exam_attempt_id, exam_attempt_seed, run_exam_cell
    out = OUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    keys, log, ledger = secrets(), JsonlLog(out / "trace.jsonl"), CostLedger(out / "ledger.jsonl")
    rows = load_rows()
    probe_ids = set(probe_questions(rows, SEED, per_dataset=10))
    order = [i for i in training_order(rows, SEED)]
    by_id = {r["id"]: r for r in rows}
    fifty = [by_id[i] for i in order if (by_id[i]["dataset"], i) not in probe_ids][:50]
    m = model()
    gen_batch = partial(generate_batch_with_model, m)
    factory_for = tools(log, ledger, keys, "stage2_probe", "base")
    timing = {}
    for mode in ("sequential", "batched"):
        started = time.monotonic()
        with ledger.gpu_timer(arm="base", stage="stage2_probe", phase=f"compare:no_search:{mode}", gpu_type=GPU):
            run_exam_cell(model_label="base", condition="no_search", questions=fifty, model_adapter=m,
                          tool_factory=None, log=log, limits=LIMITS, out_path=out / f"no_search_{mode}.jsonl", seed=SEED,
                          mode=mode, batch_size=25, generate_batch=gen_batch)
        timing[f"no_search_{mode}"] = time.monotonic() - started
    keen = fifty[:25]
    for mode in ("sequential", "batched"):
        started = time.monotonic()
        with ledger.gpu_timer(arm="base", stage="stage2_probe", phase=f"compare:keenable:{mode}", gpu_type=GPU):
            run_exam_cell(model_label="base", condition="keenable", questions=keen, model_adapter=m,
                          tool_factory=factory_for("keenable"), log=log, limits=LIMITS,
                          out_path=out / f"keenable_{mode}.jsonl", seed=SEED, mode=mode, batch_size=25,
                          generate_batch=gen_batch)
        timing[f"keenable_{mode}"] = time.monotonic() - started
    timing["peak_gb_allocated_reserved"] = peak_gb()
    timing["questions"] = {"no_search": len(fifty), "keenable": len(keen)}
    (out / "timing.json").write_text(json.dumps(timing, indent=1))


def adapter_exam():
    """Timing check: the adapter from `update`, loaded frozen as the exam loads it, on the same 50 no-search
    questions as `compare` (sequential, then batched). No search, so no vendor calls."""
    from functools import partial

    from rlo.data.sampler import probe_questions, training_order
    from rlo.jsonlog import JsonlLog
    from rlo.rl.batched import generate_batch_with_model
    from rlo.rl.exam import run_exam_cell
    out = OUT / "adapter_exam"
    out.mkdir(parents=True, exist_ok=True)
    log = JsonlLog(out / "trace.jsonl")
    rows = load_rows()
    probe_ids = set(probe_questions(rows, SEED, per_dataset=10))
    by_id = {r["id"]: r for r in rows}
    fifty = [by_id[i] for i in training_order(rows, SEED) if (by_id[i]["dataset"], i) not in probe_ids][:50]
    m = model(adapter_path=str(OUT / "update" / "offline_pool-s20261121" / "final_adapter"))
    gen_batch = partial(generate_batch_with_model, m)
    timing = {}
    for mode in ("sequential", "batched"):
        started = time.monotonic()
        run_exam_cell(model_label="update-adapter", condition="no_search", questions=fifty, model_adapter=m,
                      tool_factory=None, log=log, limits=LIMITS, out_path=out / f"no_search_{mode}.jsonl", seed=SEED,
                      mode=mode, batch_size=25, generate_batch=gen_batch)
        timing[f"no_search_{mode}"] = time.monotonic() - started
    timing["peak_gb_allocated_reserved"] = peak_gb()
    timing["questions"] = {"no_search": len(fifty)}
    (out / "timing.json").write_text(json.dumps(timing, indent=1))


def update(out=None, run_id="stage2-update", checkpoint_root=None):
    from rlo.data.sampler import training_order
    from rlo.judges.jev import JevClient
    from rlo.jsonlog import JsonlLog
    from rlo.ledger import CostLedger
    from rlo.rl.jev_judge import JevTrainingJudge
    from rlo.rl.rollout import RolloutRunner
    from rlo.rl.trainer import train_arm
    from rlo.search.http import HttpsJsonTransport
    out = out or OUT / "update"
    out.mkdir(parents=True, exist_ok=True)
    keys, log, ledger = secrets(), JsonlLog(out / "trace.jsonl"), CostLedger(out / "ledger.jsonl")
    rows = load_rows()
    by_id = {r["id"]: r for r in rows}
    questions = [by_id[i] for i in training_order(rows, SEED)][:8]
    factory_for = tools(log, ledger, keys, "stage2_update", "offline_pool")
    jev = JevClient(HttpsJsonTransport(timeout_s=30), log=log, ledger=ledger, stage="stage2_update",
                    key_lookup=keys.get, max_attempts=5)
    judge = JevTrainingJudge(jev, arm="offline_pool", run_id=run_id, seed=SEED, concurrency=8)
    plan = {"run_id": run_id, "limits": LIMITS,
            "training": {"questions_per_batch": 8, "generations_per_question": 8, "updates_per_arm": 1,
                         "learning_rate": 1e-5, "temperature": 1.0, "max_null_rewards_per_update": 3}}
    started = time.monotonic()
    with ledger.gpu_timer(arm="offline_pool", stage="stage2_update", phase="update:total", gpu_type=GPU, seed=SEED):
        summary = train_arm(plan=plan, provider="offline_pool", questions=questions,
                            model_factory=lambda adapter_path=None, trainable=True: model(trainable=True),
                            rollout_factory=lambda provider, label: RolloutRunner(
                                arm="offline_pool", tool_factory=factory_for("offline_pool"), log=log, limits=LIMITS),
                            judge=judge, ledger=None, log=log,
                            checkpoint_dir=(checkpoint_root or out) / "offline_pool-s20261121",
                            seed=SEED, seed_registry_dir=out / "seeds")
    summary["wall_seconds"] = time.monotonic() - started
    summary["jev_grade_seconds_per_update"] = judge.grade_seconds
    summary["peak_gb_allocated_reserved"] = peak_gb()
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if sys.argv[1] == "update_par":   # timing check: copy k of n identical one-update runs sharing the GPU
        n, k = int(sys.argv[2]), int(sys.argv[3])
        update(OUT / f"update_par{n}_{k}", f"stage2-update-par{n}-{k}", WS / "scratch" / f"update_par{n}_{k}")
    else:
        {"probe": probe, "compare": compare, "update": update, "adapter_exam": adapter_exam}[sys.argv[1]]()
