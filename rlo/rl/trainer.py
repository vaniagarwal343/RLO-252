"""RLO-252 GRPO training: port of September's tools/formal_v2_001/trainer_v2.py
(sha256 adefb85c559ecd9aee30bc09a6f2373fd2c3bfc6efe99bb820b295fe44c68ca9). Everything is copied
unchanged EXCEPT these listed changes (also in config/CHANGES_FROM_SEPTEMBER.json):
  1. arms: exa, serper, perplexity, keenable, parallel, no_search, offline_pool;
  2. the judge is Jev (rlo/rl/jev_judge.py); a case whose Jev call still fails after the allowed
     retries comes back with status "failed": null reward, excluded from its group, counted;
  3. pause rule (decision 11): more than `max_null_rewards_per_update` (3) null rewards in an update's 64
     -> the generated batch is persisted under <arm>/paused/ and PauseRun is raised BEFORE any optimizer
     step; a restart resumes that batch only after an explicit resolution file (accept_nulls or
     regrade_nulls), never by regenerating it;
  4. paired seeding: `seed` is the training seed s (question order is supplied in s-order by the caller,
     attempt seeds use s, LoRA init uses s through model_factory); every arm of seed s must start from
     the same initial adapter digest, enforced with a registry file on the run volume;
  5. run_id comes from the plan (no September default); adapter_digest comes from rlo.rl.model.
The TRL wiring, GRPOConfig, resume/verify logic and reward centring are September's, byte-for-byte
apart from those edits. This module imports only the standard library at module level.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
from typing import Any, Callable

CHECKPOINT_POSITION = "after_optimizer_update_before_next_rollout"
RECOVERY_SCHEMA_VERSION = 3   # 3: needs_review counter (2026-11-23)
CHECKPOINT_REQUIRED = frozenset({
    "adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt",
    "rng_state.pth", "trainer_state.json", "training_args.bin", "recovery_state.json",
})
# Qwen3-4B: 36 layers x 7 projections x (lora_A, lora_B) = 504 LoRA tensors.
EXPECTED_ADAPTER_TENSORS = 504
DEFAULT_GENERATIONS_PER_QUESTION = 8
DEFAULT_QUESTIONS_PER_BATCH = 8
DEFAULT_UPDATES_PER_ARM = 30
MAX_ACTION_TOKENS = 4096
CONTEXT_LIMIT = 16384
GROUP_SUM_TOLERANCE = 1e-9
# needs_review counts as not correct and never toward the pause rule (user decision 2026-11-23); only judge
# failures (status "failed": error, timeout, unreadable reply) are null rewards.
VERDICT_REWARD = {"correct": 1.0, "incorrect": 0.0, "needs_review": 0.0}
STATS_KEYS = ("groups", "all_correct", "all_wrong", "mixed", "dropped_cases",
              "zero_signal_groups", "resolved_cases", "raw_mean_reward", "needs_review")
COUNTER_KEYS = ("rollouts", "batches", "groups", "all_correct", "all_wrong", "mixed",
                "dropped_cases", "zero_signal_groups", "resolved_cases", "nonzero_gradient_steps", "needs_review")


@dataclass
class JudgeCase:
    """Judged case: only question, reference answer/aliases and candidate answer (never the arm)."""
    id: str
    question: str
    reference_answer: str
    reference_aliases: list[str]
    candidate_answer: str


def _judge_case_type():
    return JudgeCase


# --------------------------------------------------------------------------- pure math

def _is_binary_reward(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value in (0, 1)


def center_group_rewards(rewards: list[float | None], generations: int) -> tuple[list[float], dict]:
    """Per group of `generations`: resolved R = non-None. If len(R) >= 2: r'_i = r_i - mean(R) for resolved,
    0.0 for None. Else all 0.0. Returns centred list and stats {groups, all_correct, all_wrong, mixed,
    dropped_cases, zero_signal_groups, resolved_cases, raw_mean_reward}. Group sums must be 0 within 1e-9 (assert).

    Classification (all_correct / all_wrong / mixed) is over the resolved subset of each group; a group
    with no resolved case is counted in none of the three. `zero_signal_groups` counts groups whose
    centred vector is entirely zero (fewer than two resolved, or uniform resolved rewards).
    `raw_mean_reward` is the mean over resolved cases, None when nothing resolved.
    """
    if type(generations) is not int or generations < 2:
        raise ValueError("Group size must be an integer of at least two")
    if not isinstance(rewards, list) or not rewards or len(rewards) % generations:
        raise ValueError("Rewards must contain complete question groups")
    for value in rewards:
        if value is not None and not _is_binary_reward(value):
            raise ValueError("Training rewards must be 1.0, 0.0 or None (unresolved)")
    centred: list[float] = []
    stats = {key: 0 for key in STATS_KEYS}
    resolved_sum = 0.0
    for offset in range(0, len(rewards), generations):
        group = rewards[offset:offset + generations]
        resolved = [float(value) for value in group if value is not None]
        stats["groups"] += 1
        stats["dropped_cases"] += len(group) - len(resolved)
        stats["resolved_cases"] += len(resolved)
        resolved_sum += sum(resolved)
        if resolved:
            if all(value == 1.0 for value in resolved):
                stats["all_correct"] += 1
            elif all(value == 0.0 for value in resolved):
                stats["all_wrong"] += 1
            else:
                stats["mixed"] += 1
        if len(resolved) >= 2:
            mean = sum(resolved) / len(resolved)
            group_centred = [0.0 if value is None else float(value) - mean for value in group]
        else:
            group_centred = [0.0] * len(group)
        assert abs(sum(group_centred)) <= GROUP_SUM_TOLERANCE, "Centred group rewards must sum to zero"
        if all(value == 0.0 for value in group_centred):
            stats["zero_signal_groups"] += 1
        centred.extend(group_centred)
    stats["raw_mean_reward"] = (resolved_sum / stats["resolved_cases"]) if stats["resolved_cases"] else None
    return centred, stats


def assert_group_sums_zero(centred: list[float], generations: int) -> None:
    """Audit helper used before each optimizer step; raises instead of asserting so -O cannot disable it."""
    if not centred or len(centred) % generations:
        raise RuntimeError("Centred rewards do not form complete groups")
    for offset in range(0, len(centred), generations):
        total = sum(centred[offset:offset + generations])
        if not math.isfinite(total) or abs(total) > GROUP_SUM_TOLERANCE:
            raise RuntimeError("A centred reward group does not sum to zero before the optimizer step")


def precomputed_centered_reward(precomputed_reward: list[float], **kwargs) -> list[float]:
    """TRL reward function. Accepts only finite floats in [-1, 1]; never grades, never fills None."""
    if not isinstance(precomputed_reward, list) or not precomputed_reward:
        raise ValueError("Centred rewards missing for this generation batch")
    for value in precomputed_reward:
        if type(value) not in (int, float) or not math.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("Centred reward must be a finite float in [-1, 1]; pause instead of guessing")
    return [float(value) for value in precomputed_reward]


# --------------------------------------------------------------------------- plan / sizes

def plan_training_sizes(plan: dict) -> dict:
    """Derive frozen trainer sizes from the plan; defaults 8 generations, 8 questions, 30 updates."""
    training = plan.get("training", {}) if isinstance(plan, dict) else {}
    if not isinstance(training, dict):
        raise ValueError("plan.training must be an object")
    generations = training.get("generations_per_question", DEFAULT_GENERATIONS_PER_QUESTION)
    questions_per_batch = training.get("questions_per_batch", DEFAULT_QUESTIONS_PER_BATCH)
    updates = training.get("updates_per_arm", DEFAULT_UPDATES_PER_ARM)
    for name, value in (("generations_per_question", generations),
                        ("questions_per_batch", questions_per_batch), ("updates_per_arm", updates)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"plan.training.{name} must be a positive integer")
    if generations < 2:
        raise ValueError("generations_per_question must be at least two for group advantages")
    learning_rate = training.get("learning_rate", 1e-5)
    temperature = training.get("temperature", 1.0)
    for name, value in (("learning_rate", learning_rate), ("temperature", temperature)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"plan.training.{name} must be finite and positive")
    limits = plan.get("limits", {}) if isinstance(plan, dict) else {}
    max_action_tokens = limits.get("generated_tokens_per_attempt", MAX_ACTION_TOKENS)
    context_limit = limits.get("context_tokens", CONTEXT_LIMIT)
    generation_batch_size = questions_per_batch * generations
    return {
        "generations_per_question": generations,
        "questions_per_batch": questions_per_batch,
        "updates_per_arm": updates,
        "generation_batch_size": generation_batch_size,
        "expected_rollouts": generation_batch_size * updates,
        "expected_questions": questions_per_batch * updates,
        "learning_rate": float(learning_rate),
        "temperature": float(temperature),
        "max_action_tokens": max_action_tokens,
        "context_limit": context_limit,
        "max_null_rewards_per_update": training.get("max_null_rewards_per_update", 3),
    }


def validate_training_questions(questions: list[dict], sizes: dict) -> None:
    required = ("id", "dataset", "question", "reference_answer")
    if not isinstance(questions, list) or len(questions) != sizes["expected_questions"]:
        raise ValueError("Question count does not match questions_per_batch * updates_per_arm")
    for row in questions:
        if not isinstance(row, dict):
            raise ValueError("Training rows must be objects")
        if any(not isinstance(row.get(key), str) or not row[key] for key in required):
            raise ValueError("Every training row needs nonempty id, dataset, question and reference_answer")
        aliases = row.get("reference_aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            raise ValueError("reference_aliases must be a list of strings")
    if len({row["id"] for row in questions}) != len(questions):
        raise ValueError("Duplicate question IDs are not allowed")
    if len({row["question"] for row in questions}) != len(questions):
        raise ValueError("Duplicate question text would make the prompt mapping ambiguous")


def with_reference_answers(questions: list[dict], gold: dict | None) -> list[dict]:
    """Attach `reference_answer` / `reference_aliases` from the core.load_rows gold mapping.

    `questions` are model-input rows `{dataset, id, question}` (extra keys tolerated); `gold` maps
    `(dataset, id)` to `{answer, answer_aliases, ...}`. Rows are copied, never mutated, so the
    answer never reaches the rollout runner's prompt (it reads only `question`). With `gold=None`
    the rows must already carry the reference fields. A row whose own reference disagrees with
    the gold entry is rejected rather than silently overridden.
    """
    if gold is None:
        return list(questions)
    if not isinstance(gold, dict):
        raise ValueError("gold must map (dataset, id) to answer entries")
    merged = []
    for row in questions:
        if not isinstance(row, dict):
            raise ValueError("Training rows must be objects")
        entry = gold.get((row.get("dataset"), row.get("id")))
        if not isinstance(entry, dict) or not isinstance(entry.get("answer"), str):
            raise ValueError("Training row has no gold answer entry")
        aliases = entry.get("answer_aliases")
        if aliases is None:
            aliases = entry.get("aliases") or []
        if "reference_answer" in row and row["reference_answer"] != entry["answer"]:
            raise ValueError("Training row reference disagrees with the gold answer")
        merged.append({**row, "reference_answer": entry["answer"], "reference_aliases": list(aliases)})
    return merged


# --------------------------------------------------------------------------- rollout assembly

def attempt_seed(seed: int, batch_index: int, question_id: str, attempt_number: int) -> int:
    """Independent of provider and wall clock; every arm gets the same seed schedule (v1 rule)."""
    material = f"{seed}:{batch_index}:{question_id}:{attempt_number}"
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:4], "big")


def attempt_id_for(provider: str, question_id: str, attempt_number: int) -> str:
    return f"train:{provider}:{question_id}:{attempt_number}"


def validate_prompt_groups(prompts: list[str], expected_questions: list[str], generations: int) -> None:
    """TRL RepeatSampler repeats each question `generations` times; we return one rollout per prompt."""
    expected = [question for question in expected_questions for _ in range(generations)]
    if list(prompts) != expected:
        raise ValueError("TRL prompt order/group count differs from the one-rollout-per-prompt contract")


def validate_rollout_tokens(result: dict, max_action_tokens: int, context_limit: int) -> None:
    required = ("prompt_ids", "completion_ids", "action_mask")
    if not isinstance(result, dict) or any(key not in result for key in required):
        raise ValueError("Rollout lacks required token or action-mask fields")
    for field in ("prompt_ids", "completion_ids"):
        ids = result[field]
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"Invalid or empty token IDs: {field}")
    mask = result["action_mask"]
    if not isinstance(mask, list) or len(mask) != len(result["completion_ids"]):
        raise ValueError("Action mask must align exactly with completion IDs")
    if any(type(value) is not int or value not in (0, 1) for value in mask):
        raise ValueError("Action mask must use integer 1 for model actions and 0 for environment tokens")
    if not 0 < sum(mask) <= max_action_tokens:
        raise ValueError("No model actions or action allowance exceeded")
    if len(result["prompt_ids"]) + len(result["completion_ids"]) > context_limit:
        raise ValueError("Rollout exceeds context; do not silently truncate or replace it")
    if not isinstance(result.get("status"), str) or not isinstance(result.get("answer"), str):
        raise ValueError("Rollout must report a string status and answer")


def rewards_from_judge(results: list[dict], judge_results: list[Any], attempt_ids: list[str]) -> list[float | None]:
    """Map JudgeResult rows back onto attempts; unanswered attempts are 0.0 without a judge call."""
    by_case: dict[str, Any] = {}
    for judged in judge_results:
        case_id = getattr(judged, "case_id", None)
        if not isinstance(case_id, str) or case_id in by_case:
            raise ValueError("Judge returned a missing or duplicate case id")
        by_case[case_id] = judged
    rewards: list[float | None] = []
    expected_cases = {attempt_id for attempt_id, result in zip(attempt_ids, results) if result["status"] == "answered"}
    if set(by_case) != expected_cases:
        raise ValueError("Judge results do not cover exactly the answered attempts")
    for attempt_id, result in zip(attempt_ids, results):
        if result["status"] != "answered":
            rewards.append(0.0)
            continue
        judged = by_case[attempt_id]
        verdict = getattr(judged, "verdict", None)
        if getattr(judged, "status", None) == "failed":
            if verdict is not None or getattr(judged, "reward", "missing") is not None:
                raise ValueError("A failed judge call must carry verdict None and reward None")
            rewards.append(None)
            continue
        if verdict not in VERDICT_REWARD:
            raise ValueError("Judge verdict must be correct, incorrect or needs_review")
        expected_reward = VERDICT_REWARD[verdict]
        reward = getattr(judged, "reward", "missing")
        status = getattr(judged, "status", None)
        if reward != expected_reward or status != "graded":
            raise ValueError("Judge reward/status inconsistent with its verdict")
        rewards.append(expected_reward)
    return rewards


def build_rollout_batch(*, prompts: list[str], batch_questions: list[dict], batch_index: int,
                        provider: str, seed: int, sizes: dict, rollout: Callable, model_adapter: Any,
                        judge: Any, ledger: Any, log: Any, judge_case_type: Any = None,
                        pause_dir: Path | None = None) -> dict:
    """Generate one rollout per prompt, grade answered ones, centre rewards, log the group summary.

    Pure with respect to TRL: callers supply the runner (`rollout(row, model_adapter, attempt_id, seed)`
    with src/rl_search/rollout_002.RolloutRunner's signature and result keys), the judge
    (`judge.grade(cases, batch_id=..., purpose="training")`), and the trace (`log.write(name, **fields)`).
    Returns the TRL rollout dict with centred rewards under `precomputed_reward` plus the stats.
    """
    generations = sizes["generations_per_question"]
    if len(batch_questions) != sizes["questions_per_batch"]:
        raise ValueError("Batch does not contain questions_per_batch questions")
    validate_prompt_groups(prompts, [row["question"] for row in batch_questions], generations)
    case_type = judge_case_type or _judge_case_type()
    checker = getattr(ledger, "check", None) if ledger is not None else None
    started = time.monotonic()
    results, attempt_ids, question_ids = [], [], []
    for index in range(len(prompts)):
        if callable(checker):
            checker()  # provider caps / deadline; raises instead of generating
        row = batch_questions[index // generations]
        attempt_number = index % generations
        attempt_id = attempt_id_for(provider, row["id"], attempt_number)
        result = rollout(row, model_adapter, attempt_id, attempt_seed(seed, batch_index, row["id"], attempt_number))
        validate_rollout_tokens(result, sizes["max_action_tokens"], sizes["context_limit"])
        if attempt_number and result["prompt_ids"] != results[-1]["prompt_ids"]:
            raise ValueError("Attempts in one reward group received different initial prompts")
        results.append(result)
        attempt_ids.append(attempt_id)
        question_ids.append(row["id"])
    cases = []
    for row_index, row in enumerate(batch_questions):
        for attempt_number in range(generations):
            position = row_index * generations + attempt_number
            result = results[position]
            if result["status"] != "answered":
                continue
            cases.append(case_type(id=attempt_ids[position], question=row["question"],
                                   reference_answer=row["reference_answer"],
                                   reference_aliases=list(row.get("reference_aliases", [])),
                                   candidate_answer=result["answer"]))
    batch_id = f"{provider}:train:{batch_index:03d}"
    judge_results = judge.grade(cases, batch_id=batch_id, purpose="training") if cases else []
    if not isinstance(judge_results, list):
        raise ValueError("judge.grade must return a list of JudgeResult")
    raw_rewards = rewards_from_judge(results, judge_results, attempt_ids)
    gradings = [{"attempt_id": judged.case_id, "verdict": judged.verdict, "status": judged.status,
                 "request_sha256": getattr(judged, "request_sha256", None)} for judged in judge_results]
    needs_review = sum(g["verdict"] == "needs_review" for g in gradings)
    nulls = sum(value is None for value in raw_rewards)   # judge failures only
    if nulls > sizes["max_null_rewards_per_update"]:
        persist_paused_batch(pause_dir, batch_index=batch_index, provider=provider, results=results,
                             attempt_ids=attempt_ids, question_ids=question_ids, raw_rewards=raw_rewards,
                             gradings=gradings, cases=[asdict(case) if is_dataclass(case) else dict(case.__dict__)
                                                       for case in cases])
        log.write("training_paused", provider=provider, batch_index=batch_index, null_rewards=nulls,
                  failed=sum(g["status"] == "failed" for g in gradings), needs_review=needs_review)
        raise PauseRun(f"{nulls} null rewards in update {batch_index + 1}; batch persisted, awaiting resolution")
    centred, stats = center_group_rewards(raw_rewards, generations)
    stats["needs_review"] = needs_review
    log.write("training_group_summary", provider=provider, batch_index=batch_index, batch_id=batch_id,
              stats=dict(stats), raw_rewards=list(raw_rewards), centered_rewards=list(centred),
              question_ids=question_ids, attempt_ids=attempt_ids, gradings=gradings,
              unanswered_attempts=sum(result["status"] != "answered" for result in results),
              judge_cases=len(cases), rollout_statuses=[result["status"] for result in results],
              policy_action_tokens=sum(sum(result["action_mask"]) for result in results),
              environment_tokens=sum(result["action_mask"].count(0) for result in results),
              generation_seconds=time.monotonic() - started)
    return {
        "prompt_ids": [result["prompt_ids"] for result in results],
        "completion_ids": [result["completion_ids"] for result in results],
        "env_mask": [result["action_mask"] for result in results],
        "logprobs": None,
        "precomputed_reward": centred,
        "_stats": stats,
        "_raw_rewards": raw_rewards,
    }


# --------------------------------------------------------------------------- durable cursor

# --------------------------------------------------------------------------- RLO-252 additions

ARMS = ("exa", "serper", "perplexity", "keenable", "parallel", "no_search", "offline_pool")
PAUSE_ACTIONS = ("accept_nulls", "regrade_failed")


class PauseRun(RuntimeError):
    """Raised before an optimizer step when an update has too many null rewards (decision 11)."""


def paused_batch_path(pause_dir: Path, batch_index: int) -> Path:
    return Path(pause_dir) / f"batch-{batch_index:03d}.json"


def persist_paused_batch(pause_dir: Path | None, *, batch_index: int, provider: str, results: list[dict],
                         attempt_ids: list[str], question_ids: list[str], raw_rewards: list,
                         gradings: list[dict], cases: list[dict]) -> Path:
    if pause_dir is None:
        raise PauseRun("Pause requested but no pause directory was given")
    pause_dir = Path(pause_dir)
    pause_dir.mkdir(parents=True, exist_ok=True)
    target = paused_batch_path(pause_dir, batch_index)
    payload = {"batch_index": batch_index, "provider": provider, "results": results, "attempt_ids": attempt_ids,
               "question_ids": question_ids, "raw_rewards": raw_rewards, "gradings": gradings, "cases": cases}
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, target)
    return target


def resume_paused_batch(pause_dir: Path, *, batch_index: int, judge: Any, sizes: dict, provider: str,
                        log: Any) -> dict | None:
    """Reuse a persisted paused batch (never regenerate it). Needs batch-NNN.resolution.json with
    {"action": "accept_nulls" | "regrade_failed"}; without it the run pauses again."""
    target = paused_batch_path(pause_dir, batch_index)
    if not target.is_file():
        return None
    resolution = _read_json(target.with_name(target.stem + ".resolution.json"))
    if not isinstance(resolution, dict) or resolution.get("action") not in PAUSE_ACTIONS:
        raise PauseRun(f"Update {batch_index + 1} is paused; write {target.stem}.resolution.json to continue")
    batch = _read_json(target)
    if not isinstance(batch, dict) or batch.get("batch_index") != batch_index or batch.get("provider") != provider:
        raise RuntimeError("Paused batch file does not belong to this arm/update")
    raw_rewards = list(batch["raw_rewards"])
    gradings = list(batch["gradings"])
    if resolution["action"] == "regrade_failed":
        failed = [g["attempt_id"] for g in gradings if g["status"] == "failed"]
        if failed:
            by_id = {case["id"]: case for case in batch["cases"]}
            regraded = judge.grade([JudgeCase(**by_id[cid]) for cid in failed],
                                   batch_id=f"{provider}:train:{batch_index:03d}:regrade", purpose="training")
            new = {r.case_id: r for r in regraded}
            for i, attempt_id in enumerate(batch["attempt_ids"]):
                if attempt_id in new:
                    r = new[attempt_id]
                    raw_rewards[i] = None if r.status == "failed" else VERDICT_REWARD[r.verdict]
            gradings = [({"attempt_id": g["attempt_id"], "verdict": new[g["attempt_id"]].verdict,
                          "status": new[g["attempt_id"]].status,
                          "request_sha256": getattr(new[g["attempt_id"]], "request_sha256", None)}
                         if g["attempt_id"] in new else g) for g in gradings]
        nulls = sum(value is None for value in raw_rewards)
        if nulls > sizes["max_null_rewards_per_update"]:
            batch.update({"raw_rewards": raw_rewards, "gradings": gradings})
            target.write_text(json.dumps(batch))
            log.write("training_paused", provider=provider, batch_index=batch_index, null_rewards=nulls,
                      after="regrade_failed")
            raise PauseRun(f"{nulls} null rewards remain in update {batch_index + 1} after regrading")
    centred, stats = center_group_rewards(raw_rewards, sizes["generations_per_question"])
    stats["needs_review"] = sum(g.get("verdict") == "needs_review" for g in gradings)
    results = batch["results"]
    log.write("training_paused_batch_resumed", provider=provider, batch_index=batch_index,
              action=resolution["action"], null_rewards=sum(v is None for v in raw_rewards), stats=dict(stats))
    return {"prompt_ids": [r["prompt_ids"] for r in results], "completion_ids": [r["completion_ids"] for r in results],
            "env_mask": [r["action_mask"] for r in results], "logprobs": None, "precomputed_reward": centred,
            "_stats": stats, "_raw_rewards": raw_rewards}


def check_seed_registry(registry_dir: Path | None, *, seed: int, initial_digest: str, provider: str, log: Any) -> None:
    """Every arm trained with seed s must start from the same LoRA initialization (paired design)."""
    if registry_dir is None:
        return
    registry_dir = Path(registry_dir)
    registry_dir.mkdir(parents=True, exist_ok=True)
    path = registry_dir / f"seed-{seed}.initial_adapter_sha256"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        recorded = path.read_text().split()[0]
        if recorded != initial_digest:
            raise RuntimeError("Arms of the same seed must start from the same LoRA initialization") from None
        log.write("seed_registry_match", seed=seed, provider=provider, initial_adapter_sha256=initial_digest)
        return
    with os.fdopen(fd, "w") as handle:
        handle.write(f"{initial_digest} {provider}\n")
    log.write("seed_registry_created", seed=seed, provider=provider, initial_adapter_sha256=initial_digest)


def recovery_payload(*, run_id: str, provider: str, optimizer_steps: int, fresh_optimizer_steps: list[int],
                     restored_optimizer_steps: int, counters: dict, adapter_sha256: str,
                     mean_raw_reward_per_update: list, resumed_from: str | None) -> dict:
    """recovery_state.json body: the 025 DurableCursor fields plus v2 reward-curve bookkeeping."""
    return {"schema_version": RECOVERY_SCHEMA_VERSION, "logical_run_id": run_id, "provider": provider,
            "optimizer_steps": optimizer_steps, "fresh_optimizer_steps": list(fresh_optimizer_steps),
            "restored_optimizer_steps": restored_optimizer_steps, "counters": dict(counters),
            "adapter_sha256": adapter_sha256, "checkpoint_position": CHECKPOINT_POSITION,
            "pending_rollouts_at_checkpoint": 0,
            "mean_raw_reward_per_update": list(mean_raw_reward_per_update),
            "resumed_from_checkpoint": resumed_from}


def write_recovery_state(target: Path, payload: dict) -> None:
    """Create-only, fsynced; a checkpoint without this file is an interrupted save and is never resumed."""
    target = Path(target)
    with target.open("x") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def select_resume_checkpoint(checkpoint_dir: Path) -> Path | None:
    """Highest `checkpoint-N` under `checkpoint_dir` whose files and recovery_state.json are complete.

    Directories lacking recovery_state.json (interrupted save), with a foreign checkpoint position, a
    step mismatch, or pending rollouts are ignored. Returns None when nothing is resumable.
    """
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in root.iterdir():
        name = child.name
        if not name.startswith("checkpoint-") or child.is_symlink() or not child.is_dir():
            continue
        suffix = name[len("checkpoint-"):]
        if not suffix.isdigit() or suffix != str(int(suffix)) or int(suffix) < 1:
            continue
        step = int(suffix)
        if any((child / member).is_symlink() or not (child / member).is_file() for member in CHECKPOINT_REQUIRED):
            continue
        recovery = _read_json(child / "recovery_state.json")
        if (not isinstance(recovery, dict) or recovery.get("checkpoint_position") != CHECKPOINT_POSITION
                or recovery.get("optimizer_steps") != step or recovery.get("pending_rollouts_at_checkpoint") != 0
                or recovery.get("schema_version") != RECOVERY_SCHEMA_VERSION):
            continue
        candidates.append((step, child))
    if not candidates:
        return None
    return max(candidates)[1]


def verify_checkpoint(checkpoint_dir: Path, *, provider: str, run_id: str, sizes: dict,
                      tensor_digest: Callable[[Path], str] | None = None) -> dict:
    """Adapted from training_resume.verify_checkpoint without the 009 restore binding.

    Checks file inventory (no symlinks), trainer cursor, recovery_state consistency with the frozen sizes
    and that the saved adapter tensors hash to the recorded digest. Never deserializes pickles.
    Returns the recovery_state dict.
    """
    path = Path(checkpoint_dir)
    if path.is_symlink() or not path.is_dir() or not path.name.startswith("checkpoint-"):
        raise ValueError("An explicit per-arm checkpoint directory is required")
    suffix = path.name[len("checkpoint-"):]
    if not suffix.isdigit():
        raise ValueError("Checkpoint directory name must carry its optimizer step")
    step = int(suffix)
    for member in sorted(CHECKPOINT_REQUIRED):
        file = path / member
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Checkpoint file missing or symlinked: {member}")
    trainer_state = _read_json(path / "trainer_state.json")
    if (not isinstance(trainer_state, dict) or trainer_state.get("global_step") != step
            or trainer_state.get("max_steps") != sizes["updates_per_arm"]):
        raise ValueError("Checkpoint trainer cursor differs from the checkpoint step or frozen max_steps")
    recovery = _read_json(path / "recovery_state.json")
    if not isinstance(recovery, dict):
        raise ValueError("Checkpoint application state unreadable")
    if (recovery.get("schema_version") != RECOVERY_SCHEMA_VERSION or recovery.get("logical_run_id") != run_id
            or recovery.get("provider") != provider or recovery.get("optimizer_steps") != step
            or recovery.get("checkpoint_position") != CHECKPOINT_POSITION
            or recovery.get("pending_rollouts_at_checkpoint") != 0):
        raise ValueError("Checkpoint application state differs from this arm")
    counters = recovery.get("counters")
    if (not isinstance(counters, dict) or set(counters) != set(COUNTER_KEYS)
            or any(type(value) is not int or value < 0 for value in counters.values())
            or counters["batches"] != step or counters["rollouts"] != step * sizes["generation_batch_size"]
            or counters["groups"] != step * sizes["questions_per_batch"]
            or counters["nonzero_gradient_steps"] > step
            or counters["all_correct"] + counters["all_wrong"] + counters["mixed"] > counters["groups"]
            or counters["dropped_cases"] + counters["resolved_cases"] != counters["rollouts"]):
        raise ValueError("Checkpoint counters differ from a complete optimizer boundary")
    restored = recovery.get("restored_optimizer_steps")
    if (type(restored) is not int or not 0 <= restored <= step
            or recovery.get("fresh_optimizer_steps") != list(range(restored + 1, step + 1))):
        raise ValueError("Checkpoint update provenance differs")
    curve = recovery.get("mean_raw_reward_per_update")
    if not isinstance(curve, list) or len(curve) != step:
        raise ValueError("Checkpoint reward curve length differs from its optimizer steps")
    if not _hex64(recovery.get("adapter_sha256")):
        raise ValueError("Checkpoint must bind its saved adapter digest")
    digest_function = tensor_digest or checkpoint_tensor_digest
    if digest_function(path) != recovery["adapter_sha256"]:
        raise ValueError("Checkpoint adapter tensor digest differs from the application state")
    return recovery


def checkpoint_tensor_digest(checkpoint_dir: Path, expected_tensors: int = EXPECTED_ADAPTER_TENSORS) -> str:
    """Same canonical LoRA digest as rl_search.model.adapter_digest, from safetensors bytes (stdlib only)."""
    path = Path(checkpoint_dir) / "adapter_model.safetensors"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < header_size <= 8 * 1024 * 1024:
            raise ValueError("Invalid adapter safetensors header")
        header = json.loads(stream.read(header_size))
        data_start = 8 + header_size
        names = [name for name in header if name != "__metadata__"]
        if len(names) != expected_tensors:
            raise ValueError("Checkpoint adapter tensor allocation differs")
        for name in sorted(names):
            meta = header[name]
            if (meta.get("dtype") != "F32" or not isinstance(meta.get("shape"), list)
                    or not name.endswith((".lora_A.weight", ".lora_B.weight"))):
                raise ValueError("Checkpoint adapter format differs from the frozen LoRA recipe")
            start, end = meta["data_offsets"]
            if (type(start) is not int or type(end) is not int or start < 0
                    or end - start != math.prod(meta["shape"]) * 4):
                raise ValueError("Invalid checkpoint tensor offsets")
            parameter_name = name[:-len(".weight")] + ".default.weight"
            digest.update(json.dumps([parameter_name, meta["shape"], "torch.float32"]).encode())
            stream.seek(data_start + start)
            payload = stream.read(end - start)
            if len(payload) != end - start:
                raise ValueError("Checkpoint tensor payload truncated")
            digest.update(payload)
    return digest.hexdigest()


def verify_restored_rng(checkpoint_dir: Path) -> None:
    """Fail closed if the pinned loader silently failed to restore any RNG state (copied from 025)."""
    import random
    import numpy as np
    import torch
    from transformers.trainer_pt_utils import safe_globals
    with safe_globals():
        expected = torch.load(Path(checkpoint_dir) / "rng_state.pth", weights_only=True)
    if not isinstance(expected, dict) or set(expected) != {"python", "numpy", "cpu", "cuda"}:
        raise RuntimeError("Checkpoint RNG state must contain the four single-GPU generators")
    actual_numpy = np.random.get_state()
    expected_numpy = expected["numpy"]
    if (random.getstate() != expected["python"]
            or len(actual_numpy) != len(expected_numpy)
            or actual_numpy[0] != expected_numpy[0]
            or not np.array_equal(actual_numpy[1], expected_numpy[1])
            or actual_numpy[2:] != expected_numpy[2:]
            or not torch.equal(torch.random.get_rng_state(), expected["cpu"])
            or not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or not torch.equal(torch.cuda.random.get_rng_state(), expected["cuda"])):
        raise RuntimeError("Restored RNG states differ from the verified checkpoint")


def resume_plan(trl_output_dir: Path, resume: bool) -> tuple[Path | None, int]:
    """(checkpoint path, restored optimizer steps); (None, 0) when starting fresh."""
    if not resume:
        return None, 0
    selected = select_resume_checkpoint(trl_output_dir)
    if selected is None:
        return None, 0
    return selected, int(selected.name[len("checkpoint-"):])


def _adapter_digest_function() -> Callable[[Any], str]:
    from rlo.rl.model import adapter_digest
    return adapter_digest


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- train_arm

def train_arm(*, plan: dict, provider: str, questions: list[dict], model_factory: Callable[..., Any],
              rollout_factory: Callable[[str, str], Callable], judge: Any, ledger: Any, log: Any,
              checkpoint_dir: Path, resume: bool = True, seed: int, gold: dict | None = None,
              seed_registry_dir: Path | None = None) -> dict:
    """Train one arm with TRL GRPOTrainer; auto-resume from the last complete checkpoint.

    `checkpoint_dir` is the arm root: TRL writes `checkpoints/checkpoint-N/`, this module writes
    `training_config.json`, `initial_adapter/`, `final_adapter/`, `training_summary.json`.
    Shared factory conventions (CONTRACTS.md "Trainer interface"; the runner and controller supply
    exactly these shapes):
      `model_factory(adapter_path=None, trainable=True)` returns a LocalQwenModel-like object
      (`.model`, `.tokenizer`, `.temperature`, `.context_limit`, `.spec`) with a freshly
      initialized common LoRA adapter (evaluators call it with `trainable=False`).
      `rollout_factory(provider, checkpoint_label)` with `checkpoint_label = f"trained-{provider}"`
      returns `collect(row, model_adapter, attempt_id, seed)` (RolloutRunner's call signature);
      the controller wraps it so its deadline guard runs at every update boundary.
    `questions` are the core.load_rows model-input rows in training order; `gold` is the matching
    answer mapping keyed by `(dataset, id)` (`with_reference_answers`); without `gold` the rows must
    carry `reference_answer` / `reference_aliases` themselves.
    `judge.grade(cases, batch_id=, purpose="training")`, `ledger.check()` (optional), `log.write(event, **fields)`.
    Rollouts generated after the last complete checkpoint whose update never finished are discarded:
    generation for that update is re-run from the restored state; nothing is replayed by hand.
    """
    if provider not in ARMS:
        raise ValueError("Unknown training arm")
    sizes = plan_training_sizes(plan)
    questions = with_reference_answers(questions, gold)
    validate_training_questions(questions, sizes)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    run_id = plan.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("plan.run_id is required")
    arm_root = Path(checkpoint_dir)
    trl_output_dir = arm_root / "checkpoints"
    summary_path = arm_root / "training_summary.json"
    existing_summary = _read_json(summary_path)
    if (isinstance(existing_summary, dict) and existing_summary.get("provider") == provider
            and existing_summary.get("optimizer_steps") == sizes["updates_per_arm"]
            and (arm_root / "final_adapter" / "adapter_model.safetensors").is_file()):
        log.write("training_already_complete", provider=provider, optimizer_steps=sizes["updates_per_arm"],
                  final_adapter_sha256=existing_summary.get("final_adapter_sha256"))
        return {**existing_summary, "already_complete": True}
    resume_from, restored_steps = resume_plan(trl_output_dir, resume)
    return _train_arm_with_trl(plan=plan, provider=provider, questions=questions, model_factory=model_factory,
                               rollout_factory=rollout_factory, judge=judge, ledger=ledger, log=log,
                               arm_root=arm_root, trl_output_dir=trl_output_dir, sizes=sizes, seed=seed,
                               run_id=run_id, resume_from=resume_from, restored_steps=restored_steps,
                               seed_registry_dir=seed_registry_dir)


def gpu_peak_memory_and_reset(torch_module) -> dict | None:
    """Peak PyTorch GPU memory (GiB) since the last call, then reset the peak counters, so each
    update_completed event carries that update's peak (generation, judging and the gradient step). None on CPU."""
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        return None
    gib = 2 ** 30
    out = {"allocated_gib": round(cuda.max_memory_allocated() / gib, 2),
           "reserved_gib": round(cuda.max_memory_reserved() / gib, 2)}
    cuda.reset_peak_memory_stats()
    return out


def _train_arm_with_trl(*, plan, provider, questions, model_factory, rollout_factory, judge, ledger, log,
                        arm_root: Path, trl_output_dir: Path, sizes: dict, seed: int, run_id: str,
                        resume_from: Path | None, restored_steps: int, seed_registry_dir: Path | None = None) -> dict:
    """Everything that touches torch / trl / transformers lives here."""
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    adapter_digest = _adapter_digest_function()
    generations = sizes["generations_per_question"]
    questions_per_batch = sizes["questions_per_batch"]
    updates = sizes["updates_per_arm"]
    generation_batch_size = sizes["generation_batch_size"]

    recovery_source: dict | None = None
    if resume_from is not None:
        recovery_source = verify_checkpoint(resume_from, provider=provider, run_id=run_id, sizes=sizes)
        expected_resume_digest = recovery_source["adapter_sha256"]
    else:
        expected_resume_digest = None

    model_adapter = model_factory(adapter_path=None, trainable=True)
    if model_adapter.temperature != sizes["temperature"]:
        raise ValueError("Generation and training temperature must match")
    if model_adapter.context_limit != sizes["context_limit"]:
        raise ValueError("Unexpected model context limit")
    rollout = rollout_factory(provider, f"trained-{provider}")
    if not callable(rollout):
        raise ValueError("rollout_factory(provider, checkpoint_label) must return a callable collector")
    initial_digest = adapter_digest(model_adapter.model)
    check_seed_registry(seed_registry_dir, seed=seed, initial_digest=initial_digest, provider=provider, log=log)

    arm_root.mkdir(parents=True, exist_ok=True)
    config_path = arm_root / "training_config.json"
    config_payload = {"run_id": run_id, "provider": provider, "sizes": sizes, "seed": seed,
                      "frozen": {"loss_type": "dr_grpo", "scale_rewards": "none", "beta": 0.0, "epsilon": 0.2,
                                 "max_grad_norm": 1.0, "optim": "adamw_torch", "lora": "r32_alpha64_7proj"},
                      "checkpoint_retention": {"save_steps": 1, "save_total_limit": 2},
                      "initial_adapter_sha256": initial_digest,
                      "question_ids": [row["id"] for row in questions],
                      "model": asdict(spec) if is_dataclass(spec := getattr(model_adapter, "spec", None)) else None}
    if config_path.exists():
        previous = _read_json(config_path)
        if not isinstance(previous, dict) or previous.get("initial_adapter_sha256") != initial_digest \
                or previous.get("question_ids") != config_payload["question_ids"] \
                or previous.get("sizes") != sizes or previous.get("seed") != seed:
            raise RuntimeError("Arm directory belongs to a different configuration; refusing to mix runs")
        config_payload = previous
    else:
        if resume_from is not None:
            raise RuntimeError("Checkpoint present without its training_config.json")
        config_path.write_text(json.dumps(config_payload, indent=2, sort_keys=True) + "\n")
        model_adapter.model.save_pretrained(arm_root / "initial_adapter", safe_serialization=True)
    config_sha256 = _sha256_json(config_payload)

    counters = {key: 0 for key in COUNTER_KEYS}
    mean_raw_reward_per_update: list = []
    if recovery_source is not None:
        counters.update(recovery_source["counters"])
        mean_raw_reward_per_update.extend(recovery_source["mean_raw_reward_per_update"])
    fresh_optimizer_steps: list[int] = []
    saves: list[int] = []
    restored: set[str] = set()
    pending: dict[str, Any] = {"batch": None}

    class AuditCallback(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            if resume_from is not None and restored != {"model", "optimizer_scheduler", "rng"}:
                raise RuntimeError("Checkpoint components not all restored before training")
            if state.global_step != restored_steps + len(fresh_optimizer_steps):
                raise RuntimeError("Optimizer cursor differs from the recorded update sequence")

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            batch = pending["batch"]
            if batch is None or batch["batch_index"] != state.global_step:
                raise RuntimeError("Optimizer step without a matching graded generation batch")
            assert_group_sums_zero(batch["centred"], generations)
            squared = 0.0
            for parameter in model.parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    gradient = parameter.grad.detach().float()
                    if not torch.isfinite(gradient).all().item():
                        raise FloatingPointError("Nonfinite adapter gradient; run paused")
                    squared += gradient.square().sum().item()
            norm = math.sqrt(squared)
            batch["gradient_norm_after_clip"] = norm
            counters["nonzero_gradient_steps"] += int(norm > 0)
            log.write("pre_optimizer_gradient", provider=provider, optimizer_step=state.global_step + 1,
                      gradient_norm_after_clip=norm)

        def on_step_end(self, args, state, control, **kwargs):
            batch = pending["batch"]
            if batch is None or batch["batch_index"] != state.global_step - 1:
                raise RuntimeError("Optimizer step completed without its generation batch")
            fresh_optimizer_steps.append(state.global_step)
            if fresh_optimizer_steps != list(range(restored_steps + 1, state.global_step + 1)):
                raise RuntimeError("Optimizer step repeated or skipped")
            for key in ("groups", "all_correct", "all_wrong", "mixed", "dropped_cases",
                        "zero_signal_groups", "resolved_cases", "needs_review"):
                counters[key] += batch["stats"][key]
            counters["batches"] += 1
            counters["rollouts"] += generation_batch_size
            mean_raw_reward_per_update.append(batch["stats"]["raw_mean_reward"])
            pending["batch"] = None
            log.write("update_completed", provider=provider, optimizer_step=state.global_step,
                      elapsed_seconds=time.monotonic() - batch["started"], stats=dict(batch["stats"]),
                      gradient_norm_after_clip=batch.get("gradient_norm_after_clip"),
                      fresh_step=len(fresh_optimizer_steps), restored_steps=restored_steps,
                      peak_gpu_memory=gpu_peak_memory_and_reset(torch))

        def on_save(self, args, state, control, **kwargs):
            if (state.global_step != counters["batches"] or pending["batch"] is not None
                    or fresh_optimizer_steps != list(range(restored_steps + 1, state.global_step + 1))):
                raise RuntimeError("Checkpoint save is not at a complete optimizer boundary")
            target = Path(args.output_dir) / f"checkpoint-{state.global_step}" / "recovery_state.json"
            payload = recovery_payload(run_id=run_id, provider=provider, optimizer_steps=state.global_step,
                                       fresh_optimizer_steps=fresh_optimizer_steps,
                                       restored_optimizer_steps=restored_steps, counters=counters,
                                       adapter_sha256=adapter_digest(model_adapter.model),
                                       mean_raw_reward_per_update=mean_raw_reward_per_update,
                                       resumed_from=None if resume_from is None else resume_from.name)
            write_recovery_state(target, payload)
            saves.append(state.global_step)
            log.write("recovery_checkpoint_saved", provider=provider, optimizer_step=state.global_step,
                      adapter_sha256=payload["adapter_sha256"], metadata=str(target.relative_to(arm_root)))

    def rollout_func(prompts: list[str], trainer: Any) -> dict:
        if resume_from is not None and restored != {"model", "optimizer_scheduler", "rng"}:
            raise RuntimeError("Generation preceded complete checkpoint restoration")
        if trainer.accelerator.num_processes != 1:
            raise ValueError("The verified grouping contract supports one process only")
        batch_index = trainer.state.global_step
        if batch_index != counters["batches"] or pending["batch"] is not None:
            raise RuntimeError("Rollout advanced before the preceding update completed")
        if batch_index >= updates:
            raise RuntimeError("Trainer requested rollouts beyond the frozen allocation")
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        if unwrapped is not model_adapter.model:
            raise RuntimeError("Trainer and rollout model identity differ")
        start = batch_index * questions_per_batch
        batch_questions = questions[start:start + questions_per_batch]
        started = time.monotonic()
        resumed = resume_paused_batch(arm_root / "paused", batch_index=batch_index, judge=judge, sizes=sizes,
                                      provider=provider, log=log)
        if resumed is not None:
            assembled = resumed
        else:
            assembled = build_rollout_batch(prompts=prompts, batch_questions=batch_questions, batch_index=batch_index,
                                            provider=provider, seed=seed, sizes=sizes, rollout=rollout,
                                            model_adapter=model_adapter, judge=judge, ledger=ledger, log=log,
                                            pause_dir=arm_root / "paused")
        pending["batch"] = {"batch_index": batch_index, "centred": list(assembled["precomputed_reward"]),
                            "stats": assembled.pop("_stats"), "raw_rewards": assembled.pop("_raw_rewards"),
                            "started": started}
        return assembled

    class ResumingTrainer(GRPOTrainer):
        def _load_from_checkpoint(self, path, model=None):
            verify_checkpoint(path, provider=provider, run_id=run_id, sizes=sizes)
            super()._load_from_checkpoint(path, model)
            actual = adapter_digest(model_adapter.model)
            if actual != expected_resume_digest:
                raise RuntimeError("Restored adapter differs from the verified checkpoint payload")
            restored.add("model")
            log.write("checkpoint_model_restored", provider=provider, adapter_sha256=actual)

        def _load_optimizer_and_scheduler(self, path):
            super()._load_optimizer_and_scheduler(path)
            if self.optimizer is None or self.lr_scheduler is None:
                raise RuntimeError("Checkpoint optimizer or scheduler not restored")
            optimizer_steps = [entry.get("step") for entry in self.optimizer.state.values()]
            if (not optimizer_steps or any(value is None or float(value) != restored_steps for value in optimizer_steps)
                    or self.lr_scheduler.last_epoch != restored_steps):
                raise RuntimeError("Optimizer or scheduler did not restore the checkpoint step")
            restored.add("optimizer_scheduler")

        def _load_rng_state(self, path):
            super()._load_rng_state(path)
            verify_restored_rng(path)
            if (self.state.global_step != restored_steps
                    or self._step != restored_steps * generation_batch_size
                    or self._buffered_inputs is not None):
                raise RuntimeError("Restored trainer cursor or generation buffer differs from the checkpoint")
            restored.add("rng")
            log.write("checkpoint_state_restored", provider=provider, global_step=self.state.global_step,
                      trl_microstep=self._step, components=sorted(restored))

    args = GRPOConfig(
        output_dir=str(trl_output_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=generation_batch_size,
        generation_batch_size=generation_batch_size,
        num_generations=generations,
        max_steps=updates,
        shuffle_dataset=False,
        num_iterations=1,
        loss_type="dr_grpo", scale_rewards="none", beta=0.0,
        epsilon=0.2, temperature=sizes["temperature"], top_p=1.0, top_k=0,
        max_completion_length=sizes["max_action_tokens"],
        mask_truncated_completions=False,
        learning_rate=sizes["learning_rate"],
        lr_scheduler_type="constant", warmup_steps=0, weight_decay=0.0,
        optim="adamw_torch", max_grad_norm=1.0,
        bf16=True, fp16=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        disable_dropout=True, use_cache=False,
        use_vllm=False, use_liger_kernel=False, torch_compile=False,
        seed=seed, data_seed=seed,
        remove_unused_columns=False, dataloader_num_workers=0,
        auto_find_batch_size=False,
        eval_strategy="no", do_eval=False,
        save_strategy="steps", save_steps=1, save_total_limit=2,
        logging_steps=1, logging_first_step=True,
        report_to="none", push_to_hub=False,
        log_completions=False, disable_tqdm=True,
    )
    trainer_class = ResumingTrainer if resume_from is not None else GRPOTrainer
    trainer = trainer_class(
        model=model_adapter.model, processing_class=model_adapter.tokenizer,
        args=args,
        train_dataset=Dataset.from_list([{"prompt": row["question"]} for row in questions]),
        reward_funcs=precomputed_centered_reward,
        rollout_func=rollout_func, callbacks=[AuditCallback()],
    )
    if trainer.accelerator.num_processes != 1:
        raise RuntimeError("Only one GPU process is supported")
    if (trainer.args.steps_per_generation != generation_batch_size or trainer.num_iterations != 1
            or trainer.args.gradient_accumulation_steps != generation_batch_size
            or trainer.args.ignore_data_skip is not False):
        raise ValueError("TRL sampler/buffering contract differs from the frozen sizes")
    if resume_from is not None:
        # Skipped dataloader batches never reach _prepare_inputs, so the TRL microstep is set by hand.
        trainer._step = restored_steps * generation_batch_size
        trainer._buffered_inputs = None
        log.write("training_resume_start", provider=provider, resumed_checkpoint=resume_from.name,
                  restored_steps=restored_steps, initial_adapter_sha256=initial_digest,
                  config_sha256=config_sha256, discarded_incomplete_update=restored_steps + 1)
    else:
        log.write("training_start", provider=provider, initial_adapter_sha256=initial_digest,
                  config_sha256=config_sha256, expected_rollouts=sizes["expected_rollouts"])
    try:
        trainer.train(resume_from_checkpoint=None if resume_from is None else str(resume_from.resolve()))
    finally:
        model_adapter.model.eval()
    if counters["batches"] != updates or counters["rollouts"] != sizes["expected_rollouts"]:
        raise RuntimeError("Training finished with an unexpected update or rollout allocation")
    if trainer.state.global_step != updates:
        raise RuntimeError("Training finished with an unexpected optimizer-step count")
    if fresh_optimizer_steps != list(range(restored_steps + 1, updates + 1)):
        raise RuntimeError("Arm did not execute the exact remaining update sequence")
    if len(mean_raw_reward_per_update) != updates:
        raise RuntimeError("Reward curve length differs from the optimizer-step count")
    final_digest = adapter_digest(model_adapter.model)
    final_adapter = arm_root / "final_adapter"
    trainer.save_model(str(final_adapter))
    trainer.save_state()
    model_adapter.model.eval()
    saved_digest = checkpoint_tensor_digest(final_adapter)
    if saved_digest != final_digest:
        raise RuntimeError("Saved final adapter tensors differ from the in-memory policy")
    summary = {
        "provider": provider, "run_id": run_id,
        "optimizer_steps": trainer.state.global_step,
        "fresh_steps": len(fresh_optimizer_steps), "fresh_optimizer_steps": list(fresh_optimizer_steps),
        "restored_steps": restored_steps,
        "resumed_checkpoint": None if resume_from is None else resume_from.name,
        "rollouts": counters["rollouts"], "batches": counters["batches"],
        "groups": counters["groups"], "all_correct": counters["all_correct"],
        "all_wrong": counters["all_wrong"], "mixed": counters["mixed"],
        "dropped_cases_total": counters["dropped_cases"],
        "zero_signal_groups_total": counters["zero_signal_groups"],
        "resolved_cases_total": counters["resolved_cases"],
        "nonzero_gradient_steps": counters["nonzero_gradient_steps"],
        "needs_review_total": counters["needs_review"],
        "mean_raw_reward_per_update": list(mean_raw_reward_per_update),
        "final_adapter_path": str(final_adapter), "final_adapter_sha256": final_digest,
        "initial_adapter_sha256": initial_digest, "adapter_changed": final_digest != initial_digest,
        "config_sha256": config_sha256, "checkpoint_saves": list(saves),
        "exact_rng_process_continuation_claimed": False,
    }
    (arm_root / "training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    log.write("training_finished", **summary)
    return summary
