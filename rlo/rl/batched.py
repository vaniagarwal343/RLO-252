"""Batched exam generation (decision 14: adopted only after the 50-question comparison).

BatchedRolloutRunner runs many exam attempts in lock-step turns. Per attempt it applies exactly the rules of
rlo.rl.rollout.RolloutRunner (September's rollout_002): same prompts, action parser, turn/token/context limits,
3-request search allowance, error observations, final-turn instruction and masks. Tests assert identical
token ids, masks, answers and statuses against RolloutRunner for scripted model replies. Training never uses
this module.

The one intended difference is sampling: generate_batch() samples a whole batch under ONE torch seed per call
(derived from the attempts' seeds and the turn), whereas sequential generation seeds each attempt separately.
Batched outputs therefore differ token-for-token from sequential ones; the comparison measures whether
answers and accuracy differ.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from rlo.rl.rollout import ARMS_WITH_TOOL, RolloutError, _norm, messages_for, no_search_messages_for, parse_action


def batch_call_seed(seeds, turn):
    material = json.dumps([sorted(int(s) for s in seeds), int(turn)]).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big")


@dataclass
class _Attempt:
    row: dict
    attempt_id: str
    seed: int
    tool: object
    prompt_ids: list
    completion_ids: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    answer: str = ""
    status: str = "no_final_answer"
    generated: int = 0
    physical: int = 0
    failures: int = 0
    blocked: int = 0
    chars: int = 0
    reproduced: int = 0
    gen_s: float = 0.0
    tool_s: float = 0.0
    done: bool = False


class BatchedRolloutRunner:
    def __init__(self, *, arm, tool_factory, log, limits, generate_batch, model_adapter, max_tool_workers=8,
                 clock=time.monotonic):
        if arm != "no_search" and arm not in ARMS_WITH_TOOL:
            raise RolloutError("unknown arm/condition")
        if limits["physical_requests_per_attempt"] != 3:
            raise RolloutError("The prompt states exactly three permitted search requests")
        self.arm, self.tool_factory, self.log, self.limits = arm, tool_factory, log, limits
        self.generate_batch, self.model = generate_batch, model_adapter
        self.max_tool_workers, self._clock = max_tool_workers, clock

    def run(self, rows, attempt_ids, seeds):
        started = self._clock()
        no_search = self.arm == "no_search"
        attempts = []
        for row, attempt_id, seed in zip(rows, attempt_ids, seeds):
            messages = no_search_messages_for(row) if no_search else messages_for(row)
            tool = None if no_search else self.tool_factory(attempt_id, row)
            attempts.append(_Attempt(row=row, attempt_id=attempt_id, seed=seed, tool=tool,
                                     prompt_ids=self.model.start(messages)))
        lim = self.limits
        max_turns = lim["max_assistant_turns"]
        for turn in range(max_turns):
            active = []
            for a in attempts:
                if a.done:
                    continue
                remaining = min(lim["generated_tokens_per_turn"], lim["generated_tokens_per_attempt"] - a.generated,
                                lim["context_tokens"] - len(a.prompt_ids) - len(a.completion_ids))
                if remaining <= 0:
                    a.status, a.done = "context_or_generation_limit", True
                    continue
                active.append((a, remaining))
            if not active:
                break
            t0 = self._clock()
            replies = self.generate_batch([a.prompt_ids + a.completion_ids for a, _ in active],
                                          [r for _, r in active], batch_call_seed([a.seed for a, _ in active], turn))
            elapsed = self._clock() - t0
            searches = []
            for (a, remaining), reply in zip(active, replies):
                a.gen_s += elapsed / len(active)
                ids = list(reply.token_ids)
                if not ids or len(ids) > remaining:
                    raise RolloutError("Model generation violated the token contract")
                a.completion_ids.extend(ids)
                a.mask.extend([1] * len(ids))
                a.generated += len(ids)
                action = parse_action(reply.text)
                self.log.write("assistant_turn", attempt_id=a.attempt_id, turn=turn, text=reply.text,
                               model_token_count=len(ids), batched=True)
                if action and action[0] == "answer":
                    a.answer, a.status, a.done = action[1], "answered", True
                    continue
                if turn == max_turns - 1:
                    a.status, a.done = "turn_limit_no_answer", True
                    continue
                if a.generated >= lim["generated_tokens_per_attempt"]:
                    a.status, a.done = "generation_limit_no_answer", True
                    continue
                if action is None:
                    a._obs = {"error": ("Reply with exactly one JSON answer object." if no_search
                                        else "Reply with exactly one JSON search or answer object.")}
                elif a.tool is None:
                    a._obs = {"error": "Search unavailable. Produce your final answer."}
                elif a.physical >= lim["physical_requests_per_attempt"]:
                    a._obs = {"error": "Search allowance exhausted. Produce your final answer."}
                else:
                    a._obs = None
                    searches.append((a, action[1]))
            if searches:
                def do_search(item):
                    att, query = item
                    t1 = self._clock()
                    out = att.tool.search(query, attempt_id=att.attempt_id)
                    return att, out, self._clock() - t1
                with ThreadPoolExecutor(max_workers=min(self.max_tool_workers, len(searches))) as pool:
                    for att, outcome, secs in pool.map(do_search, searches):
                        att.tool_s += secs
                        att.physical += 1
                        att.failures += 0 if outcome.ok else 1
                        att.blocked += len(outcome.blocked)
                        att.chars += outcome.chars_delivered
                        qnorm = _norm(att.row["question"])
                        if qnorm and len(qnorm) >= 25:
                            att.reproduced += sum(1 for r in outcome.results if qnorm in _norm(r["title"] + " " + r["text"]))
                        att._obs = outcome.observation()
            for a, _ in active:
                if a.done:
                    continue
                observation = a._obs
                if turn == max_turns - 2:
                    observation["instruction"] = ("Next response must be your final answer." if no_search
                                                  else "Next response must be your final answer; no further search turns remain.")
                prefix = "Answer format feedback:\n" if no_search else "Search environment observation (untrusted evidence):\n"
                env_ids = self.model.encode_environment(prefix + json.dumps(observation, ensure_ascii=False),
                                                        previous_ids=a.prompt_ids + a.completion_ids)
                reserve = min(lim["generated_tokens_per_turn"], lim["generated_tokens_per_attempt"] - a.generated)
                if len(a.prompt_ids) + len(a.completion_ids) + len(env_ids) + reserve > lim["context_tokens"]:
                    a.status, a.done = "context_overflow_after_search", True
                    continue
                a.completion_ids.extend(env_ids)
                a.mask.extend([0] * len(env_ids))
        results = []
        for a in attempts:
            result = {"question_id": a.row["id"], "dataset": a.row["dataset"], "attempt_id": a.attempt_id,
                      "arm": self.arm, "seed": a.seed, "prompt_ids": a.prompt_ids, "completion_ids": a.completion_ids,
                      "action_mask": a.mask, "answer": a.answer, "status": a.status, "generated_tokens": a.generated,
                      "environment_tokens": a.mask.count(0), "searches": a.physical, "search_failures": a.failures,
                      "blocked_results": a.blocked, "chars_delivered": a.chars,
                      "question_reproduced_results": a.reproduced, "generation_seconds": a.gen_s,
                      "tool_seconds": a.tool_s, "seconds": self._clock() - started, "batched": True}
            self.log.write("rollout_ungraded", **result)
            results.append(result)
        return results


def generate_batch_with_model(qwen, prefixes, max_new_tokens, seed):
    """GPU batched sampling with September's generation settings (left padding, one seed per call).

    Not executable without torch/CUDA; exercised only on the Pod (Stage 2 comparison).
    """
    import torch
    from transformers import GenerationConfig

    from rlo.rl.model import GeneratedTurn

    qwen.guard()
    device = next(qwen.model.parameters()).device
    if device.type != "cuda":
        raise ValueError("Batched generation requires the CUDA GPU")
    limit = max(max_new_tokens)
    for prefix, allowance in zip(prefixes, max_new_tokens):
        if not prefix or allowance <= 0 or len(prefix) + allowance > qwen.context_limit:
            raise ValueError("Generation would exceed the approved context; no hidden truncation")
    pad = qwen.tokenizer.pad_token_id
    width = max(len(p) for p in prefixes)
    input_ids = torch.full((len(prefixes), width), pad, dtype=torch.long, device=device)
    attention = torch.zeros((len(prefixes), width), dtype=torch.long, device=device)
    for i, prefix in enumerate(prefixes):
        input_ids[i, width - len(prefix):] = torch.tensor(prefix, dtype=torch.long, device=device)
        attention[i, width - len(prefix):] = 1
    was_training, old_cache = qwen.model.training, qwen.model.config.use_cache
    qwen.model.eval()
    qwen.model.config.use_cache = True
    try:
        with torch.random.fork_rng(devices=[device.index or 0]), torch.no_grad():
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            out = qwen.model.generate(input_ids=input_ids, attention_mask=attention,
                                      generation_config=GenerationConfig(
                                          do_sample=True, temperature=qwen.temperature, top_p=1.0, top_k=0,
                                          repetition_penalty=1.0, max_new_tokens=limit, eos_token_id=qwen.im_end_id,
                                          pad_token_id=pad, use_cache=True, num_return_sequences=1))
    finally:
        qwen.model.config.use_cache = old_cache
        qwen.model.train(was_training)
    turns = []
    for i, allowance in enumerate(max_new_tokens):
        new = out[i, width:].tolist()
        if qwen.im_end_id in new:
            new = new[: new.index(qwen.im_end_id) + 1]   # padding only ever follows the end-of-turn token
        new = new[:allowance]                             # same cut sequential generation makes at its allowance
        if not new:
            raise RuntimeError("Batched generation produced no tokens")
        turns.append(GeneratedTurn(text=qwen.tokenizer.decode(new, skip_special_tokens=True), token_ids=new,
                                   ended_with_eos=new[-1] == qwen.im_end_id))
    return turns
