import json
from dataclasses import dataclass

import pytest

from rlo.jsonlog import MemoryLog
from rlo.rl import exam as E
from rlo.rl.batched import BatchedRolloutRunner, batch_call_seed
from rlo.rl.rollout import RolloutRunner
from rlo.search.wrapper import SearchOutcome

LIMITS = {"physical_requests_per_attempt": 3, "max_assistant_turns": 4, "generated_tokens_per_turn": 1024,
          "generated_tokens_per_attempt": 4096, "context_tokens": 16384}
SCRIPTS = {
    "q0": ['{"answer":"A0"}'],
    "q1": ['{"search":"alpha"}', '{"answer":"A1"}'],
    "q2": ["oops", '{"search":"beta"}', '{"answer":"A2"}'],
    "q3": ['{"search":"a"}', '{"search":"b"}', '{"search":"c"}', '{"search":"d"}'],
    "q4": ['{"search":"fail please"}', '{"answer":"A4"}'],
}
ROWS = [{"id": q, "dataset": "hotpotqa", "question": f"What is the answer to question {q} in this test set?"}
        for q in SCRIPTS]


@dataclass
class Gen:
    text: str
    token_ids: list


class ScriptedModel:
    """Each attempt's prompt starts with a marker token; replies are popped per attempt."""

    def __init__(self):
        self.scripts = {k: list(v) for k, v in SCRIPTS.items()}

    def start(self, messages):
        qid = messages[1]["content"].split("question ")[1].split(" ")[0]
        return [1000 + int(qid[1:])] + [7] * 9

    def _reply(self, prefix, allowance):
        text = self.scripts[f"q{prefix[0] - 1000}"].pop(0)
        return Gen(text, [11 + len(text) % 50] * min(4, allowance))

    def generate(self, prefix, max_new_tokens, seed):
        return self._reply(prefix, max_new_tokens)

    def generate_batch(self, prefixes, allowances, seed):
        return [self._reply(p, a) for p, a in zip(prefixes, allowances)]

    def encode_environment(self, text, previous_ids):
        return [100 + len(text) % 97] * 6


class FakeTool:
    name = "exa"

    def search(self, query, attempt_id=None):
        if query.startswith("fail"):
            return SearchOutcome(backend="exa", query=query, ok=False, error_code="http_502")
        return SearchOutcome(backend="exa", query=query, ok=True, chars_delivered=9,
                             results=[{"title": f"T {query}", "url": f"https://e.org/{query}", "text": "evidence"}])


IGNORED = {"generation_seconds", "tool_seconds", "seconds", "batched"}


def strip(r):
    return {k: v for k, v in r.items() if k not in IGNORED}


@pytest.mark.parametrize("arm", ["exa", "no_search"])
def test_batched_matches_sequential_logic(arm):
    factory = (lambda attempt_id, row: FakeTool())
    seq_model = ScriptedModel()
    seq = [RolloutRunner(arm=arm, tool_factory=factory, log=MemoryLog(), limits=LIMITS)(row, seq_model, f"a-{row['id']}", 5)
           for row in ROWS]
    bat_model = ScriptedModel()
    runner = BatchedRolloutRunner(arm=arm, tool_factory=factory, log=MemoryLog(), limits=LIMITS,
                                  generate_batch=bat_model.generate_batch, model_adapter=bat_model)
    bat = runner.run(ROWS, [f"a-{r['id']}" for r in ROWS], [5] * len(ROWS))
    assert [strip(r) for r in bat] == [strip(r) for r in seq]
    if arm == "exa":
        q3 = next(r for r in bat if r["question_id"] == "q3")
        assert q3["searches"] == 3 and q3["status"] == "turn_limit_no_answer"
        assert next(r for r in bat if r["question_id"] == "q4")["search_failures"] == 1


def test_batch_call_seed_is_order_free():
    assert batch_call_seed([3, 1, 2], 0) == batch_call_seed([1, 2, 3], 0) != batch_call_seed([1, 2, 3], 1)


def test_exam_cell_resume_and_modes(tmp_path):
    factory = (lambda attempt_id, row: FakeTool())
    out = tmp_path / "cells" / "base__exa.jsonl"
    r1 = E.run_exam_cell(model_label="base", condition="exa", questions=ROWS[:2], model_adapter=ScriptedModel(),
                         tool_factory=factory, log=MemoryLog(), limits=LIMITS, out_path=out, seed=1)
    assert r1["written"] == 2
    r2 = E.run_exam_cell(model_label="base", condition="exa", questions=ROWS, model_adapter=ScriptedModel(),
                         tool_factory=factory, log=MemoryLog(), limits=LIMITS, out_path=out, seed=1)
    assert (r2["already_done"], r2["written"], r2["total"]) == (2, 3, 5)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert all("completion_ids" not in r and r["model_label"] == "base" for r in rows)
    m = ScriptedModel()
    r3 = E.run_exam_cell(model_label="base", condition="exa", questions=ROWS, model_adapter=m, tool_factory=factory,
                         log=MemoryLog(), limits=LIMITS, out_path=tmp_path / "b.jsonl", seed=1, mode="batched",
                         batch_size=2, generate_batch=m.generate_batch)
    assert r3["written"] == 5


def test_exam_seeds_paired_across_models_only_by_design():
    a = E.exam_attempt_seed(1, "exa-s1", "keenable", "q1")
    assert a == E.exam_attempt_seed(1, "exa-s1", "keenable", "q1") and a != E.exam_attempt_seed(1, "exa-s2", "keenable", "q1")


def test_route_for_codex_flags():
    rows = [{"attempt_id": f"x{i}", "jev": {"choice": "correct", "p_chosen": 0.99}} for i in range(2000)]
    rows[0]["jev"] = {"choice": "needs_review", "p_chosen": 0.6}
    rows[1]["jev"] = {"choice": "incorrect", "p_chosen": 0.85}
    out = E.route_for_codex(rows, seed=3)
    low = [r for r in out if r["low_confidence"]]
    sampled = [r for r in out if r["random_sample"]]
    assert {r["attempt_id"] for r in low} == {"x0", "x1"}
    assert 150 <= len(sampled) <= 250
    assert out == E.route_for_codex(rows, seed=3)
