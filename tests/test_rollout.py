import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from rlo.jsonlog import MemoryLog
from rlo.ledger import CostLedger
from rlo.rl import rollout as R
from rlo.search.blocklist import Blocklist
from rlo.search.http import HttpResponse, TransportError
from rlo.search.offline_pool import OfflinePoolBackend
from rlo.search.wrapper import HttpVendorBackend, SearchTool

LIMITS = {"physical_requests_per_attempt": 3, "max_assistant_turns": 4, "generated_tokens_per_turn": 1024,
          "generated_tokens_per_attempt": 4096, "context_tokens": 16384}
ROW = {"id": "q1", "dataset": "hotpotqa", "question": "Which American director made the film Sinister in 2012?",
       "paragraphs": [{"title": "Scott Derrickson", "text": "Scott Derrickson is an American director of Sinister."},
                      {"title": "Ed Wood", "text": "Ed Wood was an American filmmaker."}]}


@dataclass
class Gen:
    text: str
    token_ids: list


class FakeModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.env_texts = []
        self.started = None

    def start(self, messages):
        self.started = messages
        return [1] * 50

    def generate(self, prefix, max_new_tokens, seed):
        text = self.replies.pop(0)
        return Gen(text, [2] * min(10, max_new_tokens))

    def encode_environment(self, text, previous_ids):
        self.env_texts.append(text)
        return [3] * 20


class FakeTransport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def post_json(self, url, headers, body):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return HttpResponse(200, json.dumps(out).encode(), 0.2, {})


def live_factory(transport, tmp_path, blocklist=()):
    def factory(attempt_id, row):
        backend = HttpVendorBackend("perplexity", {"search_type": "web"}, transport, key_lookup=lambda n: "k-123")
        return SearchTool(backend, blocklist=Blocklist(list(blocklist)), log=MemoryLog(),
                          ledger=CostLedger(tmp_path / "l.jsonl"), arm="perplexity", stage="test")
    return factory


def pplx(urls, text="Sinister was directed by Scott Derrickson."):
    return {"id": "x", "results": [{"title": "T", "url": u, "snippet": text} for u in urls]}


def test_search_then_answer_masks_and_timing(tmp_path):
    model = FakeModel(['{"search":"Sinister 2012 director"}', '{"answer":"Scott Derrickson"}'])
    t = FakeTransport([pplx(["https://a.org/1", "https://huggingface.co/datasets/x"])])
    runner = R.RolloutRunner(arm="perplexity", tool_factory=live_factory(t, tmp_path, ["huggingface.co"]),
                             log=MemoryLog(), limits=LIMITS)
    res = runner(ROW, model, "att-1", 7)
    assert res["status"] == "answered" and res["answer"] == "Scott Derrickson"
    assert res["searches"] == 1 and res["search_failures"] == 0 and res["blocked_results"] == 1
    assert res["action_mask"] == [1] * 10 + [0] * 20 + [1] * 10
    assert res["completion_ids"] == [2] * 10 + [3] * 20 + [2] * 10
    assert model.started[0]["content"] == R.SYSTEM_PROMPT
    obs = json.loads(model.env_texts[0].split("\n", 1)[1])
    assert [r["url"] for r in obs["results"]] == ["https://a.org/1"]
    assert res["generation_seconds"] >= 0 and res["tool_seconds"] >= 0


def test_failed_search_counts_and_is_shown_as_error(tmp_path):
    model = FakeModel(['{"search":"a"}', '{"search":"b"}', '{"answer":"x"}'])
    t = FakeTransport([TransportError("http_502", http_status=502), pplx(["https://a.org/1"])])
    runner = R.RolloutRunner(arm="perplexity", tool_factory=live_factory(t, tmp_path), log=MemoryLog(), limits=LIMITS)
    res = runner(ROW, model, "att-2", 1)
    assert t.calls == 2 and res["searches"] == 2 and res["search_failures"] == 1
    assert json.loads(model.env_texts[0].split("\n", 1)[1])["error"].startswith("Search failed for this query")


def test_allowance_of_three_physical_requests(tmp_path):
    limits = {**LIMITS, "max_assistant_turns": 6}
    model = FakeModel(['{"search":"a"}'] * 4 + ['{"answer":"x"}'])
    t = FakeTransport([pplx(["https://a.org/1"])] * 3)
    runner = R.RolloutRunner(arm="perplexity", tool_factory=live_factory(t, tmp_path), log=MemoryLog(), limits=limits)
    res = runner(ROW, model, "att-3", 1)
    assert t.calls == 3 and res["searches"] == 3
    assert "Search allowance exhausted" in model.env_texts[3]


def test_no_search_arm_and_format_feedback(tmp_path):
    model = FakeModel(['{"search":"a"}', 'not json', 'still not json', '{"answer":"x"}'])
    runner = R.RolloutRunner(arm="no_search", tool_factory=None, log=MemoryLog(), limits=LIMITS)
    res = runner(ROW, model, "att-4", 1)
    assert model.started[0]["content"] == R.NO_SEARCH_SYSTEM_PROMPT
    assert "Search unavailable" in model.env_texts[0] and "Reply with exactly one JSON answer object." in model.env_texts[1]
    assert "Next response must be your final answer" not in model.env_texts[1]
    assert '"instruction": "Next response must be your final answer."' in model.env_texts[2]
    assert res["searches"] == 0 and res["status"] == "answered"


def test_turn_limit_without_answer(tmp_path):
    model = FakeModel(['{"search":"a"}', '{"search":"b"}', '{"search":"c"}', '{"search":"d"}'])
    t = FakeTransport([pplx(["https://a.org/1"])] * 3)
    runner = R.RolloutRunner(arm="perplexity", tool_factory=live_factory(t, tmp_path), log=MemoryLog(), limits=LIMITS)
    res = runner(ROW, model, "att-5", 1)
    assert res["status"] == "turn_limit_no_answer" and t.calls == 3 and res["answer"] == ""


def test_offline_pool_arm(tmp_path):
    def factory(attempt_id, row):
        return SearchTool(OfflinePoolBackend(row["paragraphs"]), blocklist=Blocklist([]), log=MemoryLog(),
                          ledger=CostLedger(tmp_path / "l.jsonl"), arm="offline_pool", stage="test")
    model = FakeModel(['{"search":"director Sinister"}', '{"answer":"Scott Derrickson"}'])
    res = R.RolloutRunner(arm="offline_pool", tool_factory=factory, log=MemoryLog(), limits=LIMITS)(ROW, model, "a", 1)
    obs = json.loads(model.env_texts[0].split("\n", 1)[1])
    assert obs["results"][0]["title"] == "Scott Derrickson" and res["searches"] == 1


def test_question_reproduction_diagnostic(tmp_path):
    model = FakeModel(['{"search":"x"}', '{"answer":"y"}'])
    t = FakeTransport([pplx(["https://a.org/1"], text="Q: " + ROW["question"] + " A: Scott Derrickson")])
    res = R.RolloutRunner(arm="perplexity", tool_factory=live_factory(t, tmp_path), log=MemoryLog(), limits=LIMITS)(ROW, model, "a", 1)
    assert res["question_reproduced_results"] == 1


def test_limits_contract():
    with pytest.raises(R.RolloutError):
        R.RolloutRunner(arm="perplexity", tool_factory=None, log=MemoryLog(), limits={**LIMITS, "physical_requests_per_attempt": 2})
    with pytest.raises(R.RolloutError):
        R.RolloutRunner(arm="valyu", tool_factory=None, log=MemoryLog(), limits=LIMITS)
