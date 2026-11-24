import importlib.util
import json
import sys
from pathlib import Path

import pytest

from rlo.jsonlog import MemoryLog
from rlo.judges import jev as J
from rlo.judges.rubric import CRITERIA, RUBRIC_TEXT, make_case
from rlo.ledger import CostLedger, read_rows
from rlo.search.http import HttpResponse, TransportError

KEY = "ts-test-key-NEVER-LOGGED-999"
CASE = make_case("Who directed Ed Wood?", "Tim Burton", ["Timothy Burton"], "Tim Burton")


def ok_payload(choice="correct", probs=None, conf=0.97, extra=None):
    probs = probs or {"correct": 0.98, "incorrect": 0.015, "needs_review": 0.005}
    p = {"model": "jev-1.13.0", "answers": {"correctness": {"type": "choice", "choice": choice,
                                                             "probabilities": probs, "confidence": conf}},
         "usage": {"input_tokens": 590, "output_tokens": 41}}
    if extra:
        p.update(extra)
    return p


class Seq:
    """Transport returning queued outcomes (payload dict -> 200 response; TransportError -> raised)."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def post_json(self, url, headers, body):
        self.calls.append((url, headers, body))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return HttpResponse(status=200, body=json.dumps(out).encode(), latency_s=0.4, headers={})


def client(transport, tmp_path, **kw):
    log = MemoryLog()
    ledger = CostLedger(tmp_path / "l.jsonl")
    sleeps = []
    c = J.JevClient(transport, log=log, ledger=ledger, stage="test", key_lookup=lambda n: KEY,
                    sleep=sleeps.append, **kw)
    return c, log, ledger, sleeps


def test_request_is_pinned_and_blind(tmp_path):
    t = Seq(ok_payload())
    c, log, _, _ = client(t, tmp_path)
    c.grade(CASE, case_id="c1", arm="parallel", condition="keenable", seed=3)
    url, headers, body = t.calls[0]
    assert url == "https://api.typesafe.ai/v1/systemone" and headers == {"Authorization": "Bearer " + KEY}
    assert body["model"] == "jev-1.13.0" and body["state"] == CASE
    assert body["questions"]["correctness"] == {"type": "choice", "instructions": RUBRIC_TEXT, "criteria": CRITERIA}
    text = json.dumps(body).lower()
    for word in ("parallel", "keenable", "exa", "serper", "perplexity", "offline", "arm", "seed"):
        assert word not in text, word


def test_success_reward_tokens_ledger(tmp_path):
    c, log, ledger, _ = client(Seq(ok_payload("incorrect", {"correct": 0.1, "incorrect": 0.85, "needs_review": 0.05})), tmp_path)
    g = c.grade(CASE, case_id="c1", arm="exa", seed=1)
    assert g.choice == "incorrect" and g.reward == 0.0 and abs(g.p_chosen - 0.85) < 1e-12
    assert (g.input_tokens, g.output_tokens, g.attempts) == (590, 41, 1)
    row, = read_rows(tmp_path / "l.jsonl")
    assert row["vendor"] == "jev" and row["tokens_in"] == 590 and row["tokens_out"] == 41 and row["arm"] == "exa"
    assert log.rows[0]["request"]["headers"] == {"Authorization": "<redacted>"}


def test_needs_review_gives_null_reward(tmp_path):
    c, *_ = client(Seq(ok_payload("needs_review", {"correct": 0.3, "incorrect": 0.2, "needs_review": 0.5}, 0.25)), tmp_path)
    g = c.grade(CASE, case_id="c", arm="base")
    assert g.reward is None and J.is_low_confidence(g, p_threshold=0.9)


def test_extra_fields_tolerated_and_recorded(tmp_path):
    c, *_ = client(Seq(ok_payload(extra={"request_id": "r1"})), tmp_path)
    g = c.grade(CASE, case_id="c", arm="base")
    assert g.extra_fields == ["request_id"]


@pytest.mark.parametrize("payload,code", [
    ({**ok_payload(), "model": "jev-1.14.0"}, "response_model_not_pinned"),
    (ok_payload("maybe"), "choice_not_in_options"),
    (ok_payload(probs={"correct": 0.5, "incorrect": 0.2, "needs_review": 0.1}), "probabilities_do_not_sum_to_one"),
    ({k: v for k, v in ok_payload().items() if k != "usage"}, "response_missing_usage"),
    (ok_payload(conf=1.5), "confidence_invalid"),
])
def test_invalid_responses(payload, code, tmp_path):
    c, log, _, _ = client(Seq(payload), tmp_path)
    with pytest.raises(J.JevError) as info:
        c.grade(CASE, case_id="c", arm="base")
    assert info.value.code == code
    row, = read_rows(tmp_path / "l.jsonl")
    assert row["ok"] is False and row["error"] == code


def test_no_retry_by_default(tmp_path):
    t = Seq(TransportError("http_429", http_status=429), ok_payload())
    c, *_ = client(t, tmp_path)
    with pytest.raises(J.JevError):
        c.grade(CASE, case_id="c", arm="base")
    assert len(t.calls) == 1


def test_configured_retry_is_logged_and_counted(tmp_path):
    t = Seq(TransportError("http_429", http_status=429), TransportError("http_529", http_status=529), ok_payload())
    c, log, _, sleeps = client(t, tmp_path, max_attempts=3)
    g = c.grade(CASE, case_id="c", arm="base")
    assert g.attempts == 3 and len(t.calls) == 3 and sleeps == [5.0, 20.0]
    rows = read_rows(tmp_path / "l.jsonl")
    assert [r["ok"] for r in rows] == [False, False, True] and [r["attempt_no"] for r in rows] == [1, 2, 3]
    assert [r["will_retry"] for r in log.rows[:2]] == [True, True]


def test_non_retryable_errors_never_retried(tmp_path):
    t = Seq(TransportError("http_400", http_status=400, body=b'{"detail":"bad"}'), ok_payload())
    c, log, _, _ = client(t, tmp_path, max_attempts=4)
    with pytest.raises(J.JevError):
        c.grade(CASE, case_id="c", arm="base")
    assert len(t.calls) == 1 and log.rows[0]["error_body"] == '{"detail":"bad"}'


def test_missing_key(tmp_path):
    t = Seq(ok_payload())
    c = J.JevClient(t, log=MemoryLog(), ledger=CostLedger(tmp_path / "l.jsonl"), stage="test", key_lookup=lambda n: "")
    with pytest.raises(J.JevError):
        c.grade(CASE, case_id="c", arm="base")
    assert t.calls == []


def test_key_not_written(tmp_path):
    c, log, _, _ = client(Seq(ok_payload(), TransportError("http_401", http_status=401, body=b"no")), tmp_path)
    c.grade(CASE, case_id="a", arm="base")
    with pytest.raises(J.JevError):
        c.grade(CASE, case_id="b", arm="base")
    assert KEY not in json.dumps(log.rows) + (tmp_path / "l.jsonl").read_text()


def test_case_constructor_has_no_arm_parameter():
    import inspect
    assert list(inspect.signature(make_case).parameters) == ["question", "reference_answer", "reference_aliases",
                                                              "candidate_answer"]
    with pytest.raises(J.JevError):
        J.request_body({**CASE, "arm": "exa"})


def test_only_429_and_529_are_retried(tmp_path):
    for err in (TransportError("timeout"), TransportError("connection_error"), TransportError("http_500", http_status=500)):
        t = Seq(err, ok_payload())
        c, *_ = client(t, tmp_path / err.code, max_attempts=5)
        with pytest.raises(J.JevError):
            c.grade(CASE, case_id="c", arm="base")
        assert len(t.calls) == 1, err.code
    t = Seq(*[TransportError("http_429", http_status=429)] * 4, ok_payload())
    c, _, _, sleeps = client(t, tmp_path / "ok", max_attempts=5)
    assert c.grade(CASE, case_id="c", arm="base").attempts == 5 and len(sleeps) == 4
    t = Seq(*[TransportError("http_529", http_status=529)] * 5)
    c, *_ = client(t, tmp_path / "fail", max_attempts=5)
    with pytest.raises(J.JevError):
        c.grade(CASE, case_id="c", arm="base")
    assert len(t.calls) == 5
