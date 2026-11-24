"""Jev client (TypeSafe System One), model pinned to jev-1.13.0.

One case per request. Request/response shapes follow https://docs.typesafe.ai/api/system-one.md (read
2026-11-20) and September's adapter. Every call writes a private log row and a cost-ledger row with input
and output tokens. Retries happen only if configured (max_attempts > 1; decision 11 sets 5 = up to 4
retries), only on HTTP 429/529, and every attempt is logged and counted: nothing is retried silently.
A case that still fails raises JevError; the trainer turns it into a null reward and counts it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

from rlo.jsonlog import redact_headers
from rlo.judges.rubric import CASE_FIELDS, CRITERIA, OPTIONS, REWARD, RUBRIC_TEXT
from rlo.search.http import TransportError

MODEL = "jev-1.13.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
KEY_ENV = "TYPESAFE_API_KEY"
QUESTION_NAME = "correctness"
RETRYABLE = {"http_429", "http_529"}   # decision 11 (2026-11-21): 429/529 only


class JevError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


@dataclass
class JevGrade:
    choice: str
    probabilities: dict
    confidence: float | None
    p_chosen: float
    reward: float | None
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    attempts: int
    request_sha256: str
    response_sha256: str
    extra_fields: list = field(default_factory=list)


def request_body(case):
    if not isinstance(case, dict) or tuple(sorted(case)) != tuple(sorted(CASE_FIELDS)):
        raise JevError("case_fields")
    return {"model": MODEL, "state": case,
            "questions": {QUESTION_NAME: {"type": "choice", "instructions": RUBRIC_TEXT, "criteria": dict(CRITERIA)}}}


def _prob(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def validate_response(payload):
    """Check the documented required fields; return (answer, usage, extra_fields)."""
    if not isinstance(payload, dict):
        raise JevError("response_not_object")
    for name in ("model", "answers", "usage"):
        if name not in payload:
            raise JevError("response_missing_" + name)
    if payload["model"] != MODEL:
        raise JevError("response_model_not_pinned")
    answers = payload["answers"]
    if not isinstance(answers, dict) or QUESTION_NAME not in answers:
        raise JevError("response_missing_answer")
    ans = answers[QUESTION_NAME]
    if not isinstance(ans, dict) or ans.get("type") != "choice":
        raise JevError("answer_not_choice")
    if ans.get("choice") not in OPTIONS:
        raise JevError("choice_not_in_options")
    probs = ans.get("probabilities")
    if not isinstance(probs, dict) or set(probs) - set(OPTIONS) or not all(_prob(v) for v in probs.values()):
        raise JevError("probabilities_invalid")
    if abs(sum(probs.values()) - 1.0) > 1e-3:
        raise JevError("probabilities_do_not_sum_to_one")
    conf = ans.get("confidence")
    if conf is not None and not _prob(conf):
        raise JevError("confidence_invalid")
    usage = payload["usage"]
    if not isinstance(usage, dict) or not isinstance(usage.get("input_tokens"), int) or usage["input_tokens"] <= 0 \
            or not isinstance(usage.get("output_tokens"), int) or usage["output_tokens"] < 0:
        raise JevError("usage_invalid")
    extra = sorted(set(payload) - {"model", "answers", "usage"}) + \
        sorted("answer." + k for k in set(ans) - {"type", "choice", "probabilities", "confidence"})
    return ans, usage, extra


class JevClient:
    def __init__(self, transport, *, log, ledger, stage, key_lookup=None, max_attempts=1,
                 backoff_s=(5.0, 20.0, 60.0, 120.0), sleep=time.sleep, clock=time.monotonic):
        if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
            raise ValueError("max_attempts must be 1..5")
        self.transport = transport
        self.log, self.ledger, self.stage = log, ledger, stage
        self._key_lookup = key_lookup or (lambda name: os.environ.get(name, ""))
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self._sleep, self._clock = sleep, clock

    def grade(self, case, *, case_id, arm, run_id=None, seed=None, condition=None):
        """`arm`/`condition` are used ONLY for the local ledger tag; they are never sent."""
        body = request_body(case)
        key = (self._key_lookup(KEY_ENV) or "").strip()
        if not key or any(c in key for c in "\r\n\t "):
            raise JevError("missing_credential")
        headers = {"Authorization": "Bearer " + key}
        body_bytes = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
        request_sha = hashlib.sha256(body_bytes).hexdigest()
        attempt = 0
        while True:
            attempt += 1
            started = self._clock()
            try:
                response = self.transport.post_json(ENDPOINT, headers, body)
                payload = json.loads(response.body.decode("utf-8"))
                ans, usage, extra = validate_response(payload)
            except (TransportError, JevError, ValueError, UnicodeDecodeError) as exc:
                code = getattr(exc, "code", "invalid_json")
                latency = getattr(exc, "latency_s", None) or (self._clock() - started)
                retry = code in RETRYABLE and attempt < self.max_attempts
                self.log.write("jev_call", case_id=case_id, attempt=attempt, ok=False, error=code, will_retry=retry,
                               request={"url": ENDPOINT, "headers": redact_headers(headers), "body": body},
                               error_body=(exc.body.decode("utf-8", "replace")
                                           if isinstance(getattr(exc, "body", None), (bytes, bytearray)) else None),
                               latency_s=latency)
                self.ledger.record(kind="judge_call", vendor="jev", arm=arm, stage=self.stage, run_id=run_id, seed=seed,
                                   case_id=case_id, ok=False, error=code, latency_s=float(latency), calls=1,
                                   attempt_no=attempt, model=MODEL, condition=condition,
                                   http_status=getattr(exc, "http_status", None))
                if retry:
                    self._sleep(self.backoff_s[min(attempt - 1, len(self.backoff_s) - 1)])
                    continue
                raise JevError(code) from None
            latency = response.latency_s
            probs = {k: float(v) for k, v in ans["probabilities"].items()}
            grade = JevGrade(choice=ans["choice"], probabilities=probs,
                             confidence=None if ans.get("confidence") is None else float(ans["confidence"]),
                             p_chosen=probs.get(ans["choice"], 0.0), reward=REWARD[ans["choice"]],
                             input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                             latency_s=latency, model=payload["model"], attempts=attempt,
                             request_sha256=request_sha, response_sha256=hashlib.sha256(response.body).hexdigest(),
                             extra_fields=extra)
            self.log.write("jev_call", case_id=case_id, attempt=attempt, ok=True,
                           request={"url": ENDPOINT, "headers": redact_headers(headers), "body": body},
                           response=payload, latency_s=latency)
            self.ledger.record(kind="judge_call", vendor="jev", arm=arm, stage=self.stage, run_id=run_id, seed=seed,
                               case_id=case_id, ok=True, latency_s=float(latency), calls=1, attempt_no=attempt,
                               tokens_in=grade.input_tokens, tokens_out=grade.output_tokens, model=MODEL,
                               condition=condition)
            return grade


def is_low_confidence(grade, *, p_threshold):
    """Proposed routing rule (decision pending): needs_review, or P(chosen option) below the threshold."""
    return grade.choice == "needs_review" or grade.p_chosen < p_threshold
