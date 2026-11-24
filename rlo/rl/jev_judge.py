"""Jev as the training judge: the `judge.grade(cases, batch_id=, purpose=)` interface the trainer expects.

Each answered attempt is graded by its own Jev request (bounded thread pool). A JevError after the client's
allowed retries (HTTP error, timeout, unreadable reply) becomes status "failed": null reward, excluded from its
group, counted toward the pause rule. A needs_review verdict counts as not correct (reward 0.0, status "graded",
verdict kept as "needs_review" so it is counted and reported per run); it never counts toward the pause rule
(user decision 2026-11-23, the rule the exam uses for Codex; September made it a null reward). The arm and seed
are only ledger tags; Jev never sees them.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from rlo.judges.jev import JevError
from rlo.judges.rubric import make_case

# Training reward per Jev verdict. rubric.REWARD (September's, None for needs_review) is left unchanged.
TRAINING_REWARD = {"correct": 1.0, "incorrect": 0.0, "needs_review": 0.0}


@dataclass
class JudgeResult:
    case_id: str
    verdict: str | None
    reward: float | None
    status: str                # graded | failed  ("pending" only in batches saved before 2026-11-23)
    request_sha256: str | None = None
    p_chosen: float | None = None
    confidence: float | None = None
    attempts: int = 0
    error: str | None = None
    input_tokens: int | None = None


class JevTrainingJudge:
    def __init__(self, client, *, arm, run_id=None, seed=None, concurrency=4):
        if type(concurrency) is not int or not 1 <= concurrency <= 64:
            raise ValueError("concurrency must be 1..64")
        self.client, self.arm, self.run_id, self.seed, self.concurrency = client, arm, run_id, seed, concurrency
        self.grade_seconds = []          # wall seconds per grade() call (one per update), for costing

    def _one(self, case):
        try:
            g = self.client.grade(make_case(case.question, case.reference_answer, case.reference_aliases,
                                            case.candidate_answer),
                                  case_id=case.id, arm=self.arm, run_id=self.run_id, seed=self.seed)
        except JevError as exc:
            return JudgeResult(case_id=case.id, verdict=None, reward=None, status="failed", error=exc.code)
        return JudgeResult(case_id=case.id, verdict=g.choice, reward=TRAINING_REWARD[g.choice], status="graded",
                           request_sha256=g.request_sha256, p_chosen=g.p_chosen, confidence=g.confidence,
                           attempts=g.attempts, input_tokens=g.input_tokens)

    def grade(self, cases, *, batch_id, purpose):
        cases = list(cases)
        if not cases:
            return []
        import time
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(cases))) as pool:
            out = list(pool.map(self._one, cases))
        self.grade_seconds.append(time.monotonic() - started)
        return out
