import hashlib
import json

import pytest

from rlo.jsonlog import MemoryLog
from rlo.rl import trainer as T
from rlo.rl.jev_judge import JudgeResult, JevTrainingJudge
from rlo.judges.jev import JevError, JevGrade

SIZES = T.plan_training_sizes({"training": {"questions_per_batch": 2, "generations_per_question": 2,
                                            "updates_per_arm": 1, "max_null_rewards_per_update": 1}})
QUESTIONS = [{"id": "q1", "dataset": "hotpotqa", "question": "Q one?", "reference_answer": "A1", "reference_aliases": []},
             {"id": "q2", "dataset": "musique", "question": "Q two?", "reference_answer": "A2", "reference_aliases": ["B2"]}]
PROMPTS = ["Q one?", "Q one?", "Q two?", "Q two?"]


def fake_rollout(row, model, attempt_id, seed):
    return {"prompt_ids": [1, 2, 3], "completion_ids": [5, 6], "action_mask": [1, 1], "status": "answered",
            "answer": f"ans-{attempt_id}", "seed": seed}


class FixedJudge:
    """Returns results per attempt in order: 'c' correct, 'i' incorrect, 'r' needs_review, 'f' failed."""

    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    def grade(self, cases, *, batch_id, purpose):
        self.calls.append((batch_id, [c.id for c in cases]))
        out = []
        for case, code in zip(cases, self.codes):
            if code == "f":
                out.append(JudgeResult(case.id, None, None, "failed", error="http_529"))
            elif code == "r":
                out.append(JudgeResult(case.id, "needs_review", 0.0, "graded"))
            else:
                v = "correct" if code == "c" else "incorrect"
                out.append(JudgeResult(case.id, v, T.VERDICT_REWARD[v], "graded"))
        self.codes = self.codes[len(cases):]
        return out


def run_batch(judge, tmp_path, log=None):
    return T.build_rollout_batch(prompts=PROMPTS, batch_questions=QUESTIONS, batch_index=0, provider="exa", seed=7,
                                 sizes=SIZES, rollout=fake_rollout, model_adapter=None, judge=judge, ledger=None,
                                 log=log or MemoryLog(), pause_dir=tmp_path / "paused")


def test_attempt_seed_formula_unchanged():
    material = "20261121:3:q9:5"
    assert T.attempt_seed(20261121, 3, "q9", 5) == int.from_bytes(hashlib.sha256(material.encode()).digest()[:4], "big")


def test_null_reward_excluded_from_group_and_counted(tmp_path):
    out = run_batch(FixedJudge("cfci"), tmp_path)
    # group 1: [1, None] -> fewer than two resolved -> zero advantage; group 2: [1, 0] -> +0.5/-0.5
    assert out["precomputed_reward"] == [0.0, 0.0, 0.5, -0.5]
    assert out["_raw_rewards"] == [1.0, None, 1.0, 0.0] and out["_stats"]["dropped_cases"] == 1


def test_pause_when_nulls_exceed_threshold_before_any_update(tmp_path):
    log = MemoryLog()
    with pytest.raises(T.PauseRun):
        run_batch(FixedJudge("cffi"), tmp_path, log)          # 2 judge failures > threshold 1
    saved = json.loads((tmp_path / "paused" / "batch-000.json").read_text())
    assert saved["raw_rewards"] == [1.0, None, None, 0.0] and len(saved["results"]) == 4
    assert [g["status"] for g in saved["gradings"]] == ["graded", "failed", "failed", "graded"]
    assert any(r["event"] == "training_paused" and r["failed"] == 2 and r["needs_review"] == 0 for r in log.rows)


def test_needs_review_counts_as_not_correct_and_never_toward_pause(tmp_path):
    log = MemoryLog()
    out = run_batch(FixedJudge("rrrr"), tmp_path, log)       # 4 needs_review, threshold 1: no pause
    assert out["_raw_rewards"] == [0.0, 0.0, 0.0, 0.0] and out["_stats"]["needs_review"] == 4
    assert out["_stats"]["dropped_cases"] == 0 and out["_stats"]["all_wrong"] == 2
    assert not (tmp_path / "paused").exists()
    row, = [r for r in log.rows if r["event"] == "training_group_summary"]
    assert row["stats"]["needs_review"] == 4 and [g["verdict"] for g in row["gradings"]] == ["needs_review"] * 4


def test_needs_review_is_an_ordinary_zero_in_its_group(tmp_path):
    out = run_batch(FixedJudge("crci"), tmp_path)
    # group 1: [1, 0] -> +0.5/-0.5 (needs_review is a 0, not dropped); group 2: [1, 0]
    assert out["_raw_rewards"] == [1.0, 0.0, 1.0, 0.0] and out["precomputed_reward"] == [0.5, -0.5, 0.5, -0.5]
    assert out["_stats"]["needs_review"] == 1 and out["_stats"]["mixed"] == 2


def test_only_judge_failures_count_toward_pause(tmp_path):
    out = run_batch(FixedJudge("frri"), tmp_path)            # 1 failure (= threshold) + 2 needs_review
    assert out["_raw_rewards"] == [None, 0.0, 0.0, 0.0] and out["_stats"]["needs_review"] == 2
    assert out["_stats"]["dropped_cases"] == 1


def test_old_needs_review_shape_rejected():
    for bad in (JudgeResult("a", "needs_review", None, "pending"), JudgeResult("a", "needs_review", None, "graded"),
                JudgeResult("a", "needs_review", 0.0, "pending")):
        with pytest.raises(ValueError):
            T.rewards_from_judge([{"status": "answered"}], [bad], ["a"])


def test_needs_review_counter_is_part_of_recovery_state():
    assert "needs_review" in T.COUNTER_KEYS and "needs_review" in T.STATS_KEYS and T.RECOVERY_SCHEMA_VERSION == 3


def test_paused_batch_needs_explicit_resolution(tmp_path):
    with pytest.raises(T.PauseRun):
        run_batch(FixedJudge("cffi"), tmp_path)
    paused = tmp_path / "paused"
    with pytest.raises(T.PauseRun):
        T.resume_paused_batch(paused, batch_index=0, judge=FixedJudge(""), sizes=SIZES, provider="exa", log=MemoryLog())
    assert T.resume_paused_batch(paused, batch_index=1, judge=None, sizes=SIZES, provider="exa", log=MemoryLog()) is None
    (paused / "batch-000.resolution.json").write_text(json.dumps({"action": "accept_nulls"}))
    out = T.resume_paused_batch(paused, batch_index=0, judge=FixedJudge(""), sizes=SIZES, provider="exa", log=MemoryLog())
    assert out["_raw_rewards"] == [1.0, None, None, 0.0] and out["precomputed_reward"] == [0.0, 0.0, 0.0, 0.0]
    assert out["completion_ids"] == [[5, 6]] * 4


def test_regrade_failed_only(tmp_path):
    with pytest.raises(T.PauseRun):
        run_batch(FixedJudge("cffi"), tmp_path)
    paused = tmp_path / "paused"
    (paused / "batch-000.resolution.json").write_text(json.dumps({"action": "regrade_failed"}))
    judge = FixedJudge("cr")
    out = T.resume_paused_batch(paused, batch_index=0, judge=judge, sizes=SIZES, provider="exa", log=MemoryLog())
    assert judge.calls[0][1] == ["train:exa:q1:1", "train:exa:q2:0"]   # only the failed cases are regraded
    assert out["_raw_rewards"] == [1.0, 1.0, 0.0, 0.0]               # regraded needs_review is a 0, not null
    assert out["_stats"]["needs_review"] == 1


def test_legacy_paused_batch_with_pending_still_resumes(tmp_path):
    paused = tmp_path / "paused"
    T.persist_paused_batch(paused, batch_index=0, provider="exa",
                           results=[fake_rollout(None, None, "x", 0)] * 4, attempt_ids=list("abcd"),
                           question_ids=["q1", "q1", "q2", "q2"], raw_rewards=[1.0, None, None, 0.0],
                           gradings=[{"attempt_id": "a", "verdict": "correct", "status": "graded"},
                                     {"attempt_id": "b", "verdict": "needs_review", "status": "pending"},
                                     {"attempt_id": "c", "verdict": "needs_review", "status": "pending"},
                                     {"attempt_id": "d", "verdict": "incorrect", "status": "graded"}], cases=[])
    (paused / "batch-000.resolution.json").write_text(json.dumps({"action": "accept_nulls"}))
    out = T.resume_paused_batch(paused, batch_index=0, judge=None, sizes=SIZES, provider="exa", log=MemoryLog())
    assert out["_raw_rewards"] == [1.0, None, None, 0.0] and out["_stats"]["needs_review"] == 2


def test_regrade_that_still_fails_pauses_again(tmp_path):
    with pytest.raises(T.PauseRun):
        run_batch(FixedJudge("cffi"), tmp_path)
    paused = tmp_path / "paused"
    (paused / "batch-000.resolution.json").write_text(json.dumps({"action": "regrade_failed"}))
    with pytest.raises(T.PauseRun):
        T.resume_paused_batch(paused, batch_index=0, judge=FixedJudge("ff"), sizes=SIZES, provider="exa", log=MemoryLog())


def test_failed_result_must_carry_no_verdict():
    bad = [JudgeResult("a", "correct", None, "failed")]
    with pytest.raises(ValueError):
        T.rewards_from_judge([{"status": "answered"}], bad, ["a"])


def test_seed_registry_pairs_arms(tmp_path):
    log = MemoryLog()
    T.check_seed_registry(tmp_path, seed=1, initial_digest="a" * 64, provider="exa", log=log)
    T.check_seed_registry(tmp_path, seed=1, initial_digest="a" * 64, provider="serper", log=log)
    with pytest.raises(RuntimeError):
        T.check_seed_registry(tmp_path, seed=1, initial_digest="b" * 64, provider="keenable", log=log)
    T.check_seed_registry(tmp_path, seed=2, initial_digest="b" * 64, provider="keenable", log=log)
    T.check_seed_registry(None, seed=1, initial_digest="c" * 64, provider="x", log=log)


def test_sizes_and_arms():
    s = T.plan_training_sizes({"training": {}})
    assert (s["questions_per_batch"], s["generations_per_question"], s["updates_per_arm"]) == (8, 8, 30)
    assert s["expected_rollouts"] == 1920 and s["max_null_rewards_per_update"] == 3
    assert T.ARMS == ("exa", "serper", "perplexity", "keenable", "parallel", "no_search", "offline_pool")


class FakeJevClient:
    def __init__(self, choices):
        self.choices = dict(choices)
        self.seen = []

    def grade(self, case, *, case_id, arm, run_id=None, seed=None, condition=None):
        self.seen.append((case_id, case))
        choice = self.choices[case_id]
        if choice == "error":
            raise JevError("http_529")
        p = {"correct": 0.9, "incorrect": 0.05, "needs_review": 0.05}
        return JevGrade(choice=choice, probabilities=p, confidence=0.85, p_chosen=p[choice],
                        reward={"correct": 1.0, "incorrect": 0.0, "needs_review": None}[choice], input_tokens=590,
                        output_tokens=41, latency_s=0.3, model="jev-1.13.0", attempts=1, request_sha256="r" * 64,
                        response_sha256="s" * 64)


def test_jev_training_judge_maps_statuses_and_hides_arm():
    client = FakeJevClient({"a": "correct", "b": "needs_review", "c": "error"})
    judge = JevTrainingJudge(client, arm="parallel", seed=1, concurrency=2)
    cases = [T.JudgeCase(i, "Q?", "A", [], "x") for i in "abc"]
    out = judge.grade(cases, batch_id="b", purpose="training")
    assert [(r.case_id, r.status, r.reward) for r in out] == [("a", "graded", 1.0), ("b", "graded", 0.0),
                                                              ("c", "failed", None)]
    assert all("parallel" not in json.dumps(case) for _, case in client.seen)
