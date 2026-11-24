import json

import pytest

from rlo.data import codex_screen as S
from rlo.judges import codex as C
from tests.test_codex import env, records, set_mode  # noqa: F401  (fixture reuse: same fake binary, same isolation)


def items():
    return [(C.opaque_case_id(), S.make_item("Plain Q?", "A", ["a"])),
            (C.opaque_case_id(), S.make_item("AMBIG Q?", "B", [])),
            (C.opaque_case_id(), S.make_item("Dated Q?", "OLD", []))]


def test_screen_flags_with_one_reason_and_same_isolation(env):
    its = items()
    res = S.screen_batch(env["judge"], its, batch_id="s1")
    assert res.ok and res.error is None
    got = {iid: res.verdicts[iid]["reason"] for iid, _ in its}
    assert list(got.values()) == ["none", "multiple_readings", "wrong_or_outdated_gold"]
    rec, = records(env)
    assert "--strict-config" in rec["argv"] and rec["cwd_listing"] == []
    assert 'web_search = "disabled"' in rec["config"] and "shell_tool = false" in rec["config"]
    assert set(rec["env"]) <= {"PATH", "HOME", "CODEX_HOME", "LANG", "PWD", "SHLVL", "_", "__CF_USER_TEXT_ENCODING"}
    sent = json.loads(rec["prompt"].split("ITEMS:\n", 1)[1])
    assert all(set(x) == {"id", "question", "reference_answer", "reference_aliases"} for x in sent)
    assert rec["prompt"].startswith(S.prompt_text().rstrip())


def test_flag_without_reason_rejects_batch(env):
    set_mode(env, "screen_inconsistent")
    res = S.screen_batch(env["judge"], items(), batch_id="s2")
    assert not res.ok and res.error == "invalid_final_message" and res.verdicts == {}


def test_tool_use_rejects_screen_batch(env):
    set_mode(env, "tool")
    res = S.screen_batch(env["judge"], items(), batch_id="s3")
    assert not res.ok and res.error == "tool_used" and res.verdicts == {}


def test_inputs_validated(env):
    with pytest.raises(ValueError):
        S.screen_batch(env["judge"], [("not-hex", S.make_item("Q", "A", []))], batch_id="x")
    with pytest.raises(ValueError):
        S.screen_batch(env["judge"], [(C.opaque_case_id(), {**S.make_item("Q", "A", []), "candidate_answer": "A"})],
                       batch_id="x")


def test_parse_entry_rules():
    assert S.parse_entry({"id": "x", "decision": "keep", "reason": "none", "note": ""})["decision"] == "keep"
    for bad in ({"decision": "keep", "reason": "multiple_readings"}, {"decision": "flag", "reason": "none"},
                {"decision": "flag", "reason": "other"}):
        with pytest.raises(ValueError):
            S.parse_entry({"id": "x", "note": "", **bad})
