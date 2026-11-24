import json
import os
import re
import sys
import threading
from pathlib import Path

import pytest

from rlo.jsonlog import MemoryLog
from rlo.judges import codex as C
from rlo.judges.rubric import make_case
from rlo.ledger import CostLedger, read_rows

FAKE = Path(__file__).with_name("fake_codex.py")
MASTER_AUTH = '{"auth_mode":"chatgpt","tokens":{"refresh_token":"OLD"}}'


@pytest.fixture
def env(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    codex = bindir / "codex"
    codex.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    codex.chmod(0o755)
    master = tmp_path / "auth" / "auth.json"
    master.parent.mkdir(mode=0o700)
    master.write_text(MASTER_AUTH)
    master.chmod(0o600)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-be-passed")
    monkeypatch.setenv("CODEX_API_KEY", "should-not-be-passed")
    log = MemoryLog()
    passed_envs = []

    def recording_run(argv, **kw):
        passed_envs.append(dict(kw.get("env") or {}))
        import subprocess
        return subprocess.run(argv, **kw)

    judge = C.CodexJudge(codex_bin=codex, model="gpt-test-model", auth_master=master, log=log,
                         ledger=CostLedger(tmp_path / "l.jsonl"), stage="test", timeout_s=20, work_root=work,
                         run=recording_run)
    return {"bindir": bindir, "judge": judge, "master": master, "work": work, "log": log, "tmp": tmp_path,
            "envs": passed_envs}


def set_mode(env, mode):
    (env["bindir"] / "codex.mode").write_text(mode)


def cases(n=3):
    return [(C.opaque_case_id(), make_case(f"Q{i}?", f"A{i}", [f"alias{i}"], f"A{i}")) for i in range(n)]


def records(env):
    path = env["bindir"] / "record.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def test_ok_batch_isolation_flags_and_env(env):
    set_mode(env, "ok")
    cs = cases()
    res = env["judge"].grade_batch(cs, batch_id="b1")
    assert res.ok and set(res.verdicts) == {cid for cid, _ in cs}
    assert res.cli_version == "codex-cli 0.0-fake" and res.model == "gpt-test-model"
    assert res.usage["input_tokens"] == 1000 and res.usage["output_tokens"] == 50
    rec, = records(env)
    argv = rec["argv"]
    for flag in ("--strict-config", "--skip-git-repo-check", "--ephemeral", "--json", "--output-schema", "-o"):
        assert flag in argv
    assert argv[argv.index("-s") + 1] == "read-only" and argv[argv.index("-m") + 1] == "gpt-test-model"
    assert argv[-1] == "-"
    exec_env = env["envs"][-1]
    assert set(exec_env) == {"PATH", "HOME", "CODEX_HOME", "LANG"}
    assert "OPENAI_API_KEY" not in rec["env"] and "CODEX_API_KEY" not in rec["env"]
    assert rec["env"]["HOME"] != os.environ.get("HOME") and rec["env"]["CODEX_HOME"] != str(Path.home() / ".codex")
    assert rec["cwd_listing"] == [] and rec["home_listing"] == ["auth.json", "config.toml"]
    assert rec["auth"] == MASTER_AUTH
    assert 'web_search = "disabled"' in rec["config"] and "shell_tool = false" in rec["config"]
    assert 'model = "gpt-test-model"' in rec["config"] and 'cli_auth_credentials_store = "file"' in rec["config"]
    assert list(env["work"].iterdir()) == []                    # per-run directories deleted
    row, = read_rows(env["tmp"] / "l.jsonl")
    assert row["vendor"] == "codex" and row["ok"] is True and row["results"] == 3 and row["tokens_in"] == 1000


def test_prompt_is_blind_and_complete(env):
    cs = cases(4)
    prompt = C.build_prompt(cs)
    assert all(cid in prompt for cid, _ in cs)
    low = prompt.lower()
    for word in ("exa", "serper", "perplexity", "keenable", "parallel", "offline", "arm", "seed", "jev", "base model"):
        assert not re.search(r"\b" + re.escape(word) + r"\b", low), word


@pytest.mark.parametrize("mode,error", [("tool", "tool_used"), ("missing", "invalid_final_message"),
                                        ("usage_limit", "usage_limit"), ("write_cwd", "cwd_modified"),
                                        ("bad_json", "invalid_final_message")])
def test_failure_modes(env, mode, error):
    set_mode(env, mode)
    res = env["judge"].grade_batch(cases(), batch_id="b")
    assert not res.ok and res.error == error and res.verdicts == {}
    row, = read_rows(env["tmp"] / "l.jsonl")
    assert row["ok"] is False and row["error"] == error
    assert list(env["work"].iterdir()) == []


def test_timeout(env):
    set_mode(env, "hang")
    env["judge"].timeout_s = 1
    res = env["judge"].grade_batch(cases(), batch_id="b")
    assert res.error == "timeout" and not res.ok


def test_refreshed_auth_written_back_privately(env):
    set_mode(env, "refresh")
    res = env["judge"].grade_batch(cases(), batch_id="b")
    assert res.ok and res.auth_refreshed
    assert '"NEW"' in env["master"].read_text()
    assert (env["master"].stat().st_mode & 0o777) == 0o600
    set_mode(env, "ok")
    env["judge"].grade_batch(cases(), batch_id="b2")
    assert '"NEW"' in records(env)[-1]["auth"]


def test_runs_are_serialized(env):
    set_mode(env, "slow")
    threads = [threading.Thread(target=env["judge"].grade_batch, args=(cases(),), kwargs={"batch_id": f"b{i}"})
               for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    spans = sorted((r["start"], r["end"]) for r in records(env))
    assert len(spans) == 3
    assert all(spans[i][1] <= spans[i + 1][0] for i in range(2))


def test_inputs_validated(env):
    with pytest.raises(ValueError):
        env["judge"].grade_batch([("exa-0001", make_case("q", "a", [], "a"))], batch_id="b")
    with pytest.raises(ValueError):
        env["judge"].grade_batch([(C.opaque_case_id(), {**make_case("q", "a", [], "a"), "arm": "exa"})], batch_id="b")
    cid = C.opaque_case_id()
    with pytest.raises(ValueError):
        env["judge"].grade_batch([(cid, make_case("q", "a", [], "a"))] * 2, batch_id="b")
    with pytest.raises(ValueError):
        C.CodexJudge(codex_bin=env["bindir"] / "codex", model="", auth_master=env["master"], log=MemoryLog(),
                     ledger=None, stage="test")


def test_config_template_with_effort(env):
    env["judge"].reasoning_effort = "low"
    text = env["judge"].config_text()
    assert 'model_reasoning_effort = "low"' in text.split("[history]")[0]


def test_batch_order_is_shuffled_and_mapping_kept(env):
    set_mode(env, "by_text")
    cs = [(C.opaque_case_id(), make_case(f"Q{i}?", f"A{i}", [], f"A{i}" if i % 2 else "wrong")) for i in range(10)]
    res = env["judge"].grade_batch(cs, batch_id="shuffle-1")
    order = records(env)[-1]["order"]
    assert sorted(order) == sorted(cid for cid, _ in cs) and order != [cid for cid, _ in cs]
    for i, (cid, _) in enumerate(cs):
        assert res.verdicts[cid]["verdict"] == ("correct" if i % 2 else "incorrect")


def test_compare_batched_vs_single_agreement_and_disagreement(env):
    cs = [(C.opaque_case_id(), make_case(f"Q{i}?", f"A{i}", [], f"A{i}" if i % 3 else "x")) for i in range(20)]
    set_mode(env, "by_text")
    rep = C.compare_batched_vs_single(env["judge"], cs, batch_size=10, seed=1)
    assert rep["compared"] == 20 and rep["agree"] == 20 and rep["disagree"] == []
    set_mode(env, "first_wrong")
    rep = C.compare_batched_vs_single(env["judge"], cs, batch_size=10, seed=1)
    assert rep["compared"] == 20 and len(rep["disagree"]) == 2
