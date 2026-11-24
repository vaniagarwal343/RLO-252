import json
import sys
from pathlib import Path

import pytest

from rlo.data import sampler as S
from rlo.data import screen as SC
from rlo.jsonlog import MemoryLog

ROOT = Path(__file__).resolve().parents[1]
PROMPT = (ROOT / "config" / "screen" / "question_screen.formal-002.txt").read_text()
FAKE = r'''
import json, sys, os
args = sys.argv[1:]
mode = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mode")).read().strip()
cases = json.loads(sys.stdin.read())
assert args[args.index("--model") + 1] == "claude-fable-5-1" and args[-1] == "--print"
if mode == "ratelimit":
    print("You've hit your session limit"); sys.exit(1)
items = [{"id": c["id"], "decision": "drop" if "bad" in c["question"] else "keep",
          "category": "underdetermined" if "bad" in c["question"] else "none", "reason": "r"} for c in cases]
if mode == "malformed":
    items = items[:-1]
out = {"is_error": False, "subtype": "success", "num_turns": 1, "result": json.dumps({"items": items}),
       "modelUsage": {"claude-fable-5-1": {"inputTokens": 10, "outputTokens": 5}}, "usage": {"server_tool_use": {}}}
print(json.dumps(out))
'''


@pytest.fixture
def cli(tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    (d / "fake.py").write_text(FAKE)
    (d / "mode").write_text("ok")
    exe = d / "claude"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{d / "fake.py"}" "$@"\n')
    exe.chmod(0o755)
    return d


def items(n):
    return [{"id": f"q{i}", "dataset": "musique", "question": ("bad " if i % 3 == 0 else "") + f"question {i}?",
             "reference_answer": "a", "reference_aliases": []} for i in range(n)]


def test_prompt_is_septembers():
    import hashlib
    assert hashlib.sha256(PROMPT.encode()).hexdigest() == SC.PROMPT_SHA256


def test_screen_batches_maps_ids_and_saves(cli, tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    out = SC.run_screen(items(70), prompt_text=PROMPT, cli_path=cli / "claude", out_dir=tmp_path / "out",
                        log=MemoryLog(), environ=env)
    assert len(out) == 70 and {d["chunk"] for d in out} == {1, 2}
    assert [d["id"] for d in out if d["decision"] == "drop"] == [f"q{i}" for i in range(0, 70, 3)]
    req = json.loads((tmp_path / "out" / "chunk001" / "attempt01" / "request.json").read_text())
    assert req["id_map"]["case001"] == "q0" and "ANTHROPIC_API_KEY" not in req["environment_keys"]


def test_forbidden_api_key_and_wrong_prompt(cli, tmp_path):
    with pytest.raises(SC.ScreenError):
        SC.run_screen(items(2), prompt_text=PROMPT, cli_path=cli / "claude", out_dir=tmp_path / "o", log=MemoryLog(),
                      environ={"PATH": "/bin", "ANTHROPIC_API_KEY": "x"})
    with pytest.raises(SC.ScreenError):
        SC.run_screen(items(2), prompt_text=PROMPT + " ", cli_path=cli / "claude", out_dir=tmp_path / "o2",
                      log=MemoryLog(), environ={"PATH": "/bin"})


def test_rate_limit_waits_then_gives_up_within_budget(cli, tmp_path):
    (cli / "mode").write_text("ratelimit")
    waits = []
    with pytest.raises(SC.ScreenError):
        SC.run_screen(items(2), prompt_text=PROMPT, cli_path=cli / "claude", out_dir=tmp_path / "o", log=MemoryLog(),
                      environ={"PATH": "/bin"}, sleep=waits.append)
    assert waits[:3] == [60.0, 120.0, 240.0] and sum(waits) <= SC.RETRY["per_call_wait_budget_seconds"]


def test_malformed_retried_twice_then_fails(cli, tmp_path):
    (cli / "mode").write_text("malformed")
    log = MemoryLog()
    with pytest.raises(SC.ScreenError):
        SC.run_screen(items(3), prompt_text=PROMPT, cli_path=cli / "claude", out_dir=tmp_path / "o", log=log,
                      environ={"PATH": "/bin"})
    assert [r["kind"] for r in log.rows] == ["malformed"] * 3


def test_argv_matches_september():
    argv = SC.build_argv("claude", "SYS")
    assert argv[1:3] == ["--safe-mode", "--restricted"] and argv[argv.index("--effort") + 1] == "medium"
    assert argv[argv.index("--max-turns") + 1] == "1" and argv[argv.index("--system-prompt") + 1] == "SYS"


def test_family_cap_two_for_exam_and_finalize():
    from tests.test_sampler import sources
    src = sources()
    # give two musique dev questions a shared component so they form one family
    src["musique_dev"][1]["question_decomposition"][0]["id"] = src["musique_dev"][2]["question_decomposition"][0]["id"]
    sel, stats = S.select(src, seed=2, sept_used=set(), train_targets={"hotpotqa": 3, "musique": 3},
                          exam_targets={"hotpotqa": 3, "musique": 10}, max_per_family={"exam": {"musique": 2}},
                          allow_short=True)
    fams = [r["family_sha256"] for r in sel["exam"] if r["dataset"] == "musique"]
    assert max(fams.count(f) for f in fams) <= 2 and stats["supply"]["exam/musique"] == {"wanted": 10, "got": 10}
    chk = S.check_disjoint(sel, set())
    assert chk["train_exam_family_overlap"] == 0 and chk["train_exam_supporting_title_overlap"] == 0
    keep = {(r["dataset"], r["id"]) for r in sel["exam"] + sel["train"]} - {("musique", sel["exam"][0]["id"])}
    final, short = S.finalize_after_screen(sel, keep, {"exam": {"hotpotqa": 3, "musique": 9}, "train": {"hotpotqa": 3, "musique": 3}})
    assert short == {} and len(final["exam"]) == 12
    final, short = S.finalize_after_screen(sel, keep, {"exam": {"hotpotqa": 3, "musique": 10}, "train": {"hotpotqa": 3, "musique": 3}})
    assert short == {"exam/musique": {"target": 10, "kept": 9}}
