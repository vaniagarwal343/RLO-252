"""Stand-in for the codex binary in tests. Mode comes from <this dir>/codex.mode; records go to <this dir>/record.jsonl."""
import json
import os
import sys
import time
from pathlib import Path

args = sys.argv[1:]


def main():
    here = Path(os.environ["PATH"].split(":")[0])
    mode = (here / "codex.mode").read_text().strip() if (here / "codex.mode").exists() else "ok"
    if args == ["--version"]:
        print("codex-cli 0.0-fake")
        return 0
    assert args[0] == "exec"
    opt = {args[i]: args[i + 1] for i in range(1, len(args) - 1) if args[i].startswith("-") and not args[i + 1].startswith("-")}
    prompt = sys.stdin.read()
    codex_home = Path(os.environ["CODEX_HOME"])
    cwd = Path(opt["-C"])
    record = {"start": time.time(), "argv": args, "env": dict(os.environ), "cwd_listing": sorted(os.listdir(cwd)),
              "home_listing": sorted(os.listdir(codex_home)), "config": (codex_home / "config.toml").read_text(),
              "auth": (codex_home / "auth.json").read_text(), "prompt": prompt, "proc_cwd": os.getcwd()}
    if "ITEMS:\n" in prompt:   # second question screen
        return screen(prompt, opt, here, mode, record)
    record["order"] = [c["case_id"] for c in json.loads(prompt.split("CASES:\n", 1)[1])]
    if mode == "slow":
        time.sleep(0.3)
    if mode == "hang":
        time.sleep(5)
    cases = json.loads(prompt.split("CASES:\n", 1)[1])
    ids = [c["case_id"] for c in cases]
    print(json.dumps({"type": "thread.started", "thread_id": "t1"}))
    print(json.dumps({"type": "turn.started"}))
    if mode == "tool":
        print(json.dumps({"type": "item.completed", "item": {"id": "i1", "type": "command_execution", "command": "ls"}}))
    if mode == "usage_limit":
        sys.stderr.write("ERROR: You've hit your usage limit. Try again later.\n")
        return 1
    if mode == "refresh":
        (codex_home / "auth.json").write_text('{"auth_mode":"chatgpt","tokens":{"refresh_token":"NEW"}}')
    if mode == "write_cwd":
        (cwd / "notes.txt").write_text("x")
    if mode in ("by_text", "first_wrong"):
        grades = [{"case_id": c["case_id"],
                   "verdict": "correct" if c["candidate_answer"] == c["reference_answer"] else "incorrect",
                   "reason": "compared"} for c in cases]
        if mode == "first_wrong" and len(grades) > 1:
            grades[0]["verdict"] = "incorrect" if grades[0]["verdict"] == "correct" else "correct"
    else:
        grades = [{"case_id": i, "verdict": "correct", "reason": "matches"} for i in ids]
    if mode == "missing":
        grades = grades[:-1]
    out = Path(opt["-o"])
    out.write_text("not json" if mode == "bad_json" else json.dumps({"grades": grades}))
    print(json.dumps({"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": "done"}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 0,
                                                          "output_tokens": 50, "reasoning_output_tokens": 0}}))
    record["end"] = time.time()
    with (here / "record.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    return 0


def screen(prompt, opt, here, mode, record):
    """Flags items whose question contains AMBIG (multiple_readings) or whose answer is OLD (wrong_or_outdated_gold)."""
    items = json.loads(prompt.split("ITEMS:\n", 1)[1])
    record["order"] = [i["id"] for i in items]
    out = []
    for i in items:
        reason = ("multiple_readings" if "AMBIG" in i["question"] else
                  "wrong_or_outdated_gold" if i["reference_answer"] == "OLD" else "none")
        out.append({"id": i["id"], "decision": "keep" if reason == "none" else "flag", "reason": reason, "note": "n"})
    if mode == "screen_inconsistent":
        out[0] = {**out[0], "decision": "flag", "reason": "none"}
    if mode == "tool":
        print(json.dumps({"type": "item.completed", "item": {"id": "i1", "type": "web_search", "query": "x"}}))
    Path(opt["-o"]).write_text(json.dumps({"items": out}))
    print(json.dumps({"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": "done"}}))
    print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 500, "output_tokens": 20}}))
    with (here / "record.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
