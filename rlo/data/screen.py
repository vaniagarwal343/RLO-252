"""September's ambiguity screen, unchanged (port of tools/formal_v2_001/judge_v2.py screen path).

Same prompt file (config/screen/question_screen.formal-002.txt, sha256 01744a5b...), same batch note, same
CLI argv, same whitelisted environment, 64 items per call, opaque ids case001..., compact sorted-key JSON
on stdin, same output validation, and the same retry policy (rate-limit/transient: wait 60 s doubling to
1,800 s within 10,800 s per call; malformed output: at most 2 immediate retries). The model decides keep or
drop; nothing here overrides it. Every request and response is saved under the private output directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

MODEL = "claude-fable-5-1"
PROMPT_SHA256 = "01744a5b978eb116dee8bfb0b1ae547475af9a89d16d1214b5c6aea746678293"
CATEGORIES = frozenset({"none", "underdetermined", "granularity", "ambiguous_reference", "time_dependent",
                        "suspect_key", "term_vs_gloss", "name_vs_description", "malformed"})
DECISIONS = frozenset({"keep", "drop"})
ENV_WHITELIST = ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "TERM", "PATH",
                 "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR")
ENV_FORBIDDEN = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
ENV_FIXED = {"CLAUDE_CODE_MAX_RETRIES": "0", "DISABLE_TELEMETRY": "1", "DISABLE_AUTOUPDATER": "1",
             "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
RATE_LIMIT_MARKERS = ("hit your session limit", "hit your weekly limit", "usage limit", "rate limit",
                      "429", "overloaded", "529")
RETRY = {"initial_wait_seconds": 60, "max_wait_seconds": 1800, "per_call_wait_budget_seconds": 10800,
         "max_attempts_per_batch": 12, "max_malformed_retries": 2}
CASES_PER_CALL = 64
TIMEOUT_SECONDS = 295


class ScreenError(RuntimeError):
    pass


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def batch_note(count):
    return (f"\n\nBATCH FORMAT NOTE: The input is a JSON array of {count} independent items. Screen each "
            f"separately. Return exactly one JSON object, without markdown, {{\"items\":[{{id,decision,category,reason}}, ...]}} "
            "with every input id exactly once in input order. Keep reasons at most 200 characters.")


def build_argv(cli_path, system_prompt, model=MODEL):
    return [str(cli_path), "--safe-mode", "--restricted", "--tools", "", "--disallowedTools", "*",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--settings", '{"disableAllHooks":true,"forceLoginMethod":"claudeai"}',
            "--no-chrome", "--no-session-persistence", "--model", str(model),
            "--effort", "medium", "--max-turns", "1", "--prompt-suggestions", "false",
            "--system-prompt", system_prompt, "--output-format", "json", "--print"]


def screen_environment(environ):
    present = [name for name in ENV_FORBIDDEN if name in environ]
    if present:
        raise ScreenError("Forbidden credential variable present: " + ", ".join(sorted(present)))
    env = {name: environ[name] for name in ENV_WHITELIST if name in environ}
    if "PATH" not in env:
        raise ScreenError("PATH is required")
    env.update(ENV_FIXED)
    return env


def parse_cli_output(stdout, *, expected_ids, model=MODEL):
    """Validate the CLI's JSON completion; return (rows, model_usage) or raise ValueError."""
    actual = json.loads(stdout)
    if not (isinstance(actual, dict) and actual.get("is_error") is False and actual.get("subtype") == "success"
            and actual.get("num_turns") == 1):
        raise ValueError("CLI did not report one successful turn")
    usage = actual.get("modelUsage")
    if not (isinstance(usage, dict) and set(usage) == {model} and isinstance(usage[model], dict)):
        raise ValueError("Unexpected or fallback model")
    item = usage[model]
    if item.get("canonicalModel", model) != model or item.get("provider", "firstParty") != "firstParty":
        raise ValueError("Unexpected canonical model or provider")
    if item.get("webSearchRequests", 0) != 0:
        raise ValueError("Unexpected web search")
    tools = (actual.get("usage") or {}).get("server_tool_use") or {}
    if any(v != 0 for v in tools.values()):
        raise ValueError("Unexpected server tool use")
    result = json.loads(actual.get("result"))
    if not (isinstance(result, dict) and set(result) == {"items"}):
        raise ValueError("Invalid result object")
    rows = result["items"]
    if not (isinstance(rows, list) and len(rows) == len(expected_ids)):
        raise ValueError("Incomplete result coverage")
    if not all(isinstance(r, dict) and set(r) == {"id", "decision", "category", "reason"} for r in rows):
        raise ValueError("Malformed result row fields")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(expected_ids):
        raise ValueError("Result ids missing, repeated or unknown")
    for r in rows:
        if not (isinstance(r["reason"], str) and 0 < len(r["reason"].strip()) <= 2000):
            raise ValueError("Invalid reason")
        if r["decision"] not in DECISIONS or r["category"] not in CATEGORIES:
            raise ValueError("Invalid decision or category")
    return rows, usage


def run_screen(items, *, prompt_text, cli_path, out_dir, log, environ=None, run=subprocess.run, sleep=time.sleep,
               clock=time.monotonic, cases_per_call=CASES_PER_CALL, timeout_s=TIMEOUT_SECONDS, model=MODEL):
    """items: [{id, question, reference_answer, reference_aliases}]. Returns decisions with the real ids."""
    if hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() != PROMPT_SHA256:
        raise ScreenError("Screen prompt differs from September's frozen prompt")
    env = screen_environment(os.environ if environ is None else environ)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions = []
    for chunk_no, start in enumerate(range(0, len(items), cases_per_call), 1):
        chunk = items[start:start + cases_per_call]
        opaque = [f"case{i:03d}" for i in range(1, len(chunk) + 1)]
        cases = [{"id": o, "question": it["question"], "reference_answer": it["reference_answer"],
                  "reference_aliases": list(it.get("reference_aliases") or [])} for it, o in zip(chunk, opaque)]
        system_prompt = prompt_text + batch_note(len(cases))
        argv = build_argv(cli_path, system_prompt, model)
        payload = canonical_json(cases) + "\n"
        waited, wait, malformed, attempt = 0.0, float(RETRY["initial_wait_seconds"]), 0, 0
        while True:
            attempt += 1
            if attempt > RETRY["max_attempts_per_batch"]:
                raise ScreenError(f"chunk {chunk_no}: attempt limit reached")
            folder = out_dir / f"chunk{chunk_no:03d}" / f"attempt{attempt:02d}"
            folder.mkdir(parents=True, exist_ok=False)
            workspace = Path(tempfile.mkdtemp(prefix="screen-ws-"))
            started = clock()
            try:
                proc = run(argv, input=payload, capture_output=True, text=True, timeout=timeout_s, env=env,
                           cwd=str(workspace))
                status, code, stdout, stderr = "complete", proc.returncode, proc.stdout or "", proc.stderr or ""
            except subprocess.TimeoutExpired:
                status, code, stdout, stderr = "timeout", None, "", ""
            finally:
                try:
                    workspace.rmdir()
                except OSError:
                    pass
            seconds = clock() - started
            (folder / "request.json").write_text(json.dumps({
                "argv_without_prompt": [a for a in argv if a != system_prompt], "system_prompt_sha256":
                hashlib.sha256(system_prompt.encode()).hexdigest(), "input_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "environment_keys": sorted(env), "id_map": dict(zip(opaque, [it["id"] for it in chunk]))}, indent=1))
            (folder / "response.raw.json").write_text(json.dumps({"status": status, "exit_code": code, "seconds": seconds,
                                                                   "stdout": stdout, "stderr": stderr[-20000:]}))
            combined = (stdout + "\n" + stderr).lower()
            if status != "complete" or code != 0:
                kind = "rate_limit" if any(m in combined for m in RATE_LIMIT_MARKERS) else "transient"
            else:
                try:
                    rows, usage = parse_cli_output(stdout, expected_ids=opaque, model=model)
                    kind = "ok"
                except (ValueError, TypeError, KeyError):
                    kind = "malformed"
            log.write("screen_call", chunk=chunk_no, attempt=attempt, kind=kind, seconds=seconds, items=len(cases),
                      exit_code=code)
            if kind == "ok":
                by_id = {r["id"]: r for r in rows}
                for it, o in zip(chunk, opaque):
                    decisions.append({"id": it["id"], "dataset": it.get("dataset"), "role": it.get("role"),
                                      "decision": by_id[o]["decision"], "category": by_id[o]["category"],
                                      "reason": by_id[o]["reason"], "chunk": chunk_no, "prompt_sha256": PROMPT_SHA256})
                usage_row = next(iter(usage.values()))
                (folder / "usage.json").write_text(json.dumps(usage_row))
                break
            if kind == "malformed":
                malformed += 1
                if malformed > RETRY["max_malformed_retries"]:
                    raise ScreenError(f"chunk {chunk_no}: malformed output after retries")
                continue
            if waited + wait > RETRY["per_call_wait_budget_seconds"]:
                raise ScreenError(f"chunk {chunk_no}: wait budget exhausted ({kind})")
            sleep(wait)
            waited += wait
            wait = min(wait * 2, RETRY["max_wait_seconds"])
    return decisions
