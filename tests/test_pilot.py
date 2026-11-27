"""Pilot driver pieces that can be checked off the pod: allowance guard, scheduling, watchdog rule, copy set,
settings hash."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pod_pilot as P  # noqa: E402
import pod_watchdog as W  # noqa: E402
import settings_hash as H  # noqa: E402


def outcome(paid=False, remaining=99000, error=None):
    usage = {"vendor_usage": json.dumps({"paid": paid, "credits_remaining": remaining}),
             "vendor_credits_remaining": float(remaining)}
    return SimpleNamespace(usage=usage, error_code=error)


class FakeTool:
    name = "keenable"

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def search(self, query, *, attempt_id=None):
        self.calls += 1
        return self.outcomes.pop(0)


def test_guard_stops_before_next_request_after_paid_call():
    tool = FakeTool([outcome(), outcome(paid=True), outcome()])
    g = P.GuardedTool(tool, P.AllowanceGuard(max_calls=100, credits_floor=100))
    g.search("a")
    g.search("b")
    with pytest.raises(P.KeenableAllowanceReached):
        g.search("c")
    assert tool.calls == 2


def test_guard_trips_on_402_floor_and_cap():
    for o in (SimpleNamespace(usage={}, error_code="http_402"), outcome(remaining=50)):
        tool = FakeTool([o, outcome()])
        g = P.GuardedTool(tool, P.AllowanceGuard(max_calls=100, credits_floor=100))
        g.search("a")
        with pytest.raises(P.KeenableAllowanceReached):
            g.search("b")
        assert tool.calls == 1
    tool = FakeTool([outcome(), outcome(), outcome()])
    g = P.GuardedTool(tool, P.AllowanceGuard(max_calls=2, credits_floor=100))
    g.search("a")
    g.search("b")
    with pytest.raises(P.KeenableAllowanceReached):
        g.search("c")
    assert tool.calls == 2


def test_failed_search_without_usage_does_not_trip():
    tool = FakeTool([SimpleNamespace(usage={}, error_code="http_429"), outcome()])
    g = P.GuardedTool(tool, P.AllowanceGuard(max_calls=100, credits_floor=100))
    g.search("a")
    g.search("b")
    assert tool.calls == 2


def test_schedule_two_then_third_and_halt():
    seeds = [1, 2, 3]
    assert P.plan_launches(seeds, set(), {}, False, 2) == [1, 2]
    assert P.plan_launches(seeds, {1, 2}, {}, False, 2) == []
    assert P.plan_launches(seeds, {2}, {1: 0}, False, 2) == [3]
    assert P.plan_launches(seeds, {2}, {1: 3}, True, 2) == []
    assert P.plan_launches(seeds, set(), {}, False, 1) == [1]
    assert P.plan_launches(seeds, {1}, {}, False, 1) == []


def test_watchdog_rule():
    d = dict(hard_deadline=1000, grace=60, done_epoch=None, supervisor_alive=True, supervisor_gone_since=None)
    assert W.decide(now=10, **d)[0] is False
    assert W.decide(now=1000, **d)[0] is True
    assert W.decide(now=100, **{**d, "done_epoch": 50})[0] is False
    assert W.decide(now=110, **{**d, "done_epoch": 50})[0] is True
    gone = {**d, "supervisor_alive": False, "supervisor_gone_since": 10}
    assert W.decide(now=60, **gone)[0] is False
    assert W.decide(now=70, **gone)[0] is True


def test_copy_set_skips_checkpoint_tensors(tmp_path):
    for rel in ("keenable-s1/trace.jsonl", "keenable-s1/arm/final_adapter/adapter_model.safetensors",
                "keenable-s1/arm/checkpoints/checkpoint-3/optimizer.pt",
                "keenable-s1/arm/checkpoints/checkpoint-3/adapter_model.safetensors",
                "keenable-s1/arm/checkpoints/checkpoint-3/recovery_state.json", "MANIFEST.sha256.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    got = {p.as_posix() for p in P.copy_set(tmp_path)}
    assert got == {"keenable-s1/trace.jsonl", "keenable-s1/arm/final_adapter/adapter_model.safetensors",
                   "keenable-s1/arm/checkpoints/checkpoint-3/recovery_state.json"}


def test_settings_hash_covers_config_manifest_prompts():
    files = H.settings_files()
    for rel in ("config/rlo.draft.json", "config/questions.manifest.json", "config/screen/question_screen2.codex-002.txt",
                "rlo/rl/rollout.py", "rlo/judges/rubric.py"):
        assert rel in files
    assert H.settings_hash()["sha256"] == H.settings_hash()["sha256"]


def test_settings_hash_covers_whole_package_and_pod_scripts():
    files = set(H.settings_files())
    package = {p.relative_to(ROOT).as_posix() for p in (ROOT / "rlo").rglob("*.py") if "__pycache__" not in p.parts}
    pod = {p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts").glob("pod_*.py")}
    assert package <= files and pod <= files
    assert {"scripts/pod_pilot.py", "scripts/pod_watchdog.py", "scripts/pod_stage2.py", "rlo/rl/trainer.py",
            "rlo/rl/jev_judge.py", "config/vendors.draft.json", "config/blocklist.draft.json",
            "config/september/requirements-linux-py311-cu128.pip.txt"} <= files
    assert "config/settings.sha256.json" not in files and not any("__pycache__" in f for f in files)
    assert not any(f.startswith(("tests/", "private/")) for f in files)
    assert not any("difficulty" in f or f.startswith("analysis/") for f in files)   # freeze, 2026-11-24


def test_pilot_config():
    c = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    p = c["pilot"]
    assert p["arm"] == "keenable" and p["seeds"] == c["seeds"]["values"] and p["concurrent_runs"] == 1
    assert p["caps"]["pod_hours"] == 90 and p["training_only"] is True
    assert p["keenable_guard"]["max_calls_per_run"] == c["training"]["attempts_per_run"] * 3


class FakeRunpodError(Exception):
    def __init__(self, detail):
        super().__init__("http_400")
        self.detail = detail


class FakeClient:
    def __init__(self, start_ok, create_ok, cost=None, volume_block=False):
        self.start_ok, self.create_ok, self.cost, self.volume_block = start_ok, create_ok, cost or {}, volume_block
        self.pods = {"old": {"id": "old", "status": "EXITED", "gpu": {"id": "NVIDIA A40"}, "dataCenterId": "CA-MTL-1",
                             "cost": 0.59}}
        self.calls = []

    def get_pod(self, pid):
        return self.pods[pid]

    def action(self, pid, act):
        self.calls.append((act, pid))
        if act == "start" and not self.start_ok:
            raise FakeRunpodError("There are not enough free GPUs on the host machine to start this pod.")
        if act == "terminate":
            self.pods[pid]["status"] = "TERMINATED"
            self.volume_block = False
        if act == "start":
            self.pods[pid]["status"] = "RUNNING"

    def stop(self, pid):
        self.pods[pid]["status"] = "EXITED"

    def create_pod(self, spec, *, name, volume_id):
        gpu = spec["gpu_type_id"]
        self.calls.append(("create", gpu))
        if self.volume_block:
            raise FakeRunpodError("network volume is already attached to another pod")
        if gpu not in self.create_ok:
            raise FakeRunpodError("There are no longer any instances available with the requested specifications.")
        pid = f"new-{len(self.pods)}"
        self.pods[pid] = {"id": pid, "status": "RUNNING", "gpu": {"id": gpu}, "dataCenterId": "CA-MTL-1",
                          "cost": self.cost.get(gpu, 0.59 if gpu == "NVIDIA A40" else 0.69)}
        return self.pods[pid]

    def wait_for(self, pid, wanted, **kw):
        self.pods[pid]["status"] = wanted
        return self.pods[pid]


@pytest.fixture
def driver(monkeypatch, tmp_path):
    import pilot as D
    st = {"pod_id": "old", "volume_id": "vol"}
    pst = {}
    monkeypatch.setattr(D.S, "state", lambda: dict(st))
    monkeypatch.setattr(D.S, "save", lambda s: st.update(s))
    monkeypatch.setattr(D, "pstate", lambda: json.loads(json.dumps(pst)))
    monkeypatch.setattr(D, "psave", lambda s: (pst.clear(), pst.update(s)))
    monkeypatch.setattr(D, "log", lambda m: None)
    monkeypatch.setattr(D, "_spec", lambda gpu: {"gpu_type_id": gpu})
    return D, st, pst


def test_acquire_prefers_existing_then_a40_then_a6000(driver, monkeypatch):
    D, st, pst = driver
    c = FakeClient(start_ok=True, create_ok=set())
    monkeypatch.setattr(D.S, "client", lambda: c)
    assert D.acquire_once()["id"] == "old"
    c = FakeClient(start_ok=False, create_ok={"NVIDIA RTX A6000"})
    monkeypatch.setattr(D.S, "client", lambda: c)
    st["pod_id"] = "old"
    pod = D.acquire_once()
    assert pod["gpu"]["id"] == "NVIDIA RTX A6000"
    assert [x for x in c.calls if x[0] == "create"] == [("create", "NVIDIA A40"), ("create", "NVIDIA RTX A6000")]
    assert ("terminate", "old") not in c.calls and st["pod_id"] == pod["id"]


def test_acquire_none_when_nothing_starts(driver, monkeypatch):
    D, st, pst = driver
    c = FakeClient(start_ok=False, create_ok=set())
    monkeypatch.setattr(D.S, "client", lambda: c)
    assert D.acquire_once() is None
    assert ("terminate", "old") not in c.calls


def test_old_pod_terminated_only_for_volume_attach(driver, monkeypatch):
    D, st, pst = driver
    c = FakeClient(start_ok=False, create_ok={"NVIDIA A40"}, volume_block=True)
    monkeypatch.setattr(D.S, "client", lambda: c)
    pod = D.acquire_once()
    assert ("terminate", "old") in c.calls and pod["gpu"]["id"] == "NVIDIA A40"
    assert pst["original_pod_terminated"]["pod_id"] == "old"


def test_rate_ceiling_stops_pod(driver, monkeypatch):
    D, st, pst = driver
    c = FakeClient(start_ok=False, create_ok={"NVIDIA RTX A6000"}, cost={"NVIDIA RTX A6000": 0.95})
    monkeypatch.setattr(D.S, "client", lambda: c)
    with pytest.raises(SystemExit):
        D.acquire_once()
    assert c.pods[st["pod_id"]]["status"] == "EXITED"


def test_train_refuses_existing_run_dir_and_unknown_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT", tmp_path)
    run = tmp_path / "keenable-s20261121"
    run.mkdir()
    (run / "trace.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="REFUSED"):
        P.train("keenable", 20261121)
    with pytest.raises(SystemExit, match="not in the queue"):
        P.train("valyu", 20261121)
    # the seed registry is shared by every arm of a seed (identical LoRA init is checked there), so a
    # registered seed is not a refusal; the driver moves earlier pilot output (and its registry) aside first


# ---------------------------------------------------------------- training queue (2026-11-23)

def fail(status, text=""):
    return SimpleNamespace(ok=False, usage={}, error_code=f"http_{status}" if status else "timeout",
                           http_status=status, error_text=text)


def test_payment_error_rule():
    assert P.is_payment_error(402, "http_402", None)
    assert P.is_payment_error(400, "http_400", '{"message":"Not enough credits"}')
    assert P.is_payment_error(403, "http_403", "Your balance is too low")
    assert P.is_payment_error(429, "http_429", "insufficient credits")
    assert not P.is_payment_error(429, "http_429", "rate limit exceeded, quota per minute")
    assert not P.is_payment_error(500, "http_500", "credits service down")
    assert not P.is_payment_error(None, "timeout", None)
    assert not P.is_payment_error(400, "http_400", "invalid query")


def test_vendor_guard_payment_error_stops_before_next_request():
    tool = FakeTool([fail(402), outcome()])
    g = P.GuardedTool(tool, P.VendorGuard(arm="exa", max_calls=100))
    g.search("a")
    with pytest.raises(P.VendorStop):
        g.search("b")
    assert tool.calls == 1


def test_vendor_guard_cap_and_consecutive_failures():
    tool = FakeTool([outcome()] * 3)
    g = P.GuardedTool(tool, P.VendorGuard(arm="serper", max_calls=2))
    g.search("a")
    g.search("b")
    with pytest.raises(P.VendorStop):
        g.search("c")
    assert tool.calls == 2
    tool = FakeTool([fail(500)] * 2 + [outcome()] + [fail(None)] * 3 + [outcome()])
    g = P.GuardedTool(tool, P.VendorGuard(arm="parallel", max_calls=100, max_consecutive_failures=3))
    for q in "abcdef":
        g.search(q)                      # 2 failures, a success resets, then 3 in a row
    with pytest.raises(P.VendorStop, match="in a row"):
        g.search("g")
    assert tool.calls == 6


def test_vendor_guard_ignores_keenable_fields_for_other_vendors():
    tool = FakeTool([outcome(paid=True, remaining=1), outcome()])
    g = P.GuardedTool(tool, P.VendorGuard(arm="exa", max_calls=100, credits_floor=None))
    g.search("a")
    g.search("b")
    assert tool.calls == 2


def test_queue_plan_and_exit_policy():
    c = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    q = c["queue"]
    stages = P.queue_plan(q, q["seeds"])
    assert stages[0] == {"stage": "keenable", "runs": [("keenable", s) for s in q["seeds"]]}
    assert [st["runs"] for st in stages[1:7]] == [[(a, 20261121)] for a in
                                                  ("exa", "serper", "perplexity", "parallel", "no_search", "offline_pool")]
    assert all(st["stage"] == "run" and len(st["runs"]) == 1 for st in stages[1:])
    assert len(stages) == 19 and stages[-1]["runs"] == [("offline_pool", 20261123)]
    assert P.classify_exit("exa", P.EXIT_GUARD) == "vendor_stop"
    assert P.classify_exit("keenable", P.EXIT_GUARD) == "vendor_stop"
    assert P.classify_exit("offline_pool", P.EXIT_GUARD) == "failed"
    assert P.classify_exit("exa", P.EXIT_PAUSE) == "failed"
    assert P.classify_exit("exa", P.EXIT_FAIL) == "failed"
    assert P.classify_exit("exa", P.EXIT_OOM) == "failed"
    assert P.classify_exit("exa", -9) == "failed"
    assert P.classify_exit("exa", P.EXIT_FAIL, "stopped_by_supervisor") == "stopped"
    assert P.classify_exit("keenable", P.EXIT_OK) == "ok"
    assert q["failure_policy"]["retry"]["fallback_hours_if_no_clean_run"] == 4
    assert q["fit_check"]["info_tokens"] == [10240, 12288, 14336]
    assert q["per_run_guard"]["max_searches"] == 5760 and q["caps"]["pod_hours"] == 90
    assert q["concurrency"] == 1 and q["first"]["concurrency"] == 1 and "pairs" not in q
    assert set(q["arms"]) == set(c["arms"]) and sorted(q["per_seed_order"]) == sorted(set(q["arms"]) - {"keenable"})
    assert c["compute"]["training_runs_per_pod"]["value"] == 1 and q["fit_check"]["min_spare_gib"] == 4
    assert q["fit_check"]["tokens"] == 8192 and c["training"]["limits"]["context_tokens"] == 16384


class FakePopen:
    codes = {}
    launched = []

    def __init__(self, args, **kw):
        _, _, arm, seed = args[1:5] if args[2] == "train" else (None, None, None, None)
        self.name = f"{arm}-s{seed}"
        self.pid = 1000 + len(FakePopen.launched)
        FakePopen.launched.append(self.name)
        code = FakePopen.codes.get(self.name, 0)
        if isinstance(code, list):   # one exit code per attempt
            code = code.pop(0) if code else 0
        self.returncode = code
        state = {0: "finished", 3: "paused_null_rewards", 4: "stopped_vendor_guard"}.get(self.returncode, "failed")
        d = P.OUT / self.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps({"state": state, "error": None if state == "finished" else "x"}))
        (d / "trace.jsonl").write_text("{}\n")

    def poll(self):
        return self.returncode

    def wait(self):
        return self.returncode


class OneAtATimePopen(FakePopen):
    """Stays running for two polls; records the most runs alive at once."""
    alive, most = set(), 0

    def __init__(self, args, **kw):
        super().__init__(args, **kw)
        self._polls = 0
        OneAtATimePopen.alive.add(self.name)
        OneAtATimePopen.most = max(OneAtATimePopen.most, len(OneAtATimePopen.alive))

    def poll(self):
        self._polls += 1
        if self._polls < 3:
            return None
        OneAtATimePopen.alive.discard(self.name)
        return self.returncode


def run_queue(tmp_path, monkeypatch, codes, popen=FakePopen):
    monkeypatch.setattr(P, "OUT", tmp_path)
    FakePopen.codes, FakePopen.launched = codes, []
    monkeypatch.setattr(P.subprocess, "Popen", popen)

    def no_subprocess_run(*a, **k):
        raise AssertionError("the supervisor runs no fit check of its own")
    monkeypatch.setattr(P.subprocess, "run", no_subprocess_run)
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    code = P.supervise(9e18)
    done = json.loads((tmp_path / "supervisor_done.json").read_text())
    return code, done, list(FakePopen.launched)


def test_queue_clean_runs_everything_in_order(tmp_path, monkeypatch):
    code, done, launched = run_queue(tmp_path, monkeypatch, {})
    assert code == 0 and done["ok"] and len(launched) == 21
    assert launched[:3] == ["keenable-s20261121", "keenable-s20261122", "keenable-s20261123"]
    assert launched[3:9] == ["exa-s20261121", "serper-s20261121", "perplexity-s20261121", "parallel-s20261121",
                             "no_search-s20261121", "offline_pool-s20261121"]
    assert launched[-1] == "offline_pool-s20261123"
    assert json.loads((tmp_path / "completed_runs.json").read_text()) == launched
    assert (tmp_path / "exa-s20261121" / "MANIFEST.sha256.json").exists()


def test_queue_vendor_stop_skips_that_vendor_only(tmp_path, monkeypatch):
    code, done, launched = run_queue(tmp_path, monkeypatch, {"serper-s20261121": 4})
    assert "serper-s20261122" not in launched and "serper-s20261123" not in launched
    assert "exa-s20261123" in launched and "offline_pool-s20261123" in launched and len(launched) == 19
    assert done["runs"]["serper-s20261122"]["state"] == "skipped_vendor" and not done["ok"]
    assert done["halted"] is None and "serper" in done["skipped_vendors"]


ALL21 = 21


def test_queue_one_failed_run_continues_and_is_retried_at_the_end(tmp_path, monkeypatch):
    # OOM (exit 5) in perplexity-s20261121, first attempt only
    code, done, launched = run_queue(tmp_path, monkeypatch, {"perplexity-s20261121": [5, 0]})
    assert done["halted"] is None
    assert launched.index("parallel-s20261121") == launched.index("perplexity-s20261121") + 1
    assert len(launched) == ALL21 + 1 and launched[-1] == "perplexity-s20261121"
    assert launched[-2] == "offline_pool-s20261123"
    assert done["retries"] == {"perplexity-s20261121": "retried: ok"}
    assert [f["run"] for f in done["failures"]] == ["perplexity-s20261121"]
    assert done["failures"][0]["archived_as"] == "failed/perplexity-s20261121.attempt1"
    assert (tmp_path / "failed" / "perplexity-s20261121.attempt1" / "MANIFEST.sha256.json").exists()
    assert json.loads((tmp_path / "failed" / "perplexity-s20261121.attempt1" / "archived.json").read_text())["attempt"] == 1
    assert done["runs"]["perplexity-s20261121"]["verdict"] == "ok" and done["ok"] and code == 0
    completed = json.loads((tmp_path / "completed_runs.json").read_text())
    assert "failed/perplexity-s20261121.attempt1" in completed and completed[-1] == "perplexity-s20261121"


def test_queue_failed_keenable_run_does_not_end_the_queue(tmp_path, monkeypatch):
    code, done, launched = run_queue(tmp_path, monkeypatch, {"keenable-s20261121": [1, 1]})
    assert done["halted"] is None and len(launched) == ALL21 + 1
    assert done["retries"]["keenable-s20261121"] == "retried: failed" and not done["ok"]


def test_queue_two_failures_in_a_row_stop(tmp_path, monkeypatch):
    code, done, launched = run_queue(tmp_path, monkeypatch, {"exa-s20261121": 1, "serper-s20261121": 3})
    assert done["halted"].startswith("two failed runs in a row") and code == 1
    assert launched[-1] == "serper-s20261121" and "perplexity-s20261121" not in launched
    assert done["runs"]["offline_pool-s20261123"]["state"] == "not_started"
    assert "not retried: queue stopped" in done["retries"]["exa-s20261121"]
    assert len(done["failures"]) == 2


def test_queue_failures_not_in_a_row_do_not_stop(tmp_path, monkeypatch):
    code, done, launched = run_queue(tmp_path, monkeypatch, {"exa-s20261121": [1, 0], "perplexity-s20261121": [1, 0]})
    assert done["halted"] is None and len(launched) == ALL21 + 2 and done["ok"]


def test_vendor_stop_neither_counts_nor_resets_the_failure_streak(tmp_path, monkeypatch):
    code, done, launched = run_queue(tmp_path, monkeypatch,
                                     {"exa-s20261121": 1, "serper-s20261121": 4, "perplexity-s20261121": 1})
    assert done["halted"].startswith("two failed runs in a row (last perplexity-s20261121")


def test_gate_vendors_wait_for_a_first_clean_run(tmp_path, monkeypatch):
    # keenable-s1 fails, keenable-s2 vendor stop: Keenable skipped; exa..parallel wait; no_search goes first
    code, done, launched = run_queue(tmp_path, monkeypatch, {"keenable-s20261121": [1, 1], "keenable-s20261122": 4})
    assert launched[:3] == ["keenable-s20261121", "keenable-s20261122", "no_search-s20261121"]
    assert launched[3:7] == ["exa-s20261121", "serper-s20261121", "perplexity-s20261121", "parallel-s20261121"]
    assert done["runs"]["keenable-s20261123"]["state"] == "skipped_vendor"
    assert "keenable-s20261121" in done["retries"] and "not retried" in done["retries"]["keenable-s20261121"]


def test_gate_holds_vendors_if_nothing_ever_finishes(tmp_path, monkeypatch):
    codes = {n: 4 for n in ("keenable-s20261121",)}
    codes.update({f"{a}-s{s}": [1, 0] for a in ("no_search",) for s in (20261121,)})
    codes.update({"offline_pool-s20261121": 0})
    code, done, launched = run_queue(tmp_path, monkeypatch, codes)
    assert launched[:3] == ["keenable-s20261121", "no_search-s20261121", "offline_pool-s20261121"]
    assert launched[3] == "exa-s20261121"   # opened by the clean offline_pool run


def test_gate_never_opens(tmp_path, monkeypatch):
    codes = {"keenable-s20261121": 4, "no_search-s20261121": 1, "offline_pool-s20261121": 5}
    code, done, launched = run_queue(tmp_path, monkeypatch, codes)
    assert launched == ["keenable-s20261121", "no_search-s20261121", "offline_pool-s20261121"]
    assert done["halted"].startswith("two failed runs in a row")


def test_restart_skips_finished_runs_and_archives_leftovers(tmp_path, monkeypatch):
    finished = ["keenable-s20261121", "keenable-s20261122", "keenable-s20261123", "exa-s20261121"]
    for n in finished:
        (tmp_path / n).mkdir(parents=True)
        (tmp_path / n / "status.json").write_text(json.dumps({"state": "finished"}))
    (tmp_path / "serper-s20261121").mkdir()
    (tmp_path / "serper-s20261121" / "status.json").write_text(json.dumps({"state": "running"}))
    (tmp_path / "serper-s20261121" / "trace.jsonl").write_text("{}" + chr(10))
    (tmp_path / "queue_skip.json").write_text(json.dumps({"settings_sha256": "x", "runs": finished}))
    (tmp_path / "completed_runs.json").write_text(json.dumps(finished))
    code, done, launched = run_queue(tmp_path, monkeypatch, {})
    assert not any(n in launched for n in finished) and len(launched) == ALL21 - 4
    assert launched[0] == "serper-s20261121"
    assert (tmp_path / "failed" / "serper-s20261121.attempt1" / "archived.json").exists()
    assert done["archived_leftovers"] == ["failed/serper-s20261121.attempt1"]
    assert done["finished_earlier"] == sorted(finished) and done["ok"] and code == 0
    assert done["failures"] == []   # a leftover is archived, not counted as a failure


def test_retry_needs_time_left(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT", tmp_path)
    FakePopen.codes, FakePopen.launched = {"exa-s20261121": 1}, []
    monkeypatch.setattr(P.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    P.supervise(P.time.time() + 3 * 3600)   # 3 h left; fallback needs 4 h
    done = json.loads((tmp_path / "supervisor_done.json").read_text())
    assert done["retries"]["exa-s20261121"].startswith("not retried:") and "4.0 h needed" in done["retries"]["exa-s20261121"]
    assert P.retry_time_needed([3600.0, 7200.0], 4) == 7200.0 and P.retry_time_needed([], 4) == 4 * 3600


def test_largest_fitting():
    gate = [{"ok": True, "spare_gib": 9.0}]
    info = [{"tokens": 10240, "ok": True, "spare_gib": 5.0}, {"tokens": 12288, "ok": True, "spare_gib": 1.0},
            {"tokens": 14336, "ok": False, "error": "OOM"}]
    assert P.largest_fitting(8192, gate, info, 4) == {"largest_completed_tokens": 12288,
                                                      "largest_with_min_spare_tokens": 10240}
    assert P.largest_fitting(8192, [{"ok": False}], [], 4) == {"largest_completed_tokens": None,
                                                              "largest_with_min_spare_tokens": None}


def test_queue_never_runs_two_at_once(tmp_path, monkeypatch):
    OneAtATimePopen.alive, OneAtATimePopen.most = set(), 0
    code, done, launched = run_queue(tmp_path, monkeypatch, {}, popen=OneAtATimePopen)
    st = json.loads((tmp_path / "queue_state.json").read_text())
    assert code == 0 and len(launched) == 21 and OneAtATimePopen.most == 1 and st["concurrency"] == 1


def test_supervisor_refuses_concurrency_other_than_one(tmp_path, monkeypatch):
    c = json.loads((ROOT / "config" / "rlo.draft.json").read_text())
    c["queue"]["concurrency"] = 2
    monkeypatch.setattr(P, "cfg", lambda: c)
    monkeypatch.setattr(P, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="one run at a time"):
        P.supervise(9e18)


def test_fit_verdict_needs_four_gib_spare():
    assert P.fit_verdict([{"ok": True, "spare_gib": 4.0}], 4)
    assert not P.fit_verdict([{"ok": True, "spare_gib": 3.99}], 4)
    assert not P.fit_verdict([{"ok": False, "error": "OOM"}], 4)
    assert not P.fit_verdict([{"ok": True}], 4) and not P.fit_verdict([], 4)


def test_gpu_peak_memory_and_reset():
    from rlo.rl.trainer import gpu_peak_memory_and_reset

    class Cuda:
        resets = 0

        def is_available(self):
            return True

        def max_memory_allocated(self):
            return 20 * 2 ** 30

        def max_memory_reserved(self):
            return 30 * 2 ** 30

        def reset_peak_memory_stats(self):
            Cuda.resets += 1
    assert gpu_peak_memory_and_reset(SimpleNamespace(cuda=Cuda())) == {"allocated_gib": 20.0, "reserved_gib": 30.0}
    assert Cuda.resets == 1
    assert gpu_peak_memory_and_reset(SimpleNamespace()) is None


@pytest.mark.parametrize("arm", ["keenable", "exa", "serper", "perplexity", "parallel", "offline_pool", "no_search"])
def test_tool_factory_builds_for_every_arm(arm, tmp_path, monkeypatch):
    from rlo.jsonlog import MemoryLog
    from rlo.ledger import CostLedger
    from rlo.rl.rollout import RolloutRunner
    from rlo.search.http import HttpsJsonTransport, TransportError
    c = json.loads((ROOT / "config" / "rlo.draft.json").read_text())

    def refuse(self, *a, **k):
        raise TransportError("http_402", http_status=402, body=b'{"error":"Insufficient credits"}')
    for name in ("post_json", "post", "request", "__call__"):
        if hasattr(HttpsJsonTransport, name):
            monkeypatch.setattr(HttpsJsonTransport, name, refuse)
    keys = {k: "test-key" for k in ("EXA_API_KEY", "SERPER_API_KEY", "PERPLEXITY_API_KEY", "KEENABLE_API_KEY",
                                    "PARALLEL_API_KEY")}
    factory, guard = P.make_tool_factory(arm, c, keys, MemoryLog(), CostLedger(tmp_path / "l.jsonl"), f"{arm}-s1",
                                         20261121)
    RolloutRunner(arm=arm, tool_factory=factory, log=MemoryLog(), limits=c["training"]["limits"])
    row = {"id": "q", "question": "Q?", "paragraphs": [{"title": "T", "text": "Q answer text"}]}
    if arm == "no_search":
        assert factory is None and guard is None
    elif arm == "offline_pool":
        assert guard is None and factory("a", row).search("answer").ok
    else:
        tool = factory("a", row)
        out = tool.search("q")
        assert not out.ok and out.http_status == 402
        with pytest.raises(P.VendorStop, match="payment"):
            tool.search("q2")


# ---------------------------------------------------------------- launch path and launch check

def _wait_log(run_dir, proc, timeout=120):
    proc.wait(timeout=timeout)
    return (run_dir / "stdout.log").read_text()


def test_real_launch_path_passes_the_guard_with_only_its_own_stdout_log(tmp_path):
    """spawn_run (the queue's launch path) starts the real `pod_pilot.py train` subprocess; the run folder then
    holds only the supervisor's stdout.log, and the guard must let it through. Off the pod, the run then stops at
    the first GPU step (no torch here), which proves it got past the guard."""
    proc = P.spawn_run("keenable", P.PREFLIGHT_SEED, tmp_path, {"RLO_PREFLIGHT_ROOT": str(tmp_path)})
    log = _wait_log(tmp_path / f"keenable-s{P.PREFLIGHT_SEED}", proc)
    assert "REFUSED" not in log
    assert "gpu_name" in log or "torch" in log


def test_real_launch_path_still_refuses_a_folder_with_anything_else(tmp_path):
    run = tmp_path / f"exa-s{P.PREFLIGHT_SEED}"
    run.mkdir()
    (run / "trace.jsonl").write_text("{}\n")
    proc = P.spawn_run("exa", P.PREFLIGHT_SEED, tmp_path, {"RLO_PREFLIGHT_ROOT": str(tmp_path)})
    log = _wait_log(run, proc)
    assert "REFUSED" in log and "trace.jsonl" in log and proc.returncode != 0


def test_guard_in_process_real_root(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT", tmp_path)
    monkeypatch.delenv("RLO_PREFLIGHT_ROOT", raising=False)
    run = tmp_path / "keenable-s20261121"
    run.mkdir()
    (run / "stdout.log").write_text("")
    monkeypatch.setattr(P, "gpu_name", lambda: (_ for _ in ()).throw(RuntimeError("past the guard")))
    with pytest.raises(RuntimeError, match="past the guard"):
        P.train("keenable", 20261121)
    assert P.foreign_files(run) == []
    (run / "status.json").write_text("{}")
    with pytest.raises(SystemExit, match="REFUSED"):
        P.train("keenable", 20261121)


def test_preflight_seed_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUT", tmp_path / "real")
    monkeypatch.delenv("RLO_PREFLIGHT_ROOT", raising=False)
    with pytest.raises(SystemExit, match="not a registered seed"):
        P.train("keenable", P.PREFLIGHT_SEED)          # the scratch seed is refused outside the launch check
    monkeypatch.setenv("RLO_PREFLIGHT_ROOT", str(tmp_path / "scratch"))
    with pytest.raises(SystemExit, match="only the scratch seed"):
        P.train("keenable", 20261121)                  # the launch check never uses a real seed
    assert P.run_root() == tmp_path / "scratch"
    monkeypatch.delenv("RLO_PREFLIGHT_ROOT")
    assert P.run_root() == tmp_path / "real"
    assert P.PREFLIGHT_SEED not in json.loads((ROOT / "config" / "rlo.draft.json").read_text())["seeds"]["values"]


class FakeRun:
    def __init__(self, code, reach):
        self.code, self.reach, self.pid, self.returncode = code, reach, 4242, None

    def poll(self):
        if not self.reach:
            self.returncode = self.code
        return self.returncode


def test_launchcheck_uses_spawn_run_keeps_ledgers_discards_output(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "WS", tmp_path)
    monkeypatch.setattr(P, "OUT", tmp_path / "runs" / "pilot")
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    monkeypatch.setattr(P, "stop_children", lambda procs, log, grace_s=90: None)
    calls = []

    def fake_spawn(arm, seed, root=None, extra_env=None):
        calls.append((arm, seed, Path(root), extra_env))
        d = Path(root) / f"{arm}-s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "stdout.log").write_text("Traceback: boom\n" if arm == "parallel" else "")
        if arm != "parallel":
            (d / "trace.jsonl").write_text('{"event": "rollout_ungraded"}\n')
            (d / "ledger.jsonl").write_text(json.dumps({"kind": "search_call", "ok": True, "stage": "preflight"}) + "\n")
        return FakeRun(1, arm != "parallel")
    monkeypatch.setattr(P, "spawn_run", fake_spawn)
    code = P.launchcheck(timeout_s=5)
    v = json.loads((tmp_path / "runs" / "pilot" / "preflight" / "launchcheck.json").read_text())
    assert code == 1 and not v["all_ok"] and [a for a, r in v["results"].items() if not r["ok"]] == ["parallel"]
    assert v["results"]["exa"]["search_calls"] == 1 and v["results"]["exa"]["stages"] == ["preflight"]
    assert v["results"]["parallel"]["log_tail"] == ["Traceback: boom"]
    assert [c[0] for c in calls] == ["keenable", "exa", "serper", "perplexity", "parallel", "no_search", "offline_pool"]
    assert all(c[1] == P.PREFLIGHT_SEED and c[3] == {"RLO_PREFLIGHT_ROOT": str(c[2])} for c in calls)
    assert not (tmp_path / "runs" / "preflight_scratch").exists()           # scratch output discarded
    assert (tmp_path / "runs" / "pilot" / "preflight" / "exa.ledger.jsonl").exists()


def test_preflight_is_a_ledger_stage():
    from rlo.ledger import STAGES
    assert "preflight" in STAGES and "train" in STAGES


def test_restart_cap_continues_from_pod_hours_used(driver):
    D, _, _ = driver
    assert D.cap_epoch_for({}, 1000.0, 90, False) == 1000.0 + 90 * 3600
    ps = {"cap_epoch": 5.0, "sessions": [{"running_epoch": 0.0, "exited_confirmed_epoch": 3600.0},
                                         {"running_epoch": 7200.0, "exited_confirmed_epoch": 7200.0 + 1800}]}
    assert D.cap_epoch_for(ps, 1e6, 90, True) == 1e6 + 90 * 3600 - 5400
    assert D.cap_epoch_for(ps, 1e6, 90, False) == 5.0
    assert D.cap_epoch_for({"cap_epoch": 1, "sessions": [{"running_epoch": 0, "exited_confirmed_epoch": 1e9}]},
                           10.0, 90, True) == 10.0


def test_restart_skip_list_only_verified_clean_runs(driver, tmp_path, monkeypatch):
    D, _, pst = driver
    monkeypatch.setattr(D, "LOCAL_OUT", tmp_path)
    for name, state in (("keenable-s20261121", "finished"), ("exa-s20261121", "failed"),
                        ("serper-s20261121", "finished")):
        d = tmp_path / "pod" / name
        d.mkdir(parents=True)
        (d / "status.json").write_text(json.dumps({"state": state}))
        P.write_run_manifest(d)
    (tmp_path / "pod" / "serper-s20261121" / "status.json").write_text(json.dumps({"state": "finished", "x": 1}))
    pst["pulled_runs"] = {"keenable-s20261121": {}, "exa-s20261121": {}, "serper-s20261121": {},
                          "failed/exa-s20261121.attempt1": {}}
    assert D.verified_clean_runs() == ["keenable-s20261121"]   # serper no longer matches its manifest


def test_watchdog_stop_epoch_from_log(tmp_path):
    import pilot as D
    log = tmp_path / "watchdog.log"
    log.write_text("2026-11-24T01:00:00Z waiting\n2026-11-24T02:00:00Z STOPPING POD: runs finished\n"
                   "2026-11-24T02:01:00Z STOPPING POD: runs finished\n")
    from datetime import datetime, timezone
    assert D.watchdog_stop_epoch(log) == datetime(2026, 11, 24, 2, 1, tzinfo=timezone.utc).timestamp()
    assert D.watchdog_stop_epoch(tmp_path / "missing.log") is None


def test_setup_watchdog_exits_on_release_without_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "pod_env", lambda: ("pod", "k"))
    monkeypatch.setattr(W, "stop_pod", lambda log: (_ for _ in ()).throw(AssertionError("must not stop")))
    (tmp_path / "release").write_text("")
    W.main(str(tmp_path), 0.0, 0.0)   # hard deadline already passed: the release still wins
    assert "released by the laptop" in (tmp_path / "watchdog.log").read_text()


def test_copy_off_watchdog_stops_without_a_supervisor():
    assert W.decide(now=2800, hard_deadline=1e9, grace=2700, done_epoch=None, supervisor_alive=False,
                    supervisor_gone_since=0) == (True, "supervisor gone without a done file for 2800 s")


def test_copy_filter_keeps_what_the_pod_manifest_keeps():
    """The pod's manifest keeps recovery_state.json and trainer_state.json at any depth under checkpoints/, including
    checkpoints/trainer_state.json itself (missed on 2026-11-24 by a filter that only matched checkpoints/*/)."""
    import pilot as D
    for name in P.COPY_KEEP_IN_CHECKPOINTS:
        assert f"--include=checkpoints/{name}" in D.COPY_FILTER
        assert f"--include=checkpoints/**/{name}" in D.COPY_FILTER
    assert D.COPY_FILTER.index("--exclude=checkpoints/**") > max(
        D.COPY_FILTER.index(f"--include=checkpoints/{n}") for n in P.COPY_KEEP_IN_CHECKPOINTS)
    assert P.COPY_SKIP_DIRS == ("checkpoints",)


def _poll_setup(monkeypatch, tmp_path, statuses):
    import pilot as D
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    monkeypatch.setattr(D, "pstate", lambda: {"cap_epoch": 1e12})
    monkeypatch.setattr(D, "log", lambda m: None)
    monkeypatch.setattr(D, "pull_completed", lambda: None)
    seq = iter(statuses)

    def status():
        s = next(seq)
        if isinstance(s, Exception):
            raise s
        return s
    monkeypatch.setattr(D, "pod_status", status)
    done = json.dumps({"ok": True, "reason": "queue finished", "runs": {"a": {}}})
    monkeypatch.setattr(D.S, "ssh", lambda *a, **k: SimpleNamespace(returncode=0, stdout=done + "\n===\n"))
    return D


def test_poll_survives_a_runpod_api_blip(monkeypatch, tmp_path):
    """2026-11-25: one RunPod API connection error after a laptop wake must not end the queue."""
    D = _poll_setup(monkeypatch, tmp_path, [RuntimeError("connection_error"), "RUNNING"])
    assert D.poll_runs()["reason"] == "queue finished"


def test_poll_keeps_waiting_through_a_long_outage(monkeypatch, tmp_path):
    """Laptop offline for hours: the laptop never ends the queue; it waits and picks up again."""
    D = _poll_setup(monkeypatch, tmp_path, [RuntimeError("connection_error")] * 40 + ["RUNNING"])
    assert D.poll_runs()["reason"] == "queue finished"


def test_poll_keeps_waiting_through_ssh_failures(monkeypatch, tmp_path):
    D = _poll_setup(monkeypatch, tmp_path, ["RUNNING"] * 20)
    calls = {"n": 0}
    done = json.dumps({"ok": True, "reason": "queue finished", "runs": {"a": {}}})

    def ssh(*a, **k):
        calls["n"] += 1
        return SimpleNamespace(returncode=255 if calls["n"] <= 12 else 0, stdout=done + "\n===\n")
    monkeypatch.setattr(D.S, "ssh", ssh)
    assert D.poll_runs()["reason"] == "queue finished"


def test_poll_survives_a_hung_ssh(monkeypatch, tmp_path):
    """2026-11-26: an ssh poll that hung past its timeout raised TimeoutExpired and ended the laptop driver."""
    import subprocess
    D = _poll_setup(monkeypatch, tmp_path, ["RUNNING"] * 5)
    calls = {"n": 0}
    done = json.dumps({"ok": True, "reason": "queue finished", "runs": {"a": {}}})

    def ssh(*a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise subprocess.TimeoutExpired(["ssh"], 120)
        return SimpleNamespace(returncode=0, stdout=done + "\n===\n")
    monkeypatch.setattr(D.S, "ssh", ssh)
    assert D.poll_runs()["reason"] == "queue finished"


def _end_setup(monkeypatch, tmp_path):
    import pilot as D
    events = []
    monkeypatch.setattr(D, "LOCAL_OUT", tmp_path)
    monkeypatch.setattr(D, "log", lambda m: events.append(m))
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    monkeypatch.setattr(D, "stop_pod_confirmed", lambda *a: events.append("STOP") or "EXITED")
    monkeypatch.setattr(D, "record_pod_seconds", lambda: None)
    monkeypatch.setattr(D, "pull", lambda: events.append("PULL"))
    monkeypatch.setattr(D.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(D.S, "ssh", lambda cmd, **k: events.append("SSH " + cmd) or SimpleNamespace(returncode=0,
                                                                                                      stdout=""))
    return D, events


def test_driver_error_while_watching_leaves_the_pod_training(monkeypatch, tmp_path):
    D, events = _end_setup(monkeypatch, tmp_path)
    D.WATCHING["on"] = True
    try:
        out = D.driver_error(RuntimeError("boom"), "runs", {"ok": False})
        D.driver_end("runs", out)
    finally:
        D.WATCHING["on"] = False
    assert out["left_running"] is True
    assert "STOP" not in events and not any("halt_request" in e for e in events)


def test_driver_error_before_watching_still_halts_and_stops(monkeypatch, tmp_path):
    D, events = _end_setup(monkeypatch, tmp_path)
    out = D.driver_error(RuntimeError("boom"), "runs", {"ok": False})
    D.driver_end("runs", out)
    assert any("halt_request" in e for e in events) and "STOP" in events


def test_attach_to_a_pod_that_stopped_itself_copies_off(monkeypatch, tmp_path):
    D, events = _end_setup(monkeypatch, tmp_path)
    h = json.loads((Path(D.ROOT) / "config" / "settings.sha256.json").read_text())["sha256"]
    monkeypatch.setattr(D, "settings_hash", lambda root: {"sha256": h})
    monkeypatch.setattr(D, "pstate", lambda: {"settings_sha256": h, "queue_started_epoch": 1.0})
    monkeypatch.setattr(D, "pod_status", lambda: "EXITED")
    seen = {}

    def fq(session, root, outcome=None):
        seen["outcome"] = outcome
        return {"ok": True, "reason": "queue finished", "copied_off": True}, "copy_off"
    monkeypatch.setattr(D, "finish_queue", fq)
    D.attach()
    assert seen["outcome"]["pod_already_stopped"] is True
    assert "STOP" in events   # the copy-off session's pod is stopped and confirmed at the end


def test_gpu_wait_window_is_fresh_for_each_pod_start(monkeypatch, tmp_path):
    """2026-11-26: a wait window left from an earlier session ended a restart at once ('within 8 hours')."""
    import pilot as D
    st = {"wait_started_epoch": 1.0, "sessions": []}
    monkeypatch.setattr(D, "pstate", lambda: st)
    monkeypatch.setattr(D, "psave", lambda s: None)
    monkeypatch.setattr(D, "log", lambda m: None)
    monkeypatch.setattr(D, "stock", lambda: {})
    tries = {"n": 0}

    def acquire():
        tries["n"] += 1
        if tries["n"] >= 3:
            raise StopIteration("stop the test after two waits")
        return None
    monkeypatch.setattr(D, "acquire_once", acquire)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    with pytest.raises(StopIteration):
        D.start_pod("runs")
    assert tries["n"] == 3 and st["wait_started_epoch"] > 1.0


def test_report_queue_history_covers_every_supervisor_session(tmp_path):
    import pilot_report as R
    (tmp_path / "supervisor_events.log").write_text("\n".join([
        "2026-11-24T04:01:30Z start queue seeds=[1] concurrency=1",
        "2026-11-26T00:34:02Z a-s1 failed (exit 3, paused_null_rewards); archived as failed/a-s1.attempt1",
        "2026-11-26T00:35:43Z b-s1 failed (exit 3, paused_null_rewards); archived as failed/b-s1.attempt1",
        "2026-11-26T00:35:43Z a-s1 not retried: queue stopped (two failed runs in a row)",
        "2026-11-26T00:35:43Z b-s1 not retried: queue stopped (two failed runs in a row)",
        "2026-11-26T01:20:01Z start queue seeds=[1] concurrency=1 finished_earlier=[]",
        "2026-11-26T06:23:24Z a-s1 finished cleanly (exit 0); manifest 21 files",
    ]) + "\n")
    h = R.queue_history(tmp_path, ["a-s1"])
    assert h["sessions"] == 2
    assert [(f["run"], f["session"], f["archived_as"]) for f in h["failures"]] == [
        ("a-s1", 1, "failed/a-s1.attempt1"), ("b-s1", 1, "failed/b-s1.attempt1")]
    assert [(r["run"], r["decision"][:11]) for r in h["retries"]] == [("a-s1", "not retried"), ("b-s1", "not retried")]
    assert h["trained_again_after_restart"] == ["a-s1"]
    assert R.queue_history(tmp_path / "missing")["failures"] == []
