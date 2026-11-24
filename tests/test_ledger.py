import json
import multiprocessing

import pytest

from rlo.ledger import CostLedger, LedgerError, read_rows, summarize


def _writer(path, n, tag):
    ledger = CostLedger(path)
    for i in range(n):
        ledger.record(kind="search_call", vendor="exa", arm="exa", stage="test", attempt_id=f"{tag}-{i}",
                      ok=True, latency_s=0.1, chars_raw=10, chars_delivered=5, results=5)


def test_record_and_read(tmp_path):
    ledger = CostLedger(tmp_path / "l.jsonl", clock=lambda: 0.0)
    row = ledger.record(kind="judge_call", vendor="jev", arm="base", stage="test", tokens_in=600, tokens_out=41, ok=True)
    assert row["ts"].startswith("1970-01-01")
    rows = read_rows(tmp_path / "l.jsonl")
    assert rows == [row]


@pytest.mark.parametrize("bad", [
    dict(kind="nope", vendor="exa", arm="exa", stage="test"),
    dict(kind="search_call", vendor="google", arm="exa", stage="test"),
    dict(kind="search_call", vendor="exa", arm="valyu", stage="test"),
    dict(kind="search_call", vendor="exa", arm="exa", stage="prod"),
    dict(kind="search_call", vendor="exa", arm="exa", stage="test", api_key="secret"),
    dict(kind="search_call", vendor="exa", arm="exa", stage="test", tokens_in="600"),
    dict(kind="search_call", vendor="exa", arm="exa", stage="test", latency_s=float("nan")),
    dict(kind="search_call", vendor="exa", arm="exa", stage="test", ok=1),
])
def test_validation_refuses(tmp_path, bad):
    with pytest.raises(LedgerError):
        CostLedger(tmp_path / "l.jsonl").record(**bad)
    assert not (tmp_path / "l.jsonl").exists() or read_rows(tmp_path / "l.jsonl") == []


def test_concurrent_processes_do_not_interleave(tmp_path):
    path = tmp_path / "l.jsonl"
    procs = [multiprocessing.Process(target=_writer, args=(path, 200, t)) for t in "abcd"]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        assert p.exitcode == 0
    rows = read_rows(path)
    assert len(rows) == 800
    assert len({r["attempt_id"] for r in rows}) == 800


def test_gpu_timer_and_summary(tmp_path):
    ticks = iter([10.0, 12.5])
    ledger = CostLedger(tmp_path / "l.jsonl")
    with ledger.gpu_timer(arm="offline_pool", stage="test", phase="sampling", clock=lambda: next(ticks)):
        pass
    ledger.record(kind="search_call", vendor="exa", arm="exa", stage="test", ok=False, error="http_500")
    ledger.record(kind="search_call", vendor="exa", arm="exa", stage="test", ok=True, vendor_cost_usd=0.007)
    s = summarize(tmp_path / "l.jsonl")
    assert s["runpod|offline_pool|test|gpu_seconds"]["gpu_seconds"] == 2.5
    assert s["exa|exa|test|search_call"]["calls"] == 2
    assert s["exa|exa|test|search_call"]["failures"] == 1
    assert abs(s["exa|exa|test|search_call"]["vendor_cost_usd"] - 0.007) < 1e-12


def test_ledger_file_is_private(tmp_path):
    path = tmp_path / "l.jsonl"
    CostLedger(path).record(kind="download", vendor="huggingface", arm="none", stage="test")
    assert (path.stat().st_mode & 0o777) == 0o600
    json.loads(path.read_text().strip())
