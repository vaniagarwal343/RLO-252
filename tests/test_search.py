import json
import urllib.error
from pathlib import Path

import pytest

from rlo.jsonlog import MemoryLog, redact_headers
from rlo.ledger import CostLedger, read_rows
from rlo.search import vendors as V
from rlo.search.blocklist import Blocklist
from rlo.search.http import HttpResponse, HttpsJsonTransport, TransportError, _NoRedirect
from rlo.search.offline_pool import BM25Index, OfflinePoolBackend, pooled_paragraphs, tokenize, wiki_url
from rlo.search.wrapper import MODEL_ERROR_TEXT, HttpVendorBackend, SearchTool

ROOT = Path(__file__).resolve().parents[1]
KEY = "test-key-SHOULD-NEVER-BE-LOGGED-123"
OPTIONS = json.loads((ROOT / "config" / "vendors.draft.json").read_text())["options"]


# ---------- mocked vendor payloads (shapes from current docs, 2026-11-20) ----------
def _recs(n, url_base="https://example.org/p", long_text=False):
    return [{"title": f"T{i}", "url": f"{url_base}{i}", "text": ("x" * 2600 if long_text else f"text {i}")}
            for i in range(n)]


def payload_for(vendor, recs):
    if vendor == "exa":
        return {"requestId": "req-1", "results": [{"id": r["url"], "title": r["title"], "url": r["url"],
                                                   "text": r["text"], "highlights": [r["text"]]} for r in recs],
                "costDollars": {"total": 0.007}}
    if vendor == "serper":
        return {"organic": [{"title": r["title"], "link": r["url"], "snippet": r["text"], "position": i + 1}
                            for i, r in enumerate(recs)], "credits": 1}
    if vendor == "perplexity":
        return {"id": "pplx-1", "results": [{"title": r["title"], "url": r["url"], "snippet": r["text"]} for r in recs]}
    if vendor == "keenable":
        return {"query": "q", "mode": "pro", "results": [{"title": r["title"], "url": r["url"], "snippet": r["text"],
                                                          "description": ""} for r in recs],
                "usage": {"sku": "search.pro", "amount": 1, "credits": 1, "paid": False, "credits_remaining": 99999}}
    if vendor == "parallel":
        return {"search_id": "search_1", "session_id": "s", "results": [
            {"url": r["url"], "title": r["title"], "excerpts": [r["text"]]} for r in recs],
                "usage": [{"name": "sku_search", "count": 1}]}
    raise AssertionError(vendor)


class FakeTransport:
    def __init__(self, payload=None, error=None, raw=None):
        self.payload, self.error, self.raw = payload, error, raw
        self.calls = []

    def post_json(self, url, headers, body):
        self.calls.append((url, dict(headers), body))
        if self.error is not None:
            raise self.error
        data = self.raw if self.raw is not None else json.dumps(self.payload).encode()
        return HttpResponse(status=200, body=data, latency_s=0.25, headers={"content-type": "application/json"})


def make_tool(vendor, transport, tmp_path, blocklist=None, key=KEY):
    log = MemoryLog()
    ledger = CostLedger(tmp_path / "ledger.jsonl")
    backend = HttpVendorBackend(vendor, OPTIONS[vendor], transport, key_lookup=lambda name: key)
    tool = SearchTool(backend, blocklist=blocklist or Blocklist([]), log=log, ledger=ledger, arm=vendor
                      if vendor != "perplexity" else "perplexity", stage="test")
    return tool, log, ledger


# ---------- requests ----------
@pytest.mark.parametrize("vendor", V.VENDORS)
def test_request_shape_and_key_only_in_header(vendor, tmp_path):
    transport = FakeTransport(payload_for(vendor, _recs(5)))
    tool, log, _ = make_tool(vendor, transport, tmp_path)
    tool.search("who directed the film", attempt_id="a1")
    (url, headers, body), = transport.calls
    assert url == V.ENDPOINTS[vendor]
    assert KEY not in json.dumps(body)
    assert any(KEY in v for v in headers.values())
    if vendor == "exa":
        assert body == {"query": "who directed the film", "numResults": 5,
                        "contents": {"highlights": {"maxCharacters": 2000}}}
        assert headers == {"x-api-key": KEY}
    if vendor == "serper":
        assert body == {"q": "who directed the film", "num": 5}
        assert headers == {"X-API-KEY": KEY}
    if vendor == "perplexity":
        assert body == {"query": "who directed the film", "max_results": 5}
        assert headers == {"Authorization": "Bearer " + KEY}
    if vendor == "keenable":
        assert body == {"query": "who directed the film", "max_results": 5,
                        "snippet_max_length": 2000, "disable_cards": True}
    if vendor == "parallel":
        assert body == {"search_queries": ["who directed the film"],
                        "max_chars_total": 10000, "advanced_settings": {"max_results": 5}}
        assert "objective" not in body and "session_id" not in body


@pytest.mark.parametrize("vendor", V.VENDORS)
def test_content_field_mapping_and_cut(vendor, tmp_path):
    transport = FakeTransport(payload_for(vendor, _recs(5, long_text=True)))
    tool, log, ledger = make_tool(vendor, transport, tmp_path)
    out = tool.search("q", attempt_id="a1")
    assert out.ok and len(out.results) == 5
    assert all(len(r["text"]) == 2000 for r in out.results)
    assert out.chars_raw == 5 * 2600 and out.chars_delivered == 5 * 2000
    assert [r["url"] for r in out.results] == [f"https://example.org/p{i}" for i in range(5)]
    row, = read_rows(tmp_path / "ledger.jsonl")
    assert row["vendor"] == vendor and row["ok"] is True and row["results"] == 5 and row["chars_delivered"] == 10000


def test_vendor_usage_fields(tmp_path):
    for vendor, check in [("exa", lambda r: r["vendor_cost_usd"] == 0.007 and r["request_id"] == "req-1"),
                          ("keenable", lambda r: r["vendor_credits"] == 1 and r["vendor_credits_remaining"] == 99999),
                          ("parallel", lambda r: r["request_id"] == "search_1" and "sku_search" in r["vendor_usage"]),
                          ("serper", lambda r: r["vendor_credits"] == 1)]:
        sub = tmp_path / vendor
        tool, _, _ = make_tool(vendor, FakeTransport(payload_for(vendor, _recs(2))), sub)
        tool.search("q")
        assert check(read_rows(sub / "ledger.jsonl")[0]), vendor


# ---------- window, blocklist, dedupe ----------
def test_top5_window_then_blocklist_without_backfill(tmp_path):
    recs = _recs(8)
    recs[1]["url"] = "https://huggingface.co/datasets/hotpot_qa"
    recs[3]["url"] = "https://raw.githubusercontent.com/x/y"
    tool, log, _ = make_tool("perplexity", FakeTransport(payload_for("perplexity", recs)), tmp_path,
                             blocklist=Blocklist(["huggingface.co", "githubusercontent.com"]))
    out = tool.search("q")
    assert out.returned == 8 and out.considered == 5
    assert [r["url"] for r in out.results] == ["https://example.org/p0", "https://example.org/p2", "https://example.org/p4"]
    assert [b["rank"] for b in out.blocked] == [2, 4]
    assert log.rows[0]["blocked"][0]["rule"] == "huggingface.co"


def test_invalid_and_duplicate_urls_dropped(tmp_path):
    recs = _recs(5)
    recs[1]["url"] = "ftp://example.org/x"
    recs[2]["url"] = recs[0]["url"]
    recs[3]["url"] = "https://anon@example.org/x"  # userinfo without a password: still invalid, and secret scanners stay quiet
    tool, _, _ = make_tool("keenable", FakeTransport(payload_for("keenable", recs)), tmp_path)
    out = tool.search("q")
    assert out.dropped_invalid == 2 and out.dropped_duplicate == 1 and len(out.results) == 2


# ---------- failures: returned as errors, counted, never retried ----------
@pytest.mark.parametrize("error", [TransportError("http_500", http_status=500, latency_s=0.1, body=b"boom"),
                                   TransportError("timeout", latency_s=30.0),
                                   TransportError("http_429", http_status=429, latency_s=0.1)])
def test_failure_is_error_observation_counted_no_retry(error, tmp_path):
    transport = FakeTransport(error=error)
    tool, log, _ = make_tool("exa", transport, tmp_path)
    out = tool.search("q", attempt_id="a9")
    assert len(transport.calls) == 1
    assert not out.ok and out.error_code == error.code
    assert out.observation() == {"error": MODEL_ERROR_TEXT}
    assert tool.failures == 1 and tool.calls == 1
    row, = read_rows(tmp_path / "ledger.jsonl")
    assert row["ok"] is False and row["error"] == error.code


def test_missing_key_never_calls_vendor(tmp_path):
    transport = FakeTransport(payload_for("serper", _recs(5)))
    tool, _, _ = make_tool("serper", transport, tmp_path, key="")
    out = tool.search("q")
    assert transport.calls == [] and out.error_code == "missing_credential"


def test_invalid_json_and_schema_errors(tmp_path):
    tool, _, _ = make_tool("exa", FakeTransport(raw=b"<html>"), tmp_path / "a")
    assert tool.search("q").error_code == "invalid_json"
    tool, _, _ = make_tool("exa", FakeTransport(payload={"results": "nope"}), tmp_path / "b")
    assert tool.search("q").error_code.startswith("schema_")
    tool, _, _ = make_tool("parallel", FakeTransport(payload={"results": [{"url": "https://a.b", "excerpts": "x"}]}), tmp_path / "c")
    assert tool.search("q").error_code.startswith("schema_")


def test_invalid_query_rejected_without_call(tmp_path):
    transport = FakeTransport(payload_for("exa", _recs(5)))
    tool, _, _ = make_tool("exa", transport, tmp_path)
    assert tool.search("   ").error_code == "invalid_query"
    assert tool.search("x" * 1001).error_code == "invalid_query"
    assert transport.calls == []


def test_key_never_written_to_log_or_ledger(tmp_path):
    transport = FakeTransport(payload_for("perplexity", _recs(5)))
    tool, log, _ = make_tool("perplexity", transport, tmp_path)
    tool.search("q")
    tool2, log2, _ = make_tool("perplexity", FakeTransport(error=TransportError("http_401", http_status=401, body=b"{}")),
                               tmp_path / "e")
    tool2.search("q")
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) == 2
    blob = json.dumps(log.rows) + json.dumps(log2.rows) + "".join(p.read_text() for p in files)
    assert KEY not in blob
    assert log.rows[0]["request"]["headers"] == {"Authorization": "<redacted>"}


def test_redact_headers():
    assert redact_headers({"x-api-key": "k", "X-API-KEY": "k", "Authorization": "Bearer k", "Accept": "a"}) == {
        "x-api-key": "<redacted>", "X-API-KEY": "<redacted>", "Authorization": "<redacted>", "Accept": "a"}


@pytest.mark.parametrize("vendor,opts", [("exa", {"type": "deep", "content": "highlights"}),
                                         ("perplexity", {"search_type": "web", "max_tokens": 5000}),
                                         ("keenable", {"mode": "pro"}),
                                         ("parallel", {"mode": "advanced", "objective": "x"}),
                                         ("serper", {"gl": 5})])
def test_options_validation(vendor, opts):
    with pytest.raises(V.VendorError):
        V.validate_options(vendor, opts)


# ---------- transport: one attempt, no redirect ----------
def test_transport_single_attempt_on_http_error(monkeypatch):
    transport = HttpsJsonTransport(timeout_s=1)
    calls = []

    def fake_open(request, timeout):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)

    monkeypatch.setattr(transport._opener, "open", fake_open)
    with pytest.raises(TransportError) as info:
        transport.post_json("https://api.exa.ai/search", {"x-api-key": KEY}, {"query": "q"})
    assert info.value.code == "http_503" and len(calls) == 1
    assert KEY not in str(info.value)


def test_transport_refuses_plain_http_and_redirects():
    with pytest.raises(TransportError):
        HttpsJsonTransport().post_json("http://api.exa.ai/search", {}, {})
    assert _NoRedirect().redirect_request(None, None, 302, "x", {}, "https://evil.example") is None


# ---------- blocklist ----------
def test_blocklist_matching():
    b = Blocklist(["huggingface.co", "github.io", "tensorflow.org/datasets"])
    assert b.match("https://huggingface.co/datasets/x") == "huggingface.co"
    assert b.match("https://hotpotqa.github.io/") == "github.io"
    assert b.match("https://www.tensorflow.org/datasets/catalog/hotpot_qa") == "tensorflow.org/datasets"
    assert b.match("https://www.tensorflow.org/datasetsX") is None
    assert b.match("https://www.tensorflow.org/guide") is None
    assert b.match("https://nothuggingface.co/") is None
    assert b.match("https://en.wikipedia.org/wiki/X") is None
    with pytest.raises(ValueError):
        Blocklist(["https://github.com"])


def test_draft_blocklist_file_loads_and_covers_audit_hosts():
    b = Blocklist.from_file(ROOT / "config" / "blocklist.draft.json")
    for url in ["https://huggingface.co/datasets/axon-rl/search-eval", "https://github.com/x/y",
                "https://www.alphaxiv.org/abs/2305.14283", "https://aclanthology.org/P19-1262.pdf",
                "https://arxiv.org/html/2601.04767", "https://www.researchgate.net/x", "https://dl.acm.org/doi/x"]:
        assert b.match(url), url
    for url in ["https://en.wikipedia.org/wiki/Neil_Patrick_Harris", "https://www.britannica.com/x",
                "https://www.cs.unc.edu/~mbansal/papers/x.pdf", "https://pubmed.ncbi.nlm.nih.gov/1/"]:
        assert b.match(url) is None, url


# ---------- offline_pool ----------
PARAS = [{"title": "Scott Derrickson", "text": "Scott Derrickson is an American director, screenwriter and producer."},
         {"title": "Ed Wood", "text": "Edward Davis Wood Jr. was an American filmmaker, actor, writer."},
         {"title": "Tyler Bates", "text": "Tyler Bates is an American musician, music producer, and composer."}]


def test_bm25_ranking_and_zero_overlap():
    idx = BM25Index(PARAS)
    top = idx.top("Ed Wood filmmaker nationality", 5)
    assert top[0][0]["title"] == "Ed Wood"
    assert idx.top("zzzz qqqq", 5) == []
    assert tokenize("Café, É!") == ["café", "é"]


def test_bm25_ties_are_deterministic():
    docs = [{"title": "A", "text": "same words"}, {"title": "B", "text": "same words"}]
    assert [d["title"] for d, _ in BM25Index(docs).top("same", 5)] == ["A", "B"]


def test_offline_pool_through_wrapper(tmp_path):
    ledger = CostLedger(tmp_path / "l.jsonl")
    log = MemoryLog()
    tool = SearchTool(OfflinePoolBackend(PARAS), blocklist=Blocklist(["huggingface.co"]), log=log, ledger=ledger,
                      arm="offline_pool", stage="test")
    out = tool.search("American director screenwriter")
    assert out.ok and out.results[0]["title"] == "Scott Derrickson"
    assert out.results[0]["url"] == "https://en.wikipedia.org/wiki/Scott_Derrickson"
    row, = read_rows(tmp_path / "l.jsonl")
    assert row["vendor"] == "offline_pool" and row["chars_delivered"] == sum(len(r["text"]) for r in out.results)


def test_pooled_paragraphs_dedupe():
    rows = [{"paragraphs": PARAS[:2]}, {"paragraphs": PARAS[1:]}]
    assert [p["title"] for p in pooled_paragraphs(rows)] == ["Scott Derrickson", "Ed Wood", "Tyler Bates"]


def test_wiki_url():
    assert wiki_url("Ed Wood (film)") == "https://en.wikipedia.org/wiki/Ed_Wood_(film)"


def test_per_result_chars_and_tiered_blocks(tmp_path):
    recs = _recs(5, long_text=True)
    recs[1]["url"] = "https://huggingface.co/datasets/x"
    recs[2]["url"] = "https://www.researchgate.net/publication/1"
    b = Blocklist.from_file(ROOT / "config" / "blocklist.draft.json")
    tool, log, _ = make_tool("exa", FakeTransport(payload_for("exa", recs)), tmp_path, blocklist=b)
    out = tool.search("q")
    assert out.result_chars == [[2600, 2000], [2600, 2000], [2600, 2000]]
    assert sorted(x["tier"] for x in out.blocked) == ["A", "B"]
    row, = read_rows(tmp_path / "ledger.jsonl")
    assert row["blocked_a"] == 1 and row["blocked_b"] == 1 and row["result_chars"] == "2600:2000;2600:2000;2600:2000"
    assert log.rows[0]["result_chars"] == [[2600, 2000]] * 3


def test_failure_keeps_http_status_and_error_text_for_the_guard(tmp_path):
    body = b'{"message": "Not enough credits"}'
    tool, *_ = make_tool("serper", FakeTransport(error=TransportError("http_400", http_status=400, body=body)), tmp_path)
    out = tool.search("q")
    assert not out.ok and out.http_status == 400 and "Not enough credits" in out.error_text
    assert out.observation() == {"error": MODEL_ERROR_TEXT}       # the model never sees the vendor's text
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import pod_pilot
    assert pod_pilot.is_payment_error(out.http_status, out.error_code, out.error_text)
