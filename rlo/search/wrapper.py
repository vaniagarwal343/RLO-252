"""One search interface for every backend (five live APIs and offline_pool).

search(query) -> SearchOutcome. Steps, identical for every backend:
  1. validate the query; 2. one backend call (no retry, no fallback);
  3. take the first `results_per_call` records in native rank; drop invalid / duplicate URLs;
  4. apply the blocklist (no backfill); 5. cut title to 300 and text to `chars_per_result` characters;
  6. log request, raw response, latency, characters and blocked hits; 7. write one cost-ledger row.
A failed call is returned as an error outcome; the rollout shows it to the model and counts it.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from rlo.jsonlog import redact_headers
from rlo.search import vendors as V
from rlo.search.http import TransportError

MODEL_ERROR_TEXT = ("Search failed for this query. Produce your final answer, "
                    "or try a different search if allowance remains.")


@dataclass
class SearchOutcome:
    backend: str
    query: str
    ok: bool
    error_code: str | None = None
    results: list = field(default_factory=list)
    returned: int = 0            # records the backend returned
    considered: int = 0          # records inside the top-N window
    dropped_invalid: int = 0
    dropped_duplicate: int = 0
    blocked: list = field(default_factory=list)   # [{"rank", "url", "rule"}]
    chars_raw: int = 0           # text chars of considered records before the cut
    chars_delivered: int = 0     # text chars delivered to the model
    result_chars: list = field(default_factory=list)      # per delivered result: [raw text chars, delivered chars]
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)
    http_status: int | None = None   # on failure: the vendor's HTTP status (None for timeouts/connection errors)
    error_text: str | None = None    # on failure: first 500 chars of the vendor's error body (never shown to the model)

    def observation(self):
        if not self.ok:
            return {"error": MODEL_ERROR_TEXT}
        return {"results": [dict(r) for r in self.results]}


def _valid_url(url, max_chars):
    if not isinstance(url, str) or not url or len(url) > max_chars:
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname) and parts.username is None and parts.password is None


class HttpVendorBackend:
    """Calls one live search API exactly once per query."""

    def __init__(self, vendor, options, transport, *, key_lookup=None):
        self.name = vendor
        self.options = V.validate_options(vendor, options)
        self.transport = transport
        self._key_lookup = key_lookup or (lambda name: os.environ.get(name, ""))

    def fetch(self, query, *, n_results, chars_per_result):
        key = (self._key_lookup(V.KEY_ENV[self.name]) or "").strip()
        if not key or any(c in key for c in "\r\n\t "):
            raise TransportError("missing_credential")
        url, headers, body = V.build_request(self.name, query, self.options, key,
                                             n_results=n_results, chars_per_result=chars_per_result)
        request_record = {"url": url, "headers": redact_headers(headers), "body": body}
        try:
            response = self.transport.post_json(url, headers, body)
        except TransportError as exc:
            exc.request_record = request_record
            raise
        try:
            payload = json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            err = TransportError("invalid_json", http_status=response.status, latency_s=response.latency_s,
                                 body=response.body[:65_536])
            err.request_record = request_record
            raise err from None
        try:
            records, usage = V.parse_response(self.name, payload, exa_content=self.options.get("content", "highlights"))
        except V.VendorError as exc:
            err = TransportError("schema_" + exc.code, http_status=response.status, latency_s=response.latency_s)
            err.request_record = request_record
            err.payload = payload
            raise err from None
        return records, {"latency_s": response.latency_s, "raw": payload, "usage": usage,
                         "request": request_record, "headers": response.headers}


class SearchTool:
    def __init__(self, backend, *, blocklist, log, ledger, arm, stage, run_id=None, seed=None,
                 results_per_call=5, chars_per_result=2000, title_chars=300, url_chars=2000, query_chars=1000,
                 clock=time.monotonic):
        self.backend = backend
        self.blocklist = blocklist
        self.log = log
        self.ledger = ledger
        self.arm, self.stage, self.run_id, self.seed = arm, stage, run_id, seed
        self.n = int(results_per_call)
        self.chars = int(chars_per_result)
        self.title_chars, self.url_chars, self.query_chars = title_chars, url_chars, query_chars
        self._clock = clock
        self.calls = 0
        self.failures = 0

    @property
    def name(self):
        return self.backend.name

    def search(self, query, *, attempt_id=None):
        self.calls += 1
        outcome = SearchOutcome(backend=self.name, query=query if isinstance(query, str) else "", ok=False)
        if not isinstance(query, str) or not query.strip() or len(query) > self.query_chars:
            outcome.error_code = "invalid_query"
            return self._finish(outcome, attempt_id, raw=None, request=None, error_body=None)
        query = query.strip()
        started = self._clock()
        try:
            records, meta = self.backend.fetch(query, n_results=self.n, chars_per_result=self.chars)
        except TransportError as exc:
            outcome.error_code = exc.code
            outcome.latency_s = exc.latency_s if exc.latency_s is not None else self._clock() - started
            body = exc.body.decode("utf-8", "replace") if isinstance(exc.body, (bytes, bytearray)) else None
            outcome.http_status = exc.http_status
            outcome.error_text = body[:500] if body else None
            return self._finish(outcome, attempt_id, raw=getattr(exc, "payload", None),
                                request=getattr(exc, "request_record", None), error_body=body,
                                http_status=exc.http_status)
        outcome.ok = True
        outcome.latency_s = meta.get("latency_s", self._clock() - started)
        outcome.usage = meta.get("usage", {})
        outcome.returned = len(records)
        window = records[: self.n]
        outcome.considered = len(window)
        seen = set()
        for rank, rec in enumerate(window, start=1):
            url = (rec.get("url") or "").strip()
            text = (rec.get("text") or "").strip()
            outcome.chars_raw += len(text)
            if not _valid_url(url, self.url_chars):
                outcome.dropped_invalid += 1
                continue
            if url in seen:
                outcome.dropped_duplicate += 1
                continue
            seen.add(url)
            rule = self.blocklist.match(url) if self.blocklist is not None else None
            if rule is not None:
                tier = self.blocklist.tier_of(rule) if hasattr(self.blocklist, "tier_of") else None
                outcome.blocked.append({"rank": rank, "url": url, "rule": rule, "tier": tier})
                continue
            delivered = {"title": (rec.get("title") or "").strip()[: self.title_chars], "url": url,
                         "text": text[: self.chars]}
            outcome.chars_delivered += len(delivered["text"])
            outcome.result_chars.append([len(text), len(delivered["text"])])
            outcome.results.append(delivered)
        return self._finish(outcome, attempt_id, raw=meta.get("raw"), request=meta.get("request"), error_body=None,
                            http_status=200, headers=meta.get("headers"))

    def _finish(self, outcome, attempt_id, *, raw, request, error_body, http_status=None, headers=None):
        if not outcome.ok:
            self.failures += 1
        self.log.write("search_call", backend=self.name, arm=self.arm, stage=self.stage, run_id=self.run_id,
                       seed=self.seed, attempt_id=attempt_id, query=outcome.query, ok=outcome.ok,
                       error_code=outcome.error_code, http_status=http_status, latency_s=outcome.latency_s,
                       request=request, response=raw, error_body=error_body, response_headers=headers,
                       returned=outcome.returned, considered=outcome.considered,
                       dropped_invalid=outcome.dropped_invalid, dropped_duplicate=outcome.dropped_duplicate,
                       blocked=outcome.blocked, chars_raw=outcome.chars_raw, chars_delivered=outcome.chars_delivered,
                       result_chars=outcome.result_chars,
                       delivered=outcome.results, usage=outcome.usage)
        if self.ledger is not None:
            u = outcome.usage
            self.ledger.record(kind="search_call", vendor=self.name, arm=self.arm, stage=self.stage,
                               run_id=self.run_id, seed=self.seed, attempt_id=attempt_id, ok=outcome.ok,
                               error=outcome.error_code, http_status=http_status,
                               latency_s=float(outcome.latency_s), calls=1, results=len(outcome.results),
                               blocked=len(outcome.blocked), chars_raw=outcome.chars_raw,
                               blocked_a=sum(1 for b in outcome.blocked if b.get("tier") == "A"),
                               blocked_b=sum(1 for b in outcome.blocked if b.get("tier") == "B"),
                               result_chars=";".join(f"{r}:{d}" for r, d in outcome.result_chars),
                               chars_delivered=outcome.chars_delivered, request_id=u.get("request_id"),
                               vendor_cost_usd=u.get("vendor_cost_usd"), vendor_credits=u.get("vendor_credits"),
                               vendor_credits_remaining=u.get("vendor_credits_remaining"),
                               vendor_usage=u.get("vendor_usage"))
        return outcome
