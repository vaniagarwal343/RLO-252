"""Request builders and response parsers for the five live search APIs.

Each vendor maps to one plain search endpoint. Parsers return records in the vendor's native rank as
{"title", "url", "text"} using that vendor's own content field, plus usage metadata the vendor reports.
Parsers never fetch pages, never call a second endpoint and never retry.
"""
from __future__ import annotations

import json

VENDORS = ("exa", "serper", "perplexity", "keenable", "parallel")

ENDPOINTS = {
    "exa": "https://api.exa.ai/search",
    "serper": "https://google.serper.dev/search",
    "perplexity": "https://api.perplexity.ai/search",
    "keenable": "https://api.keenable.ai/v1/search",
    "parallel": "https://api.parallel.ai/v1/search",
}
KEY_ENV = {
    "exa": "EXA_API_KEY",
    "serper": "SERPER_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
    "keenable": "KEENABLE_API_KEY",
    "parallel": "PARALLEL_API_KEY",
}
# Options a config may set per vendor (everything else is refused). Result count and the per-result
# character budget are always taken from the common search settings, not from vendor options.
ALLOWED_OPTIONS = {
    "exa": {"type", "content"},
    "serper": {"gl", "hl", "autocorrect"},
    "perplexity": {"search_type"},
    "keenable": {"mode", "disable_cards"},
    "parallel": {"mode", "max_chars_total"},
}


class VendorError(RuntimeError):
    """Schema/validation failure with a fixed code."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def validate_options(vendor, options):
    """Vendor defaults rule (user, 2026-11-21): send only the query, the shared cap and answer-card switches.

    Optional fields are omitted unless set, so the vendor's documented default applies.
    """
    if vendor not in VENDORS:
        raise VendorError("unknown_vendor")
    extra = set(options) - ALLOWED_OPTIONS[vendor]
    if extra:
        raise VendorError("unsupported_option:" + ",".join(sorted(extra)))
    if vendor == "exa":
        if options.get("type") not in (None, "auto", "lite"):
            raise VendorError("exa_type_must_be_auto_lite_or_omitted")
        if options.get("content") not in ("highlights", "text"):
            raise VendorError("exa_content_must_be_highlights_or_text")
    if vendor == "perplexity" and options.get("search_type") not in (None, "web", "fast"):
        raise VendorError("perplexity_search_type_invalid")
    if vendor == "keenable":
        if options.get("mode") not in (None, "pro", "realtime"):
            raise VendorError("keenable_mode_invalid")
        if options.get("disable_cards") is not True:
            raise VendorError("keenable_cards_must_be_disabled")
    if vendor == "parallel":
        if options.get("mode") not in (None, "turbo", "fast", "basic", "advanced"):
            raise VendorError("parallel_mode_invalid")
        mct = options.get("max_chars_total")
        if mct is not None and (type(mct) is not int or mct < 1):
            raise VendorError("parallel_max_chars_total_invalid")
    if vendor == "serper":
        for key in ("gl", "hl"):
            if key in options and not isinstance(options[key], str):
                raise VendorError("serper_locale_invalid")
        if "autocorrect" in options and type(options["autocorrect"]) is not bool:
            raise VendorError("serper_autocorrect_invalid")
    return dict(options)


def _optional(body, options, *keys):
    for key in keys:
        if options.get(key) is not None:
            body[key] = options[key]
    return body


def build_request(vendor, query, options, api_key, *, n_results, chars_per_result):
    """Return (url, headers, body). The key only ever goes into headers."""
    if vendor == "exa":
        content = {options["content"]: {"maxCharacters": chars_per_result}}
        return ENDPOINTS[vendor], {"x-api-key": api_key}, _optional(
            {"query": query, "numResults": n_results, "contents": content}, options, "type")
    if vendor == "serper":
        return ENDPOINTS[vendor], {"X-API-KEY": api_key}, _optional({"q": query, "num": n_results}, options,
                                                                    "gl", "hl", "autocorrect")
    if vendor == "perplexity":
        return ENDPOINTS[vendor], {"Authorization": "Bearer " + api_key}, _optional(
            {"query": query, "max_results": n_results}, options, "search_type")
    if vendor == "keenable":
        return ENDPOINTS[vendor], {"X-API-Key": api_key}, _optional(
            {"query": query, "max_results": n_results, "snippet_max_length": max(180, chars_per_result),
             "disable_cards": True}, options, "mode")
    if vendor == "parallel":
        body = {"search_queries": [query], "advanced_settings": {"max_results": n_results}}
        return ENDPOINTS[vendor], {"x-api-key": api_key}, _optional(body, options, "mode", "max_chars_total")
    raise VendorError("unknown_vendor")


def _text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    raise VendorError("non_text_field")


def _joined(value):
    if value is None:
        return ""
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise VendorError("content_list_has_wrong_shape")
    return "\n".join(value)


def _list(payload, key):
    if not isinstance(payload, dict):
        raise VendorError("response_not_object")
    records = payload.get(key)
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise VendorError("results_missing_or_malformed")
    return records


def parse_response(vendor, payload, *, exa_content="highlights"):
    """Return (records, usage). usage holds vendor-reported ids/costs/credits only."""
    usage = {}
    if vendor == "exa":
        out = [{"title": _text(r.get("title")), "url": _text(r.get("url")),
                "text": _joined(r.get("highlights")) if exa_content == "highlights" else _text(r.get("text"))}
               for r in _list(payload, "results")]
        cost = payload.get("costDollars")
        if isinstance(cost, dict) and isinstance(cost.get("total"), (int, float)):
            usage["vendor_cost_usd"] = float(cost["total"])
        if isinstance(payload.get("requestId"), str):
            usage["request_id"] = payload["requestId"]
        return out, usage
    if vendor == "serper":
        out = [{"title": _text(r.get("title")), "url": _text(r.get("link")), "text": _text(r.get("snippet"))}
               for r in _list(payload, "organic")]
        if isinstance(payload.get("credits"), (int, float)):
            usage["vendor_credits"] = float(payload["credits"])
        return out, usage
    if vendor == "perplexity":
        out = [{"title": _text(r.get("title")), "url": _text(r.get("url")), "text": _text(r.get("snippet"))}
               for r in _list(payload, "results")]
        if isinstance(payload.get("id"), str):
            usage["request_id"] = payload["id"]
        return out, usage
    if vendor == "keenable":
        out = [{"title": _text(r.get("title")), "url": _text(r.get("url")), "text": _text(r.get("snippet"))}
               for r in _list(payload, "results")]
        u = payload.get("usage")
        if isinstance(u, dict):
            if isinstance(u.get("credits"), (int, float)):
                usage["vendor_credits"] = float(u["credits"])
            if isinstance(u.get("credits_remaining"), (int, float)):
                usage["vendor_credits_remaining"] = float(u["credits_remaining"])
            usage["vendor_usage"] = json.dumps(u, sort_keys=True)
        return out, usage
    if vendor == "parallel":
        out = [{"title": _text(r.get("title")), "url": _text(r.get("url")), "text": _joined(r.get("excerpts"))}
               for r in _list(payload, "results")]
        if isinstance(payload.get("search_id"), str):
            usage["request_id"] = payload["search_id"]
        if isinstance(payload.get("usage"), list):
            usage["vendor_usage"] = json.dumps(payload["usage"], sort_keys=True)
        return out, usage
    raise VendorError("unknown_vendor")
