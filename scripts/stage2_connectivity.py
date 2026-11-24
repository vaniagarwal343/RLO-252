"""Stage 2 step 1: one call per search vendor and one Jev decision. Prints a pass/fail table; never prints keys.

    .venv/bin/python -B scripts/stage2_connectivity.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from rlo.jsonlog import JsonlLog  # noqa: E402
from rlo.judges.jev import JevClient, JevError  # noqa: E402
from rlo.judges.rubric import make_case  # noqa: E402
from rlo.ledger import CostLedger  # noqa: E402
from rlo.search.blocklist import Blocklist  # noqa: E402
from rlo.search.http import HttpsJsonTransport  # noqa: E402
from rlo.search.wrapper import HttpVendorBackend, SearchTool  # noqa: E402

QUERY = "Who wrote the novel Middlemarch?"


def load_env(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def main():
    env = load_env(ROOT / ".env")
    lookup = lambda name: env.get(name, "")  # noqa: E731 - values stay in memory, never printed
    out = ROOT / "runs" / "stage2" / "connectivity"
    log = JsonlLog(out / "calls.jsonl")
    ledger = CostLedger(ROOT / "ledger" / "cost_ledger.jsonl")
    vendors = json.loads((ROOT / "config" / "vendors.draft.json").read_text())
    blocklist = Blocklist.from_file(ROOT / "config" / "blocklist.draft.json")
    transport = HttpsJsonTransport(timeout_s=vendors["common"]["timeout_seconds"])
    report = {}
    for vendor in ("exa", "serper", "perplexity", "keenable", "parallel"):
        tool = SearchTool(HttpVendorBackend(vendor, vendors["options"][vendor], transport, key_lookup=lookup),
                          blocklist=blocklist, log=log, ledger=ledger, arm=vendor, stage="stage2_connectivity")
        o = tool.search(QUERY, attempt_id=f"connectivity-{vendor}")
        report[vendor] = {"ok": o.ok, "error": o.error_code, "latency_s": round(o.latency_s, 3), "returned": o.returned,
                          "delivered": len(o.results), "blocked": [(b["rule"], b["tier"]) for b in o.blocked],
                          "chars_per_result_raw_delivered": o.result_chars,
                          "usage": {k: v for k, v in o.usage.items() if k != "vendor_usage"},
                          "vendor_usage": o.usage.get("vendor_usage")}
    jev = JevClient(transport, log=log, ledger=ledger, stage="stage2_connectivity", key_lookup=lookup, max_attempts=5)
    try:
        g = jev.grade(make_case("Who wrote the novel Middlemarch?", "George Eliot", ["Mary Ann Evans"], "George Eliot"),
                      case_id="connectivity-jev", arm="base")
        report["jev"] = {"ok": True, "choice": g.choice, "p_chosen": round(g.p_chosen, 4), "confidence": g.confidence,
                         "input_tokens": g.input_tokens, "output_tokens": g.output_tokens,
                         "latency_s": round(g.latency_s, 3), "model": g.model, "attempts": g.attempts,
                         "extra_fields": g.extra_fields}
    except JevError as exc:
        report["jev"] = {"ok": False, "error": exc.code}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
