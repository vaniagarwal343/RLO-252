"""offline_pool: BM25 over only the paragraphs that ship with the questions in the dataset.

Scope "per_question": the index holds the current question's own paragraphs (HotpotQA: 10, MuSiQue: 20).
Scope "pooled": one index over the paragraphs of every question in a given set (deduplicated by title+text).
Behaves as a backend for rlo.search.wrapper.SearchTool, so truncation, blocklist, logging and the
ledger are identical to the live APIs. Only paragraphs sharing at least one query term are returned.
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter
from urllib.parse import quote

TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text or "").casefold())


def wiki_url(title):
    return "https://en.wikipedia.org/wiki/" + quote((title or "").strip().replace(" ", "_"), safe="_()'-.,")


class BM25Index:
    def __init__(self, docs, *, k1=1.2, b=0.75):
        """docs: list of {"title", "text"}; indexed text is title + text."""
        self.docs = list(docs)
        self.k1, self.b = float(k1), float(b)
        self.tfs = [Counter(tokenize(f"{d.get('title', '')} {d.get('text', '')}")) for d in self.docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.docs)
        self.idf = {term: math.log(1.0 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()}

    def scores(self, query):
        terms = tokenize(query)
        out = []
        for i, tf in enumerate(self.tfs):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (self.lengths[i] / self.avgdl if self.avgdl else 0.0))
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    score += self.idf[term] * f * (self.k1 + 1.0) / (f + norm)
            out.append(score)
        return out

    def top(self, query, n):
        scored = [(s, i) for i, s in enumerate(self.scores(query)) if s > 0.0]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [(self.docs[i], s) for s, i in scored[:n]]


class OfflinePoolBackend:
    name = "offline_pool"

    def __init__(self, paragraphs, *, k1=1.2, b=0.75, clock=time.monotonic):
        self.index = BM25Index(paragraphs, k1=k1, b=b)
        self._clock = clock

    def fetch(self, query, *, n_results, chars_per_result):
        started = self._clock()
        hits = self.index.top(query, n_results)
        records = [{"title": doc.get("title", ""), "url": wiki_url(doc.get("title", "")), "text": doc.get("text", "")}
                   for doc, _ in hits]
        latency = self._clock() - started
        raw = {"scores": [round(score, 6) for _, score in hits], "pool_size": len(self.index.docs)}
        return records, {"latency_s": latency, "raw": raw, "usage": {},
                         "request": {"query": query, "n_results": n_results}, "headers": None}


def pooled_paragraphs(question_rows):
    """Deduplicated union of paragraphs (title, text) over a set of questions, in first-seen order."""
    seen, out = set(), []
    for row in question_rows:
        for p in row["paragraphs"]:
            key = (p["title"], p["text"])
            if key not in seen:
                seen.add(key)
                out.append({"title": p["title"], "text": p["text"]})
    return out
