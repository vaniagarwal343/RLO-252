"""Normalized exact match, the exam's third score (config judges.exact_match).

Rule: the normalized answer equals the normalized gold answer or one of its normalized aliases. Normalization:
Unicode NFKC, lower case, ASCII punctuation removed, the articles a / an / the removed, whitespace collapsed. The
same normalization Stage 2 used (scripts/stage2_judge.py normalize, moved here unchanged). One difference from
Stage 2's exact_match: a gold answer or alias that normalizes to the empty string is not a match target (so an
empty answer never matches). Returns None only when no target is left.
"""
from __future__ import annotations

import re
import string
import unicodedata

_PUNCT = set(string.punctuation)


def normalize(text):
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(answer, gold, aliases):
    targets = {normalize(g) for g in [gold, *(aliases or [])] if isinstance(g, str)} - {""}
    if not targets:
        return None
    return normalize(answer) in targets
