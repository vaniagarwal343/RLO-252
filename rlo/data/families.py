"""Question families: verbatim port of September's family algorithm.

Source: September study, src/rl_search/formal_data.py
        sha256 3efd6fa2a27924911eb3b03c578b5524ed077528b2e8656665a37b03f3bf7f71
Ported unchanged: encoded, digest, normalize_question, rank, SourceRecord, records_from_sources (record
construction and MuSiQue chain keys), family_labels. Only the error class name and `require_all`
default differ; FAMILY_ALGORITHM is the same string so labels are comparable with September's.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

FAMILY_ALGORITHM = "dataset-scoped-all-source-component-and-question-v1"
DATASETS = ("musique", "hotpotqa")
SOURCES = {
    "musique_train": ("musique", "train"),
    "musique_dev": ("musique", "dev"),
    "hotpotqa_train": ("hotpotqa", "train"),
    "hotpotqa_dev": ("hotpotqa", "dev"),
}


class DataError(ValueError):
    """Fixed-message failure; never embeds question or answer text."""


def require(condition, message):
    if not condition:
        raise DataError(message)


def encoded(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as error:
        raise DataError("Nonfinite or invalid data value") from error


def digest(value):
    return hashlib.sha256(value).hexdigest()


def normalize_question(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def rank(seed, *parts):
    return digest(encoded([seed, *parts]))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class SourceRecord:
    dataset: str
    source_split: str
    identifier: str
    question: str
    answer: str
    aliases: tuple
    chain_keys: frozenset
    source_record_sha256: str
    unresolved_chain_texts: int

    @property
    def key(self):
        return self.dataset, self.source_split, self.identifier

    @property
    def normalized(self):
        return normalize_question(self.question)


def records_from_sources(sources, *, require_all=False):
    require(isinstance(sources, dict) and bool(sources) and set(sources).issubset(SOURCES)
            and (not require_all or set(sources) == set(SOURCES)), "Exact source collections required")
    records = []
    for name, (dataset, source_split) in SOURCES.items():
        if name not in sources:
            continue
        rows = sources[name]
        require(isinstance(rows, list) and bool(rows), "Source collection must be nonempty")
        before = len(records)
        identifiers = set()
        for row in rows:
            require(isinstance(row, dict), "Source record must be an object")
            identifier = row.get("id" if dataset == "musique" else "_id")
            question, answer = row.get("question"), row.get("answer")
            require(all(_text(value) for value in (identifier, question, answer)), "Invalid native source fields")
            require(identifier not in identifiers, "Duplicate source record identifier")
            identifiers.add(identifier)
            aliases, chain_keys, unresolved = (), set(), 0
            if dataset == "musique":
                require(row.get("answerable") is True, "Only answerable MuSiQue records are allowed")
                native_aliases = row.get("answer_aliases")
                require(isinstance(native_aliases, list) and all(isinstance(value, str) for value in native_aliases),
                        "Invalid native source aliases")
                aliases = tuple(native_aliases)  # Deliberately no normalization, sorting or deduplication.
                decomposition = row.get("question_decomposition")
                require(isinstance(decomposition, list) and bool(decomposition), "Missing decomposition metadata")
                for index, component in enumerate(decomposition):
                    require(isinstance(component, dict), "Invalid decomposition component")
                    component_id, subquestion = component.get("id"), component.get("question")
                    require(type(component_id) in (str, int) and bool(str(component_id).strip()) and _text(subquestion),
                            "Invalid decomposition identifier or text")
                    chain_keys.add("id:" + str(component_id))
                    resolved = True

                    def substitute(match):
                        nonlocal resolved
                        prior = int(match.group(1)) - 1
                        if not 0 <= prior < index or not _text(decomposition[prior].get("answer")):
                            resolved = False
                            return match.group(0)
                        return decomposition[prior]["answer"]

                    contextual = re.sub(r"#(\d+)", substitute, subquestion)
                    if resolved:
                        chain_keys.add("question:" + normalize_question(contextual))
                    else:
                        unresolved += 1
            records.append(SourceRecord(dataset, source_split, identifier, question, answer, aliases,
                                        frozenset(chain_keys), digest(encoded(row)), unresolved))
        require(len(records) > before, "Source collection must be nonempty")
    return records


def family_labels(records, *, include_native_duplicates=True):
    """Connected components before deduplication, including all train/dev bridges.

    HotpotQA has no decomposition keys: only native ID/question duplicates join.
    """
    parent = list(range(len(records)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    owners = {}
    for index, record in enumerate(records):
        tokens = {"chain:" + token for token in record.chain_keys}
        if include_native_duplicates:
            tokens.update(("native-id:" + record.identifier, "native-question:" + record.normalized))
        for token in sorted(tokens):
            key = record.dataset, token
            if key in owners:
                parent[root(index)] = root(owners[key])
            else:
                owners[key] = index
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[root(index)].append(record)
    labels = {}
    for group in groups.values():
        label = digest(encoded(sorted(record.key for record in group)))
        for record in group:
            labels[record.key] = label
    return labels
