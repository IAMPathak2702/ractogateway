"""Deterministic text utilities used by non-LLM metrics."""

from __future__ import annotations

import importlib
import re
import string
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n{2,}")
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize_answer(text: str) -> str:
    """SQuAD normalisation: lowercase, strip punctuation / articles / extra spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return _WORD.findall(normalize_answer(text))


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD token-level F1."""
    p, r = tokens(prediction), tokens(reference)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(r)
    return 2 * precision * recall / (precision + recall)


def token_containment(needle: str, haystack: str) -> float:
    """Fraction of *needle*'s tokens that occur in *haystack*."""
    n = tokens(needle)
    if not n:
        return 0.0
    h = Counter(tokens(haystack))
    common = Counter(n) & h
    return sum(common.values()) / len(n)


def fuzzy_ratio(a: str, b: str) -> float:
    """Character-level similarity in [0, 1] (rapidfuzz when installed, else difflib)."""
    try:
        fuzz: Any = importlib.import_module("rapidfuzz.fuzz")
        return float(fuzz.ratio(a, b)) / 100.0
    except ImportError:
        return SequenceMatcher(None, a, b, autojunk=False).ratio()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text.strip())]
    return [p for p in parts if p]


def text_matches(candidate: str, gold: str, *, mode: str = "auto", threshold: float = 0.5) -> bool:
    """Does a retrieved chunk *candidate* correspond to gold context *gold*?

    ``mode``: ``"exact"`` (normalised equality), ``"contains"`` (either contains the
    other), ``"token"`` (token containment of gold in candidate >= *threshold*),
    ``"fuzzy"`` (character ratio >= *threshold*) or ``"auto"`` (contains, then token).
    """
    a, b = normalize_answer(candidate), normalize_answer(gold)
    if not a or not b:
        return False
    if mode == "exact":
        return a == b
    contains = a in b or b in a
    if mode == "contains":
        return contains
    if mode == "fuzzy":
        return fuzzy_ratio(a, b) >= threshold
    if mode == "token":
        return token_containment(gold, candidate) >= threshold
    return contains or token_containment(gold, candidate) >= threshold
