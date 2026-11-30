"""Multilingual text normalisation, tokenisation and typo-tolerant word lookup.

Tokenisation rules (in the spirit of Meilisearch's *charabia*):

* A word is a run of Unicode letters / digits **plus combining marks**, so
  Devanagari, Thai, Bengali, Tamil ... words are not split at their vowel signs.
* Scripts written without spaces (Han, Hiragana, Katakana, Thai, Lao, Khmer,
  Myanmar) are segmented into overlapping character **bigrams** — the classic
  dictionary-free CJK indexing scheme.  The query side is segmented the same
  way, so ``"東京タワー"`` matches documents containing it, and bigram
  positions keep the proximity rule meaningful.
* Normalisation casefolds, applies NFKD (full-width -> ASCII, ligatures), and
  strips diacritics only where that is a standard search folding: Latin,
  Greek, Cyrillic, Arabic harakat and Hebrew niqqud.  Indic and South-East
  Asian vowel signs are kept because they change meaning.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache
from itertools import pairwise

_UNSEGMENTED = (
    "฀-๿"  # Thai
    "຀-໿"  # Lao
    "က-႟"  # Myanmar
    "ក-៿"  # Khmer
    "぀-ゟ"  # Hiragana
    "゠-ヿ"  # Katakana
    "ㇰ-ㇿ"  # Katakana phonetic extensions
    "㐀-䶿"  # CJK extension A
    "一-鿿"  # CJK unified ideographs
    "豈-﫿"  # CJK compatibility ideographs
    "ｦ-ﾟ"  # Half-width katakana
    "\U00020000-\U0002fa1f"  # CJK extensions B-F + compatibility supplement
)
_UNSEG_SPLIT_RE = re.compile(f"([{_UNSEGMENTED}]+)")
_UNSEG_CHAR_RE = re.compile(f"[{_UNSEGMENTED}]")


def _ranges(predicate_categories: tuple[str, ...]) -> str:
    out: list[str] = []
    start: int | None = None
    prev = -2
    for cp in range(min(sys.maxunicode, 0x1FFFF) + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        if unicodedata.category(chr(cp)).startswith(predicate_categories):
            if start is None:
                start = cp
            elif cp != prev + 1:
                out.append(_range_str(start, prev))
                start = cp
            prev = cp
    if start is not None:
        out.append(_range_str(start, prev))
    return "".join(out)


def _range_str(a: int, b: int) -> str:
    return re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}"


@lru_cache(maxsize=1)
def _word_re() -> re.Pattern[str]:
    marks = _ranges(("M",))
    return re.compile(f"(?:[^\\W_]|[{marks}])+")


def _foldable_mark(mark: str, base: str) -> bool:
    cp = ord(mark)
    if 0x0591 <= cp <= 0x05C7 or 0x064B <= cp <= 0x065F or cp == 0x0670:
        return True  # Hebrew niqqud / Arabic harakat
    if not base:
        return False
    b = ord(base)
    return b < 0x0530 or 0x1E00 <= b <= 0x1FFF


@lru_cache(maxsize=131072)
def normalize_word(word: str) -> str:
    """Casefold + script-aware diacritic folding (``"Élan"`` -> ``"elan"``)."""
    decomposed = unicodedata.normalize("NFKD", word)
    out: list[str] = []
    base = ""
    for ch in decomposed:
        if unicodedata.combining(ch):
            if _foldable_mark(ch, base):
                continue
        else:
            base = ch
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)).casefold()


def _clusters(run: str) -> list[tuple[int, int]]:
    """Split *run* into ``(start, end)`` grapheme clusters: a base char + its marks."""
    out: list[tuple[int, int]] = []
    for i, ch in enumerate(run):
        if out and unicodedata.category(ch).startswith("M"):
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return out


def iter_token_spans(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, normalised_token)`` for every token in *text*."""
    spans: list[tuple[int, int, str]] = []
    for m in _word_re().finditer(text):
        word = m.group()
        if not _UNSEG_CHAR_RE.search(word):
            spans.append((m.start(), m.end(), normalize_word(word)))
            continue
        offset = m.start()
        for part in _UNSEG_SPLIT_RE.split(word):
            if not part:
                continue
            if _UNSEG_CHAR_RE.match(part):
                clusters = _clusters(part)
                if len(clusters) == 1:
                    a, b = clusters[0]
                    spans.append((offset + a, offset + b, normalize_word(part[a:b])))
                for (a, _), (_, b) in pairwise(clusters):
                    spans.append((offset + a, offset + b, normalize_word(part[a:b])))
            else:
                spans.append((offset, offset + len(part), normalize_word(part)))
            offset += len(part)
    return spans


def tokenize(text: str) -> list[str]:
    """Split *text* into normalised tokens (see module docstring)."""
    return [tok for _, _, tok in iter_token_spans(text)]


class _Node:
    __slots__ = ("children", "word")

    def __init__(self) -> None:
        self.children: dict[str, _Node] = {}
        self.word: str | None = None


class WordTrie:
    """Character trie over the index vocabulary.

    Meilisearch walks an FST with a Levenshtein automaton to find every indexed
    word within *n* typos of a query word.  A trie walked with one Levenshtein
    DP row per node is the same algorithm: subtrees whose best possible
    distance already exceeds the budget are pruned, so a lookup touches only a
    small fraction of the vocabulary.
    """

    def __init__(self) -> None:
        self._root = _Node()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, word: str) -> None:
        node = self._root
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _Node()
                node.children[ch] = nxt
            node = nxt
        if node.word is None:
            node.word = word
            self._size += 1

    def search(
        self,
        word: str,
        max_typos: int,
        *,
        prefix: bool = False,
        limit: int = 10_000,
    ) -> dict[str, int]:
        """Return ``{indexed_word: distance}`` for words within *max_typos*.

        With ``prefix=True`` an indexed word also matches when one of its
        prefixes is within *max_typos* of *word* (search-as-you-type).
        """
        results: dict[str, int] = {}
        if not word:
            return results
        first_row = list(range(len(word) + 1))
        for ch, child in self._root.children.items():
            self._walk(
                child,
                ch,
                "",
                word,
                first_row,
                None,
                first_row[-1],
                max_typos,
                prefix,
                results,
                limit,
            )
            if len(results) >= limit:
                break
        return results

    def _walk(
        self,
        node: _Node,
        ch: str,
        prev_ch: str,
        word: str,
        prev_row: list[int],
        prev_prev_row: list[int] | None,
        best_prefix: int,
        max_typos: int,
        prefix: bool,
        results: dict[str, int],
        limit: int,
    ) -> None:
        row = [prev_row[0] + 1]
        for col in range(1, len(word) + 1):
            row.append(
                min(
                    row[col - 1] + 1,
                    prev_row[col] + 1,
                    prev_row[col - 1] + (word[col - 1] != ch),
                )
            )
            # Damerau (optimal string alignment): a transposition is one typo.
            if (
                prev_prev_row is not None
                and col > 1
                and word[col - 1] == prev_ch
                and word[col - 2] == ch
            ):
                row[col] = min(row[col], prev_prev_row[col - 2] + 1)
        dist = row[-1]
        best = min(best_prefix, dist) if prefix else dist
        if node.word is not None and best <= max_typos:
            prev = results.get(node.word)
            if prev is None or best < prev:
                results[node.word] = best
        if len(results) >= limit:
            return
        if min(row) <= max_typos:
            for nch, child in node.children.items():
                self._walk(
                    child, nch, ch, word, row, prev_row, best, max_typos, prefix, results, limit
                )
                if len(results) >= limit:
                    return
        elif prefix and best <= max_typos:
            # The prefix already matched and no deeper path can improve it:
            # every word below this node matches at distance ``best``.
            self._collect(node, best, results, limit)

    @staticmethod
    def _collect(node: _Node, dist: int, results: dict[str, int], limit: int) -> None:
        stack = list(node.children.values())
        while stack and len(results) < limit:
            cur = stack.pop()
            if cur.word is not None:
                prev = results.get(cur.word)
                if prev is None or dist < prev:
                    results[cur.word] = dist
            stack.extend(cur.children.values())
