"""Chunking checks: sizes, boundaries, overlap, offsets, coverage, duplicates,
metadata, PII and alignment with gold evidence spans."""

from __future__ import annotations

import itertools
import random
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from ractogateway.evaluation._stats import mean, stdev
from ractogateway.evaluation.ingestion._common import (
    CheckOutcome,
    EvalConfig,
    IssueCollector,
    skipped,
)
from ractogateway.evaluation.ingestion._inputs import ChunkRecord, DocRecord
from ractogateway.evaluation.ingestion._pii import scan_pii
from ractogateway.evaluation.ingestion._textlib import (
    UNSEGMENTED_SCRIPTS,
    char_script,
    content_hash,
    detect_language,
    ends_sentence,
    is_mark,
    is_word_char,
    language_matches,
    near_duplicate_pairs,
    normalise_for_hash,
    percentile,
    preview,
    starts_sentence,
    token_spans,
    tokens,
)
from ractogateway.evaluation.ingestion.parsing import normalise_line


@dataclass
class ChunkContext:
    """Chunks joined to their documents, with offsets resolved where possible."""

    chunks: list[ChunkRecord]
    docs: dict[str, DocRecord]
    known_doc_ids: set[str]
    by_doc: dict[str, list[ChunkRecord]]
    #: chunk_id -> "given" | "recovered" | "invalid" | None
    offset_origin: dict[str, str | None]

    def doc_text(self, doc_id: str | None) -> str | None:
        if doc_id is None:
            return None
        d = self.docs.get(doc_id)
        return None if d is None else d.text

    def span(self, ch: ChunkRecord) -> tuple[int, int] | None:
        ok = self.offset_origin.get(ch.chunk_id) in ("given", "recovered")
        if ok and ch.start is not None and ch.end is not None:
            return ch.start, ch.end
        return None


def _order_key(ch: ChunkRecord) -> tuple[int, int, int]:
    idx = ch.metadata.get("chunk_index")
    idx_i = idx if isinstance(idx, int) and not isinstance(idx, bool) else None
    if idx_i is not None:
        return (0, idx_i, ch.position)
    if ch.start is not None:
        return (1, ch.start, ch.position)
    return (2, ch.position, 0)


def _offsets_valid(ch: ChunkRecord, text: str | None) -> bool:
    if ch.start is None or ch.end is None:
        return False
    if ch.start < 0 or ch.end < ch.start:
        return False
    if text is None:
        return True
    if ch.end > len(text):
        return False
    window = text[ch.start : ch.end]
    if window == ch.text:
        return True
    return normalise_for_hash(window) == normalise_for_hash(ch.text) or (
        bool(ch.text.strip()) and ch.text.strip() in window
    )


def build_context(chunks: Sequence[ChunkRecord], docs: Sequence[DocRecord]) -> ChunkContext:
    doc_map = {d.doc_id: d for d in docs}
    known = set(doc_map) | {d.group for d in docs}
    by_doc: dict[str, list[ChunkRecord]] = defaultdict(list)
    for ch in chunks:
        by_doc[ch.doc_id or "<none>"].append(ch)
    for group in by_doc.values():
        group.sort(key=_order_key)
    origin: dict[str, str | None] = {}
    for doc_id, group in by_doc.items():
        text = doc_map[doc_id].text if doc_id in doc_map else None
        cursor = 0
        for ch in group:
            if ch.start is not None and ch.end is not None:
                origin[ch.chunk_id] = "given" if _offsets_valid(ch, text) else "invalid"
                if origin[ch.chunk_id] == "given":
                    cursor = ch.start + 1
                continue
            if text is None or not ch.text:
                origin[ch.chunk_id] = None
                continue
            pos = text.find(ch.text, cursor)
            if pos < 0:
                pos = text.find(ch.text)
            needle = ch.text
            if pos < 0 and ch.text.strip() != ch.text:
                needle = ch.text.strip()
                pos = text.find(needle, cursor)
                if pos < 0:
                    pos = text.find(needle)
            if pos < 0:
                origin[ch.chunk_id] = None
                continue
            ch.start, ch.end = pos, pos + len(needle)
            ch.offsets_recovered = True
            origin[ch.chunk_id] = "recovered"
            cursor = pos + 1
    return ChunkContext(list(chunks), doc_map, known, dict(by_doc), origin)


# ── sizes ────────────────────────────────────────────────────────────────


def _dist(values: Sequence[float]) -> dict[str, float | None]:
    s = sorted(values)
    m = mean(s)
    sd = stdev(s)
    return {
        "mean": m,
        "stdev": sd,
        "min": s[0] if s else None,
        "p5": percentile(s, 0.05),
        "p50": percentile(s, 0.5),
        "p95": percentile(s, 0.95),
        "max": s[-1] if s else None,
        "cv": (sd / m) if sd is not None and m else None,
    }


def check_chunk_size(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_size", cfg.max_issues_per_code)
    th = cfg.thresholds
    if not ctx.chunks:
        return skipped("chunk_size", "no chunks")
    last_ids = {g[-1].chunk_id for g in ctx.by_doc.values() if g}
    tok_counts: list[float] = []
    char_counts: list[float] = []
    bad = empty = over_limit = 0
    for ch in ctx.chunks:
        n_tok = cfg.count_tokens(ch.text)
        n_chr = len(ch.text)
        tok_counts.append(n_tok)
        char_counts.append(n_chr)
        loc: dict[str, Any] = {"chunk_id": ch.chunk_id, "doc_id": ch.doc_id}
        if not ch.text.strip():
            empty += 1
            bad += 1
            col.add(
                "empty_chunk",
                "error",
                "chunk is empty or whitespace-only",
                suggestion="Drop empty chunks before embedding (they all embed to the same "
                "vector and pollute results).",
                **loc,
            )
            continue
        if n_tok > th.embedding_max_tokens:
            over_limit += 1
            bad += 1
            col.add(
                "exceeds_embedding_limit",
                "error",
                f"{n_tok} tokens > embedding model limit {th.embedding_max_tokens}: the tail is "
                "silently truncated",
                suggestion="Lower chunk_size or split long sections.",
                tokens=n_tok,
                **loc,
            )
        elif n_tok > th.max_chunk_tokens:
            bad += 1
            col.add(
                "oversized_chunk",
                "warning",
                f"{n_tok} tokens > max_chunk_tokens {th.max_chunk_tokens}",
                suggestion="Large chunks dilute the embedding; split into smaller units.",
                tokens=n_tok,
                **loc,
            )
        elif th.max_chunk_chars is not None and n_chr > th.max_chunk_chars:
            bad += 1
            col.add(
                "oversized_chunk",
                "warning",
                f"{n_chr} characters > max_chunk_chars {th.max_chunk_chars}",
                **loc,
            )
        tiny_tok = n_tok < th.min_chunk_tokens
        tiny_chr = th.min_chunk_chars is not None and n_chr < th.min_chunk_chars
        if tiny_tok or tiny_chr:
            trailing = ch.chunk_id in last_ids
            if not trailing:
                bad += 1
            col.add(
                "tiny_trailing_chunk" if trailing else "tiny_chunk",
                "info" if trailing else "warning",
                f"only {n_tok} tokens / {n_chr} chars (< {th.min_chunk_tokens} tokens): "
                f"{preview(ch.text, 40)!r}",
                suggestion="Merge tiny fragments into their neighbour; they retrieve poorly.",
                tokens=n_tok,
                **loc,
            )
    tok_d = _dist(tok_counts)
    cv = tok_d["cv"]
    if cv is not None and cv > 1.0 and len(tok_counts) >= 5:
        col.add(
            "high_size_variance",
            "info",
            f"chunk sizes vary widely (coefficient of variation {cv:.2f})",
            suggestion="Very uneven chunks usually mean a separator mismatch in the chunker.",
        )
    return col.finish(
        1 - bad / len(ctx.chunks),
        passed=empty == 0 and over_limit == 0,
        tokens=tok_d,
        chars=_dist(char_counts),
        empty=empty,
        over_embedding_limit=over_limit,
    )


# ── boundaries ───────────────────────────────────────────────────────────


def _first_letter(text: str) -> str | None:
    for ch in text:
        if ch.isalpha():
            return ch
        if not ch.isspace() and not ch.isalpha():
            return None
    return None


def _mid_sentence(cur: str, nxt: str) -> bool:
    if ends_sentence(cur):
        return False
    first = _first_letter(nxt)
    if first is not None and first.lower() == first.upper():
        return True  # caseless script: judge by the end of the chunk only
    return not starts_sentence(nxt)


def _cut_kind(text: str, pos: int) -> str | None:
    """'grapheme' / 'word' if cutting *text* at *pos* splits one, else ``None``."""
    if pos <= 0 or pos >= len(text):
        return None
    a, b = text[pos - 1], text[pos]
    if is_mark(b):
        return "grapheme"
    if is_word_char(a) and is_word_char(b):
        if char_script(a) in UNSEGMENTED_SCRIPTS or char_script(b) in UNSEGMENTED_SCRIPTS:
            return None
        return "word"
    return None


def _add_sentence_splits(col: IssueCollector, pairs: list[tuple[ChunkRecord, ChunkRecord]]) -> int:
    split = [(cur, nxt) for cur, nxt in pairs if _mid_sentence(cur.text, nxt.text)]
    for cur, nxt in split:
        col.add(
            "mid_sentence_split",
            "info",
            f"chunk ends mid-sentence: …{preview(cur.text[-40:], 40)!r} | "
            f"{preview(nxt.text[:30], 30)!r}…",
            doc_id=cur.doc_id,
            chunk_id=cur.chunk_id,
            end=cur.end,
            suggestion="Use a sentence/recursive chunker or larger overlap.",
        )
    return len(split)


def _may_split_word(cur: str, nxt: str) -> bool:
    return (
        bool(cur and nxt)
        and is_word_char(cur[-1])
        and is_word_char(nxt[0])
        and char_script(cur[-1]) not in UNSEGMENTED_SCRIPTS
        and not cur.endswith(nxt[:5])
    )


def _add_possible_word_splits(col: IssueCollector, group: Sequence[ChunkRecord]) -> None:
    """Without the document text a split word can only be suspected."""
    for cur, nxt in itertools.pairwise(group):
        if _may_split_word(cur.text, nxt.text):
            col.add(
                "possible_mid_word_split",
                "info",
                f"{preview(cur.text[-15:], 15)!r} | {preview(nxt.text[:15], 15)!r} "
                "may split a word (no offsets to confirm)",
                doc_id=cur.doc_id,
                chunk_id=cur.chunk_id,
            )


def _add_cuts(
    col: IssueCollector, ctx: ChunkContext, doc_id: str, text: str, group: Sequence[ChunkRecord]
) -> Counter[str]:
    """Report every chunk edge that splits a word or a grapheme; counts per kind."""
    cuts: dict[int, str] = {}
    for ch in group:
        for pos in reversed(ctx.span(ch) or ()):
            cuts.setdefault(pos, ch.chunk_id)
    found: Counter[str] = Counter()
    for pos, owner_id in sorted(cuts.items()):
        kind = _cut_kind(text, pos)
        if kind is None:
            continue
        found[kind] += 1
        context = text[max(0, pos - 12) : pos + 12]
        if kind == "grapheme":
            col.add(
                "split_grapheme",
                "error",
                f"cut at char {pos} separates a combining mark from its base letter ({context!r})",
                doc_id=doc_id,
                chunk_id=owner_id,
                start=pos,
                end=pos,
                suggestion="Split on grapheme / whitespace boundaries, never mid-cluster "
                "(Devanagari, Thai, Arabic, emoji ZWJ sequences).",
            )
        else:
            col.add(
                "mid_word_split",
                "warning",
                f"cut at char {pos} splits a word: {preview(context, 24)!r}",
                doc_id=doc_id,
                chunk_id=owner_id,
                start=pos,
                end=pos,
                suggestion="Use a chunker that backs off to whitespace (RecursiveChunker) "
                "instead of fixed character windows.",
            )
    return found


def check_boundaries(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_boundaries", cfg.max_issues_per_code)
    th = cfg.thresholds
    boundaries = mid_sentence = 0
    cuts: Counter[str] = Counter()
    for doc_id, group in ctx.by_doc.items():
        pairs = [
            (cur, nxt)
            for cur, nxt in itertools.pairwise(group)
            if cur.text.strip() and nxt.text.strip()
        ]
        boundaries += len(pairs)
        mid_sentence += _add_sentence_splits(col, pairs)
        text = ctx.doc_text(doc_id)
        if text is None:
            _add_possible_word_splits(col, group)
        else:
            cuts += _add_cuts(col, ctx, doc_id, text, group)
    if not boundaries and not cuts:
        return skipped("chunk_boundaries", "no consecutive chunk pairs")
    rate = mid_sentence / boundaries if boundaries else 0.0
    return col.finish(
        1 - rate,
        threshold=1 - th.max_mid_sentence_rate,
        passed=rate <= th.max_mid_sentence_rate and cuts.total() <= th.max_mid_word_splits,
        boundaries=boundaries,
        mid_sentence_rate=rate,
        mid_word_splits=cuts["word"],
        grapheme_splits=cuts["grapheme"],
    )


# ── overlap ──────────────────────────────────────────────────────────────


def _suffix_prefix_overlap(a: str, b: str, cap: int = 2000) -> int:
    for k in range(min(len(a), len(b), cap), 0, -1):
        if a.endswith(b[:k]):
            return k
    return 0


def check_overlap(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_overlap", cfg.max_issues_per_code)
    overlaps: list[float] = []
    ratios: list[float] = []
    boundaries = gaps = 0
    for doc_id, group in ctx.by_doc.items():
        text = ctx.doc_text(doc_id)
        for cur, nxt in itertools.pairwise(group):
            sa, sb = ctx.span(cur), ctx.span(nxt)
            boundaries += 1
            if sa is not None and sb is not None and text is not None:
                overlap = max(0, sa[1] - sb[0])
                if sb[0] >= sa[0] and sb[1] <= sa[1] and sb != sa:
                    col.add(
                        "contained_chunk",
                        "warning",
                        "chunk lies entirely inside the previous chunk",
                        doc_id=doc_id,
                        chunk_id=nxt.chunk_id,
                        start=sb[0],
                        end=sb[1],
                    )
                gap = sb[0] - sa[1]
                if gap > 0 and text[sa[1] : sb[0]].strip():
                    gaps += 1
                    lost = text[sa[1] : sb[0]]
                    col.add(
                        "gap_lost_text",
                        "error",
                        f"{len(lost.strip())} non-whitespace chars between chunks are in no "
                        f"chunk: {preview(lost, 50)!r}",
                        doc_id=doc_id,
                        chunk_id=cur.chunk_id,
                        start=sa[1],
                        end=sb[0],
                        suggestion="Chunk steps must be <= chunk size; check the chunker's "
                        "separators and processors that drop text.",
                    )
            else:
                overlap = _suffix_prefix_overlap(cur.text, nxt.text)
            overlaps.append(overlap)
            if cur.text:
                ratios.append(overlap / len(cur.text))
                if overlap >= 0.5 * len(cur.text) and len(cur.text) > 20:
                    col.add(
                        "excessive_overlap",
                        "warning",
                        f"{overlap} of {len(cur.text)} chars repeat in the next chunk",
                        doc_id=doc_id,
                        chunk_id=cur.chunk_id,
                        suggestion="Overlap above ~20% wastes storage and returns near-identical "
                        "neighbours.",
                    )
    if not boundaries:
        return skipped("chunk_overlap", "no consecutive chunk pairs")
    mean_overlap = mean(overlaps)
    if cfg.expected_overlap is not None and mean_overlap is not None:
        tol = max(5.0, 0.25 * cfg.expected_overlap)
        if abs(mean_overlap - cfg.expected_overlap) > tol:
            col.add(
                "overlap_mismatch",
                "warning",
                f"mean actual overlap {mean_overlap:.1f} chars vs configured "
                f"{cfg.expected_overlap}",
                suggestion="Overlap is lost when a processor strips text after chunking, or "
                "the chunker snaps to separators.",
            )
    return col.finish(
        1 - gaps / boundaries,
        threshold=1.0,
        mean_overlap_chars=mean_overlap,
        mean_overlap_ratio=mean(ratios),
        expected_overlap=cfg.expected_overlap,
        gaps=gaps,
    )


# ── offsets ──────────────────────────────────────────────────────────────


def _invalid_span_message(ch: ChunkRecord, start: int, end: int, text: str | None) -> str:
    if start < 0 or end < start:
        return f"invalid span [{start}, {end})"
    if text is not None and end > len(text):
        return f"span [{start}, {end}) exceeds document length {len(text)}"
    wanted = ch.text.strip()
    found = text.find(wanted) if text and wanted else -1
    where = f"; the text is actually at {found}" if found >= 0 else ""
    return f"document[{start}:{end}] does not match the chunk text{where}"


def _check_given_offsets(
    col: IssueCollector, ctx: ChunkContext, doc_id: str, group: Sequence[ChunkRecord]
) -> tuple[int, int]:
    """Check the chunks that came with offsets; returns ``(given, valid)``."""
    text = ctx.doc_text(doc_id)
    given = valid = 0
    prev_start: int | None = None
    for ch in group:
        start, end = ch.start, ch.end
        origin = ctx.offset_origin.get(ch.chunk_id)
        if origin == "recovered" or start is None or end is None:
            continue
        given += 1
        where: dict[str, Any] = {
            "doc_id": doc_id, "chunk_id": ch.chunk_id, "start": start, "end": end,
        }  # fmt: skip
        if origin == "invalid":
            col.add(
                "offset_mismatch",
                "error",
                _invalid_span_message(ch, start, end, text),
                **where,
                suggestion="Offsets must index the document text the chunk was cut from; "
                "highlighting and citations break otherwise.",
            )
            continue
        valid += 1
        if text is not None and text[start:end] != ch.text:
            col.add(
                "content_transformed",
                "info",
                "chunk text differs from document[start:end] only by whitespace / "
                "normalisation (post-chunk processors)",
                **where,
            )
        if prev_start is not None and start < prev_start:
            col.add(
                "non_monotonic_offsets",
                "warning",
                f"start_char {start} is before the previous chunk's start {prev_start}",
                **where,
            )
        prev_start = start
    return given, valid


def check_offsets(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_offsets", cfg.max_issues_per_code)
    given = valid = recovered = total = 0
    for doc_id, group in ctx.by_doc.items():
        n_given, n_valid = _check_given_offsets(col, ctx, doc_id, group)
        given += n_given
        valid += n_valid
        total += len(group)
        recovered += sum(1 for ch in group if ctx.offset_origin.get(ch.chunk_id) == "recovered")
    missing = total - given - recovered
    if recovered:
        col.add(
            "offsets_recovered",
            "info",
            f"{recovered} chunk(s) had no offsets; they were located in the document text",
            suggestion="Store start_char / end_char at chunk time.",
        )
    if missing:
        col.add(
            "offsets_missing",
            "info",
            f"{missing} chunk(s) have no offsets and could not be located in any document",
        )
    if not given:
        return col.finish(
            None,
            skipped=True,
            reason="no chunk carries offsets",
            recovered=recovered,
            missing=missing,
        )
    return col.finish(
        valid / given, threshold=1.0, given=given, recovered=recovered, missing=missing
    )


# ── coverage ─────────────────────────────────────────────────────────────


def _uncovered_runs(text: str, mask: bytearray) -> Iterator[tuple[int, int]]:
    """``(start, end)`` of every stretch outside all chunks, from its first visible char."""
    i = 0
    while i < len(text):
        if mask[i] or text[i].isspace():
            i += 1
            continue
        end = mask.find(0x01, i)
        end = len(text) if end < 0 else end
        yield i, end
        i = end


def _covered_by_spans(
    col: IssueCollector, doc_id: str, text: str, spans: Sequence[tuple[int, int]]
) -> int:
    """Visible characters inside *spans*; reports every stretch that is in none."""
    mask = bytearray(len(text))
    for s, e in spans:
        start, end = max(0, s), min(len(text), e)
        mask[start:end] = b"\x01" * (end - start)
    for start, end in _uncovered_runs(text, mask):
        lost = text[start:end]
        col.add(
            "uncovered_text",
            "error",
            f"{len(lost.strip())} chars are in no chunk: {preview(lost, 50)!r}",
            doc_id=doc_id,
            start=start,
            end=end,
            suggestion="Lost text can never be retrieved; check chunk steps and "
            "readers / processors that drop content.",
        )
    return sum(1 for i, c in enumerate(text) if mask[i] and not c.isspace())


def _token_share(text: str, group: Sequence[ChunkRecord]) -> float:
    """Share of the document's tokens found in any chunk (used without offsets)."""
    doc_toks = tokens(text)
    chunk_toks = set(tokens(" ".join(c.text for c in group)))
    return sum(1 for t in doc_toks if t in chunk_toks) / len(doc_toks) if doc_toks else 1


def _covered_chars(
    col: IssueCollector, ctx: ChunkContext, doc: DocRecord, group: Sequence[ChunkRecord], size: int
) -> int:
    """How many of the *size* visible characters of *doc* are in its chunks."""
    spans = [sp for c in group if (sp := ctx.span(c)) is not None]
    if not spans:
        return round(_token_share(doc.text, group) * size)
    if len(spans) < len(group):
        col.add(
            "partial_offsets",
            "info",
            f"{len(group) - len(spans)} chunk(s) of this document have no usable "
            "offsets; coverage may be underestimated",
            doc_id=doc.doc_id,
        )
    return _covered_by_spans(col, doc.doc_id, doc.text, spans)


def check_coverage(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_coverage", cfg.max_issues_per_code)
    if not ctx.docs:
        return skipped("chunk_coverage", "documents are needed to measure coverage")
    total = covered_total = 0.0
    per_doc: dict[str, float] = {}
    for doc_id, d in ctx.docs.items():
        size = sum(1 for c in d.text if not c.isspace())
        group = ctx.by_doc.get(doc_id, [])
        # a page whose chunks reference the parent document is covered there
        by_parent = not group and d.group != doc_id and d.group in ctx.by_doc
        if size == 0 or by_parent:
            continue
        covered = 0
        if group:
            covered = _covered_chars(col, ctx, d, group, size)
        else:
            col.add(
                "document_not_chunked",
                "error",
                "document has text but produced no chunks",
                doc_id=doc_id,
                source=d.source,
                suggestion="Check the chunker / reader for this file type.",
            )
        per_doc[doc_id] = covered / size
        total += size
        covered_total += covered
    if not total:
        return skipped("chunk_coverage", "documents have no text")
    return col.finish(
        covered_total / total,
        threshold=cfg.thresholds.min_chunk_coverage,
        per_document=per_doc,
    )


# ── duplicates ───────────────────────────────────────────────────────────


def find_duplicate_groups(
    chunks: Sequence[ChunkRecord], cfg: EvalConfig
) -> tuple[list[tuple[int, int, float]], list[list[str]]]:
    live = [i for i, c in enumerate(chunks) if c.text.strip()]
    pairs: list[tuple[int, int, float]] = []
    by_hash: dict[str, int] = {}
    for i in live:
        h = content_hash(chunks[i].text)
        if h in by_hash:
            pairs.append((by_hash[h], i, 1.0))
        else:
            by_hash[h] = i
    exact = {(a, b) for a, b, _ in pairs}
    texts = [chunks[i].text for i in live]
    for a, b, sim in near_duplicate_pairs(
        texts,
        threshold=cfg.thresholds.near_duplicate_threshold,
        method=cfg.near_duplicate_method,
    ):
        ia, ib = live[a], live[b]
        if (ia, ib) not in exact and content_hash(chunks[ia].text) != content_hash(
            chunks[ib].text
        ):
            pairs.append((ia, ib, sim))
    parent = list(range(len(chunks)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        parent[find(b)] = find(a)
    groups: dict[int, list[str]] = defaultdict(list)
    for i in live:
        groups[find(i)].append(chunks[i].chunk_id)
    return pairs, [g for g in groups.values() if len(g) > 1]


def check_duplicates(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_duplicates", cfg.max_issues_per_code)
    th = cfg.thresholds
    if not ctx.chunks:
        return skipped("chunk_duplicates", "no chunks")
    pairs, groups = find_duplicate_groups(ctx.chunks, cfg)
    dup_idx: set[int] = set()
    for a, b, sim in pairs:
        if b in dup_idx:
            continue
        dup_idx.add(b)
        ca, cb = ctx.chunks[a], ctx.chunks[b]
        exact = sim >= 1.0 and content_hash(ca.text) == content_hash(cb.text)
        col.add(
            "duplicate_chunk" if exact else "near_duplicate_chunk",
            "warning",
            (
                f"identical to chunk {ca.chunk_id!r}"
                if exact
                else f"{sim:.0%} shingle-Jaccard similar to chunk {ca.chunk_id!r}"
            ),
            doc_id=cb.doc_id,
            chunk_id=cb.chunk_id,
            suggestion="Deduplicate before embedding; duplicates crowd out diverse results "
            "in top-k.",
            duplicate_of=ca.chunk_id,
            similarity=sim,
        )
    rate = len(dup_idx) / len(ctx.chunks)
    return col.finish(
        1 - rate,
        threshold=1 - th.max_duplicate_rate,
        duplicate_rate=rate,
        duplicate_groups=groups,
    )


# ── orphans / metadata / index consistency ───────────────────────────────


def check_orphans(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_orphans", cfg.max_issues_per_code)
    if not ctx.chunks:
        return skipped("chunk_orphans", "no chunks")
    bad = 0
    for ch in ctx.chunks:
        if ch.doc_id is None:
            bad += 1
            col.add(
                "missing_doc_id",
                "warning",
                "chunk has no parent doc_id",
                chunk_id=ch.chunk_id,
                suggestion="Keep doc_id on every chunk so deletes / re-ingests can find it.",
            )
        elif ctx.docs and ch.doc_id not in ctx.known_doc_ids:
            bad += 1
            col.add(
                "orphan_chunk",
                "error",
                f"parent document {ch.doc_id!r} is not in the document set",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                suggestion="Stale chunks from a deleted / re-ingested document: purge them.",
            )
    return col.finish(1 - bad / len(ctx.chunks), threshold=1.0)


def _present(value: Any) -> bool:
    return value is not None and not (isinstance(value, (str, list, dict)) and not value)


#: metadata key -> (issue code, smallest valid value, how the message describes it)
_INT_METADATA = {
    "page": ("invalid_page", 1, "an int >= 1 (1-based)"),
    "chunk_index": ("invalid_chunk_index", 0, "an int >= 0"),
    "total_chunks": ("invalid_total_chunks", 1, "an int >= 1"),
}


def _add_invalid_ints(col: IssueCollector, ch: ChunkRecord) -> None:
    for key, (code, smallest, expected) in _INT_METADATA.items():
        value = ch.metadata.get(key)
        is_int = isinstance(value, int) and not isinstance(value, bool)
        if value is not None and (not is_int or value < smallest):
            col.add(
                code,
                "error",
                f"{key} must be {expected}, got {value!r}",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
            )


def _required_metadata(ctx: ChunkContext, ch: ChunkRecord, cfg: EvalConfig) -> list[str]:
    """The configured keys, plus ``page`` when the parent document has pages."""
    required = list(cfg.required_metadata)
    parent = ctx.docs.get(ch.doc_id or "")
    paginated = parent is not None and (parent.pages or parent.page is not None)
    if paginated and "page" not in required:
        required.append("page")
    return required


def check_metadata(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_metadata", cfg.max_issues_per_code)
    if not ctx.chunks:
        return skipped("chunk_metadata", "no chunks")
    scores: list[float] = []
    for ch in ctx.chunks:
        required = _required_metadata(ctx, ch, cfg)
        if not required:
            continue
        missing = [k for k in required if not _present(ch.metadata.get(k))]
        scores.append(1 - len(missing) / len(required))
        if missing:
            col.add(
                "missing_metadata",
                "warning",
                f"missing / empty metadata: {', '.join(missing)}",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                suggestion="Attach provenance at chunk time; citations and filters need it.",
                missing=missing,
            )
        _add_invalid_ints(col, ch)
    if not scores:
        return skipped("chunk_metadata", "no required metadata keys configured")
    return col.finish(
        mean(scores),
        threshold=cfg.thresholds.min_metadata_completeness,
        required=list(cfg.required_metadata),
    )


def check_index_consistency(ctx: ChunkContext, cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("chunk_index_consistency", cfg.max_issues_per_code)
    checked = ok = 0
    for doc_id, group in ctx.by_doc.items():
        idxs = [c.metadata.get("chunk_index") for c in group]
        ints = [i for i in idxs if isinstance(i, int) and not isinstance(i, bool)]
        if not ints:
            continue
        checked += 1
        good = True
        dup = sorted({i for i in ints if ints.count(i) > 1})
        if dup:
            good = False
            col.add(
                "duplicate_chunk_index",
                "error",
                f"chunk_index value(s) {dup[:10]} used more than once",
                doc_id=doc_id,
            )
        if sorted(set(ints)) != list(range(len(set(ints)))):
            good = False
            missing = sorted(set(range(max(ints) + 1)) - set(ints))
            col.add(
                "chunk_index_gap",
                "warning",
                f"chunk_index is not contiguous from 0 (missing {missing[:10]})",
                doc_id=doc_id,
                suggestion="Some chunks were dropped or the doc was partially re-ingested.",
            )
        totals = {
            t
            for c in group
            if isinstance(t := c.metadata.get("total_chunks"), int) and not isinstance(t, bool)
        }
        if totals and totals != {len(group)}:
            good = False
            col.add(
                "total_chunks_mismatch",
                "warning",
                f"total_chunks says {sorted(totals)} but {len(group)} chunk(s) were supplied",
                doc_id=doc_id,
            )
        ok += good
    if not checked:
        return skipped("chunk_index_consistency", "no chunk_index metadata")
    return col.finish(ok / checked, threshold=1.0)


# ── boilerplate leakage ──────────────────────────────────────────────────


def check_boilerplate_leakage(
    ctx: ChunkContext, boilerplate: Sequence[str], cfg: EvalConfig
) -> CheckOutcome:
    col = IssueCollector("boilerplate_leakage", cfg.max_issues_per_code)
    th = cfg.thresholds
    lines = set(boilerplate)
    if not lines or not ctx.chunks:
        return skipped("boilerplate_leakage", "no repeated headers / footers detected")
    leaked = 0
    for ch in ctx.chunks:
        hits = {normalise_line(ln) for ln in ch.text.split("\n")} & lines
        if hits:
            leaked += 1
            col.add(
                "boilerplate_in_chunk",
                "info",
                f"chunk contains header/footer line(s): {sorted(hits)[:3]}",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
            )
    rate = leaked / len(ctx.chunks)
    if rate > th.max_boilerplate_chunk_rate:
        col.add(
            "boilerplate_leakage",
            "warning",
            f"{rate:.0%} of chunks contain repeated headers / footers "
            f"(> {th.max_boilerplate_chunk_rate:.0%})",
            suggestion="Strip headers/footers/page numbers before chunking.",
        )
    return col.finish(1 - rate, threshold=1 - th.max_boilerplate_chunk_rate, leak_rate=rate)


# ── PII ──────────────────────────────────────────────────────────────────


def check_pii(
    items: Sequence[tuple[str | None, str | None, str]], cfg: EvalConfig, *, check: str = "pii"
) -> CheckOutcome:
    """*items*: ``(doc_id, chunk_id, text)``."""
    col = IssueCollector(check, cfg.max_issues_per_code)
    if not items:
        return skipped(check, "nothing to scan")
    policy = cfg.pii_policy
    flagged = 0
    by_kind: dict[str, int] = defaultdict(int)
    for doc_id, chunk_id, text in items:
        matches = scan_pii(text, cfg.pii_kinds)
        serious = False
        for m in matches:
            by_kind[m.kind] += 1
            if policy == "allow":
                sev = "info"
            elif m.category == "credential":
                sev = "error"
            elif m.category in ("financial", "national_id") or m.category == "contact":
                sev = "error" if policy == "redact" else "warning"
            else:
                sev = "info"
            serious = serious or sev != "info"
            col.add(
                f"pii_{m.kind}",
                sev,  # type: ignore[arg-type]
                f"{m.kind.replace('_', ' ')} found: {m.masked}",
                doc_id=doc_id,
                chunk_id=chunk_id,
                start=m.start,
                end=m.end,
                suggestion=(
                    "Revoke and rotate this credential, then remove it from the corpus."
                    if m.category == "credential"
                    else "Redact before indexing (or set pii_policy='allow' if intended)."
                ),
                masked=m.masked,
                category=m.category,
            )
        flagged += serious
    return col.finish(
        1 - flagged / len(items),
        passed=not col.has("error"),
        by_kind=dict(by_kind),
        policy=policy,
    )


# ── gold evidence alignment (Chroma-style token IoU) ─────────────────────


def _resolve_span(item: Any, ctx: ChunkContext) -> tuple[str, int, int] | None:
    doc_id: str | None = None
    text: str | None = None
    start = end = None
    if isinstance(item, str):
        text = item
    elif isinstance(item, (list, tuple)) and len(item) == 3:
        doc_id, start, end = str(item[0]), int(item[1]), int(item[2])
    elif isinstance(item, dict):
        doc_id = item.get("doc_id")
        text = item.get("text") or item.get("content") or item.get("reference")
        start = item.get("start", item.get("start_char"))
        end = item.get("end", item.get("end_char"))
    if doc_id is not None and start is not None and end is not None:
        return (str(doc_id), int(start), int(end)) if str(doc_id) in ctx.docs else None
    if not text:
        return None
    candidates = (
        [ctx.docs[str(doc_id)]] if doc_id and str(doc_id) in ctx.docs else list(ctx.docs.values())
    )
    for d in candidates:
        pos = d.text.find(text)
        if pos < 0:
            pos = d.text.casefold().find(text.casefold())
        if pos >= 0:
            return d.doc_id, pos, pos + len(text)
    return None


def _tokens_in(spans: Sequence[tuple[int, int, str]], start: int, end: int) -> set[int]:
    return {i for i, (a, b, _) in enumerate(spans) if a < end and b > start}


def _add_split_evidence(
    col: IssueCollector, evidence: tuple[str, int, int], chunk_ids: list[str], best: float
) -> None:
    """Report evidence that is in no chunk, or in no single chunk."""
    doc_id, start, end = evidence
    if not chunk_ids:
        col.add(
            "evidence_unchunked",
            "error",
            "gold evidence lies in text that no chunk covers (or chunks lack offsets)",
            doc_id=doc_id,
            start=start,
            end=end,
        )
    elif best < 1.0:
        col.add(
            "evidence_split",
            "warning" if best < 0.5 else "info",
            f"gold evidence is split across {len(chunk_ids)} chunks (best single chunk "
            f"holds {best:.0%})",
            doc_id=doc_id,
            start=start,
            end=end,
            suggestion="Larger chunks / semantic chunking keep answers inside one chunk.",
            chunks=chunk_ids,
        )


def _score_evidence(
    col: IssueCollector,
    ctx: ChunkContext,
    evidence: tuple[str, int, int],
    doc_tokens: Sequence[tuple[int, int, str]],
) -> dict[str, float] | None:
    """Token IoU / precision / recall of one gold span; ``None`` when it has no tokens."""
    doc_id, start, end = evidence
    wanted = _tokens_in(doc_tokens, start, end)
    if not wanted:
        return None
    held: list[tuple[str, set[int]]] = []
    for ch in ctx.by_doc.get(doc_id, []):
        span = ctx.span(ch)
        if span is not None and span[1] > start and span[0] < end:
            held.append((ch.chunk_id, _tokens_in(doc_tokens, *span)))
    union: set[int] = set().union(*(toks for _, toks in held))
    shared = len(wanted & union)
    best = max((len(wanted & toks) / len(wanted) for _, toks in held), default=0.0)
    _add_split_evidence(col, evidence, [chunk_id for chunk_id, _ in held], best)
    return {
        "iou": shared / len(wanted | union),
        "precision": shared / len(union) if union else 0.0,
        "recall": shared / len(wanted),
        "single_chunk_recall": best,
    }


def check_evidence_alignment(
    ctx: ChunkContext, gold_spans: Sequence[Any], cfg: EvalConfig
) -> CheckOutcome:
    col = IssueCollector("evidence_alignment", cfg.max_issues_per_code)
    if not gold_spans:
        return skipped("evidence_alignment", "no gold evidence spans")
    if not ctx.docs:
        return skipped("evidence_alignment", "documents are needed to locate evidence")
    doc_tokens: dict[str, list[tuple[int, int, str]]] = {}
    scores: list[dict[str, float]] = []
    for n, item in enumerate(gold_spans):
        evidence = _resolve_span(item, ctx)
        if evidence is None:
            col.add(
                "evidence_not_found",
                "warning",
                f"gold evidence #{n} could not be located in any document: "
                f"{preview(str(item), 50)!r}",
            )
            continue
        doc_id = evidence[0]
        if doc_id not in doc_tokens:
            doc_tokens[doc_id] = token_spans(ctx.docs[doc_id].text)
        score = _score_evidence(col, ctx, evidence, doc_tokens[doc_id])
        if score is not None:
            scores.append(score)
    if not scores:
        return col.finish(None, skipped=True, reason="no gold span could be resolved")
    single = mean([s["single_chunk_recall"] for s in scores])
    return col.finish(
        single,
        threshold=cfg.thresholds.min_evidence_recall,
        iou=mean([s["iou"] for s in scores]),
        precision=mean([s["precision"] for s in scores]),
        recall=mean([s["recall"] for s in scores]),
        single_chunk_recall=single,
    )


# ── chunk language ───────────────────────────────────────────────────────


def check_chunk_language(ctx: ChunkContext, cfg: EvalConfig, *, sample: int = 500) -> CheckOutcome:
    col = IssueCollector("chunk_language", cfg.max_issues_per_code)
    th = cfg.thresholds
    candidates = [c for c in ctx.chunks if len(c.text.strip()) >= max(200, cfg.min_language_chars)]
    if not candidates:
        return skipped("chunk_language", "no chunk long enough for language detection")
    if len(candidates) > sample:
        candidates = random.Random(cfg.seed).sample(candidates, sample)
    doc_lang: dict[str, str | None] = {}
    checked = bad = 0
    for ch in candidates:
        expected = ch.metadata.get("language") or ch.metadata.get("lang")
        if not expected and ch.doc_id in ctx.docs:
            d = ctx.docs[ch.doc_id]
            if ch.doc_id not in doc_lang:
                lang, conf = detect_language(
                    d.text[:5000], cfg.language_backend, fasttext_model=cfg.fasttext_model
                )
                doc_lang[ch.doc_id] = d.language or (
                    lang if conf >= th.min_language_confidence else None
                )
            expected = doc_lang[ch.doc_id]
        if not expected:
            continue
        lang, conf = detect_language(
            ch.text, cfg.language_backend, fasttext_model=cfg.fasttext_model
        )
        if lang is None or conf < th.min_language_confidence:
            continue
        checked += 1
        if not language_matches(str(expected), lang):
            bad += 1
            col.add(
                "chunk_language_mismatch",
                "info",
                f"chunk looks like {lang!r} (confidence {conf:.2f}) but its document / metadata "
                f"says {expected!r}",
                doc_id=ch.doc_id,
                chunk_id=ch.chunk_id,
                suggestion="Mixed-language documents need a multilingual embedder; otherwise "
                "fix the language metadata.",
            )
    if not checked:
        return skipped("chunk_language", "no expected language to compare against")
    return col.finish(1 - bad / checked, checked=checked)
