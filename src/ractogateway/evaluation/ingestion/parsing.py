"""Parsing / extraction checks: extracted documents vs. source text and intrinsic quality."""

from __future__ import annotations

import importlib
import itertools
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any

from ractogateway.evaluation._stats import mean
from ractogateway.evaluation.ingestion._common import (
    CheckOutcome,
    EvalConfig,
    IssueCollector,
    skipped,
)
from ractogateway.evaluation.ingestion._inputs import DocRecord
from ractogateway.evaluation.ingestion._textlib import (
    content_hash,
    control_chars,
    detect_language,
    find_mojibake,
    ftfy_badness,
    is_unsegmented,
    language_matches,
    near_duplicate_pairs,
    normalise_for_hash,
    preview,
    private_use_count,
    tokens,
    word_quality,
    zero_width_count,
)

PageUnit = tuple[str, int | None, str, DocRecord]  # (doc_id, page, text, record)


def page_units(docs: Sequence[DocRecord]) -> list[PageUnit]:
    """Every page of every document (a page-less document is one unit)."""
    units: list[PageUnit] = []
    for d in docs:
        if d.pages:
            units.extend((d.doc_id, num, text, d) for num, text in d.pages)
        else:
            units.append((d.doc_id, d.page, d.text, d))
    return units


def page_groups(docs: Sequence[DocRecord]) -> dict[str, list[PageUnit]]:
    """Pages grouped per logical document (``PageEntry`` pages share ``doc_id``)."""
    groups: dict[str, list[PageUnit]] = defaultdict(list)
    for unit in page_units(docs):
        groups[unit[3].group].append(unit)
    for units in groups.values():
        units.sort(key=lambda u: (u[1] is None, u[1] or 0))
    return dict(groups)


# ── empty / near-empty ───────────────────────────────────────────────────


def check_empty_content(docs: Sequence[DocRecord], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("empty_content", cfg.max_issues_per_code)
    units = page_units(docs)
    if not units:
        return skipped("empty_content", "no documents")
    min_chars = cfg.thresholds.min_nonempty_chars
    bad = 0
    for doc_id, page, text, rec in units:
        n = sum(1 for ch in text if not ch.isspace())
        if n >= min_chars:
            continue
        bad += 1
        hint = (
            "OCR was applied but produced almost no text; check image quality / DPI."
            if rec.ocr_applied
            else "Likely a scanned / image-only page: enable OCR (PageIndexRAG(ocr_backend=...)"
            " or an OCR reader) or check the extractor."
        )
        what = "page" if page is not None else "document"
        col.add(
            "empty_page" if page is not None else "empty_document",
            "error" if n == 0 or page is None else "warning",
            f"{what} has {n} non-whitespace character(s) (< {min_chars}): needs OCR?",
            doc_id=doc_id,
            page=page,
            source=rec.source,
            suggestion=hint,
            non_whitespace_chars=n,
        )
    return col.finish(1 - bad / len(units), threshold=1.0, units=len(units), empty_units=bad)


# ── coverage vs. source ──────────────────────────────────────────────────


def _levenshtein(a: Sequence[Any], b: Sequence[Any], cap: int) -> int | None:
    try:
        lev: Any = importlib.import_module("rapidfuzz.distance.Levenshtein")
        return int(lev.distance(a, b))
    except ImportError:
        pass
    if len(a) > cap or len(b) > cap:
        return None
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def order_similarity(ref_tokens: Sequence[str], ext_tokens: Sequence[str]) -> float:
    """Order-aware token similarity (difflib ratio over token sequences)."""
    if not ref_tokens and not ext_tokens:
        return 1.0
    a, b = list(ref_tokens[:20000]), list(ext_tokens[:20000])
    big = len(a) + len(b) > 4000
    return SequenceMatcher(None, a, b, autojunk=big).ratio()


def coverage_stats(reference: str, extracted: str, *, edit_cap: int = 1500) -> dict[str, Any]:
    """Token recall / precision, order similarity, char ratio, CER and WER."""
    rt, et = tokens(reference), tokens(extracted)
    common = sum((Counter(rt) & Counter(et)).values())
    ref_chars = "".join(reference.split())
    ext_chars = "".join(extracted.split())
    out: dict[str, Any] = {
        "token_recall": common / len(rt) if rt else None,
        "token_precision": common / len(et) if et else None,
        "order_similarity": order_similarity(rt, et),
        "char_ratio": len(ext_chars) / len(ref_chars) if ref_chars else None,
        "reference_tokens": len(rt),
        "extracted_tokens": len(et),
    }
    ref_n, ext_n = " ".join(reference.split()), " ".join(extracted.split())
    cer = _levenshtein(ref_n, ext_n, edit_cap)
    out["cer"] = cer / len(ref_n) if cer is not None and ref_n else None
    wer = _levenshtein(rt, et, edit_cap)
    out["wer"] = wer / len(rt) if wer is not None and rt else None
    return out


def check_text_coverage(
    docs: Sequence[DocRecord], refs: dict[str, str], cfg: EvalConfig
) -> CheckOutcome:
    col = IssueCollector("text_coverage", cfg.max_issues_per_code)
    th = cfg.thresholds
    pairs = [(d, refs[d.doc_id]) for d in docs if d.doc_id in refs]
    if not pairs:
        return skipped("text_coverage", "no source / reference text provided (sources=...)")
    recalls: list[float] = []
    orders: list[float] = []
    per_doc: dict[str, dict[str, Any]] = {}
    all_ok = True
    for d, ref in pairs:
        st = coverage_stats(ref, d.text)
        per_doc[d.doc_id] = st
        rec = st["token_recall"]
        if rec is None:
            col.add(
                "empty_reference",
                "info",
                "reference text has no tokens; coverage undefined",
                doc_id=d.doc_id,
                source=d.source,
            )
            continue
        recalls.append(rec)
        orders.append(st["order_similarity"])
        if rec < th.min_text_coverage:
            all_ok = False
            col.add(
                "low_text_coverage",
                "error" if rec < 0.8 else "warning",
                f"extracted text keeps {rec:.1%} of the source tokens "
                f"(< {th.min_text_coverage:.0%})",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Try another extractor (pypdf vs pdfminer / docx XML) or OCR the "
                "missing pages.",
                token_recall=rec,
            )
        ratio = st["char_ratio"]
        if ratio is not None and not th.min_char_ratio <= ratio <= th.max_char_ratio:
            all_ok = False
            col.add(
                "char_ratio_out_of_range",
                "warning",
                f"extracted/source character ratio is {ratio:.2f} "
                f"(expected {th.min_char_ratio}-{th.max_char_ratio})",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="A ratio > 1 usually means duplicated text, boilerplate or OCR noise;"
                " < 1 means lost text.",
                char_ratio=ratio,
            )
        if st["order_similarity"] < 0.8 and rec >= th.min_text_coverage:
            col.add(
                "reading_order_changed",
                "warning",
                f"tokens are present but their order differs (similarity "
                f"{st['order_similarity']:.2f}): multi-column or table layout read out of order",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Use a layout-aware extractor (column detection) for this file.",
            )
        cer = st["cer"]
        if cer is not None and cer > th.max_cer:
            col.add(
                "high_cer",
                "info",
                f"character error rate vs reference is {cer:.2%} (> {th.max_cer:.0%})",
                doc_id=d.doc_id,
                source=d.source,
                cer=cer,
            )
    return col.finish(
        mean(recalls),
        threshold=th.min_text_coverage,
        passed=all_ok if recalls else None,
        mean_order_similarity=mean(orders),
        per_document=per_doc,
    )


# ── encoding ─────────────────────────────────────────────────────────────


def check_encoding(docs: Sequence[DocRecord], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("encoding", cfg.max_issues_per_code)
    if not docs:
        return skipped("encoding", "no documents")
    th = cfg.thresholds
    clean = 0
    corrupt = 0
    stats: dict[str, dict[str, Any]] = {}
    for d in docs:
        text = d.text
        before = col.counts["warning"] + col.counts["error"]
        n = max(1, len(text))
        fffd = text.count("�")
        moj = find_mojibake(text)
        moj_chars = sum(e - s for s, e, _, _ in moj)
        ctrl = control_chars(text)
        nul = text.count("\x00")
        pua = private_use_count(text)
        zw = zero_width_count(text)
        bad_ratio = (fffd + moj_chars + len(ctrl)) / n
        badness = ftfy_badness(text[:20000]) if moj or fffd else None
        stats[d.doc_id] = {
            "replacement_chars": fffd,
            "mojibake_runs": len(moj),
            "control_chars": len(ctrl),
            "nul_bytes": nul,
            "private_use_chars": pua,
            "zero_width_chars": zw,
            "bad_ratio": bad_ratio,
            "ftfy_badness": badness,
        }
        if nul:
            col.add(
                "nul_bytes",
                "error",
                f"{nul} NUL byte(s) in extracted text (binary data or UTF-16 read as UTF-8)",
                doc_id=d.doc_id,
                source=d.source,
                start=text.index("\x00"),
                suggestion="Decode with the right codec (utf-16?) or strip \\x00 before chunking;"
                " many vector stores reject NUL.",
            )
        if fffd:
            col.add(
                "replacement_char",
                "warning",
                f"{fffd} U+FFFD replacement character(s): bytes were lost during decoding",
                doc_id=d.doc_id,
                source=d.source,
                start=text.index("�"),
                suggestion="Read the file with its real encoding (chardet/charset-normalizer) "
                "instead of errors='replace'.",
            )
        for s, e, bad, fixed in moj:
            col.add(
                "mojibake",
                "warning",
                f"mojibake {bad!r} (UTF-8 decoded as cp1252/latin-1); should read {fixed!r}",
                doc_id=d.doc_id,
                source=d.source,
                start=s,
                end=e,
                suggestion="Repair with text.encode('cp1252').decode('utf-8') or ftfy.fix_text,"
                " and decode the source as UTF-8.",
                repaired=fixed,
            )
        other_ctrl = [i for i in ctrl if text[i] != "\x00"]
        if other_ctrl:
            col.add(
                "control_chars",
                "warning",
                f"{len(other_ctrl)} control character(s) (C0/C1, not tab/newline)",
                doc_id=d.doc_id,
                source=d.source,
                start=other_ctrl[0],
                suggestion="Strip them (TextCleaner(strip_control_chars=True)).",
            )
        if pua:
            col.add(
                "private_use_glyphs",
                "warning",
                f"{pua} private-use character(s): a PDF font without a ToUnicode map",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="OCR the affected pages or use another PDF extractor.",
            )
        if zw:
            col.add(
                "zero_width_chars",
                "info",
                f"{zw} zero-width / soft-hyphen / BOM character(s) inside the text",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Remove U+200B/U+00AD/U+FEFF so tokens match queries.",
            )
        if bad_ratio > th.max_mojibake_ratio and (fffd or moj or other_ctrl):
            corrupt += 1
            col.add(
                "encoding_corruption",
                "error",
                f"{bad_ratio:.2%} of characters are corrupted (> {th.max_mojibake_ratio:.1%})",
                doc_id=d.doc_id,
                source=d.source,
                bad_ratio=bad_ratio,
            )
        if col.counts["warning"] + col.counts["error"] == before:
            clean += 1
    return col.finish(
        clean / len(docs),
        threshold=1.0,
        passed=corrupt == 0 and not col.counts["error"],
        per_document=stats,
    )


# ── layout artefacts ─────────────────────────────────────────────────────

_HYPHEN_BREAK_RE = re.compile(r"([^\W\d_])-[ \t]*\r?\n[ \t]*([^\W\d_])")
_PARA_RE = re.compile(r"\n[ \t]*\n")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+|\S*[/\\]\S*")


def _layout_line_endings(col: IssueCollector, d: DocRecord, text: str) -> None:
    crlf = text.count("\r\n")
    if crlf:
        col.add(
            "crlf_line_endings",
            "info",
            f"{crlf} CRLF line ending(s); character offsets shift by 1 per line if the "
            "text is normalised later",
            doc_id=d.doc_id,
            source=d.source,
            suggestion="Normalise to '\\n' before chunking so offsets stay valid.",
        )
    bare_cr = text.count("\r") - crlf
    if bare_cr:
        col.add(
            "bare_carriage_return",
            "warning",
            f"{bare_cr} bare '\\r' line break(s) (old Mac line endings / overprint)",
            doc_id=d.doc_id,
            source=d.source,
        )


def _layout_hyphenation(col: IssueCollector, d: DocRecord, norm: str) -> None:
    hyph = [m for m in _HYPHEN_BREAK_RE.finditer(norm) if m.group(2).islower()]
    if hyph:
        col.add(
            "broken_hyphenation",
            "warning",
            f"{len(hyph)} word(s) hyphenated across line breaks, e.g. "
            f"{preview(hyph[0].group(), 30)!r}",
            doc_id=d.doc_id,
            source=d.source,
            start=hyph[0].start(),
            suggestion="De-hyphenate: re.sub(r'(\\w)-\\n(\\w)', r'\\1\\2', text).",
            count=len(hyph),
        )


def _layout_line_structure(col: IssueCollector, d: DocRecord, norm: str) -> bool:
    """Vertical text, excessive breaks, hard wraps. Returns whether *norm* is segmented."""
    lines = [ln.strip() for ln in norm.split("\n")]
    non_empty = [ln for ln in lines if ln]
    words = tokens(norm)
    single = sum(1 for ln in non_empty if len(ln) == 1 and ln.isalpha())
    if single >= 5 and single > 0.1 * len(non_empty):
        col.add(
            "vertical_text_lines",
            "warning",
            f"{single} lines hold a single letter: text was extracted one glyph per line",
            doc_id=d.doc_id,
            source=d.source,
            suggestion="Use a layout-aware extractor or OCR for this file.",
        )
    segmented = not is_unsegmented(norm)
    if segmented and len(words) >= 50 and norm.count("\n") > 0.5 * len(words):
        col.add(
            "excessive_line_breaks",
            "warning",
            f"{norm.count(chr(10))} line breaks for {len(words)} words",
            doc_id=d.doc_id,
            source=d.source,
            suggestion="Reflow lines into paragraphs before chunking.",
        )
    if segmented and len(non_empty) >= 10:
        wrapped = sum(
            1
            for a, b in itertools.pairwise(lines)
            if a and b and a[-1].isalpha() and b[0].islower()
        )
        if wrapped > 0.5 * len(non_empty):
            col.add(
                "hard_wrapped_lines",
                "info",
                f"{wrapped} lines break mid-sentence (hard-wrapped PDF text)",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Join wrapped lines so sentence-aware chunkers see whole sentences.",
            )
    return segmented


def _layout_glued_words(col: IssueCollector, d: DocRecord, norm: str, max_ratio: float) -> None:
    alpha = re.findall(r"[^\W\d_]+", _URL_RE.sub(" ", norm))
    long_words = [w for w in alpha if len(w) > 30]
    if alpha and len(long_words) / len(alpha) > max_ratio:
        col.add(
            "missing_spaces",
            "warning",
            f"{len(long_words)} implausibly long word(s), e.g. "
            f"{preview(long_words[0], 40)!r}: spaces between words were lost",
            doc_id=d.doc_id,
            source=d.source,
            suggestion="Enable the extractor's space inference (pdfminer laparams) or use OCR.",
            ratio=len(long_words) / len(alpha),
        )


def _layout_vs_reference(col: IssueCollector, d: DocRecord, norm: str, ref: str) -> None:
    ref_n = ref.replace("\r\n", "\n")
    ref_paras = len(_PARA_RE.findall(ref_n))
    ext_paras = len(_PARA_RE.findall(norm))
    if ref_paras >= 3 and ext_paras < 0.1 * ref_paras:
        col.add(
            "paragraph_structure_lost",
            "warning",
            f"source has {ref_paras} paragraph breaks, extracted text {ext_paras}",
            doc_id=d.doc_id,
            source=d.source,
            suggestion="Keep blank lines: paragraph-aware chunkers depend on them.",
        )
    if ref_n.count("\n") >= 5 and "\n" not in norm:
        col.add(
            "line_breaks_collapsed",
            "warning",
            "every line break of the source was collapsed into spaces",
            doc_id=d.doc_id,
            source=d.source,
        )
    rt, et = tokens(ref_n), tokens(norm)
    if rt and et and not is_unsegmented(ref_n):
        ratio = (sum(map(len, et)) / len(et)) / (sum(map(len, rt)) / len(rt))
        if ratio > 1.3:
            col.add(
                "words_glued_vs_source",
                "warning",
                f"average word length is {ratio:.2f}x the source's: words were glued",
                doc_id=d.doc_id,
                source=d.source,
            )


def check_layout(docs: Sequence[DocRecord], refs: dict[str, str], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("layout_artifacts", cfg.max_issues_per_code)
    if not docs:
        return skipped("layout_artifacts", "no documents")
    clean = 0
    for d in docs:
        before = col.counts["warning"] + col.counts["error"]
        _layout_line_endings(col, d, d.text)
        norm = d.text.replace("\r\n", "\n").replace("\r", "\n")
        _layout_hyphenation(col, d, norm)
        if _layout_line_structure(col, d, norm):
            _layout_glued_words(col, d, norm, cfg.thresholds.max_glued_word_ratio)
        ref = refs.get(d.doc_id)
        if ref is not None:
            _layout_vs_reference(col, d, norm, ref)
        if col.counts["warning"] + col.counts["error"] == before:
            clean += 1
    return col.finish(clean / len(docs))


# ── repeated headers / footers / page numbers ────────────────────────────

_PAGE_NUM_RE = re.compile(
    r"^(?:-\s*)?(?:page|pg\.?|p\.|seite|página|pagina|страница)?\s*#+"
    r"(?:\s*(?:of|/|von|de|из)\s*#+)?(?:\s*-)?$",
    re.IGNORECASE,
)


def normalise_line(line: str) -> str:
    return re.sub(r"\d+", "#", normalise_for_hash(line)).strip()


def _repeated_page_lines(gid: str, paged: Sequence[Any], col: IssueCollector, th: Any) -> set[str]:
    """Header / footer lines and page numbers that repeat across the pages of a document."""
    counts: Counter[str] = Counter()
    for _, _, text, _ in paged:
        lines = [ln for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
        cands = {normalise_line(ln) for ln in lines[:3] + lines[-3:]}
        counts.update(c for c in cands if c)
    repeated: set[str] = set()
    for line, n in counts.items():
        if n < 2 or n / len(paged) <= th.boilerplate_page_fraction:
            continue
        repeated.add(line)
        is_num = bool(_PAGE_NUM_RE.match(line))
        col.add(
            "page_number_line" if is_num else "repeated_header_footer",
            "info" if is_num else "warning",
            f"line {line!r} repeats on {n}/{len(paged)} pages "
            f"({'page number' if is_num else 'header/footer'})",
            doc_id=gid,
            source=paged[0][3].source,
            suggestion="Strip lines repeated on >50% of pages before chunking; they "
            "pollute every chunk and its embedding.",
            pages=n,
        )
    return repeated


def _repeated_lines(text: str, rec: DocRecord, col: IssueCollector) -> Counter[str]:
    """Page markers that repeat inside one unpaginated text, with their counts."""
    counts = Counter(normalise_line(ln) for ln in text.split("\n") if len(ln.strip()) >= 8)
    markers: Counter[str] = Counter()
    for line, n in counts.items():
        if n < 3:
            continue
        if _PAGE_NUM_RE.match(line) or re.search(r"\bpage #", line):
            markers[line] = n
            col.add(
                "repeated_page_marker",
                "warning",
                f"page marker {line!r} repeats {n} times inside one document",
                doc_id=rec.doc_id,
                source=rec.source,
                suggestion="Remove page headers/footers before chunking.",
            )
        elif len(line) >= 15:
            col.add(
                "repeated_line",
                "info",
                f"line {line!r} repeats {n} times (header/footer without page breaks?)",
                doc_id=rec.doc_id,
                source=rec.source,
            )
    return markers


def check_boilerplate(docs: Sequence[DocRecord], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("boilerplate", cfg.max_issues_per_code)
    boiler: set[str] = set()
    total_chars = boiler_chars = 0
    pages_seen = 0
    for gid, units in page_groups(docs).items():
        total_chars += sum(len(text) for _, _, text, _ in units)
        paged = [u for u in units if u[1] is not None or len(units) > 1]
        if len(paged) >= 3:
            pages_seen += len(paged)
            boiler |= _repeated_page_lines(gid, paged, col, cfg.thresholds)
            boiler_chars += sum(
                len(ln)
                for _, _, text, _ in paged
                for ln in text.split("\n")
                if normalise_line(ln) in boiler
            )
        else:
            for _, _, text, rec in units:
                markers = _repeated_lines(text, rec, col)
                boiler |= set(markers)
                boiler_chars += sum(n * len(line) for line, n in markers.items())
    score = 1 - boiler_chars / total_chars if total_chars else None
    reason = None if pages_seen else "no paginated documents; only in-document repeats checked"
    return col.finish(score, reason=reason, boilerplate_lines=sorted(boiler), pages=pages_seen)


# ── tables ───────────────────────────────────────────────────────────────

_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,.]*%?(?![\w])")
_ALIGNED_RE = re.compile(r"\S+(?: {2,}|\t)\S+")


def table_lines(text: str) -> dict[str, int]:
    pipe = tab = aligned = 0
    for ln in text.replace("\r\n", "\n").split("\n"):
        if ln.count("|") >= 2:
            pipe += 1
        elif ln.count("\t") >= 2:
            tab += 1
        elif len(_NUM_RE.findall(ln)) >= 3 and len(re.findall(r" {2,}|\t", ln.strip())) >= 2:
            aligned += 1
    html = len(re.findall(r"<tr\b", text, re.IGNORECASE))
    return {"pipe": pipe, "tab": tab, "aligned": aligned, "html": html}


def _table_numbers(text: str) -> Counter[str]:
    nums: Counter[str] = Counter()
    for ln in text.replace("\r\n", "\n").split("\n"):
        if ln.count("|") >= 2 or ln.count("\t") >= 2 or len(_NUM_RE.findall(ln)) >= 3:
            nums.update(n.strip(",.") for n in _NUM_RE.findall(ln))
    for row in re.findall(r"<tr\b.*?</tr>", text, re.IGNORECASE | re.DOTALL):
        nums.update(n.strip(",.") for n in _NUM_RE.findall(re.sub(r"<[^>]+>", " ", row)))
    return nums


def check_tables(docs: Sequence[DocRecord], refs: dict[str, str], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("table_structure", cfg.max_issues_per_code)
    th = cfg.thresholds
    scores: list[float] = []
    for d in docs:
        ref = refs.get(d.doc_id)
        ext_lines = table_lines(d.text)
        if ref is None:
            if ext_lines["aligned"] >= 2 and not (ext_lines["pipe"] or ext_lines["tab"]):
                col.add(
                    "possible_flattened_table",
                    "info",
                    f"{ext_lines['aligned']} space-aligned numeric rows: a table may have "
                    "been flattened to text",
                    doc_id=d.doc_id,
                    source=d.source,
                    suggestion="Extract tables to Markdown (pdfplumber find_tables) so cells "
                    "stay associated with headers.",
                )
            continue
        src_lines = table_lines(ref)
        src_rows = sum(src_lines.values())
        if src_rows == 0:
            continue
        ext_rows = sum(ext_lines.values())
        structure = min(1.0, ext_rows / src_rows)
        src_nums = _table_numbers(ref)
        ext_nums = Counter(n.strip(",.") for n in _NUM_RE.findall(d.text))
        num_recall = (
            sum((src_nums & ext_nums).values()) / sum(src_nums.values()) if src_nums else 1.0
        )
        scores.append(0.5 * structure + 0.5 * num_recall)
        if num_recall < th.min_table_recall:
            col.add(
                "table_cells_lost",
                "error",
                f"only {num_recall:.0%} of the source table's numeric cells survived extraction",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Use a table-aware extractor; numbers lost here can never be "
                "retrieved.",
                numeric_recall=num_recall,
            )
        if structure < th.min_table_recall:
            col.add(
                "table_structure_flattened",
                "warning",
                f"source has {src_rows} table rows, extracted text keeps {ext_rows} "
                "row-structured lines",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Serialise tables as Markdown / HTML rows instead of running text.",
                structure_recall=structure,
            )
    if not scores:
        return col.finish(None, skipped=True, reason="no tables found in the provided source text")
    return col.finish(mean(scores), threshold=th.min_table_recall)


# ── headings ─────────────────────────────────────────────────────────────

_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_HTML_HEADING_RE = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.IGNORECASE | re.DOTALL)
_SETEXT_RE = re.compile(r"^([^\n]{2,80})\n[=-]{3,}\s*$", re.MULTILINE)


def extract_headings(text: str) -> list[str]:
    """Markdown ATX / setext, HTML h1-h6 and short ALL-CAPS lines, in order."""
    found: list[tuple[int, str]] = []
    for rx in (_MD_HEADING_RE, _SETEXT_RE):
        found += [(m.start(), m.group(1)) for m in rx.finditer(text)]
    found += [
        (m.start(), re.sub(r"<[^>]+>", "", m.group(1))) for m in _HTML_HEADING_RE.finditer(text)
    ]
    pos = 0
    for ln in text.split("\n"):
        s = ln.strip()
        letters = [c for c in s if c.isalpha()]
        if (
            2 <= len(s.split()) <= 10
            and len(letters) >= 4
            and all(c.isupper() for c in letters)
            and not s.endswith((".", ","))
        ):
            found.append((pos, s))
        pos += len(ln) + 1
    seen: set[str] = set()
    out: list[str] = []
    for _, h in sorted(found):
        key = _heading_key(h)
        if key and key not in seen:
            seen.add(key)
            out.append(h.strip())
    return out


def _heading_key(h: str) -> str:
    return " ".join(tokens(h))


def _kendall_tau(order: Sequence[int]) -> float | None:
    n = len(order)
    if n < 3:
        return None
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if order[i] < order[j]:
                conc += 1
            elif order[i] > order[j]:
                disc += 1
    return (conc - disc) / (conc + disc) if conc + disc else None


def check_headings(
    docs: Sequence[DocRecord], refs: dict[str, str], cfg: EvalConfig
) -> CheckOutcome:
    col = IssueCollector("heading_structure", cfg.max_issues_per_code)
    th = cfg.thresholds
    recalls: list[float] = []
    for d in docs:
        ref = refs.get(d.doc_id)
        headings = extract_headings(ref) if ref is not None else []
        declared = d.metadata.get("headings")
        if isinstance(declared, list) and declared:
            headings = [str(h) for h in declared]
        if not headings:
            continue
        ext_key = " " + " ".join(tokens(d.text)) + " "
        positions: list[int] = []
        found = 0
        for h in headings:
            key = _heading_key(h)
            idx = ext_key.find(" " + key + " ")
            if idx >= 0:
                found += 1
                positions.append(idx)
            else:
                col.add(
                    "heading_lost",
                    "warning",
                    f"heading {preview(h, 50)!r} is missing from the extracted text",
                    doc_id=d.doc_id,
                    source=d.source,
                    suggestion="Keep headings (and put them into chunk metadata['section']) — "
                    "they anchor retrieval.",
                )
        recalls.append(found / len(headings))
        tau = _kendall_tau(positions)
        if tau is not None and tau < 0.8:
            col.add(
                "heading_order_changed",
                "warning",
                f"headings appear out of source order (Kendall tau {tau:.2f})",
                doc_id=d.doc_id,
                source=d.source,
            )
    if not recalls:
        return col.finish(None, skipped=True, reason="no headings in source text / metadata")
    return col.finish(mean(recalls), threshold=th.min_heading_recall)


# ── OCR / gibberish ──────────────────────────────────────────────────────


def _page_confidence(page: int | None, rec: DocRecord) -> float | None:
    """OCR confidence of one page (0-1), or of the whole document."""
    by_page = rec.metadata.get("page_ocr_confidence")
    if rec.pages and page is not None and isinstance(by_page, dict) and page in by_page:
        value = float(by_page[page])
        return value / 100 if value > 1 else value
    return rec.ocr_confidence


def _add_text_noise(
    col: IssueCollector, text: str, where: dict[str, Any], cfg: EvalConfig
) -> None:
    """Gibberish, unknown words, stray symbols and orphan combining marks on one page."""
    th = cfg.thresholds
    q = word_quality(text, cfg.vocabulary)
    pr = q["plausible_ratio"]
    if pr is not None and q["alpha_words"] >= 20 and pr < th.min_plausible_word_ratio:
        col.add(
            "gibberish_text",
            "error" if pr < 0.4 else "warning",
            f"only {pr:.0%} of words look like real words (OCR noise or broken font encoding)",
            **where,
            suggestion="OCR this page or fix the PDF font mapping; gibberish embeds as noise.",
            plausible_ratio=pr,
        )
    vr = q["vocabulary_ratio"]
    if vr is not None and q["alpha_words"] >= 20 and vr < th.min_plausible_word_ratio:
        col.add(
            "low_dictionary_ratio",
            "warning",
            f"only {vr:.0%} of words are in the supplied vocabulary",
            **where,
        )
    if q["junk_ratio"] > 0.05 and len(text.strip()) >= 50:
        col.add(
            "ocr_noise_symbols",
            "warning",
            f"{q['junk_ratio']:.1%} of characters are stray symbols (~ ^ | ¦ ■ ...)",
            **where,
        )
    if q["orphan_marks"]:
        col.add(
            "orphan_combining_marks",
            "warning",
            f"{q['orphan_marks']} combining mark(s) without a base letter (broken "
            "Indic / Arabic shaping or a split grapheme)",
            **where,
            suggestion="Extract with a shaping-aware tool or OCR; normalise to NFC.",
        )


def check_text_quality(docs: Sequence[DocRecord], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("text_quality", cfg.max_issues_per_code)
    lowest = cfg.thresholds.min_ocr_confidence
    units = page_units(docs)
    if not units:
        return skipped("text_quality", "no documents")
    clean = 0
    confidences: list[float] = []
    for doc_id, page, text, rec in units:
        before = col.counts["warning"] + col.counts["error"]
        where: dict[str, Any] = {"doc_id": doc_id, "page": page, "source": rec.source}
        conf = _page_confidence(page, rec)
        if conf is not None:
            confidences.append(conf)
            if conf < lowest:
                col.add(
                    "low_ocr_confidence",
                    "warning",
                    f"OCR confidence {conf:.2f} < {lowest:.2f}",
                    **where,
                    suggestion="Re-scan at >= 300 DPI, deskew, or use a stronger OCR backend.",
                    ocr_confidence=conf,
                )
        _add_text_noise(col, text, where, cfg)
        clean += col.counts["warning"] + col.counts["error"] == before
    return col.finish(
        clean / len(units),
        mean_ocr_confidence=mean(confidences),
        min_ocr_confidence=min(confidences, default=None),
    )


# ── language ─────────────────────────────────────────────────────────────


def check_language(docs: Sequence[DocRecord], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("language_consistency", cfg.max_issues_per_code)
    th = cfg.thresholds
    if not docs:
        return skipped("language_consistency", "no documents")
    detected: dict[str, tuple[str | None, float]] = {}
    checked = mismatched = 0
    for d in docs:
        sample = d.text[:5000]
        if len(sample.strip()) < cfg.min_language_chars:
            continue
        lang, conf = detect_language(
            sample, cfg.language_backend, fasttext_model=cfg.fasttext_model
        )
        detected[d.doc_id] = (lang, conf)
        if d.language and lang and conf >= th.min_language_confidence:
            checked += 1
            if not language_matches(d.language, lang):
                mismatched += 1
                col.add(
                    "language_mismatch",
                    "warning",
                    f"declared language {d.language!r} but text looks like {lang!r} "
                    f"(confidence {conf:.2f})",
                    doc_id=d.doc_id,
                    source=d.source,
                    suggestion="Fix metadata['language'] or the extractor (wrong file / OCR "
                    "language pack); language-specific embedders and filters depend on it.",
                    detected=lang,
                    confidence=conf,
                )
        elif d.language and lang is None and conf == 0.0:
            col.add(
                "language_undetected",
                "info",
                "language could not be detected",
                doc_id=d.doc_id,
                source=d.source,
            )
    dist = Counter(lang for lang, conf in detected.values() if lang)
    score = 1 - mismatched / checked if checked else None
    reason = None if checked else "no declared document language to compare against"
    return col.finish(
        score,
        threshold=1.0 if checked else None,
        reason=reason,
        languages=dict(dist),
        detected={k: v[0] for k, v in detected.items()},
    )


# ── duplicate documents ──────────────────────────────────────────────────


def check_document_duplicates(docs: Sequence[DocRecord], cfg: EvalConfig) -> CheckOutcome:
    col = IssueCollector("document_duplicates", cfg.max_issues_per_code)
    th = cfg.thresholds
    live = [d for d in docs if d.text.strip()]
    if len(live) < 2:
        return col.finish(1.0 if live else None, threshold=1 - th.max_duplicate_rate)
    dup_ids: set[str] = set()
    first: dict[str, DocRecord] = {}
    for d in live:
        h = content_hash(d.text)
        if h in first:
            dup_ids.add(d.doc_id)
            col.add(
                "duplicate_document",
                "warning",
                f"identical to document {first[h].doc_id!r}",
                doc_id=d.doc_id,
                source=d.source,
                suggestion="Deduplicate by content hash before ingesting (PageIndexRAG does "
                "this by file hash).",
                duplicate_of=first[h].doc_id,
            )
        else:
            first[h] = d
    for i, j, sim in near_duplicate_pairs(
        [d.text for d in live],
        threshold=th.document_near_duplicate_threshold,
        method=cfg.near_duplicate_method,
    ):
        a, b = live[i], live[j]
        if (
            b.doc_id in dup_ids
            or a.doc_id in dup_ids
            or content_hash(a.text) == content_hash(b.text)
        ):
            continue
        dup_ids.add(b.doc_id)
        col.add(
            "near_duplicate_document",
            "warning",
            f"{sim:.0%} similar to document {a.doc_id!r} (versions / copies?)",
            doc_id=b.doc_id,
            source=b.source,
            similarity=sim,
            duplicate_of=a.doc_id,
        )
    rate = len(dup_ids) / len(live)
    return col.finish(1 - rate, threshold=1 - th.max_duplicate_rate, duplicate_rate=rate)
