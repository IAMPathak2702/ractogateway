"""Tests for ractogateway.evaluation.ingestion — offline, no network, no model downloads."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ractogateway.evaluation import EvaluationReport, GoldenDataset
from ractogateway.evaluation.ingestion import (
    ALL_CHECKS,
    IngestionEvaluator,
    IngestionReport,
    IngestionThresholds,
    SyntheticTestsetGenerator,
    approx_tokens,
    detect_language,
    dominant_script,
    evaluate_rag_ingestion,
    extract_headings,
    find_mojibake,
    mask,
    near_duplicate_pairs,
    scan_pii,
    simhash,
    word_quality,
)
from ractogateway.evaluation.ingestion import embeddings as em_mod
from ractogateway.evaluation.ingestion._pii import iban_valid, luhn_valid, verhoeff_valid
from ractogateway.rag._models.document import Chunk, ChunkMetadata, Document
from ractogateway.rag.chunkers import FixedChunker, SentenceChunker
from ractogateway.rag.page_index._models import PageEntry

# ── fixtures / helpers ───────────────────────────────────────────────────

TOPICS = [
    "Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen.",
    "The French Revolution began in 1789 and abolished the feudal system in France.",
    "Rust guarantees memory safety through ownership, borrowing and lifetimes.",
    "Mount Kilimanjaro is the highest mountain in Africa at 5895 metres.",
    "Insulin is a hormone produced by the pancreas that regulates blood glucose.",
    "The Treaty of Westphalia ended the Thirty Years War in 1648.",
    "Quantum entanglement links particles so that measuring one affects the other.",
    "Coral reefs are built by colonies of tiny animals called polyps.",
]


def _evaluator(**kw: Any) -> IngestionEvaluator:
    kw.setdefault("tokenizer", "approx")
    kw.setdefault("language_detector", "builtin")
    return IngestionEvaluator(**kw)


def _doc(text: str, doc_id: str = "d1", **meta: Any) -> Document:
    return Document(content=text, source=f"{doc_id}.txt", doc_id=doc_id, metadata=meta)


def _chunk(
    doc: Document, start: int, end: int, idx: int, total: int, cid: str | None = None
) -> Chunk:
    return Chunk(
        chunk_id=cid or f"{doc.doc_id}-c{idx}",
        doc_id=doc.doc_id,
        content=doc.content[start:end],
        metadata=ChunkMetadata(
            source=doc.source,
            chunk_index=idx,
            total_chunks=total,
            start_char=start,
            end_char=end,
            doc_id=doc.doc_id,
        ),
    )


def _sentence_chunks(doc: Document) -> list[Chunk]:
    """One chunk per sentence, exact offsets."""
    spans: list[tuple[int, int]] = []
    pos = 0
    text = doc.content
    while pos < len(text):
        end = text.find(". ", pos)
        end = len(text) if end < 0 else end + 1
        spans.append((pos, end))
        pos = end
        while pos < len(text) and text[pos] == " ":
            pos += 1
    return [_chunk(doc, s, e, i, len(spans)) for i, (s, e) in enumerate(spans)]


def _clean_doc() -> Document:
    return _doc(" ".join(TOPICS))


def _issue_codes(report: IngestionReport) -> set[str]:
    return {i.code for i in report.issues}


# ── empty inputs ─────────────────────────────────────────────────────────


def test_empty_inputs_everywhere() -> None:
    ev = _evaluator()
    rep = ev.run()
    assert rep.checks == {}
    assert rep.health_score is None
    assert rep.passed
    assert ev.run(documents=[], chunks=[], embeddings=[]).issues == []
    chunks_rep = ev.evaluate_chunks([])
    assert all(c.skipped for c in chunks_rep.checks.values())
    assert ev.evaluate_embeddings([]).checks["embedding_validity"].skipped
    assert ev.evaluate_retrievability([]).checks["self_retrieval"].skipped
    assert ev.evaluate_documents([]).checks["empty_content"].skipped
    assert "ingestion" in rep.to_markdown()


def test_clean_corpus_passes() -> None:
    doc = _clean_doc()
    chunks = _sentence_chunks(doc)
    rep = _evaluator(thresholds=IngestionThresholds(min_chunk_tokens=5)).run(
        documents=[doc], chunks=chunks
    )
    assert rep.passed, rep.to_markdown()
    assert rep.checks["chunk_coverage"].score == pytest.approx(1.0)
    assert rep.checks["chunk_offsets"].score == 1.0
    assert rep.checks["self_retrieval"].details["hit_rate"] == 1.0
    assert not rep.errors


# ── chunk sizes / duplicates / offsets ───────────────────────────────────


def test_single_huge_chunk_exceeds_embedding_limit() -> None:
    text = "word " * 40000
    doc = _doc(text)
    chunk = _chunk(doc, 0, len(text), 0, 1)
    rep = _evaluator().evaluate_chunks([chunk], documents=[doc])
    size = rep.checks["chunk_size"]
    assert size.passed is False
    assert size.details["over_embedding_limit"] == 1
    assert "exceeds_embedding_limit" in _issue_codes(rep)
    assert rep.checks["chunk_coverage"].score == pytest.approx(1.0)


def test_all_duplicate_chunks() -> None:
    chunks = [f"Identical boilerplate disclaimer text number {''} goes here." for _ in range(10)]
    rep = _evaluator().evaluate_chunks(chunks)
    dup = rep.checks["chunk_duplicates"]
    assert dup.details["duplicate_rate"] == pytest.approx(0.9)
    assert dup.passed is False
    assert len(dup.details["duplicate_groups"]) == 1
    assert len(dup.details["duplicate_groups"][0]) == 10


def test_near_duplicates_minhash_and_simhash() -> None:
    base = " ".join(f"token{i}" for i in range(60))
    near = base.replace("token30", "changed")
    other = " ".join(f"other{i}" for i in range(60))
    pairs = near_duplicate_pairs([base, near, other], threshold=0.8)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)]
    sim_pairs = near_duplicate_pairs([base, base, other], method="simhash")
    assert (0, 1) in [(a, b) for a, b, _ in sim_pairs]
    assert simhash(base) == simhash(base)
    rep = _evaluator(near_duplicate_method="simhash").evaluate_chunks([base, base, other])
    assert rep.checks["chunk_duplicates"].details["duplicate_rate"] == pytest.approx(1 / 3)


def test_offsets_missing_are_recovered() -> None:
    doc = _clean_doc()
    chunks = [{"text": c.content, "doc_id": doc.doc_id} for c in _sentence_chunks(doc)]
    rep = _evaluator().evaluate_chunks(chunks, documents=[doc])
    off = rep.checks["chunk_offsets"]
    assert off.skipped and off.details["recovered"] == len(chunks)
    assert "offsets_recovered" in _issue_codes(rep)
    assert rep.checks["chunk_coverage"].score == pytest.approx(1.0)


def test_offsets_wrong() -> None:
    doc = _clean_doc()
    chunks = _sentence_chunks(doc)
    bad = chunks[2].model_copy(deep=True)
    bad.metadata.start_char += 7
    bad.metadata.end_char += 7
    over = chunks[3].model_copy(deep=True)
    over.metadata.end_char = len(doc.content) + 50
    rep = _evaluator().evaluate_chunks([chunks[0], chunks[1], bad, over], documents=[doc])
    off = rep.checks["chunk_offsets"]
    assert off.score == pytest.approx(0.5)
    assert off.passed is False
    msgs = [i.message for i in rep.filter_issues(code="offset_mismatch")]
    assert any("actually at" in m for m in msgs)
    assert any("exceeds document length" in m for m in msgs)


def test_gap_and_uncovered_text_detected() -> None:
    doc = _clean_doc()
    chunks = _sentence_chunks(doc)
    del chunks[3]
    rep = _evaluator().evaluate_chunks(chunks, documents=[doc])
    assert "gap_lost_text" in _issue_codes(rep)
    assert "uncovered_text" in _issue_codes(rep)
    assert rep.checks["chunk_coverage"].score < 0.99
    assert rep.checks["chunk_coverage"].passed is False
    # index gap too
    assert "chunk_index_gap" in _issue_codes(rep)
    assert "total_chunks_mismatch" in _issue_codes(rep)


def test_fixed_chunker_mid_word_and_overlap() -> None:
    doc = _clean_doc()
    chunks = FixedChunker(chunk_size=120, overlap=20).chunk(doc)
    rep = _evaluator(expected_overlap=20).evaluate_chunks(chunks, documents=[doc])
    b = rep.checks["chunk_boundaries"]
    assert b.details["mid_word_splits"] > 0
    assert b.passed is False
    ov = rep.checks["chunk_overlap"]
    assert ov.details["mean_overlap_chars"] == pytest.approx(20, abs=1)
    assert "overlap_mismatch" not in _issue_codes(rep)
    rep2 = _evaluator(expected_overlap=80).evaluate_chunks(chunks, documents=[doc])
    assert "overlap_mismatch" in _issue_codes(rep2)


def test_sentence_chunker_is_clean() -> None:
    pytest.importorskip("nltk")  # SentenceChunker needs the rag-nlp extra
    doc = _clean_doc()
    rep = _evaluator(thresholds=IngestionThresholds(min_chunk_tokens=5)).run(
        documents=[doc], chunks=SentenceChunker().chunk(doc)
    )
    assert rep.passed, rep.to_markdown()


def test_metadata_completeness_and_orphans() -> None:
    doc = _clean_doc()
    chunks: list[Any] = ["plain string chunk without metadata at all here."]
    chunks.append({"text": "orphan text", "doc_id": "ghost", "metadata": {"page": 0}})
    rep = _evaluator().evaluate_chunks(chunks, documents=[doc])
    assert rep.checks["chunk_metadata"].score == 0.0
    assert "invalid_page" in _issue_codes(rep)
    assert "orphan_chunk" in _issue_codes(rep)
    assert "missing_doc_id" in _issue_codes(rep)
    assert rep.checks["chunk_orphans"].score == 0.0
    assert "document_not_chunked" in _issue_codes(rep)


def test_tiny_and_empty_chunks() -> None:
    rep = _evaluator().evaluate_chunks(
        [
            {"text": "   ", "doc_id": "a", "chunk_id": "e"},
            {"text": "tiny", "doc_id": "a", "chunk_id": "t"},
            {"text": "x " * 200, "doc_id": "a", "chunk_id": "big"},
        ]
    )
    codes = _issue_codes(rep)
    assert {"empty_chunk", "tiny_chunk"} <= codes
    assert rep.checks["chunk_size"].passed is False
    stats = rep.checks["chunk_size"].details["tokens"]
    assert stats["p95"] is not None and stats["cv"] is not None


# ── multilingual edge cases ──────────────────────────────────────────────


HINDI = (
    "भारत एक विशाल देश है। यहाँ अनेक भाषाएँ बोली जाती हैं। हिंदी भारत की राजभाषा है और "
    "करोड़ों लोग इसे बोलते हैं। गंगा नदी हिमालय से निकलती है और बंगाल की खाड़ी में मिलती है। "
    "दिल्ली भारत की राजधानी है।"
)
ARABIC = (
    "اللغة العربية هي إحدى أكثر اللغات انتشارا في العالم. يتحدث بها أكثر من أربعمائة مليون "
    "شخص. تكتب العربية من اليمين إلى اليسار وتتكون أبجديتها من ثمانية وعشرين حرفا."
)
CHINESE = (
    "长城是中国古代的军事防御工程。它的历史可以追溯到两千多年前。"
    "故宫位于北京市中心\N{FULLWIDTH COMMA}是明清两代的皇家宫殿。黄河是中国第二长的河流。"
)


@pytest.mark.parametrize("text", [HINDI, ARABIC, CHINESE])
def test_non_latin_scripts_not_flagged_as_gibberish(text: str) -> None:
    q = word_quality(text)
    assert q["orphan_marks"] == 0
    rep = _evaluator().evaluate_documents([_doc(text)])
    assert rep.checks["text_quality"].score == 1.0, rep.to_markdown()
    assert rep.checks["encoding"].score == 1.0
    assert rep.checks["layout_artifacts"].score == 1.0


def test_script_and_language_detection() -> None:
    assert dominant_script(HINDI) == "Devanagari"
    assert dominant_script(ARABIC) == "Arabic"
    assert dominant_script(CHINESE) == "Han"
    assert dominant_script("東京タワーはとても高いです") == "Japanese"
    assert detect_language(HINDI, "builtin")[0] == "hi"
    assert detect_language(ARABIC, "builtin")[0] == "ar"
    assert detect_language(" ".join(TOPICS), "builtin")[0] == "en"
    fr = "Le chat est sur la table et il ne veut pas descendre pour le dîner avec nous."
    assert detect_language(fr, "builtin")[0] == "fr"
    assert detect_language("x", lambda t: ("de", 0.9)) == ("de", 0.9)


def test_language_mismatch_flagged() -> None:
    doc = _doc(" ".join(TOPICS), language="fr")
    rep = _evaluator().evaluate_documents([doc])
    lang = rep.checks["language_consistency"]
    assert lang.score == 0.0
    assert "language_mismatch" in _issue_codes(rep)
    ok = _evaluator().evaluate_documents([_doc(HINDI, language="hi-IN")])
    assert ok.checks["language_consistency"].score == 1.0


def test_cjk_without_spaces_chunks_and_retrieval() -> None:
    doc = _doc(CHINESE)
    chunks = FixedChunker(chunk_size=20, overlap=0).chunk(doc)
    rep = _evaluator(thresholds=IngestionThresholds(min_chunk_tokens=3)).run(
        documents=[doc], chunks=chunks
    )
    # CJK has no word spaces: fixed cuts are not mid-word errors
    assert rep.checks["chunk_boundaries"].details["mid_word_splits"] == 0
    assert rep.checks["chunk_coverage"].score == pytest.approx(1.0)
    assert rep.checks["self_retrieval"].details["hit_rate"] >= 0.8
    assert approx_tokens("长城是中国") == 5


def test_hindi_split_grapheme_is_error() -> None:
    doc = _doc(HINDI)
    # find a position right before a combining vowel sign
    pos = next(i for i, ch in enumerate(HINDI) if i > 5 and ch == "ि")
    chunks = [_chunk(doc, 0, pos, 0, 2), _chunk(doc, pos, len(HINDI), 1, 2)]
    rep = _evaluator().evaluate_chunks(chunks, documents=[doc])
    assert "split_grapheme" in _issue_codes(rep)
    assert rep.checks["chunk_boundaries"].details["grapheme_splits"] >= 1
    assert rep.checks["chunk_boundaries"].passed is False


def test_rtl_arabic_full_run() -> None:
    doc = _doc(ARABIC, language="ar")
    rep = _evaluator(thresholds=IngestionThresholds(min_chunk_tokens=3)).run(
        documents=[doc], chunks=_sentence_chunks(doc)
    )
    assert rep.checks["language_consistency"].score == 1.0
    assert rep.checks["text_quality"].score == 1.0
    assert not rep.errors, rep.to_markdown()


def test_emoji_text() -> None:
    text = "Launch day 🚀🎉! The team 👩‍💻👨‍💻 shipped the release. Customers love it ❤️."
    doc = _doc(text)
    rep = _evaluator().run(documents=[doc], chunks=_sentence_chunks(doc))
    assert rep.checks["encoding"].score == 1.0
    assert "split_grapheme" not in _issue_codes(rep)
    assert "pii" in rep.checks


def test_crlf_text() -> None:
    text = "First line of the report.\r\nSecond line continues here.\r\nThird line ends it."
    doc = _doc(text)
    rep = _evaluator().run(documents=[doc], chunks=FixedChunker(40, 5).chunk(doc))
    assert "crlf_line_endings" in _issue_codes(rep)
    assert rep.checks["chunk_coverage"].score == pytest.approx(1.0)
    assert rep.checks["chunk_offsets"].score == 1.0


# ── encoding / mojibake / control chars ──────────────────────────────────


def test_mojibake_detected_and_repaired() -> None:
    bad = "The cafÃ© was closed â€™til Monday, said the naÃ¯ve owner."
    runs = find_mojibake(bad)
    repaired = {fixed for _, _, _, fixed in runs}
    assert "é" in repaired
    assert "ï" in repaired
    assert any("\N{RIGHT SINGLE QUOTATION MARK}" in f for f in repaired)
    assert find_mojibake("Le café et la crème brûlée — très naïve résumé à Zürich") == []
    rep = _evaluator().evaluate_documents([_doc(bad)])
    enc = rep.checks["encoding"]
    assert "mojibake" in _issue_codes(rep)
    assert enc.passed is False  # corruption ratio far above 0.1%
    assert "encoding_corruption" in _issue_codes(rep)


def test_replacement_nul_and_control_chars() -> None:
    text = "Valid text � with a lost byte and a NUL\x00 and bell\x07 here and more words."
    rep = _evaluator().evaluate_documents([_doc(text)])
    codes = _issue_codes(rep)
    assert {"replacement_char", "nul_bytes", "control_chars"} <= codes
    assert rep.checks["encoding"].passed is False
    pua = _evaluator().evaluate_documents([_doc("Glyphs  from a broken PDF font.")])
    assert "private_use_glyphs" in _issue_codes(pua)


# ── PDF-like structure ───────────────────────────────────────────────────


def _pdf_pages() -> list[str]:
    return [
        f"ACME Corp Annual Report 2025\n{TOPICS[i]}\n{TOPICS[i + 1]}\nPage {i + 1} of 4"
        for i in range(4)
    ]


def test_repeated_headers_via_form_feed_and_leakage() -> None:
    text = "\f".join(_pdf_pages())
    doc = _doc(text)
    chunks = [
        _chunk(doc, s, s + len(p), i, 4)
        for i, (s, p) in enumerate((text.index(p), p) for p in _pdf_pages())
    ]
    for c in chunks:
        c.metadata.page = c.metadata.chunk_index + 1
    rep = _evaluator(thresholds=IngestionThresholds(min_chunk_tokens=5)).run(
        documents=[doc], chunks=chunks
    )
    bp = rep.checks["boilerplate"]
    assert "acme corp annual report #" in bp.details["boilerplate_lines"]
    assert "page # of #" in bp.details["boilerplate_lines"]
    assert "repeated_header_footer" in _issue_codes(rep)
    leak = rep.checks["boilerplate_leakage"]
    assert leak.details["leak_rate"] == 1.0
    assert leak.passed is False


def test_page_map_metadata_and_page_entries_with_ocr() -> None:
    pages = _pdf_pages()
    doc = _doc("\n\n".join(pages), page_map=[(i + 1, p) for i, p in enumerate(pages)])
    rep = _evaluator().evaluate_documents([doc])
    assert rep.checks["boilerplate"].details["pages"] == 4
    entries = [
        PageEntry(
            page_number=i + 1,
            content=p,
            source="scan.pdf",
            doc_id="scan",
            char_count=len(p),
            ocr_applied=True,
            ocr_confidence=45.0 if i == 2 else 95.0,
        )
        for i, p in enumerate(pages)
    ]
    entries.append(
        PageEntry(page_number=5, content="  ", source="scan.pdf", doc_id="scan", char_count=2)
    )
    rep2 = _evaluator().evaluate_documents(entries)
    assert "low_ocr_confidence" in _issue_codes(rep2)
    assert "empty_page" in _issue_codes(rep2)
    assert "repeated_header_footer" in _issue_codes(rep2)
    low = rep2.filter_issues(code="low_ocr_confidence")[0]
    assert low.location.page == 3


def test_gibberish_ocr_flagged() -> None:
    junk = " ".join(["xkcdqrst", "bvnmzxw", "qwrtzpl", "hjklmnb", "zzzzzz", "tRwQpLk"] * 6)
    rep = _evaluator().evaluate_documents([_doc(junk)])
    assert "gibberish_text" in _issue_codes(rep)
    vocab = {"the", "cat", "sat"}
    rep2 = _evaluator(vocabulary=vocab).evaluate_documents([_doc(" ".join(TOPICS))])
    assert "low_dictionary_ratio" in _issue_codes(rep2)


def test_layout_artifacts() -> None:
    text = (
        "The experi-\nment showed that the reac-\ntion was fast.\n"
        + "\n".join(["v", "e", "r", "t", "i", "c", "a", "l"])
        + "\nAveryveryverylongwordthatisdefinitelygluedtogether here."
    )
    rep = _evaluator().evaluate_documents([_doc(text)])
    codes = _issue_codes(rep)
    assert {"broken_hyphenation", "vertical_text_lines", "missing_spaces"} <= codes


# ── coverage vs. source, tables, headings ────────────────────────────────


def test_text_coverage_tables_and_headings_vs_source() -> None:
    source = (
        "# Revenue Overview\n\nRevenue grew strongly in every region this year.\n\n"
        "| Region | Q1 | Q2 |\n|---|---|---|\n| North | 1200 | 1350 |\n| South | 980 | 1010 |\n\n"
        "## Outlook\n\nWe expect continued growth next year in all markets.\n\n"
        "## Risks\n\nCurrency movements remain the largest risk to margins."
    )
    extracted = (
        "Revenue Overview\nRevenue grew strongly in every region this year.\n"
        "Region Q1 Q2 North 1200 South\nOutlook\nWe expect continued growth next year."
    )
    doc = _doc(extracted)
    rep = _evaluator().evaluate_documents([doc], sources={"d1": source})
    cov = rep.checks["text_coverage"]
    assert cov.score is not None and cov.score < 0.95
    assert cov.passed is False
    assert "low_text_coverage" in _issue_codes(rep)
    assert "table_cells_lost" in _issue_codes(rep)
    assert "heading_lost" in _issue_codes(rep)
    assert rep.checks["heading_structure"].score == pytest.approx(2 / 3)
    assert extract_headings(source) == ["Revenue Overview", "Outlook", "Risks"]
    # identical text = perfect coverage; sources aligned by position also work
    same = _evaluator().evaluate_documents([_doc(source)], sources=[source])
    assert same.checks["text_coverage"].score == 1.0
    assert same.checks["table_structure"].score == 1.0


def test_duplicate_documents() -> None:
    a = _doc(" ".join(TOPICS), "a")
    b = _doc(" ".join(TOPICS), "b")
    c = _doc(" ".join(TOPICS[:-1]) + " Coral reefs are built by colonies of polyps.", "c")
    rep = _evaluator().evaluate_documents([a, b, c])
    codes = _issue_codes(rep)
    assert "duplicate_document" in codes
    assert "near_duplicate_document" in codes
    assert rep.checks["document_duplicates"].passed is False


# ── PII ──────────────────────────────────────────────────────────────────


def _aadhaar() -> str:
    base = "23456789012"
    return next(base + str(d) for d in range(10) if verhoeff_valid(base + str(d)))


def test_pii_detectors_and_checksums() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert iban_valid("GB82 WEST 1234 5698 7654 32")
    assert not iban_valid("GB00 WEST 1234 5698 7654 32")
    aad = _aadhaar()
    text = (
        "Mail jane.doe@example.com or call +1 415-555-0132. Card 4111 1111 1111 1111, "
        "bad card 4111 1111 1111 1112. IBAN GB82 WEST 1234 5698 7654 32. SSN 123-45-6789. "
        f"Aadhaar {aad[:4]} {aad[4:8]} {aad[8:]}. PAN ABCPE1234F. Server 10.0.0.12."
    )
    kinds = [m.kind for m in scan_pii(text)]
    for kind in ("email", "phone", "credit_card", "iban", "us_ssn", "aadhaar", "india_pan"):
        assert kind in kinds, kind
    assert kinds.count("credit_card") == 1
    assert "ip_address" in kinds
    assert mask("abcdefghij") == "ab******ij"


def test_secret_keys_masked_everywhere() -> None:
    openai_key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
    chunk = f"Config: OPENAI_API_KEY={openai_key} and aws key {aws_key} were committed."
    rep = _evaluator().evaluate_chunks([chunk])
    pii = rep.checks["pii"]
    assert pii.passed is False
    assert {"pii_openai_api_key", "pii_aws_access_key_id"} <= _issue_codes(rep)
    dump = rep.to_json() + rep.to_markdown(max_issues=100) + repr(rep.model_dump())
    assert openai_key not in dump
    assert aws_key not in dump
    assert "sk" in rep.filter_issues(code="pii_openai_api_key")[0].message


def test_pii_policies() -> None:
    text = "Contact jane.doe@example.com for details about the project timeline."
    flag = _evaluator().evaluate_chunks([text])
    assert flag.filter_issues(code="pii_email")[0].severity == "warning"
    redact = _evaluator(pii_policy="redact").evaluate_chunks([text])
    assert redact.filter_issues(code="pii_email")[0].severity == "error"
    allow = _evaluator(pii_policy="allow").evaluate_chunks([text])
    assert allow.filter_issues(code="pii_email")[0].severity == "info"
    assert allow.checks["pii"].score == 1.0


# ── embeddings ───────────────────────────────────────────────────────────


def _unit(i: int, dim: int = 16) -> list[float]:
    v = [math.sin(i * 1.7 + j * 0.9) + (1.0 if j == i % dim else 0.0) for j in range(dim)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def test_embedding_validity_problems() -> None:
    vecs: list[Any] = [_unit(i) for i in range(12)]
    vecs[1] = [float("nan")] * 16
    vecs[2] = [0.0] * 16
    vecs[3] = _unit(3, dim=8)
    vecs[4] = list(vecs[5])
    texts = [f"text {i}" for i in range(12)]
    rep = _evaluator().evaluate_embeddings(vecs, texts=texts)
    codes = _issue_codes(rep)
    assert {"non_finite_values", "zero_vector", "dimension_mismatch", "duplicate_vector"} <= codes
    assert rep.checks["embedding_validity"].score == pytest.approx(9 / 12)
    assert rep.checks["embedding_validity"].details["dimension"] == 16
    dup = rep.filter_issues(code="duplicate_vector")[0]
    assert dup.severity == "error"


def test_embedding_collapse_and_norms() -> None:
    pytest.importorskip("numpy")  # the effective-rank collapse check needs numpy
    base = _unit(0, 32)
    vecs = [[x + 1e-4 * math.sin(i + j) for j, x in enumerate(base)] for i in range(40)]
    rep = _evaluator().evaluate_embeddings(vecs, texts=[f"t{i}" for i in range(40)])
    assert "anisotropic_space" in _issue_codes(rep)
    assert "embedding_collapse" in _issue_codes(rep)
    iso = rep.checks["embedding_isotropy"]
    assert iso.details["mean_pairwise_cosine"] > 0.99
    good = _evaluator().evaluate_embeddings([_unit(i, 32) for i in range(40)])
    assert good.checks["embedding_norms"].details["unit_normalised"]
    assert "embedding_collapse" not in _issue_codes(good)


def test_embedding_consistency_with_embedder() -> None:
    texts = [f"text number {i}" for i in range(10)]
    stored = {f"c{i}": _unit(i) for i in range(10)}
    chunks = [{"chunk_id": f"c{i}", "text": t} for i, t in enumerate(texts)]

    class Fresh:
        dimension = 16

        def embed(self, batch: list[str]) -> list[list[float]]:
            return [_unit(int(t.split()[-1])) for t in batch]

    class Stale(Fresh):
        def embed(self, batch: list[str]) -> list[list[float]]:
            return [_unit(int(t.split()[-1]) + 50) for t in batch]

    ok = _evaluator().evaluate_embeddings(stored, chunks=chunks, embedder=Fresh())
    assert ok.checks["embedding_consistency"].score == 1.0
    bad = _evaluator().evaluate_embeddings(stored, chunks=chunks, embedder=Stale())
    assert "stale_embedding" in _issue_codes(bad)
    assert bad.checks["embedding_consistency"].passed is False


def test_numpy_missing_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "numpy", None)  # import numpy -> ImportError
    assert em_mod._numpy() is None
    vecs = [_unit(i, 16) for i in range(30)]
    vecs.append(list(vecs[0]))
    rep = _evaluator().evaluate_embeddings(vecs, texts=[f"t{i}" for i in range(31)])
    assert rep.checks["embedding_validity"].score == 1.0
    assert "effective_rank_skipped" in _issue_codes(rep)
    assert "near_duplicate_scan_skipped" in _issue_codes(rep)
    assert "duplicate_vector" in _issue_codes(rep)  # exact dup still found in pure Python
    assert rep.checks["embedding_isotropy"].score is not None


def test_numpy_array_input() -> None:
    np = pytest.importorskip("numpy")
    arr = np.asarray([_unit(i) for i in range(30)])
    rep = _evaluator().evaluate_embeddings(arr)
    assert rep.checks["embedding_validity"].score == 1.0
    assert "effective_rank" in rep.checks["embedding_isotropy"].details


# ── retrievability ───────────────────────────────────────────────────────


def test_self_retrieval_default_and_custom_retrievers() -> None:
    chunks = [{"chunk_id": f"c{i}", "text": t} for i, t in enumerate(TOPICS)]
    ev = _evaluator()
    rep = ev.evaluate_retrievability(chunks)
    sr = rep.checks["self_retrieval"]
    assert sr.details["hit_rate"] == 1.0
    assert sr.details["query_mode"] == "keyphrase"
    assert sr.details["mrr"] > 0.8

    def always_first(query: str, k: int) -> list[str]:
        return ["c0"]

    bad = ev.evaluate_retrievability(chunks, retriever=always_first)
    assert bad.checks["self_retrieval"].details["hit_rate"] == pytest.approx(1 / len(TOPICS))
    assert "not_self_retrievable" in _issue_codes(bad)

    def by_text(query: str) -> list[dict[str, Any]]:
        return [{"text": TOPICS[1]}, SimpleNamespace(page_content=TOPICS[2], metadata={})]

    rep3 = ev.evaluate_retrievability(chunks, retriever=by_text, k=2)
    assert rep3.checks["self_retrieval"].details["hit_rate"] == pytest.approx(2 / len(TOPICS))


def test_self_retrieval_with_llm_questions() -> None:
    chunks = [{"chunk_id": f"c{i}", "text": t} for i, t in enumerate(TOPICS)]
    prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        prompts.append(prompt)
        passage = prompt.split("### Passage\n", 1)[1].split("\n", 1)[0]
        words = [w.strip(".,") for w in passage.split() if len(w) > 5][:3]
        return json.dumps({"reason": "facts", "questions": [" ".join(words) + "?"]})

    rep = _evaluator(llm=fake_llm).evaluate_retrievability(chunks)
    sr = rep.checks["self_retrieval"]
    assert sr.details["query_mode"] == "llm"
    assert sr.details["hit_rate"] >= 0.8
    assert len(prompts) == len(TOPICS)


def test_duplicates_count_as_relevant() -> None:
    chunks = [{"chunk_id": "a", "text": TOPICS[0]}, {"chunk_id": "b", "text": TOPICS[0]}]
    rep = _evaluator().evaluate_retrievability(chunks, retriever=lambda q, k: ["b"])
    assert rep.checks["self_retrieval"].details["hit_rate"] == 1.0


# ── gold evidence alignment ──────────────────────────────────────────────


def test_evidence_alignment_iou() -> None:
    doc = _clean_doc()
    chunks = _sentence_chunks(doc)
    gold = [TOPICS[1], {"doc_id": "d1", "text": TOPICS[2] + " " + TOPICS[3]}, "not in corpus"]
    rep = _evaluator().evaluate_chunks(chunks, documents=[doc], gold_spans=gold)
    ev = rep.checks["evidence_alignment"]
    assert ev.details["recall"] == pytest.approx(1.0)
    assert ev.score == pytest.approx(0.75, abs=0.05)  # second span split across 2 chunks
    assert "evidence_split" in _issue_codes(rep)
    assert "evidence_not_found" in _issue_codes(rep)


# ── input flexibility ────────────────────────────────────────────────────


def test_langchain_and_llamaindex_like_inputs() -> None:
    text = " ".join(TOPICS)
    lc_doc = SimpleNamespace(page_content=text, metadata={"source": "lc.txt", "id": "lc"})
    lc_chunks = [
        SimpleNamespace(
            page_content=t,
            metadata={
                "source": "lc.txt",
                "doc_id": "lc",
                "start_index": text.index(t),
                "chunk_index": i,
                "total_chunks": len(TOPICS),
            },
        )
        for i, t in enumerate(TOPICS)
    ]
    rep = _evaluator(thresholds=IngestionThresholds(min_chunk_tokens=5)).run(
        documents=[lc_doc], chunks=lc_chunks
    )
    assert rep.checks["chunk_offsets"].score == 1.0
    assert rep.checks["chunk_coverage"].score == pytest.approx(1.0)
    li_nodes = [
        SimpleNamespace(
            text=t,
            node_id=f"n{i}",
            ref_doc_id="lc",
            start_char_idx=text.index(t),
            end_char_idx=text.index(t) + len(t),
            metadata={},
            embedding=_unit(i),
        )
        for i, t in enumerate(TOPICS)
    ]
    rep2 = _evaluator(required_metadata=()).run(documents=[lc_doc], chunks=li_nodes)
    assert rep2.checks["chunk_offsets"].score == 1.0
    assert rep2.checks["embedding_validity"].score == 1.0


# ── report API ───────────────────────────────────────────────────────────


def test_report_exports_and_filters(tmp_path: Path) -> None:
    doc = _doc("The cafÃ© opened. " + " ".join(TOPICS))
    rep = _evaluator().run(documents=[doc], chunks=FixedChunker(100, 10).chunk(doc))
    assert rep.filter_issues(severity="warning")
    assert all(i.rank >= 1 for i in rep.filter_issues(min_severity="warning"))
    assert rep.filter_issues(check="encoding", code="mojibake")
    data = json.loads(rep.to_json(tmp_path / "r.json"))
    assert data["health_score"] == pytest.approx(rep.health_score)
    assert (tmp_path / "r.json").exists()
    md = rep.to_markdown()
    assert "| check | score |" in md and "## Issues" in md
    ev = rep.to_evaluation_report()
    assert isinstance(ev, EvaluationReport)
    assert set(ev.summary()) == set(rep.checks)
    merged = rep.merge(_evaluator().evaluate_embeddings([_unit(i) for i in range(12)]))
    assert "embedding_validity" in merged.checks and "encoding" in merged.checks
    assert rep.issue_counts("check")


def test_check_selection_and_validation() -> None:
    ev = _evaluator(checks={"chunk_size", "pii"})
    rep = ev.run(chunks=["some text here that is long enough to not be tiny at all ok"])
    assert set(rep.checks) == {"chunk_size", "pii"}
    rep2 = _evaluator(skip_checks={"self_retrieval"}).run(chunks=["a b c d e"])
    assert "self_retrieval" not in rep2.checks
    with pytest.raises(ValueError, match="unknown check"):
        IngestionEvaluator(checks={"nope"})
    with pytest.raises(ValueError):
        IngestionEvaluator(pii_policy="delete")
    assert "self_retrieval" in ALL_CHECKS


def test_failing_check_is_recorded_not_raised() -> None:
    def broken(text: str) -> int:
        raise RuntimeError("tokenizer exploded")

    rep = _evaluator(tokenizer=broken).evaluate_chunks(["abc def"])
    assert "check_failed" in _issue_codes(rep)
    assert rep.checks["chunk_size"].skipped
    with pytest.raises(RuntimeError):
        _evaluator(tokenizer=broken, raise_exceptions=True).evaluate_chunks(["abc"])


# ── async parity ─────────────────────────────────────────────────────────


async def test_async_parity() -> None:
    doc = _clean_doc()
    chunks = FixedChunker(150, 20).chunk(doc)
    vecs = {c.chunk_id: _unit(i) for i, c in enumerate(chunks)}
    ev = _evaluator()
    sync = ev.run(documents=[doc], chunks=chunks, embeddings=vecs)
    asy = await ev.arun(documents=[doc], chunks=chunks, embeddings=vecs)
    assert set(sync.checks) == set(asy.checks)
    for name, check in sync.checks.items():
        assert asy.checks[name].score == check.score, name
    assert len(sync.issues) == len(asy.issues)
    assert asy.health_score == pytest.approx(sync.health_score)

    class AsyncEmbedder:
        async def aembed(self, batch: list[str]) -> list[list[float]]:
            return [vecs[c.chunk_id] for c in chunks if c.content in batch]

    rep = await ev.aevaluate_embeddings(vecs, chunks=chunks, embedder=AsyncEmbedder())
    assert rep.checks["embedding_consistency"].score is not None

    async def aretriever(query: str, k: int) -> list[str]:
        return [chunks[0].chunk_id]

    r = await ev.aevaluate_retrievability(chunks, retriever=aretriever)
    assert r.checks["self_retrieval"].details["hit_rate"] < 1.0


# ── synthetic test sets ──────────────────────────────────────────────────


def test_synthetic_offline_generation() -> None:
    docs = [
        _doc(" ".join(TOPICS[:4]) + "\n\nGlucose fuels the cells of plants and animals.", "a"),
        _doc(" ".join(TOPICS[4:]) + "\n\nGlucose levels rise after a meal.", "b"),
    ]
    gen = SyntheticTestsetGenerator(passage_chars=120, seed=1)
    ds = gen.generate(docs, testset_size=8)
    assert isinstance(ds, GoldenDataset)
    assert 1 <= len(ds) <= 8
    synths = {s.metadata["synthesizer_name"] for s in ds}
    assert "single_hop_specific" in synths
    assert synths & {"multi_hop_specific", "multi_hop_abstract"}
    for s in ds:
        assert s.user_input and s.reference
        assert s.reference_contexts and s.reference_context_ids
        assert len(s.reference_contexts) == len(s.reference_context_ids)
        assert s.metadata["generated_by"] == "offline"
        # extractive reference is grounded in its contexts
        assert all(tok in " ".join(s.reference_contexts) for tok in s.reference.split()[:3])
    # deterministic
    again = SyntheticTestsetGenerator(passage_chars=120, seed=1).generate(docs, testset_size=8)
    assert [s.user_input for s in again] == [s.user_input for s in ds]


def test_synthetic_from_chunks_uses_chunk_ids_and_llm() -> None:
    chunks = [{"chunk_id": f"c{i}", "text": t} for i, t in enumerate(TOPICS)]

    def fake_llm(prompt: str) -> str:
        ctx = prompt.split("### Context 1\n", 1)[1].split("\n", 1)[0]
        return json.dumps({"reason": "r", "question": f"What about {ctx[:30]}?", "answer": ctx})

    ds = SyntheticTestsetGenerator(llm=fake_llm).generate(chunks=chunks, testset_size=4)
    assert len(ds) >= 1
    ids = {f"c{i}" for i in range(len(TOPICS))}
    for s in ds:
        assert set(s.reference_context_ids or []) <= ids
        assert s.metadata["generated_by"] == "llm"


async def test_synthetic_async_parity() -> None:
    docs = [_doc(" ".join(TOPICS), "a")]
    gen = SyntheticTestsetGenerator(passage_chars=150)
    a = gen.generate(docs, testset_size=5)
    b = await gen.agenerate(docs, testset_size=5)
    assert [s.user_input for s in a] == [s.user_input for s in b]


def test_synthetic_validation_and_tiny_corpus() -> None:
    with pytest.raises(ValueError):
        SyntheticTestsetGenerator(distribution={"bogus": 1.0})
    ds = SyntheticTestsetGenerator().generate(
        ["One short sentence about turtles."], testset_size=3
    )
    assert all(s.metadata["synthesizer_name"] == "single_hop_specific" for s in ds)
    assert len(SyntheticTestsetGenerator().generate([], testset_size=3)) == 0


# ── RactoRAG helper ──────────────────────────────────────────────────────


class _HashEmbedder:
    """Deterministic offline embedder (BaseEmbedder-compatible)."""

    dimension = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_unit(sum(map(ord, t)) % 97) for t in texts]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


def test_evaluate_rag_ingestion(tmp_path: Path) -> None:
    pytest.importorskip("nltk")  # RactoRAG's default processing needs the rag-nlp extra
    from ractogateway.rag import RactoRAG
    from ractogateway.rag.stores import InMemoryVectorStore

    (tmp_path / "a.txt").write_text(" ".join(TOPICS[:4]), encoding="utf-8")
    (tmp_path / "b.md").write_text("# Title\n\n" + " ".join(TOPICS[4:]), encoding="utf-8")
    (tmp_path / "skip.xyz").write_text("unsupported", encoding="utf-8")
    store = InMemoryVectorStore()
    rag = RactoRAG(vector_store=store, embedder=_HashEmbedder(), chunker=SentenceChunker())
    rep = evaluate_rag_ingestion(
        rag, tmp_path, tokenizer="approx", thresholds=IngestionThresholds(min_chunk_tokens=5)
    )
    assert rep.stats["files"] == 2
    assert rep.checks["reader"].score == 1.0
    assert rep.checks["chunk_coverage"].score is not None
    assert "embedding_validity" not in rep.checks  # embed=False: no embedder call
    assert store.count() == 0  # nothing written

    rep2 = evaluate_rag_ingestion(
        rag, [tmp_path / "a.txt", tmp_path / "missing.txt"], embed=True, tokenizer="approx"
    )
    assert "read_failed" in _issue_codes(rep2)
    assert rep2.checks["reader"].score == 0.5
    assert rep2.checks["embedding_validity"].score == 1.0
    assert rep2.checks["embedding_consistency"].score == 1.0
