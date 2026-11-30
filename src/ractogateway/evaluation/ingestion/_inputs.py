"""Normalise the many shapes callers pass in (ractogateway models, dicts, strings,
LangChain / LlamaIndex objects, ``PageEntry``) into two internal record types."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_TEXT_KEYS = ("content", "text", "page_content", "chunk", "document", "body", "passage")
_ID_KEYS = ("chunk_id", "id", "node_id", "id_", "entry_id", "uuid")
_DOC_ID_KEYS = ("doc_id", "document_id", "parent_id", "ref_doc_id", "source_id")
_START_KEYS = ("start_char", "start_index", "start_char_idx", "start", "char_start")
_END_KEYS = ("end_char", "end_index", "end_char_idx", "end", "char_end")
_PAGE_KEYS = ("page", "page_number", "page_no", "page_num")


@dataclass
class DocRecord:
    """One extracted document (or one page of it)."""

    doc_id: str
    text: str
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    pages: list[tuple[int, str]] | None = None
    page: int | None = None
    group_id: str | None = None
    ocr_applied: bool = False
    ocr_confidence: float | None = None  # normalised to [0, 1]
    language: str | None = None

    @property
    def group(self) -> str:
        return self.group_id or self.doc_id


@dataclass
class ChunkRecord:
    """One chunk with flattened metadata and optional offsets / vector."""

    chunk_id: str
    text: str
    doc_id: str | None = None
    start: int | None = None
    end: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None
    position: int = 0
    offsets_recovered: bool = False


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _first(obj: Any, keys: Sequence[str]) -> Any:
    for key in keys:
        value = _get(obj, key)
        if value is None or (isinstance(value, str) and value == ""):
            continue
        return value
    return None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_metadata(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        data = dump()
        if isinstance(data, dict):
            extra = data.pop("extra", None)
            if isinstance(extra, dict):
                for k, v in extra.items():
                    data.setdefault(k, v)
            return data
    return {}


def to_vector(value: Any) -> list[float] | None:
    """Convert a list / tuple / numpy array to ``list[float]`` (``None`` if absent)."""
    if value is None:
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, Mapping):
        value = value.get("embedding") or value.get("vector") or value.get("values")
        if value is None:
            return None
    vec = getattr(value, "embedding", None)
    if vec is not None and not isinstance(value, (list, tuple)):
        return to_vector(vec)
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"Embedding must be a sequence of numbers, got {type(value).__name__}")
    return [float(x) for x in value]


def _normalise_confidence(value: Any) -> float | None:
    if value is None:
        return None
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return None
    return conf / 100.0 if conf > 1.0 else conf


def _pages_from(meta: Mapping[str, Any], text: str) -> list[tuple[int, str]] | None:
    raw = meta.get("page_map") or meta.get("pages")
    pages: list[tuple[int, str]] = []
    if isinstance(raw, (list, tuple)):
        for i, item in enumerate(raw):
            if isinstance(item, str):
                pages.append((i + 1, item))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                num = _as_int(item[0])
                pages.append((num if num is not None else i + 1, str(item[1] or "")))
            elif isinstance(item, Mapping):
                body = _first(item, _TEXT_KEYS)
                num = _as_int(_first(item, _PAGE_KEYS))
                pages.append((num if num is not None else i + 1, str(body or "")))
    if pages:
        return pages
    if "\f" in text:
        return [(i + 1, part) for i, part in enumerate(text.split("\f"))]
    return None


def coerce_documents(documents: Iterable[Any] | None) -> list[DocRecord]:
    """Accept ``Document``, ``PageEntry``, ``str``, ``dict`` or LangChain/LlamaIndex docs."""
    out: list[DocRecord] = []
    for i, doc in enumerate(documents or []):
        if isinstance(doc, DocRecord):
            out.append(doc)
            continue
        if isinstance(doc, str):
            out.append(DocRecord(doc_id=f"doc-{i}", text=doc, pages=_pages_from({}, doc)))
            continue
        if isinstance(doc, Path):
            text = doc.read_text(encoding="utf-8", errors="replace")
            out.append(DocRecord(doc_id=str(doc), text=text, source=str(doc)))
            continue
        meta = _as_metadata(_get(doc, "metadata"))
        text = _first(doc, _TEXT_KEYS)
        text = "" if text is None else str(text)
        is_page_entry = _get(doc, "entry_id") is not None
        if is_page_entry:
            doc_id = str(_get(doc, "entry_id"))
            group = _get(doc, "doc_id")
            page = _as_int(_get(doc, "page_number"))
            extra = _get(doc, "extra")
            if isinstance(extra, Mapping):
                meta = {**dict(extra), **meta}
        else:
            raw_id = _first(doc, ("doc_id", "id", "id_", "document_id")) or _first(
                meta, ("doc_id", "id", "document_id")
            )
            doc_id = str(raw_id) if raw_id is not None else f"doc-{i}"
            group = _first(meta, ("parent_doc_id", "group_id"))
            page = _as_int(_first(meta, _PAGE_KEYS))
        source = _get(doc, "source") or meta.get("source") or meta.get("file_path")
        conf = _get(doc, "ocr_confidence")
        if conf is None:
            conf = meta.get("ocr_confidence")
        ocr_applied = bool(_get(doc, "ocr_applied") or meta.get("ocr_applied"))
        lang = meta.get("language") or meta.get("lang")
        out.append(
            DocRecord(
                doc_id=doc_id,
                text=text,
                source=None if source is None else str(source),
                metadata=meta,
                pages=None if is_page_entry else _pages_from(meta, text),
                page=page,
                group_id=None if group is None else str(group),
                ocr_applied=ocr_applied,
                ocr_confidence=_normalise_confidence(conf),
                language=None if lang is None else str(lang),
            )
        )
    return out


def coerce_chunks(chunks: Iterable[Any] | None) -> list[ChunkRecord]:
    """Accept ``Chunk``, ``PageEntry``, ``str``, ``dict``, LangChain docs, LlamaIndex nodes."""
    out: list[ChunkRecord] = []
    for i, ch in enumerate(chunks or []):
        if isinstance(ch, ChunkRecord):
            ch.position = i
            out.append(ch)
            continue
        if isinstance(ch, str):
            out.append(ChunkRecord(chunk_id=f"chunk-{i}", text=ch, position=i))
            continue
        meta = _as_metadata(_get(ch, "metadata"))
        text = _first(ch, _TEXT_KEYS)
        text = "" if text is None else str(text)
        raw_id = _first(ch, _ID_KEYS) or _first(meta, ("chunk_id", "id"))
        doc_id = _first(ch, _DOC_ID_KEYS) or _first(meta, _DOC_ID_KEYS)
        start = _as_int(_first(ch, _START_KEYS))
        if start is None:
            start = _as_int(_first(meta, _START_KEYS))
        end = _as_int(_first(ch, _END_KEYS))
        if end is None:
            end = _as_int(_first(meta, _END_KEYS))
        if start is not None and end is None:
            end = start + len(text)
        if _get(ch, "page_number") is not None:
            meta.setdefault("page", _get(ch, "page_number"))
        if _get(ch, "source") is not None:
            meta.setdefault("source", _get(ch, "source"))
        out.append(
            ChunkRecord(
                chunk_id=str(raw_id) if raw_id is not None else f"chunk-{i}",
                text=text,
                doc_id=None if doc_id is None else str(doc_id),
                start=start,
                end=end,
                metadata=meta,
                embedding=to_vector(_first(ch, ("embedding", "vector"))),
                position=i,
            )
        )
    return out


def coerce_sources(sources: Any, docs: Sequence[DocRecord]) -> dict[str, str]:
    """Map ``doc_id -> reference text``.

    *sources* may be a mapping keyed by doc_id or by source path, a sequence
    aligned with *docs*, or ``None`` (then ``metadata["reference_text"]`` is used).
    Values may be strings or :class:`~pathlib.Path` objects (read as UTF-8).
    """

    def read(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, Path):
            return value.read_text(encoding="utf-8", errors="replace")
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    out: dict[str, str] = {}
    if isinstance(sources, Mapping):
        for d in docs:
            ref = sources.get(d.doc_id)
            if ref is None and d.source is not None:
                ref = sources.get(d.source)
            text = read(ref)
            if text is not None:
                out[d.doc_id] = text
    elif isinstance(sources, (list, tuple)):
        for d, ref in zip(docs, sources, strict=False):
            text = read(ref)
            if text is not None:
                out[d.doc_id] = text
    for d in docs:
        if d.doc_id not in out and d.metadata.get("reference_text") is not None:
            out[d.doc_id] = str(d.metadata["reference_text"])
    return out
