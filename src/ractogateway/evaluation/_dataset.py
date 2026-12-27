"""Golden datasets: one canonical sample model + a loader for (almost) any input.

Accepted sources for :meth:`GoldenDataset.load`:

* a path to ``.json`` / ``.jsonl`` / ``.ndjson`` / ``.csv`` / ``.tsv`` / ``.yaml`` /
  ``.yml`` / ``.xlsx`` / ``.parquet`` / ``.md`` / ``.txt`` (or a BEIR-style
  directory with ``queries.jsonl`` + ``qrels/*.tsv`` + ``corpus.jsonl``)
* a raw string holding JSON, JSONL, CSV or plain-text ``Q:`` / ``A:`` pairs
* a ``list[dict]``, a ``dict`` (``{"samples": [...]}`` / ``{"data": [...]}`` /
  column-oriented ``{"question": [...], "answer": [...]}``), a pandas / polars
  DataFrame, or a Hugging Face ``datasets.Dataset``

Field names from Ragas (0.1 and 0.2+), DeepEval, TruLens, LangSmith, MLflow,
Phoenix, promptfoo and OpenAI Evals are mapped onto the canonical names via
:data:`FIELD_ALIASES`; pass ``field_map=`` for anything custom.
"""

from __future__ import annotations

import csv
import importlib
import io
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ractogateway.evaluation._errors import DatasetError

#: canonical field -> accepted aliases (case-insensitive, compared after normalising)
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "sample_id", "qid", "query_id", "_id", "uid", "example_id"),
    "user_input": (
        "user_input", "question", "query", "input", "prompt", "inputs", "user_query",
        "instruction", "goal", "task", "q",
    ),
    "response": (
        "response", "answer", "output", "actual_output", "prediction", "generated_answer",
        "completion", "outputs", "model_answer", "final_answer", "a_pred",
    ),
    "reference": (
        "reference", "ground_truth", "ground_truths", "expected_output", "expected",
        "expected_answer", "reference_answer", "gold_answer", "target", "ideal", "label",
        "golden_answer", "a",
    ),
    "retrieved_contexts": (
        "retrieved_contexts", "contexts", "retrieval_context", "context", "retrieved",
        "documents", "sources", "passages", "retrieved_documents",
    ),
    "reference_contexts": (
        "reference_contexts", "gold_contexts", "expected_contexts", "relevant_contexts",
        "golden_contexts", "supporting_facts", "evidence",
    ),
    "retrieved_context_ids": (
        "retrieved_context_ids", "retrieved_ids", "retrieved_doc_ids", "doc_ids",
        "result_ids",
    ),
    "reference_context_ids": (
        "reference_context_ids", "relevant_ids", "relevant_doc_ids", "gold_ids",
        "expected_ids", "positive_ids", "qrels",
    ),
    "relevance": ("relevance", "graded_relevance", "relevance_scores", "judgments"),
    "tool_calls": ("tool_calls", "actual_tool_calls", "tools_called", "trajectory", "steps"),
    "reference_tool_calls": (
        "reference_tool_calls", "expected_tool_calls", "expected_tools",
        "reference_trajectory", "expected_trajectory",
    ),
    "conversation": ("conversation", "messages", "turns", "chat_history", "history"),
    "rubric": ("rubric", "criteria", "rubrics"),
}  # fmt: skip

_LIST_FIELDS = {
    "retrieved_contexts",
    "reference_contexts",
    "retrieved_context_ids",
    "reference_context_ids",
    "tool_calls",
    "reference_tool_calls",
    "conversation",
}


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", key.strip().lower()).strip("_")


_ALIAS_INDEX: dict[str, str] = {
    _norm_key(alias): canonical
    for canonical, aliases in FIELD_ALIASES.items()
    for alias in aliases
}


class GoldenSample(BaseModel):
    """One evaluation example.  Every field except the ones a metric needs is optional."""

    model_config = ConfigDict(extra="allow")
    # Declared explicitly (pydantic's documented pattern) so the extra-field
    # annotation resolves in this module; inheriting it fails under Sphinx autodoc.
    __pydantic_extra__: dict[str, Any] = Field(init=False)

    id: str | None = None
    user_input: str | None = None
    response: str | None = None
    reference: str | None = None
    retrieved_contexts: list[str] | None = None
    reference_contexts: list[str] | None = None
    retrieved_context_ids: list[str] | None = None
    reference_context_ids: list[str] | None = None
    relevance: dict[str, float] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    reference_tool_calls: list[dict[str, Any]] | None = None
    conversation: list[dict[str, Any]] | None = None
    rubric: str | dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def require(self, *fields: str) -> None:
        """Raise :class:`DatasetError` if any of *fields* is missing / empty."""
        missing = [f for f in fields if getattr(self, f, None) in (None, "", [])]
        if missing:
            raise DatasetError(f"Sample {self.id!r} is missing required field(s): {missing}")


def _coerce_list(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):  # NaN from pandas
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return [value]
            return parsed if isinstance(parsed, list) else [parsed]
        if "||" in text:
            return [p.strip() for p in text.split("||") if p.strip()]
        return [value]
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, Iterable):
        return list(value)
    return [value]


def _coerce_text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return (
            "\n".join(_coerce_text(v) or "" for v in value)
            if len(value) > 1
            else _coerce_text(value[0])
        )
    if isinstance(value, Mapping):
        for key in ("content", "text", "answer", "output", "value"):
            if key in value:
                return _coerce_text(value[key])
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _context_text(item: Any) -> str:
    if isinstance(item, Mapping):
        for key in ("content", "text", "page_content", "chunk", "passage", "body"):
            if key in item:
                return str(item[key])
        return json.dumps(item, ensure_ascii=False)
    return str(item)


def _context_id(item: Any) -> str | None:
    if isinstance(item, Mapping):
        for key in ("id", "doc_id", "chunk_id", "_id", "corpus_id"):
            if key in item:
                return str(item[key])
    return None


def _list_field(name: str, value: Any) -> dict[str, Any]:
    """A list field, plus the context ids found in its items."""
    items = _coerce_list(value)
    if items is None:
        return {}
    if name in ("retrieved_contexts", "reference_contexts"):
        out: dict[str, Any] = {name: [_context_text(x) for x in items]}
        ids = [i for i in (_context_id(x) for x in items) if i is not None]
        if ids and len(ids) == len(items):
            out[name.replace("contexts", "context_ids")] = ids
        return out
    if name in ("retrieved_context_ids", "reference_context_ids"):
        return {name: [str(_context_id(x) or x) for x in items]}
    return {name: [x if isinstance(x, Mapping) else {"name": str(x)} for x in items]}


def _scalar_field(name: str, value: Any) -> dict[str, Any]:
    if name == "relevance":
        grades = json.loads(value) if isinstance(value, str) else value
        if not isinstance(grades, Mapping):
            return {}
        return {name: {str(k): float(v) for k, v in grades.items()}}
    if name == "rubric":
        return {name: value}
    if name == "id":
        return {name: None if value is None else str(value)}
    return {name: _coerce_text(value)}


def normalise_record(
    record: Mapping[str, Any], *, field_map: Mapping[str, str] | None = None, index: int = 0
) -> GoldenSample:
    """Map an arbitrary record onto :class:`GoldenSample`."""
    explicit = {_norm_key(src): dst for src, dst in (field_map or {}).items()}
    data: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    for raw_key, value in record.items():
        key = _norm_key(str(raw_key))
        canonical = explicit.get(key) or _ALIAS_INDEX.get(key)
        if key == "metadata" and isinstance(value, Mapping):
            metadata.update(value)
        elif canonical is None:
            extra[str(raw_key)] = value
        elif canonical not in data:
            data[canonical] = value

    out: dict[str, Any] = {}
    for name, value in data.items():
        fields = _list_field(name, value) if name in _LIST_FIELDS else _scalar_field(name, value)
        # Ids given in their own field win over ids found inside the contexts.
        out.update({k: v for k, v in fields.items() if k == name or k not in data})
    if out.get("reference_context_ids") and not out.get("relevance"):
        out["relevance"] = dict.fromkeys(out["reference_context_ids"], 1.0)
    out.setdefault("id", str(index))
    out["metadata"] = metadata
    return GoldenSample(**out, **extra)


_Q_LABEL = r"(?:Q|Question|Query|User)"
_A_LABEL = r"(?:A|Answer|Reference|Expected|Ground[ _]truth)"
_QA_RE = re.compile(
    rf"^\s*{_Q_LABEL}\s*[:\-]\s*(?P<q>.+?)\s*$\n+"
    rf"^\s*{_A_LABEL}\s*[:\-]\s*(?P<a>.+?)\s*(?=^\s*{_Q_LABEL}\s*[:\-]|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def _parse_plain_text(text: str) -> list[dict[str, Any]]:
    pairs = [
        {"user_input": m.group("q").strip(), "reference": m.group("a").strip()}
        for m in _QA_RE.finditer(text)
    ]
    if pairs:
        return pairs
    # Fallback: one question per non-empty line ("question<TAB>answer" also accepted).
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            q, a = line.split("\t", 1)
            rows.append({"user_input": q.strip(), "reference": a.strip()})
        else:
            rows.append({"user_input": line})
    return rows


def _parse_markdown_table(text: str) -> list[dict[str, Any]] | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3 or not re.match(r"^\|?\s*:?-{3,}", lines[1].strip("| ")):
        return None
    header = [h.strip() for h in lines[0].strip("|").split("|")]
    rows = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        rows.append(dict(zip(header, cells, strict=False)))
    return rows


def _parse_csv(text: str, delimiter: str | None = None) -> list[dict[str, Any]]:
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",\t;|").delimiter
        except csv.Error:
            delimiter = ","
    return [dict(r) for r in csv.DictReader(io.StringIO(text), delimiter=delimiter)]


def _parse_json_text(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        rows = []
        for n, line in enumerate(stripped.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"Invalid JSON/JSONL at line {n}: {exc}") from exc
        return rows
    return _records_from_obj(data)


def _records_from_obj(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [dict(r) if isinstance(r, Mapping) else {"user_input": r} for r in data]
    if isinstance(data, Mapping):
        for key in (
            "samples",
            "data",
            "examples",
            "items",
            "records",
            "rows",
            "test_cases",
            "dataset",
        ):
            if key in data and isinstance(data[key], list):
                return _records_from_obj(data[key])
        values = list(data.values())
        if values and all(isinstance(v, list) for v in values):
            lengths = {len(v) for v in values}
            if len(lengths) == 1:  # column-oriented
                n = lengths.pop()
                return [{k: data[k][i] for k in data} for i in range(n)]
        return [dict(data)]
    raise DatasetError(f"Unsupported dataset object of type {type(data).__name__}")


def _looks_like_path(source: str) -> bool:
    if "\n" in source or len(source) > 1024:
        return False
    try:
        return Path(source).exists()
    except (OSError, ValueError):
        return False


def _load_beir(root: Path) -> list[dict[str, Any]]:
    queries = {
        str(q["_id"]): q.get("text", "")
        for q in (
            json.loads(ln)
            for ln in (root / "queries.jsonl").read_text("utf-8").splitlines()
            if ln.strip()
        )
    }
    corpus: dict[str, str] = {}
    corpus_path = root / "corpus.jsonl"
    if corpus_path.exists():
        for ln in corpus_path.read_text("utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                corpus[str(d["_id"])] = (d.get("title", "") + "\n" + d.get("text", "")).strip()
    qrels_dir = root / "qrels"
    qrel_file = next(
        iter(sorted(qrels_dir.glob("test*.tsv")) or sorted(qrels_dir.glob("*.tsv"))), None
    )
    if qrel_file is None:
        raise DatasetError(f"BEIR directory {root} has no qrels/*.tsv")
    rel: dict[str, dict[str, float]] = {}
    for row in _parse_csv(qrel_file.read_text("utf-8"), "\t"):
        qid = str(row.get("query-id") or row.get("query_id"))
        cid = str(row.get("corpus-id") or row.get("corpus_id"))
        score = float(row.get("score") or 1)
        if score > 0:
            rel.setdefault(qid, {})[cid] = score
    return [
        {
            "id": qid,
            "user_input": queries.get(qid, ""),
            "reference_context_ids": list(r),
            "relevance": r,
            "reference_contexts": [corpus[c] for c in r if c in corpus] or None,
        }
        for qid, r in rel.items()
    ]


def _load_path(path: Path, fmt: str | None) -> list[dict[str, Any]]:
    if path.is_dir():
        if (path / "queries.jsonl").exists():
            return _load_beir(path)
        rows: list[dict[str, Any]] = []
        for child in sorted(path.iterdir()):
            if child.is_file() and child.suffix.lower() in _SUFFIXES:
                rows.extend(_load_path(child, None))
        return rows
    suffix = (fmt or path.suffix.lstrip(".")).lower()
    if suffix in ("xlsx", "xlsm", "xls"):
        try:
            import openpyxl
        except ImportError as exc:
            raise ImportError(
                "Excel datasets need openpyxl: pip install ractogateway[rag-excel]"
            ) from exc
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        it = ws.iter_rows(values_only=True)
        header = [str(h) for h in next(it)]
        return [dict(zip(header, r, strict=False)) for r in it if any(c is not None for c in r)]
    if suffix == "parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("Parquet datasets need pandas + pyarrow") from exc
        return list(pd.read_parquet(path).to_dict(orient="records"))
    text = path.read_text(encoding="utf-8-sig")
    return load_records_from_text(text, suffix)


_SUFFIXES = {
    ".json",
    ".jsonl",
    ".ndjson",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".txt",
    ".md",
    ".xlsx",
    ".parquet",
}


def load_records_from_text(text: str, fmt: str | None = None) -> list[dict[str, Any]]:
    """Parse *text* in the given (or sniffed) format into raw records."""
    fmt = (fmt or "").lower()
    stripped = text.strip()
    if not stripped:
        return []
    if fmt in ("json", "jsonl", "ndjson") or (not fmt and stripped[0] in "[{"):
        return _parse_json_text(stripped)
    if fmt in ("yaml", "yml"):
        try:
            yaml: Any = importlib.import_module("yaml")
        except ImportError as exc:
            raise ImportError("YAML datasets need PyYAML: pip install pyyaml") from exc
        return _records_from_obj(yaml.safe_load(stripped))
    if fmt in ("csv", "tsv"):
        return _parse_csv(stripped, "\t" if fmt == "tsv" else None)
    if fmt == "md" or not fmt:
        table = _parse_markdown_table(stripped)
        if table is not None:
            return table
    if not fmt:
        first = stripped.splitlines()[0]
        if any(_norm_key(c) in _ALIAS_INDEX for c in re.split(r"[,\t;|]", first)) and re.search(
            r"[,\t;|]", first
        ):
            return _parse_csv(stripped)
    return _parse_plain_text(stripped)


def _read_records(source: Any, fmt: str | None) -> list[Any]:
    """Records from anything that is not a path: text, bytes, a DataFrame or objects."""
    if isinstance(source, (bytes, bytearray)):
        return load_records_from_text(source.decode("utf-8-sig"), fmt)
    if isinstance(source, str):
        return load_records_from_text(source, fmt)
    if hasattr(source, "to_dict") and hasattr(source, "columns"):  # pandas
        return list(source.to_dict(orient="records"))
    if hasattr(source, "to_dicts"):  # polars
        return list(source.to_dicts())
    if hasattr(source, "column_names") and hasattr(source, "to_list"):  # HF datasets
        return list(source.to_list())
    if isinstance(source, GoldenSample):
        return [source]
    if isinstance(source, (Mapping, Sequence)):
        return _records_from_obj(source)
    raise DatasetError(f"Cannot load a golden dataset from {type(source).__name__}")


def _make_ids_unique(samples: list[GoldenSample]) -> None:
    seen: set[str | None] = set()
    for i, s in enumerate(samples):
        if s.id in seen:
            s.id = f"{s.id}#{i}"
        seen.add(s.id)


class GoldenDataset(BaseModel):
    """An ordered collection of :class:`GoldenSample`."""

    name: str = "golden"
    samples: list[GoldenSample] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[GoldenSample]:  # type: ignore[override]
        return iter(self.samples)

    def __getitem__(self, i: int) -> GoldenSample:
        return self.samples[i]

    @classmethod
    def load(
        cls,
        source: Any,
        *,
        format: str | None = None,
        field_map: Mapping[str, str] | None = None,
        name: str | None = None,
    ) -> GoldenDataset:
        """Load a golden dataset from a path, raw string, records or a DataFrame."""
        if isinstance(source, GoldenDataset):
            return source
        if isinstance(source, Path) or (isinstance(source, str) and _looks_like_path(source)):
            path = Path(source)
            records = _load_path(path, format)
            label = name or path.stem
        else:
            records = _read_records(source, format)
            label = name or "golden"
        samples = [
            r if isinstance(r, GoldenSample) else normalise_record(r, field_map=field_map, index=i)
            for i, r in enumerate(records)
        ]
        if not samples:
            raise DatasetError("Golden dataset is empty")
        _make_ids_unique(samples)
        return cls(name=label, samples=samples)

    def filter(self, *fields: str) -> GoldenDataset:
        """Keep only samples that have every field in *fields*."""
        keep = [
            s
            for s in self.samples
            if all(getattr(s, f, None) not in (None, "", []) for f in fields)
        ]
        return GoldenDataset(name=self.name, samples=keep)

    def to_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(
            "\n".join(s.model_dump_json(exclude_none=True) for s in self.samples) + "\n",
            encoding="utf-8",
        )
        return target
