"""Deterministic output checks: JSON validity, schema compliance (partial credit), JSON
field match, regex / contains / length checks and conciseness."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation._errors import DatasetError, JudgeError
from ractogateway.evaluation._judge import extract_json
from ractogateway.evaluation._text import split_sentences
from ractogateway.evaluation.llm._jsonschema import validate_json_schema

_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_json_output(text: str, *, strict: bool = False) -> tuple[bool, Any, str | None]:
    """``(ok, value, error)``.  Code fences are always stripped; ``strict=False`` also
    tolerates leading / trailing prose around the first JSON value."""
    body = text.strip()
    m = _FENCE.match(body)
    if m:
        body = m.group(1)
    try:
        return True, json.loads(body), None
    except json.JSONDecodeError as exc:
        if strict:
            return False, None, f"{exc.msg} at line {exc.lineno} col {exc.colno}"
    try:
        return True, extract_json(body), None
    except JudgeError as exc:
        return False, None, str(exc)


class JSONValidity(BaseMetric):
    """1.0 when the response parses as JSON (fences stripped; ``strict`` forbids prose)."""

    name = "json_validity"

    def __init__(self, *, strict: bool = False, threshold: float | None = 1.0) -> None:
        super().__init__(threshold=threshold)
        self.strict = strict

    def _score(self, sample: GoldenSample) -> MetricResult:
        ok, _, err = parse_json_output(sample.response or "", strict=self.strict)
        return self.result(float(ok), reason=err or "valid JSON")


Schema = type[BaseModel] | Mapping[str, Any]


FieldReport = tuple[float, dict[str, list[str]]]


def _not_an_object(value: Any) -> FieldReport:
    return 0.0, {"$": [f"expected object, got {type(value).__name__}"]}


def _model_field_report(value: Any, model: type[BaseModel]) -> FieldReport:
    if not isinstance(value, Mapping):
        return _not_an_object(value)
    try:
        model.model_validate(value)
        return 1.0, {}
    except ValidationError as exc:
        errors: dict[str, list[str]] = {}
        for e in exc.errors():
            loc = e.get("loc", ())
            key = str(loc[0]) if loc else "$"
            errors.setdefault(key, []).append(f"{'.'.join(str(p) for p in loc)}: {e['msg']}")
    names = [f.alias or n for n, f in model.model_fields.items()]
    bad_known = sum(1 for k in errors if k in names)
    total = len(names) + len(errors) - bad_known  # unknown keys count as extra fields
    return (len(names) - bad_known) / total if total else 0.0, errors


def _json_field_report(value: Any, schema: Mapping[str, Any]) -> FieldReport:
    props: Mapping[str, Any] = schema.get("properties") or {}
    if schema.get("type") != "object" and not props:
        errs = validate_json_schema(value, schema)
        return (0.0, {"$": errs}) if errs else (1.0, {})
    if not isinstance(value, Mapping):
        return _not_an_object(value)
    required = set(schema.get("required") or [])
    errors: dict[str, list[str]] = {}
    for name, sub in props.items():
        if name in value:
            errs = validate_json_schema(value[name], sub, path=f"$.{name}", root=schema)
            if errs:
                errors[name] = errs
        elif name in required:
            errors[name] = [f"$.{name}: required property missing"]
    extra = [k for k in value if k not in props]
    if schema.get("additionalProperties") is not False:
        extra = []
    for k in extra:
        errors[k] = [f"$.{k}: unexpected property"]
    total = len(props) + len(extra)
    return ((total - len(errors)) / total if total else 1.0), errors


def schema_field_report(value: Any, schema: Schema) -> FieldReport:
    """Fraction of schema fields that are valid + errors per field (``"$"`` = root)."""
    if isinstance(schema, type):
        return _model_field_report(value, schema)
    return _json_field_report(value, schema)


class SchemaCompliance(BaseMetric):
    """Parse the response as JSON and validate it against a Pydantic model or JSON
    schema (constructor or ``sample.metadata["schema"]``).  Partial credit: the share
    of schema fields that are valid (unexpected keys count as invalid fields)."""

    name = "schema_compliance"

    def __init__(self, schema: Schema | None = None, *, threshold: float | None = 1.0) -> None:
        super().__init__(threshold=threshold)
        self.schema = schema

    def _score(self, sample: GoldenSample) -> MetricResult:
        schema = self.schema or sample.metadata.get("schema") or sample.metadata.get("json_schema")
        if schema is None:
            raise DatasetError("SchemaCompliance needs schema= or metadata['schema']")
        ok, value, err = parse_json_output(sample.response or "")
        if not ok:
            return self.result(0.0, reason=f"not JSON: {err}", parse_error=err)
        score, errors = schema_field_report(value, schema)
        return self.result(
            score,
            reason="valid" if not errors else f"{len(errors)} invalid field(s)",
            errors=errors,
        )


class JSONFieldMatch(BaseMetric):
    """openevals-style JSON match of the response against the reference JSON.

    Each reference key (minus ``exclude_keys``) is compared with type-tolerant deep
    equality; ``aggregator="average"`` gives the share of matching keys, ``"all"``
    gives 1 only if every key matches.
    """

    name = "json_field_match"

    def __init__(
        self,
        *,
        aggregator: str = "average",
        exclude_keys: Iterable[str] = (),
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        if aggregator not in ("average", "all"):
            raise ValueError("aggregator must be 'average' or 'all'")
        self.aggregator = aggregator
        self.exclude = set(exclude_keys)

    def _score(self, sample: GoldenSample) -> MetricResult:
        from ractogateway.evaluation.agent._matching import DEFAULT_NORMALIZER

        sample.require("reference")
        ok_r, ref, err_r = parse_json_output(sample.reference or "")
        if not ok_r or not isinstance(ref, Mapping):
            raise DatasetError(f"Reference is not a JSON object: {err_r}")
        ok, value, err = parse_json_output(sample.response or "")
        if not ok or not isinstance(value, Mapping):
            return self.result(0.0, reason=f"response is not a JSON object: {err}")
        keys = [k for k in ref if k not in self.exclude]
        if not keys:
            return self.result(None, reason="no reference keys to compare")
        per = {k: k in value and DEFAULT_NORMALIZER.equal(value[k], ref[k]) for k in keys}
        n_ok = sum(per.values())
        score = n_ok / len(keys) if self.aggregator == "average" else float(n_ok == len(keys))
        return self.result(score, reason=f"{n_ok}/{len(keys)} keys match", keys=per)


def _items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


class ContainsAll(BaseMetric):
    """Share of required strings present (``items=`` or ``metadata["must_contain"]``)."""

    name = "contains_all"

    def __init__(
        self,
        items: Sequence[str] | None = None,
        *,
        case_sensitive: bool = False,
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        self.items = list(items) if items is not None else None
        self.case_sensitive = case_sensitive

    def _norm(self, s: str) -> str:
        return s if self.case_sensitive else s.casefold()

    def _needles(self, sample: GoldenSample, key: str) -> list[str]:
        needles = self.items if self.items is not None else _items(sample.metadata.get(key))
        if not needles:
            raise DatasetError(f"{type(self).__name__} needs items= or metadata[{key!r}]")
        return needles

    def _score(self, sample: GoldenSample) -> MetricResult:
        text = self._norm(sample.response or "")
        needles = self._needles(sample, "must_contain")
        missing = [n for n in needles if self._norm(n) not in text]
        return self.result(
            (len(needles) - len(missing)) / len(needles),
            reason=f"missing: {missing}" if missing else "all present",
            missing=missing,
        )


class ContainsAny(ContainsAll):
    """1.0 if at least one string is present (``items=`` or ``metadata["contains_any"]``)."""

    name = "contains_any"

    def _score(self, sample: GoldenSample) -> MetricResult:
        text = self._norm(sample.response or "")
        needles = self._needles(sample, "contains_any")
        hits = [n for n in needles if self._norm(n) in text]
        return self.result(float(bool(hits)), reason=f"found: {hits}" if hits else "none found")


class RegexMatch(BaseMetric):
    """1.0 when the response matches ``pattern`` (or ``metadata["regex"]``).
    ``mode="search"`` (anywhere) or ``"fullmatch"``."""

    name = "regex_match"

    def __init__(
        self,
        pattern: str | None = None,
        *,
        mode: str = "search",
        flags: int = 0,
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        if mode not in ("search", "fullmatch", "match"):
            raise ValueError("mode must be search, match or fullmatch")
        self.pattern = pattern
        self.mode = mode
        self.flags = flags

    def _score(self, sample: GoldenSample) -> MetricResult:
        pattern = self.pattern or sample.metadata.get("regex")
        if not pattern:
            raise DatasetError("RegexMatch needs pattern= or metadata['regex']")
        rx = re.compile(str(pattern), self.flags)
        text = (
            (sample.response or "").strip() if self.mode == "fullmatch" else sample.response or ""
        )
        m = getattr(rx, self.mode)(text)
        return self.result(float(m is not None), reason=f"{self.mode} {pattern!r}")


def text_length(text: str, unit: str) -> int:
    if unit == "chars":
        return len(text)
    if unit == "words":
        return len(text.split())
    if unit == "sentences":
        return len(split_sentences(text))
    if unit == "tokens":  # same len//4 heuristic as ractogateway.truncation
        return (len(text) + 3) // 4
    raise ValueError("unit must be chars, words, sentences or tokens")


class LengthWithin(BaseMetric):
    """1.0 when ``min_length <= len(response) <= max_length`` in ``unit``."""

    name = "length_within"

    def __init__(
        self,
        min_length: int | None = None,
        max_length: int | None = None,
        *,
        unit: str = "words",
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        if min_length is None and max_length is None:
            raise ValueError("LengthWithin needs min_length and/or max_length")
        text_length("", unit)
        self.min_length, self.max_length, self.unit = min_length, max_length, unit

    def _score(self, sample: GoldenSample) -> MetricResult:
        n = text_length(sample.response or "", self.unit)
        ok = (self.min_length is None or n >= self.min_length) and (
            self.max_length is None or n <= self.max_length
        )
        return self.result(float(ok), reason=f"{n} {self.unit}", length=n)


class Conciseness(BaseMetric):
    """``min(1, target / len(response))`` in words, where *target* is the reference
    length (or ``target_words``).  ``details["verbosity_ratio"] = len / target``."""

    name = "conciseness"

    def __init__(self, *, target_words: int | None = None, threshold: float | None = 0.5) -> None:
        super().__init__(threshold=threshold)
        self.target_words = target_words

    def _score(self, sample: GoldenSample) -> MetricResult:
        n = len((sample.response or "").split())
        target = self.target_words
        if target is None:
            if not sample.reference:
                raise DatasetError("Conciseness needs a reference or target_words=")
            target = len(sample.reference.split())
        if n == 0:
            return self.result(None, reason="empty response")
        ratio = n / target if target else float("inf")
        return self.result(
            min(1.0, target / n),
            reason=f"{n} words vs target {target}",
            verbosity_ratio=ratio if target else None,
            words=n,
        )
