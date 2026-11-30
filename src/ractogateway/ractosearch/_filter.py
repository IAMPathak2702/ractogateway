"""Meilisearch-compatible filter expression parser.

Supported grammar (keywords are case-insensitive)::

    expr      := or_expr
    or_expr   := and_expr ("OR" and_expr)*
    and_expr  := not_expr ("AND" not_expr)*
    not_expr  := "NOT" not_expr | primary
    primary   := "(" expr ")" | geo | condition
    condition := attr ("=" | "!=" | ">" | ">=" | "<" | "<=") value
               | attr value "TO" value
               | attr ["NOT"] "IN" "[" value ("," value)* "]"
               | attr ["NOT"] "EXISTS"
               | attr "IS" ["NOT"] ("NULL" | "EMPTY")
               | attr ["NOT"] "CONTAINS" value
               | attr ["NOT"] "STARTS" "WITH" value
    geo       := "_geoRadius" "(" lat "," lng "," meters ")"
               | "_geoBoundingBox" "(" "[" lat "," lng "]" "," "[" lat "," lng "]" ")"

The array form ``["a = 1", ["b = 2", "c = 3"]]`` means ``a = 1 AND (b = 2 OR c = 3)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ractogateway.ractosearch._models import FilterError

CompareOp = Literal["=", "!=", ">", ">=", "<", "<="]


@dataclass(frozen=True)
class Compare:
    attr: str
    op: CompareOp
    value: str


@dataclass(frozen=True)
class Range:
    attr: str
    low: str
    high: str


@dataclass(frozen=True)
class In:
    attr: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class Exists:
    attr: str


@dataclass(frozen=True)
class IsNull:
    attr: str


@dataclass(frozen=True)
class IsEmpty:
    attr: str


@dataclass(frozen=True)
class Contains:
    attr: str
    value: str


@dataclass(frozen=True)
class StartsWith:
    attr: str
    value: str


@dataclass(frozen=True)
class GeoRadius:
    lat: float
    lng: float
    meters: float


@dataclass(frozen=True)
class GeoBox:
    top_lat: float
    right_lng: float
    bottom_lat: float
    left_lng: float


@dataclass(frozen=True)
class Not:
    child: FilterNode


@dataclass(frozen=True)
class And:
    children: tuple[FilterNode, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Or:
    children: tuple[FilterNode, ...] = field(default_factory=tuple)


FilterNode = (
    Compare
    | Range
    | In
    | Exists
    | IsNull
    | IsEmpty
    | Contains
    | StartsWith
    | GeoRadius
    | GeoBox
    | Not
    | And
    | Or
)

FilterInput = str | list[str | list[str]] | None

_SPECIAL = set("()[],")
_OPS = ("!=", ">=", "<=", "=", ">", "<")


@dataclass(frozen=True)
class _Tok:
    kind: Literal["word", "str", "op", "punct"]
    text: str
    pos: int


def _tokenize(src: str) -> list[_Tok]:
    toks: list[_Tok] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch in _SPECIAL:
            toks.append(_Tok("punct", ch, i))
            i += 1
            continue
        if ch in "\"'":
            quote, start, i = ch, i, i + 1
            buf: list[str] = []
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(src[i])
                i += 1
            if i >= n:
                raise FilterError(f"Unterminated string starting at position {start}: {src!r}")
            i += 1
            toks.append(_Tok("str", "".join(buf), start))
            continue
        op = next((o for o in _OPS if src.startswith(o, i)), None)
        if op is not None:
            toks.append(_Tok("op", op, i))
            i += len(op)
            continue
        start = i
        while (
            i < n and not src[i].isspace() and src[i] not in _SPECIAL and src[i] not in "\"'=!<>"
        ):
            i += 1
        toks.append(_Tok("word", src[start:i], start))
    return toks


class _Parser:
    def __init__(self, src: str) -> None:
        self.src = src
        self.toks = _tokenize(src)
        self.i = 0

    # ── helpers ──────────────────────────────────────────────────────────
    def _peek(self, offset: int = 0) -> _Tok | None:
        j = self.i + offset
        return self.toks[j] if j < len(self.toks) else None

    def _next(self) -> _Tok:
        tok = self._peek()
        if tok is None:
            raise FilterError(f"Unexpected end of filter: {self.src!r}")
        self.i += 1
        return tok

    def _is_kw(self, kw: str, offset: int = 0) -> bool:
        tok = self._peek(offset)
        return tok is not None and tok.kind == "word" and tok.text.upper() == kw

    def _expect_punct(self, ch: str) -> None:
        tok = self._next()
        if tok.kind != "punct" or tok.text != ch:
            raise FilterError(f"Expected {ch!r} at position {tok.pos} in filter {self.src!r}")

    def _expect_kw(self, kw: str) -> None:
        if not self._is_kw(kw):
            tok = self._peek()
            where = tok.pos if tok else len(self.src)
            raise FilterError(f"Expected {kw} at position {where} in filter {self.src!r}")
        self.i += 1

    def _value(self) -> str:
        tok = self._next()
        if tok.kind not in ("word", "str"):
            raise FilterError(f"Expected a value at position {tok.pos} in filter {self.src!r}")
        return tok.text

    def _number(self) -> float:
        raw = self._value()
        try:
            return float(raw)
        except ValueError as exc:
            raise FilterError(f"Expected a number, got {raw!r} in filter {self.src!r}") from exc

    # ── grammar ──────────────────────────────────────────────────────────
    def parse(self) -> FilterNode:
        if not self.toks:
            raise FilterError("Empty filter expression")
        node = self._or()
        if self._peek() is not None:
            tok = self._next()
            raise FilterError(
                f"Unexpected token {tok.text!r} at position {tok.pos} in filter {self.src!r}"
            )
        return node

    def _or(self) -> FilterNode:
        parts = [self._and()]
        while self._is_kw("OR"):
            self.i += 1
            parts.append(self._and())
        return parts[0] if len(parts) == 1 else Or(tuple(parts))

    def _and(self) -> FilterNode:
        parts = [self._not()]
        while self._is_kw("AND"):
            self.i += 1
            parts.append(self._not())
        return parts[0] if len(parts) == 1 else And(tuple(parts))

    def _not(self) -> FilterNode:
        if self._is_kw("NOT"):
            self.i += 1
            return Not(self._not())
        return self._primary()

    def _primary(self) -> FilterNode:
        tok = self._peek()
        if tok is not None and tok.kind == "punct" and tok.text == "(":
            self.i += 1
            node = self._or()
            self._expect_punct(")")
            return node
        if tok is not None and tok.kind == "word":
            low = tok.text.lower()
            if low == "_georadius":
                return self._geo_radius()
            if low == "_geoboundingbox":
                return self._geo_box()
        return self._condition()

    def _geo_radius(self) -> FilterNode:
        self.i += 1
        self._expect_punct("(")
        lat = self._number()
        self._expect_punct(",")
        lng = self._number()
        self._expect_punct(",")
        meters = self._number()
        self._expect_punct(")")
        return GeoRadius(lat, lng, meters)

    def _geo_point(self) -> tuple[float, float]:
        self._expect_punct("[")
        lat = self._number()
        self._expect_punct(",")
        lng = self._number()
        self._expect_punct("]")
        return lat, lng

    def _geo_box(self) -> FilterNode:
        self.i += 1
        self._expect_punct("(")
        top_lat, right_lng = self._geo_point()
        self._expect_punct(",")
        bottom_lat, left_lng = self._geo_point()
        self._expect_punct(")")
        return GeoBox(top_lat, right_lng, bottom_lat, left_lng)

    def _condition(self) -> FilterNode:
        attr = self._value()
        tok = self._peek()
        if tok is None:
            raise FilterError(f"Incomplete condition on {attr!r} in filter {self.src!r}")
        if tok.kind == "op":
            self.i += 1
            op: CompareOp = tok.text  # type: ignore[assignment]
            return Compare(attr, op, self._value())

        negate = False
        if self._is_kw("NOT"):
            negate = True
            self.i += 1
        node = self._keyword_condition(attr, negate_allowed=negate)
        return Not(node) if negate else node

    def _keyword_condition(self, attr: str, *, negate_allowed: bool) -> FilterNode:
        if self._is_kw("IN"):
            self.i += 1
            self._expect_punct("[")
            values = [self._value()]
            while self._peek() is not None and self._peek().text == ",":  # type: ignore[union-attr]
                self.i += 1
                values.append(self._value())
            self._expect_punct("]")
            return In(attr, tuple(values))
        if self._is_kw("EXISTS"):
            self.i += 1
            return Exists(attr)
        if self._is_kw("CONTAINS"):
            self.i += 1
            return Contains(attr, self._value())
        if self._is_kw("STARTS"):
            self.i += 1
            self._expect_kw("WITH")
            return StartsWith(attr, self._value())
        if self._is_kw("IS") and not negate_allowed:
            self.i += 1
            neg = False
            if self._is_kw("NOT"):
                neg = True
                self.i += 1
            if self._is_kw("NULL"):
                self.i += 1
                node: FilterNode = IsNull(attr)
            elif self._is_kw("EMPTY"):
                self.i += 1
                node = IsEmpty(attr)
            else:
                raise FilterError(f"Expected NULL or EMPTY after IS in filter {self.src!r}")
            return Not(node) if neg else node
        if not negate_allowed:
            low = self._value()
            self._expect_kw("TO")
            return Range(attr, low, self._value())
        raise FilterError(
            f"Expected IN, EXISTS, CONTAINS or STARTS WITH after NOT in filter {self.src!r}"
        )


def parse_filter(filter_: FilterInput) -> FilterNode | None:
    """Parse a filter string or Meilisearch array form into an AST."""
    if filter_ is None:
        return None
    if isinstance(filter_, str):
        return _Parser(filter_).parse() if filter_.strip() else None
    parts: list[FilterNode] = []
    for item in filter_:
        if isinstance(item, str):
            node = parse_filter(item)
            if node is not None:
                parts.append(node)
        else:
            ors = [n for n in (parse_filter(s) for s in item) if n is not None]
            if ors:
                parts.append(ors[0] if len(ors) == 1 else Or(tuple(ors)))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else And(tuple(parts))


def filter_attributes(node: FilterNode) -> set[str]:
    """Return every attribute name referenced by *node* (``_geo`` for geo nodes)."""
    if isinstance(node, (And, Or)):
        out: set[str] = set()
        for child in node.children:
            out |= filter_attributes(child)
        return out
    if isinstance(node, Not):
        return filter_attributes(node.child)
    if isinstance(node, (GeoRadius, GeoBox)):
        return {"_geo"}
    return {node.attr}
