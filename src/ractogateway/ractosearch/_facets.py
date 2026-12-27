"""Facet index and filter evaluation.

Layout follows Meilisearch's ``facet_id_string_docids`` / ``facet_id_f64_docids``
databases:

* string facets: ``normalised value -> doc set``
* number facets: ``value -> doc set`` plus a **level tree** — level 0 holds one
  set per distinct value in sorted order and level *L* holds the union of
  ``GROUP`` consecutive level *L-1* sets.  A range filter ``price 10 TO 500``
  then unions ``O(GROUP * levels)`` sets instead of one set per distinct price.
* ``exists`` / ``null`` / ``empty`` sets per attribute for ``EXISTS``,
  ``IS NULL`` and ``IS EMPTY``.

Every filter evaluates to a doc set; ``AND`` / ``OR`` / ``NOT`` become set
intersection / union / difference against the live-document universe.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Any

from ractogateway.ractosearch import _filter as flt
from ractogateway.ractosearch._bitset import intersect_all, union_all
from ractogateway.ractosearch._document import EMPTY
from ractogateway.ractosearch._models import FilterError
from ractogateway.ractosearch._text import normalize_word

GROUP = 8
_EARTH_RADIUS_M = 6_371_008.8


def normalize_facet(value: str) -> str:
    return normalize_word(value.strip())


def number_or_none(raw: str) -> float | None:
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def facet_label(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class AttributeFacets:
    """All facet structures for one attribute."""

    def __init__(self, cls: type[Any]) -> None:
        self._cls = cls
        self.strings: dict[str, Any] = {}
        self.labels: dict[str, str] = {}
        self.numbers: dict[float, Any] = {}
        self.exists: Any = cls()
        self.null: Any = cls()
        self.empty: Any = cls()
        self._keys: list[float] = []
        self._levels: list[list[Any]] = []
        self._dirty = False

    # ── indexing (batched) ───────────────────────────────────────────────
    def add_batch(self, rows: list[tuple[int, list[Any]]]) -> None:
        strings: dict[str, list[int]] = defaultdict(list)
        numbers: dict[float, list[int]] = defaultdict(list)
        exists: list[int] = []
        null: list[int] = []
        empty: list[int] = []
        for doc, values in rows:
            exists.append(doc)
            for v in values:
                if v is EMPTY:
                    empty.append(doc)
                elif v is None:
                    null.append(doc)
                elif isinstance(v, bool):
                    strings["true" if v else "false"].append(doc)
                elif isinstance(v, (int, float)):
                    if math.isfinite(v):
                        numbers[float(v)].append(doc)
                else:
                    raw = str(v)
                    key = normalize_facet(raw)
                    strings[key].append(doc)
                    self.labels.setdefault(key, raw)
        for key, ids in strings.items():
            self._merge(self.strings, key, ids)
        for num, ids in numbers.items():
            self._merge(self.numbers, num, ids)
        if numbers:
            self._dirty = True
        self.exists.update(exists)
        self.null.update(null)
        self.empty.update(empty)

    def _merge(self, store: dict[Any, Any], key: Any, ids: list[int]) -> None:
        cur = store.get(key)
        if cur is None:
            store[key] = self._cls(ids)
        else:
            cur.update(ids)

    # ── number level tree ────────────────────────────────────────────────
    def _ensure_levels(self) -> None:
        if not self._dirty and self._levels:
            return
        self._keys = sorted(self.numbers)
        level = [self.numbers[k] for k in self._keys]
        self._levels = [level]
        while len(level) > GROUP:
            level = [
                union_all(self._cls, level[i : i + GROUP]) for i in range(0, len(level), GROUP)
            ]
            self._levels.append(level)
        self._dirty = False

    def number_range(
        self, low: float | None, high: float | None, *, low_incl: bool, high_incl: bool
    ) -> Any:
        self._ensure_levels()
        keys = self._keys
        a = 0 if low is None else (bisect_left(keys, low) if low_incl else bisect_right(keys, low))
        b = (
            len(keys)
            if high is None
            else (bisect_right(keys, high) if high_incl else bisect_left(keys, high))
        )
        parts: list[Any] = []
        lvl = 0
        while a < b:
            level = self._levels[lvl]
            if lvl + 1 == len(self._levels):
                parts.extend(level[a:b])
                break
            while a < b and a % GROUP:
                parts.append(level[a])
                a += 1
            while a < b and b % GROUP:
                b -= 1
                parts.append(level[b])
            a //= GROUP
            b //= GROUP
            lvl += 1
        return union_all(self._cls, parts)

    def sorted_numbers(self) -> list[float]:
        self._ensure_levels()
        return self._keys

    def equal(self, raw: str) -> Any:
        parts = []
        s = self.strings.get(normalize_facet(raw))
        if s is not None:
            parts.append(s)
        num = number_or_none(raw)
        if num is not None and num in self.numbers:
            parts.append(self.numbers[num])
        return union_all(self._cls, parts)


class FacetIndex:
    """Facets for every filterable attribute + the geo point store."""

    def __init__(self, cls: type[Any]) -> None:
        self._cls = cls
        self.attrs: dict[str, AttributeFacets] = {}
        self.geo: dict[int, tuple[float, float]] = {}

    def attribute(self, name: str) -> AttributeFacets:
        facets = self.attrs.get(name)
        if facets is None:
            facets = AttributeFacets(self._cls)
            self.attrs[name] = facets
        return facets

    # ── evaluation ───────────────────────────────────────────────────────
    def evaluate(self, node: flt.FilterNode, universe: Any, is_filterable: Any) -> Any:
        """Evaluate *node* to a doc set (always a subset of *universe*)."""
        return self._eval(node, universe, is_filterable) & universe

    def _facet(self, attr: str, is_filterable: Any) -> AttributeFacets:
        if not is_filterable(attr):
            raise FilterError(
                f"Attribute {attr!r} is not filterable. Add it to "
                "settings.filterable_attributes first."
            )
        return self.attrs.get(attr) or AttributeFacets(self._cls)

    def _eval(self, node: flt.FilterNode, universe: Any, is_filterable: Any) -> Any:
        """Boolean and geo nodes; everything else tests one attribute."""
        if isinstance(node, (flt.And, flt.Or)):
            combine = intersect_all if isinstance(node, flt.And) else union_all
            return combine(
                self._cls, [self._eval(c, universe, is_filterable) for c in node.children]
            )
        if isinstance(node, flt.Not):
            return universe - self._eval(node.child, universe, is_filterable)
        if isinstance(node, (flt.GeoRadius, flt.GeoBox)):
            if not is_filterable("_geo"):
                raise FilterError(
                    "Add '_geo' to settings.filterable_attributes to use geo filters."
                )
            return self._cls(self._geo_ids(node))
        facet = self._facet(node.attr, is_filterable)
        if isinstance(node, flt.Compare):
            return self._compare(node, facet, universe)
        if isinstance(node, (flt.Exists, flt.IsNull, flt.IsEmpty)):
            return self._presence(node, facet)
        return self._match(node, facet)

    @staticmethod
    def _compare(node: flt.Compare, facet: AttributeFacets, universe: Any) -> Any:
        if node.op == "=":
            return facet.equal(node.value)
        if node.op == "!=":
            return universe - facet.equal(node.value)
        num = number_or_none(node.value)
        if num is None:
            raise FilterError(
                f"Operator {node.op!r} on {node.attr!r} needs a number, got {node.value!r}"
            )
        if node.op in (">", ">="):
            return facet.number_range(num, None, low_incl=node.op == ">=", high_incl=True)
        return facet.number_range(None, num, low_incl=True, high_incl=node.op == "<=")

    @staticmethod
    def _presence(node: flt.Exists | flt.IsNull | flt.IsEmpty, facet: AttributeFacets) -> Any:
        if isinstance(node, flt.Exists):
            return facet.exists
        return facet.null if isinstance(node, flt.IsNull) else facet.empty

    def _match(
        self, node: flt.Range | flt.In | flt.Contains | flt.StartsWith, facet: AttributeFacets
    ) -> Any:
        if isinstance(node, flt.Range):
            low, high = number_or_none(node.low), number_or_none(node.high)
            if low is None or high is None:
                raise FilterError(f"TO range on {node.attr!r} needs numbers")
            return facet.number_range(low, high, low_incl=True, high_incl=True)
        if isinstance(node, flt.In):
            return union_all(self._cls, [facet.equal(v) for v in node.values])
        needle = normalize_facet(node.value)
        if isinstance(node, flt.Contains):
            matches = [s for k, s in facet.strings.items() if needle in k]
        else:
            matches = [s for k, s in facet.strings.items() if k.startswith(needle)]
        return union_all(self._cls, matches)

    def _geo_ids(self, node: flt.GeoRadius | flt.GeoBox) -> list[int]:
        if isinstance(node, flt.GeoRadius):
            return [
                d
                for d, (lat, lng) in self.geo.items()
                if haversine_m(node.lat, node.lng, lat, lng) <= node.meters
            ]
        crosses = node.left_lng > node.right_lng
        out = []
        for d, (lat, lng) in self.geo.items():
            if not node.bottom_lat <= lat <= node.top_lat:
                continue
            in_lng = (
                (lng >= node.left_lng or lng <= node.right_lng)
                if crosses
                else node.left_lng <= lng <= node.right_lng
            )
            if in_lng:
                out.append(d)
        return out


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dl = math.radians(lng2 - lng1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * _EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))
