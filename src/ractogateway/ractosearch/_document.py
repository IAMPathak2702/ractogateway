"""Document helpers: flattening nested JSON, path lookup, embedding templates."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: Leaf marker for ``[]`` / ``{}`` / ``""`` values (``IS EMPTY``).
EMPTY: Any = type("_Empty", (), {"__repr__": lambda self: "EMPTY"})()

_TEMPLATE_RE = re.compile(r"\{\{\s*doc\.([A-Za-z0-9_.\-]+)\s*\}\}")


def flatten(doc: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Flatten nested objects to dotted paths, Meilisearch style.

    ``{"author": {"name": "Ann"}, "tags": ["a", "b"]}`` ->
    ``{"author": [], "author.name": ["Ann"], "tags": ["a", "b"]}``.
    Objects inside arrays are flattened too, so ``reviews.score`` collects the
    score of every review.  ``_vectors`` is never flattened.
    """
    out: dict[str, list[Any]] = {}
    for key, value in doc.items():
        if key == "_vectors":
            continue
        _flatten_value(str(key), value, out)
    return out


def _flatten_value(path: str, value: Any, out: dict[str, list[Any]]) -> None:
    if isinstance(value, Mapping):
        leaves = out.setdefault(path, [])
        if not value:
            leaves.append(EMPTY)
        for key, sub in value.items():
            _flatten_value(f"{path}.{key}", sub, out)
    elif isinstance(value, (list, tuple)):
        leaves = out.setdefault(path, [])
        if not value:
            leaves.append(EMPTY)
        for item in value:
            if isinstance(item, Mapping):
                for key, sub in item.items():
                    _flatten_value(f"{path}.{key}", sub, out)
            elif isinstance(item, (list, tuple)):
                _flatten_value(path, item, out)
            else:
                leaves.append(item)
    else:
        out.setdefault(path, []).append(EMPTY if value == "" else value)


def path_matches(path: str, patterns: set[str]) -> bool:
    """``True`` if *path* or one of its parent objects is in *patterns* (or ``*``)."""
    if "*" in patterns or path in patterns:
        return True
    while "." in path:
        path = path.rsplit(".", 1)[0]
        if path in patterns:
            return True
    return False


def get_path(doc: Mapping[str, Any], path: str) -> Any:
    """Fetch a dotted path; returns ``None`` when absent."""
    cur: Any = doc
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(_as_text(v) for v in value)
    if isinstance(value, Mapping):
        return ", ".join(f"{k}: {_as_text(v)}" for k, v in value.items())
    return str(value)


def render_template(template: str | None, doc: Mapping[str, Any]) -> str:
    """Render a Liquid-style ``{{doc.field}}`` template (Meilisearch syntax subset).

    Without a template every top-level field except ``_vectors`` is rendered as
    ``"field: value"`` lines, which works well for most embedding models.
    """
    if template is None:
        return "\n".join(
            f"{k}: {_as_text(v)}"
            for k, v in doc.items()
            if k != "_vectors" and v not in (None, "")
        )
    return _TEMPLATE_RE.sub(lambda m: _as_text(get_path(doc, m.group(1))), template)
