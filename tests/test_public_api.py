"""Public API snapshot: catches accidental breaking changes (semver guard).

``tests/data/public_api.json`` records every top-level export and the
signatures of the core public classes and functions.  The test fails when:

* a name disappears or a parameter is removed / renamed / reordered: a
  breaking change, allowed only in a release that the deprecation policy
  permits (``docs/guide/versioning.md``);
* something is added: not breaking, but the snapshot must be refreshed so the
  addition is reviewed.

Refresh after an intended change::

    python tests/test_public_api.py --update
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any

SNAPSHOT = Path(__file__).parent / "data" / "public_api.json"

#: Objects whose call signatures are part of the stable core API.
CORE_SIGNATURES = [
    "ractogateway.ChatConfig",
    "ractogateway.EmbeddingConfig",
    "ractogateway.LLMResponse",
    "ractogateway.RactoPrompt",
    "ractogateway.ToolRegistry",
    "ractogateway.RetryPolicy",
    "ractogateway.RetryBudget",
    "ractogateway.FallbackKit",
    "ractogateway.GuardedKit",
    "ractogateway.SpendBudget",
    "ractogateway.SpendBudget.reserve",
    "ractogateway.SpendBudget.settle",
    "ractogateway.SpendBudget.release",
    "ractogateway.SpendBudget.record",
    "ractogateway.UnknownPricePolicy",
    "ractogateway.compute_cost",
    "ractogateway.get_kit",
    "ractogateway.chat",
    "ractogateway.achat",
    "ractogateway.cache.ExactMatchCache",
    "ractogateway.cache.SemanticCache",
    "ractogateway.guardrails.PIIRedactor",
    "ractogateway.guardrails.PromptInjectionGuard",
    "ractogateway.identifiers.is_valid_aadhaar",
]


def _resolve(path: str) -> Any:
    import importlib

    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(path)


def _params(obj: Any) -> list[str]:
    try:
        target = obj.__init__ if inspect.isclass(obj) else obj
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return []
    out = []
    for p in sig.parameters.values():
        if p.name == "self":
            continue
        kind = {
            p.POSITIONAL_ONLY: "pos",
            p.POSITIONAL_OR_KEYWORD: "arg",
            p.VAR_POSITIONAL: "*args",
            p.KEYWORD_ONLY: "kw",
            p.VAR_KEYWORD: "**kwargs",
        }[p.kind]
        out.append(f"{kind}:{p.name}")
    return out


def _pydantic_fields(obj: Any) -> list[str] | None:
    fields = getattr(obj, "model_fields", None)
    return sorted(fields) if isinstance(fields, dict) else None


def current_api() -> dict[str, Any]:
    import ractogateway

    signatures: dict[str, Any] = {}
    for path in CORE_SIGNATURES:
        obj = _resolve(path)
        fields = _pydantic_fields(obj)
        signatures[path] = {"fields": fields} if fields is not None else _params(obj)
    return {"exports": sorted(ractogateway.__all__), "signatures": signatures}


def test_public_api_matches_snapshot() -> None:
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    actual = current_api()

    removed = sorted(set(expected["exports"]) - set(actual["exports"]))
    added = sorted(set(actual["exports"]) - set(expected["exports"]))
    problems = []
    if removed:
        problems.append(f"exports removed (breaking): {removed}")
    for path, old in expected["signatures"].items():
        new = actual["signatures"].get(path)
        if new is None:
            problems.append(f"{path}: no longer checked/available (breaking)")
            continue
        old_items = old["fields"] if isinstance(old, dict) else old
        new_items = new["fields"] if isinstance(new, dict) else new
        missing = [x for x in old_items if x not in new_items]
        if missing:
            problems.append(f"{path}: removed/renamed {missing} (breaking)")
        elif not isinstance(old, dict) and new_items[: len(old_items)] != old_items:
            problems.append(f"{path}: parameters reordered (breaking)")
    if added or actual["signatures"] != expected["signatures"]:
        problems.append(
            f"API additions {added or '(signatures)'}: review, then run "
            "`python tests/test_public_api.py --update`"
        )
    assert not problems, "\n".join(problems)


if __name__ == "__main__" and "--update" in sys.argv:
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(current_api(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT}")
