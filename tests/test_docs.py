"""Keep the documentation in step with the code.

These tests read every Markdown page (``README.md`` and ``docs/**/*.md``) and
check the Python examples in it, without running them (examples call real
providers):

* every ```` ```python ```` block is valid Python (API signature summaries such
  as ``class RactoTracer`` or ``RactoTracer(*, port: int = 8000)`` are allowed);
* every ``from ractogateway... import X`` in an example names something that
  exists;
* every keyword argument passed to a RactoGateway class or function in an
  example is a real parameter of it (catches renamed arguments such as
  ``SemanticCache(embedder=...)`` vs ``embed_fn=``);
* the version the docs announce matches ``ractogateway.__version__``, and every
  guide page is reachable from the Sphinx table of contents.

Optional extras that are not installed are skipped, never failed.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import ractogateway

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
_FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)
_SIG_LINE = re.compile(
    r"^(\s*)((?:async\s+)?def\s.*\)\s*(?:->.*)?|class\s+\w+(?:\(.*\))?|\)\s*->.*)\s*$"
)
_CALL_SIG = re.compile(r"^\s*[\w.]+\s*\(", re.S)


def _markdown_files() -> list[Path]:
    files = [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]
    return [f for f in files if not {"_build", "_llms"} & set(f.parts)]


def _blocks() -> Iterator[tuple[str, str]]:
    for path in _markdown_files():
        text = path.read_text(encoding="utf-8")
        for match in _FENCE.finditer(text):
            line = text[: match.start()].count("\n") + 2
            yield f"{path.relative_to(ROOT).as_posix()}:{line}", match.group(1)


BLOCKS = list(_blocks())


def _is_signature_summary(code: str) -> bool:
    """True for API-reference stubs: ``class X`` / ``def f(...) -> T`` / ``X(a: int = 1)``."""
    patched = "\n".join(
        _SIG_LINE.sub(lambda m: f"{m.group(1)}{m.group(2)}: ...", line)
        for line in code.splitlines()
    )
    try:
        ast.parse(patched)
        return True
    except SyntaxError:
        pass
    stripped = code.strip()
    if _CALL_SIG.match(stripped):
        # "Name(\n *, arg: T = default,\n) -> R" is a constructor/method signature.
        body = re.sub(r"\)\s*(->[^\n]*)?\s*$", ")", stripped)
        _, _, rest = body.partition("(")
        candidate = f"def _sig({rest}: ..."
        try:
            ast.parse(candidate.replace("self, ", "", 1))
            return True
        except SyntaxError:
            return False
    return False


def _parsed_blocks() -> Iterator[tuple[str, ast.Module]]:
    for where, code in BLOCKS:
        try:
            yield where, ast.parse(code)
        except SyntaxError:
            continue


def _try_import(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def _keyword_names(obj: Any) -> set[str] | None:
    """Accepted keyword names, or ``None`` when anything goes (``**kwargs``)."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    params = sig.parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return {p.name for p in params if p.kind is not p.POSITIONAL_ONLY}


# -- tests -----------------------------------------------------------------


def test_docs_have_python_examples() -> None:
    assert len(BLOCKS) > 100


@pytest.mark.parametrize(("where", "code"), BLOCKS, ids=[w for w, _ in BLOCKS])
def test_python_example_is_valid_syntax(where: str, code: str) -> None:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        if _is_signature_summary(code):
            return
        pytest.fail(f"{where}: line {exc.lineno}: {exc.msg}")


def test_example_imports_exist() -> None:
    missing: list[str] = []
    for where, tree in _parsed_blocks():
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ImportFrom) and node.module):
                continue
            if not node.module.startswith("ractogateway"):
                continue
            module = _try_import(node.module)
            if module is None:
                continue  # optional extra not installed
            for alias in node.names:
                if alias.name == "*" or hasattr(module, alias.name):
                    continue
                if _try_import(f"{node.module}.{alias.name}") is None:
                    missing.append(f"{where}: {node.module} has no {alias.name!r}")
    assert not missing, "\n".join(missing)


def _resolve_targets(tree: ast.Module) -> dict[str, Any]:
    """Map names bound by ractogateway imports in one example to their objects."""
    bound: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if not node.module.startswith("ractogateway"):
                continue
            module = _try_import(node.module)
            if module is None:
                continue
            for alias in node.names:
                obj = getattr(module, alias.name, None)
                if obj is None:
                    obj = _try_import(f"{node.module}.{alias.name}")
                if obj is not None:
                    bound[alias.asname or alias.name] = obj
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("ractogateway"):
                    module = _try_import(alias.name)
                    if module is not None:
                        bound[alias.asname or alias.name.split(".")[0]] = module
    return bound


def test_example_keyword_arguments_exist() -> None:
    wrong: list[str] = []
    for where, tree in _parsed_blocks():
        bound = _resolve_targets(tree)
        if not bound:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.keywords:
                continue
            func = node.func
            target: Any = None
            label = ""
            if isinstance(func, ast.Name) and func.id in bound:
                target, label = bound[func.id], func.id
            elif (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and inspect.ismodule(bound.get(func.value.id))
            ):
                target = getattr(bound[func.value.id], func.attr, None)
                label = f"{func.value.id}.{func.attr}"
            if target is None or inspect.ismodule(target) or not callable(target):
                continue
            accepted = _keyword_names(target)
            if accepted is None:
                continue
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in accepted:
                    wrong.append(f"{where} (+{node.lineno - 1}): {label}({kw.arg}=...)")
    assert not wrong, "Unknown keyword arguments in doc examples:\n" + "\n".join(wrong)


def test_module_attributes_used_in_examples_exist() -> None:
    """``gpt.ChatConfig`` style references must exist on the imported module."""
    missing: list[str] = []
    for where, tree in _parsed_blocks():
        bound = _resolve_targets(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and inspect.ismodule(bound.get(node.value.id))
            ):
                module = bound[node.value.id]
                if hasattr(module, node.attr):
                    continue
                if _try_import(f"{module.__name__}.{node.attr}") is not None:
                    continue
                missing.append(f"{where} (+{node.lineno - 1}): {node.value.id}.{node.attr}")
    assert not missing, "\n".join(missing)


def test_docs_announce_current_version() -> None:
    version = ractogateway.__version__
    install = (DOCS / "installation.md").read_text(encoding="utf-8")
    assert f"The current release is **{version}**." in install
    assert f"__version__)   # {version}" in install
    agents = (ROOT / "src" / "ractogateway" / "AGENTS.md").read_text(encoding="utf-8")
    assert f"Version: {version}." in agents
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{version}]" in changelog
    assert f"## [{version}]" in (DOCS / "guide" / "changelogs.md").read_text(encoding="utf-8")


def test_every_guide_page_is_in_the_toctree() -> None:
    index = (DOCS / "index.md").read_text(encoding="utf-8")
    pipelines = (DOCS / "guide" / "pipelines.md").read_text(encoding="utf-8")
    toctree_text = index + pipelines
    orphans = [
        page.relative_to(DOCS).with_suffix("").as_posix()
        for page in sorted((DOCS / "guide").glob("*.md"))
        if page.relative_to(DOCS).with_suffix("").as_posix() not in toctree_text
    ]
    assert not orphans, f"Guide pages missing from docs/index.md toctree: {orphans}"
