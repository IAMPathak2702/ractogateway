"""Packages export lazily, so parallel first imports cannot deadlock."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from ractogateway._lazy import KIT_EXPORTS

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGES = sorted(
    ".".join(path.parent.relative_to(SRC).parts)
    for path in (SRC / "ractogateway").rglob("__init__.py")
    if path.parent != SRC / "ractogateway"  # the root has its own lazy table
)


def _tree(package: str) -> ast.Module:
    path = SRC.joinpath(*package.split(".")) / "__init__.py"
    return ast.parse(path.read_text(encoding="utf-8"))


def _imports(package: str, nodes: list[ast.stmt]) -> dict[str, tuple[str, str]]:
    """``{local name: (module, imported name)}`` for RactoGateway imports."""
    found = {}
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            module = f"{package}.{node.module}" if node.level else str(node.module)
            if module.startswith("ractogateway"):
                for alias in node.names:
                    found[alias.asname or alias.name] = (module, alias.name)
    return found


def _type_checking_block(package: str) -> ast.If | None:
    for node in _tree(package).body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            return node
    return None


@pytest.mark.parametrize("package", PACKAGES)
def test_init_does_not_import_its_own_submodules(package: str) -> None:
    eager = _imports(package, _tree(package).body)
    assert not [n for n, (module, _) in eager.items() if module.startswith(package)]


@pytest.mark.parametrize("package", PACKAGES)
def test_runtime_exports_match_the_static_imports(package: str) -> None:
    block = _type_checking_block(package)
    assert block is not None
    static = _imports(package, block.body)
    call = next(n for n in ast.walk(ast.Module(block.orelse, [])) if isinstance(n, ast.Call))
    exports = ast.literal_eval(call.args[1])
    keywords = {str(kw.arg): kw.value for kw in call.keywords}
    if keywords.pop("shared", None) is not None:
        exports = {**KIT_EXPORTS, **exports}
    extra = {name: ast.literal_eval(value) for name, value in keywords.items()}
    runtime = {name: (module, name) for module, names in exports.items() for name in names}
    modules = {n: tuple(m.rpartition(".")[::2]) for n, m in extra.get("modules", {}).items()}
    assert {**runtime, **modules} == static

    public = next(
        ast.literal_eval(n.value)
        for n in _tree(package).body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "__all__"
    )
    assert set(public) <= {*static, *extra.get("aliases", {})}


def test_lazy_names_resolve_and_are_listed() -> None:
    rag = importlib.import_module("ractogateway.rag")
    assert rag.InMemoryVectorStore.__name__ == "InMemoryVectorStore"
    assert rag.stores.__name__ == "ractogateway.rag.stores"
    assert {"InMemoryVectorStore", "stores"} <= set(dir(rag))
    ollama_kit = importlib.import_module("ractogateway.ollama_developer_kit")
    assert ollama_kit.Chat is ollama_kit.OllamaDeveloperKit
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = rag.nope


_RACE = """
import importlib, sys, threading, time
from importlib.machinery import SourceFileLoader

load = SourceFileLoader.exec_module

def slow(self, module):  # give the other thread time to take the opposite lock
    if module.__name__.startswith("ractogateway"):
        time.sleep(0.003)
    return load(self, module)

SourceFileLoader.exec_module = slow
errors = []

def run(name):
    barrier.wait()
    try:
        module = importlib.import_module(name)
        [getattr(module, n) for n in getattr(module, "__all__", [])]
    except BaseException as exc:
        errors.append(repr(exc))

names = sys.argv[1:]
barrier = threading.Barrier(len(names))
threads = [threading.Thread(target=run, args=(n,), daemon=True) for n in names]
[t.start() for t in threads]
[t.join(60) for t in threads]
assert not any(t.is_alive() for t in threads), "hung"
assert not errors, errors
"""


@pytest.mark.parametrize(
    "names",
    [
        ("prompts", "prompts.engine"),
        ("cache", "cache.exact_cache"),
        ("adapters", "adapters.base"),
        ("rag", "rag.embedders", "rag.stores.in_memory_store"),
    ],
    ids=lambda names: names[0],
)
def test_parallel_first_imports_do_not_deadlock(names: tuple[str, ...]) -> None:
    result = subprocess.run(  # noqa: S603 - fixed script, own interpreter
        [sys.executable, "-c", _RACE, *(f"ractogateway.{n}" for n in names)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
