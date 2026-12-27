"""The hardened core imports nothing beyond the stdlib, Pydantic and itself.

See ``ractogateway._core``.  Imports inside functions (lazy optional
dependencies) and under ``if TYPE_CHECKING:`` are allowed; module-level
imports of third-party packages are not, so ``pip install ractogateway``
with no extras always has a working core.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from ractogateway._core import CORE_MODULES, CORE_THIRD_PARTY

SRC = Path(__file__).resolve().parents[1] / "src"


def core_files() -> list[Path]:
    files: list[Path] = []
    for name in CORE_MODULES:
        rel = Path(*name.removesuffix(".*").split("."))
        if name.endswith(".*"):
            files.extend(sorted((SRC / rel).rglob("*.py")))
        else:
            files.append((SRC / rel).with_suffix(".py"))
    return files


def _is_type_checking(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _module_level_imports(tree: ast.Module) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            if isinstance(node, ast.Import):
                found.extend((node.lineno, a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.append((node.lineno, node.module))
            elif isinstance(node, ast.If) and not _is_type_checking(node):
                visit(node.body)
                visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body)

    visit(tree.body)
    return found


def _is_core(module: str) -> bool:
    for name in CORE_MODULES:
        if name.endswith(".*"):
            pkg = name[:-2]
            if module == pkg or module.startswith(pkg + "."):
                return True
        elif module == name:
            return True
    return module == "ractogateway"


def test_core_files_exist() -> None:
    missing = [str(p) for p in core_files() if not p.exists()]
    assert not missing, missing


def test_core_imports_only_stdlib_pydantic_and_core() -> None:
    stdlib = set(sys.stdlib_module_names)
    bad: list[str] = []
    for path in core_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, module in _module_level_imports(tree):
            top = module.split(".")[0]
            if top == "__future__" or top in stdlib or top in CORE_THIRD_PARTY:
                continue
            if top == "ractogateway" and _is_core(module):
                continue
            bad.append(f"{path.relative_to(SRC)}:{lineno}: import {module}")
    assert not bad, "core module imports a non-core dependency:\n" + "\n".join(bad)


def test_core_imports_in_a_clean_interpreter() -> None:
    """Import every core module with third-party extras made unimportable."""
    modules = sorted(
        ".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
        for p in core_files()
    )
    blocked = ["openai", "anthropic", "google", "boto3", "ollama", "huggingface_hub",
               "numpy", "faiss", "redis", "httpx", "tiktoken", "sqlglot"]  # fmt: skip
    script = (
        "import sys, importlib\n"
        f"for name in {blocked!r}:\n"
        "    sys.modules[name] = None\n"
        f"for m in {modules!r}:\n"
        "    importlib.import_module(m)\n"
        "print('ok')\n"
    )
    out = subprocess.run(  # noqa: S603 - fixed script run by the test interpreter
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr[-2000:]
