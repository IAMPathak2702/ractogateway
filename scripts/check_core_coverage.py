"""Fail when branch coverage of the hardened core is below the gate.

Usage (after ``pytest --cov --cov-report=json:coverage.json``)::

    python scripts/check_core_coverage.py coverage.json

The core module list and the gate live in ``src/ractogateway/_core.py``.
Prints a per-module table (lowest first) and the core total.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ractogateway._core import CORE_COVERAGE_GATE, CORE_MODULES


def _module_name(path: str) -> str | None:
    norm = path.replace("\\", "/")
    if "ractogateway/" not in norm:
        return None
    rel = norm[norm.rindex("ractogateway/") :].removesuffix(".py")
    return rel.replace("/", ".").removesuffix(".__init__")


def is_core(module: str) -> bool:
    for name in CORE_MODULES:
        if name.endswith(".*"):
            pkg = name[:-2]
            if module == pkg or module.startswith(pkg + "."):
                return True
        elif module == name:
            return True
    return False


def main(argv: list[str]) -> int:
    report = Path(argv[1] if len(argv) > 1 else "coverage.json")
    data = json.loads(report.read_text(encoding="utf-8"))
    rows = []
    for path, info in data["files"].items():
        module = _module_name(path)
        if module is None or not is_core(module):
            continue
        s = info["summary"]
        total = s["num_statements"] + s.get("num_branches", 0)
        hit = s["covered_lines"] + s.get("covered_branches", 0)
        rows.append((module, total, hit))
    if not rows:
        print("no core modules found in the coverage report", file=sys.stderr)
        return 2
    total = sum(r[1] for r in rows)
    hit = sum(r[2] for r in rows)
    pct = 100.0 * hit / total if total else 100.0
    for module, t, h in sorted(rows, key=lambda r: (r[2] / r[1]) if r[1] else 1.0):
        print(f"{module:55s} {100.0 * h / t if t else 100.0:6.1f}%  ({t} lines+branches)")
    print(f"\nCORE: {pct:.1f}% of {total} lines+branches (gate {CORE_COVERAGE_GATE:.0f}%)")
    if pct < CORE_COVERAGE_GATE:
        print("FAIL: core coverage below the gate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
