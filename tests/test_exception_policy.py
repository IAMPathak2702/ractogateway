"""Exception-handling policy: every broad ``except`` states why it is broad.

A bare ``except Exception`` / ``except BaseException`` is allowed only when the
same line carries a comment giving the reason (for example
``# noqa: BLE001 - user callback isolation`` or
``# boundary: cleaned up / converted, then re-raised``).  New broad handlers
without a reason fail this test; narrow the exception types instead where you
can.  ruff's ``BLE`` rules enforce the non-re-raising half of this in CI.
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "ractogateway"
_BROAD = re.compile(r"^\s*except\s*(\(\s*)?(Exception|BaseException)\b[^:]*:\s*(#.*)?$")
_BARE = re.compile(r"^\s*except\s*:")


def _violations() -> list[str]:
    bad: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _BARE.match(line):
                bad.append(f"{path.relative_to(SRC)}:{lineno}: bare except")
                continue
            m = _BROAD.match(line)
            if m and not (m.group(3) or "").strip("# ").strip():
                bad.append(f"{path.relative_to(SRC)}:{lineno}: {line.strip()}")
    return bad


def test_every_broad_except_has_a_reason() -> None:
    bad = _violations()
    assert not bad, "broad except without a reason comment:\n" + "\n".join(bad)


def test_broad_except_count_does_not_grow() -> None:
    """Ratchet: 162 before 0.4.3, 104 after it, 39 once run / arun shared their steps."""
    count = 0
    for path in SRC.rglob("*.py"):
        count += sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if _BROAD.match(ln))
    assert count <= 39, f"{count} broad except handlers; narrow new ones instead"
