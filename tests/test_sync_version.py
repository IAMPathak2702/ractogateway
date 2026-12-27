"""``_version.py`` is the only version to edit; everything else follows it."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sync_version", ROOT / "scripts/sync_version.py")
assert _spec is not None and _spec.loader is not None
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)

pytestmark = pytest.mark.skipif(
    not (ROOT / "docs/installation.md").exists(), reason="docs are not in the sdist"
)


def test_repository_is_in_sync() -> None:
    stale = [path.name for path in sync.planned_changes()]
    assert not stale, f"run `python scripts/sync_version.py` ({stale})"


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    names = {name for name, _ in sync.RULES} | {sync.VERSION_FILE, "docs/guide/changelogs.md"}
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    return tmp_path


def _bump(root: Path, version: str) -> None:
    (root / sync.VERSION_FILE).write_text(f'__version__ = "{version}"\n', encoding="utf-8")


def test_bump_updates_every_file_once(copy: Path) -> None:
    current = sync.read_version(copy)
    log = copy / "CHANGELOG.md"
    text = log.read_text(encoding="utf-8")
    log.write_text(
        text.replace("## [Unreleased]", "## [Unreleased]\n\n- A note.", 1), encoding="utf-8"
    )
    _bump(copy, "9.8.7")
    changes = sync.planned_changes(copy)
    assert len(changes) == 7
    for path, new in changes.items():
        assert "9.8.7" in new, path
        path.write_text(new, encoding="utf-8")
    assert sync.planned_changes(copy) == {}

    text = log.read_text(encoding="utf-8")
    assert text.index("## [Unreleased]") < text.index("## [9.8.7]") < text.index("- A note.")
    assert f"/v{current}...v9.8.7" in text and "/v9.8.7...HEAD" in text
    assert "| 9.8.x (latest: 9.8.7) | Yes |" in (copy / "SECURITY.md").read_text(encoding="utf-8")


def test_bump_without_notes_is_refused(copy: Path) -> None:
    log = copy / "CHANGELOG.md"
    text = log.read_text(encoding="utf-8")
    start = text.index("## [Unreleased]")
    end = text.index("\n## [", start + 1)
    log.write_text(f"{text[:start]}## [Unreleased]\n{text[end:]}", encoding="utf-8")
    _bump(copy, "9.8.7")
    with pytest.raises(SystemExit, match="Unreleased"):
        sync.planned_changes(copy)
