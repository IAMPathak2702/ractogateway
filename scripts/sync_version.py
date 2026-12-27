"""Copy the version in ``src/ractogateway/_version.py`` to every file that repeats it.

``_version.py`` is the only place to edit.  To release::

    1. Edit __version__ in src/ractogateway/_version.py
    2. python scripts/sync_version.py

The package metadata, the docs site and the publish workflow read ``_version.py``
directly.  This script updates the rest: AGENTS.md, the install guide, llms.txt,
SECURITY.md, the release-verification commands, and the changelog, where the
``[Unreleased]`` notes move under the new version.

``--check`` changes nothing and exits 1 if a file is out of date (tests run it).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = "src/ractogateway/_version.py"
_V = r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?"
_HEADING = re.compile(rf"^## \[({_V})\].*$", re.MULTILINE)
_COMPARE = "https://github.com/IAMPathak2702/RactoGateway/compare"


def read_version(root: Path = ROOT) -> str:
    """Return ``__version__`` from ``_version.py``."""
    text = (root / VERSION_FILE).read_text(encoding="utf-8")
    match = re.search(rf'^__version__ = "({_V})"$', text, re.MULTILINE)
    if match is None:
        raise SystemExit(f'{VERSION_FILE} needs a line like __version__ = "1.2.3"')
    return match.group(1)


def _replace(pattern: str, template: str) -> Callable[[str, str], str]:
    """Rule replacing every match of *pattern*; it is an error if there is none."""

    def _apply(text: str, version: str) -> str:
        minor = ".".join(version.split(".")[:2])
        new, count = re.subn(pattern, template.format(v=version, minor=minor), text)
        if not count:
            raise SystemExit(f"sync_version: nothing matches {pattern!r}; update the script")
        return new

    return _apply


def _changelog(text: str, version: str) -> str:
    if f"## [{version}]" not in text:
        start = text.index("## [Unreleased]") + len("## [Unreleased]")
        following = _HEADING.search(text, start)
        if not text[start : following.start() if following else None].strip():
            raise SystemExit(f"CHANGELOG.md: write notes under [Unreleased] for {version} first")
        text = f"{text[:start]}\n\n## [{version}] - {date.today().isoformat()}{text[start:]}"
    versions = _HEADING.findall(text)
    position = versions.index(version)
    if position == 0:
        unreleased = f"[Unreleased]: {_COMPARE}/v{version}...HEAD"
        text = re.sub(r"^\[Unreleased\]: .*$", unreleased, text, flags=re.MULTILINE)
    if f"\n[{version}]: " not in text and position + 1 < len(versions):
        link = f"[{version}]: {_COMPARE}/v{versions[position + 1]}...v{version}"
        text = re.sub(
            r"^(\[Unreleased\]: .*)$", lambda m: f"{m[1]}\n{link}", text, flags=re.MULTILINE
        )
    return text


def _changelog_page(text: str, version: str, changelog: str) -> str:
    """Add the include block for *version* to the docs changelog page."""
    if f"## [{version}]" in text:
        return text
    headings = [m.group(0) for m in _HEADING.finditer(changelog)]
    index = next(i for i, h in enumerate(headings) if h.startswith(f"## [{version}]"))
    heading, previous = headings[index], headings[index + 1]
    block = (
        f"{heading}\n\n```{{include}} ../../CHANGELOG.md\n"
        f':start-after: "{heading}"\n:end-before: "{previous}"\n```\n\n'
    )
    first = _HEADING.search(text)
    if first is None:
        raise SystemExit("docs/guide/changelogs.md has no version heading")
    return text[: first.start()] + block + text[first.start() :]


RULES: list[tuple[str, Callable[[str, str], str]]] = [
    ("src/ractogateway/AGENTS.md", _replace(rf"Version: {_V}\.", "Version: {v}.")),
    (
        "docs/installation.md",
        _replace(rf"The current release is \*\*{_V}\*\*", "The current release is **{v}**"),
    ),
    ("docs/installation.md", _replace(rf"__version__\)   # {_V}", "__version__)   # {v}")),
    ("docs/llms.txt", _replace(rf"Current version: {_V}\.", "Current version: {v}.")),
    (
        "SECURITY.md",
        _replace(
            rf"\| \d+\.\d+\.x \(latest: {_V}\) \| Yes \|\n\| < \d+\.\d+ \|",
            "| {minor}.x (latest: {v}) | Yes |\n| < {minor} |",
        ),
    ),
    ("docs/guide/security.md", _replace(rf"ractogateway-{_V}-py3", "ractogateway-{v}-py3")),
    ("CHANGELOG.md", _changelog),
]


def planned_changes(root: Path = ROOT) -> dict[Path, str]:
    """Return ``{file: new text}`` for every file that is out of date."""
    version = read_version(root)
    texts: dict[str, str] = {}
    for name, rule in RULES:
        current = texts.get(name) or (root / name).read_text(encoding="utf-8")
        texts[name] = rule(current, version)
    page = "docs/guide/changelogs.md"
    texts[page] = _changelog_page(
        (root / page).read_text(encoding="utf-8"), version, texts["CHANGELOG.md"]
    )
    return {
        root / name: text
        for name, text in texts.items()
        if text != (root / name).read_text(encoding="utf-8")
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync every file with _version.py.")
    parser.add_argument("--check", action="store_true", help="report only; exit 1 if out of date")
    check = parser.parse_args(argv).check
    changes = planned_changes()
    for path, text in changes.items():
        print(f"{'out of date' if check else 'updated'}: {path.relative_to(ROOT).as_posix()}")
        if not check:
            newline = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
            path.write_text(text, encoding="utf-8", newline=newline)
    if check and changes:
        print("Run: python scripts/sync_version.py")
        return 1
    print(f"version {read_version()}: {len(changes)} file(s) changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
