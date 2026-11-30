"""Durable agent runs — save loop state after every step, resume after a crash.

Pass a store to :class:`~ractogateway.pipelines.agent.AgentPipeline` and a
``run_id`` to ``run()``::

    from ractogateway.pipelines.agent import AgentPipeline, FileCheckpointStore

    agent = AgentPipeline(kit, tools=[...], checkpoint_store=FileCheckpointStore(".agent-runs"))
    result = agent.run("Research and summarise X", run_id="job-42")

    # The process dies at step 6 — later, in a new process:
    result = agent.resume("job-42")      # continues from step 6; finished tools are not re-run

A finished run deletes its checkpoint.  A run that raised (or stopped with
``StopReason.ERROR`` in ``safe_mode``) keeps it so it can be resumed.

Any object with ``save(run_id, state)``, ``load(run_id)`` and
``delete(run_id)`` works as a store (Redis, a database ...).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Protocol

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


class CheckpointStore(Protocol):
    """Where agent checkpoints live."""

    def save(self, run_id: str, state: dict[str, Any]) -> None:
        """Persist *state* for *run_id*, replacing any earlier checkpoint."""

    def load(self, run_id: str) -> dict[str, Any] | None:
        """Return the saved state for *run_id*, or ``None``."""

    def delete(self, run_id: str) -> None:
        """Remove the checkpoint for *run_id* (no error when missing)."""


def validate_run_id(run_id: str) -> str:
    """Accept only ids that are safe as file names: letters, digits, ``_ . -``."""
    if not _SAFE_ID.match(run_id) or run_id in {".", ".."}:
        raise ValueError(f"Invalid run_id {run_id!r}: use 1-128 letters, digits, '_', '.' or '-'.")
    return run_id


class InMemoryCheckpointStore:
    """Checkpoints kept in process memory (tests, single-process jobs)."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._lock = threading.Lock()

    def save(self, run_id: str, state: dict[str, Any]) -> None:
        with self._lock:
            self._data[run_id] = json.dumps(state)

    def load(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            raw = self._data.get(run_id)
        return None if raw is None else dict(json.loads(raw))

    def delete(self, run_id: str) -> None:
        with self._lock:
            self._data.pop(run_id, None)

    def run_ids(self) -> list[str]:
        """Runs that currently have a checkpoint."""
        with self._lock:
            return sorted(self._data)


class FileCheckpointStore:
    """One JSON file per run in *directory* (written atomically)."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        return self.directory / f"{validate_run_id(run_id)}.json"

    def save(self, run_id: str, state: dict[str, Any]) -> None:
        path = self._path(run_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(path)

    def load(self, run_id: str) -> dict[str, Any] | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def delete(self, run_id: str) -> None:
        self._path(run_id).unlink(missing_ok=True)

    def run_ids(self) -> list[str]:
        """Runs that currently have a checkpoint."""
        return sorted(p.stem for p in self.directory.glob("*.json"))


__all__ = [
    "CheckpointStore",
    "FileCheckpointStore",
    "InMemoryCheckpointStore",
    "validate_run_id",
]
