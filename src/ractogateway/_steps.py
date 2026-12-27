"""Write a multi-step operation once and run it sync or async.

The operation is a generator that yields the result of each provider call.  A
sync client returns the value itself and an async client returns an awaitable,
so the same generator works for both::

    def _fetch(client, job_id):
        job = yield client.jobs.get(job_id)
        file = yield client.files.get(job.file_id)
        return file.text

    drive(_fetch(sync_client, "j1"))
    await adrive(_fetch(async_client, "j1"))
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, TypeVar, cast

T = TypeVar("T")

#: A generator that yields call results (or awaitables) and returns ``T``.
Steps = Generator[Any, Any, T]


def drive(steps: Steps[T]) -> T:
    """Run *steps* whose calls are synchronous."""
    try:
        value = next(steps)
        while True:
            value = steps.send(value)
    except StopIteration as done:
        return cast("T", done.value)


async def adrive(steps: Steps[T]) -> T:
    """Run *steps*, awaiting every yielded value.  Errors are raised at the ``yield``."""
    try:
        pending = next(steps)
        while True:
            try:
                value = await pending
            except BaseException as exc:  # noqa: BLE001 - raised inside the generator, like a sync call
                pending = steps.throw(exc)
            else:
                pending = steps.send(value)
    except StopIteration as done:
        return cast("T", done.value)


__all__ = ["Steps", "adrive", "drive"]
