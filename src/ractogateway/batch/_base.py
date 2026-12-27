"""Parts shared by the batch processors: waiting, results and response building."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from ractogateway._steps import Steps, adrive, drive
from ractogateway.adapters.base import (
    FinishReason,
    LLMResponse,
    strip_markdown_fences,
    try_parse_json,
)
from ractogateway.batch._models import BatchItem, BatchJobInfo, BatchResult, BatchStatus
from ractogateway.exceptions import provider_errors
from ractogateway.prompts.engine import RactoPrompt

_ENDED_BADLY = (BatchStatus.FAILED, BatchStatus.CANCELLED, BatchStatus.EXPIRED)


def batch_response(
    custom_id: str,
    content: str | None,
    finish_reason: FinishReason,
    usage: dict[str, int],
    raw: Any,
) -> BatchResult:
    """A successful :class:`BatchResult` with fences stripped and JSON parsed."""
    cleaned = strip_markdown_fences(content) if content else None
    response = LLMResponse(
        content=cleaned,
        parsed=try_parse_json(cleaned) if cleaned else None,
        finish_reason=finish_reason,
        usage=usage,
        raw=raw,
    )
    return BatchResult(custom_id=custom_id, response=response, raw=raw)


class BatchProcessorBase:
    """Sync and async batch operations on top of a provider's step generators."""

    provider: str
    _model: str
    _default_prompt: RactoPrompt | None

    # -- provider hooks ----------------------------------------------------

    def _sync_client(self) -> Any:  # pragma: no cover - processors override
        raise NotImplementedError

    def _async_client(self) -> Any:  # pragma: no cover - processors override
        raise NotImplementedError

    def _payload(  # pragma: no cover - processors override
        self, items: list[BatchItem], prompt: RactoPrompt
    ) -> Any:
        """The provider's form of the whole batch."""
        raise NotImplementedError

    def _submit_steps(  # pragma: no cover - processors override
        self, client: Any, payload: Any, count: int, **options: Any
    ) -> Steps[BatchJobInfo]:
        raise NotImplementedError

    def _poll_steps(  # pragma: no cover - processors override
        self, client: Any, job_id: str
    ) -> Steps[BatchJobInfo]:
        raise NotImplementedError

    # -- shared operations -------------------------------------------------

    def _resolve_prompt(self, prompt: RactoPrompt | None) -> RactoPrompt:
        p = prompt or self._default_prompt
        if p is None:
            raise ValueError("No prompt provided and no default_prompt on the processor.")
        return p

    def _submit(
        self, items: list[BatchItem], prompt: RactoPrompt | None, **options: Any
    ) -> BatchJobInfo:
        payload = self._payload(items, self._resolve_prompt(prompt))
        client = self._sync_client()
        with provider_errors(self.provider):
            return drive(self._submit_steps(client, payload, len(items), **options))

    async def _asubmit(
        self, items: list[BatchItem], prompt: RactoPrompt | None, **options: Any
    ) -> BatchJobInfo:
        payload = self._payload(items, self._resolve_prompt(prompt))
        client = self._async_client()
        with provider_errors(self.provider):
            return await adrive(self._submit_steps(client, payload, len(items), **options))

    def poll_status(self, job_id: str) -> BatchJobInfo:
        """Fetch the current status of batch job *job_id*."""
        client = self._sync_client()
        with provider_errors(self.provider):
            return drive(self._poll_steps(client, job_id))

    async def apoll_status(self, job_id: str) -> BatchJobInfo:
        """Async variant of :meth:`poll_status`."""
        client = self._async_client()
        with provider_errors(self.provider):
            return await adrive(self._poll_steps(client, job_id))

    def get_results(self, job_id: str) -> list[BatchResult]:  # pragma: no cover
        """Download and parse the results of a completed job."""
        raise NotImplementedError

    async def aget_results(self, job_id: str) -> list[BatchResult]:  # pragma: no cover
        """Async variant of :meth:`get_results`."""
        raise NotImplementedError

    def _wait(
        self, info: BatchJobInfo, poll_interval_s: float, max_wait_s: float
    ) -> list[BatchResult]:
        return drive(
            _wait_steps(
                info.job_id,
                self.poll_status,
                self.get_results,
                time.sleep,
                poll_interval_s,
                max_wait_s,
            )
        )

    async def _await(
        self, info: BatchJobInfo, poll_interval_s: float, max_wait_s: float
    ) -> list[BatchResult]:
        return await adrive(
            _wait_steps(
                info.job_id,
                self.apoll_status,
                self.aget_results,
                asyncio.sleep,
                poll_interval_s,
                max_wait_s,
            )
        )


def _wait_steps(
    job_id: str,
    poll: Callable[[str], Any],
    results: Callable[[str], Any],
    sleep: Callable[[float], Any],
    poll_interval_s: float,
    max_wait_s: float,
) -> Steps[list[BatchResult]]:
    """Poll until the job ends, then fetch its results."""
    deadline = time.monotonic() + max_wait_s
    while True:
        info: BatchJobInfo = yield poll(job_id)
        if info.status is BatchStatus.COMPLETED:
            found: list[BatchResult] = yield results(job_id)
            return found
        if info.status in _ENDED_BADLY:
            raise RuntimeError(f"Batch {job_id!r} ended with status {info.status.value!r}.")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Batch {job_id!r} did not complete within {max_wait_s:.0f} s.")
        yield sleep(poll_interval_s)


__all__ = ["BatchProcessorBase", "batch_response"]
