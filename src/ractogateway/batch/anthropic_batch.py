"""Anthropic Message Batches API processor.

Submits large sets of Claude messages using Anthropic's asynchronous Batch
API, which processes them at **~50 % of standard API cost**.

Workflow::

    create batch job  →  poll until ended_at is set
    →  stream results  →  parse into BatchResult list

Both synchronous and async variants are provided for every operation.

Usage::

    from ractogateway import anthropic_developer_kit as claude
    from ractogateway.prompts.engine import RactoPrompt

    prompt = RactoPrompt(role="assistant", aim="answer briefly",
                         constraints="", tone="", output_format="text")

    processor = claude.AnthropicBatchProcessor(
        model="claude-haiku-4-5-20251001",
        default_prompt=prompt,
    )

    results = processor.submit_and_wait([
        claude.BatchItem(custom_id="q1", user_message="What is 2+2?"),
        claude.BatchItem(custom_id="q2", user_message="Capital of France?"),
    ])

    for r in results:
        print(r.custom_id, r.response.content if r.ok else r.error)
"""

from __future__ import annotations

import os
import time
from typing import Any

from ractogateway._steps import Steps, adrive, drive
from ractogateway.adapters.anthropic_kit import AnthropicLLMKit, anthropic_usage
from ractogateway.batch._base import BatchProcessorBase, batch_response
from ractogateway.batch._models import BatchItem, BatchJobInfo, BatchResult, BatchStatus
from ractogateway.exceptions import provider_errors
from ractogateway.prompts.engine import RactoPrompt


def _require_anthropic() -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for AnthropicBatchProcessor. "
            "Install it with:  pip install ractogateway[anthropic]"
        ) from exc
    return anthropic


def _ts(dt: Any) -> float:
    """Extract a Unix float timestamp from a datetime or return now()."""
    return dt.timestamp() if hasattr(dt, "timestamp") else float(time.time())


_ANTHROPIC_STATUS_MAP: dict[str, BatchStatus] = {
    "in_progress": BatchStatus.IN_PROGRESS,
    "canceling": BatchStatus.CANCELLING,
    "ended": BatchStatus.COMPLETED,
}


def _map_batch_status(status: str) -> BatchStatus:
    return _ANTHROPIC_STATUS_MAP.get(status, BatchStatus.IN_PROGRESS)


def _build_requests(
    items: list[BatchItem],
    prompt: RactoPrompt,
    model: str,
) -> list[dict[str, Any]]:
    """Build Anthropic MessageBatchRequestParam dicts from batch items."""
    system_prompt = prompt.compile()
    requests: list[dict[str, Any]] = []
    for item in items:
        params: dict[str, Any] = {
            "model": model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": item.user_message}],
            "max_tokens": item.max_tokens,
            "temperature": item.temperature,
        }
        params.update(item.extra)
        requests.append(
            {
                "custom_id": item.custom_id,
                "params": params,
            }
        )
    return requests


def _parse_anthropic_result(result: Any) -> BatchResult:
    """Convert one Anthropic MessageBatchResult into a :class:`BatchResult`."""
    custom_id: str = result.custom_id

    result_type = result.result.type if hasattr(result, "result") else "error"

    if result_type == "errored":
        err = result.result.error if hasattr(result.result, "error") else result.result
        return BatchResult(custom_id=custom_id, error=str(err), raw=result)

    if result_type != "succeeded":
        return BatchResult(
            custom_id=custom_id,
            error=f"Unexpected result type: {result_type!r}",
            raw=result,
        )

    message = result.result.message

    text_parts = [block.text for block in message.content if block.type == "text"]
    return batch_response(
        custom_id,
        "\n".join(text_parts) if text_parts else None,
        AnthropicLLMKit._map_finish_reason(getattr(message, "stop_reason", None)),
        anthropic_usage(getattr(message, "usage", None)),
        result,
    )


def _job_info(batch: Any, count: int) -> BatchJobInfo:
    return BatchJobInfo(
        job_id=batch.id,
        provider="anthropic",
        status=_map_batch_status(batch.processing_status),
        created_at=_ts(batch.created_at),
        request_count=count,
        raw=batch,
    )


class AnthropicBatchProcessor(BatchProcessorBase):
    """Submit thousands of Claude requests to Anthropic's Message Batches API
    at ~50 % of standard API cost.

    Parameters
    ----------
    model:
        Claude model for all items (e.g. ``"claude-haiku-4-5-20251001"``).
    api_key:
        Anthropic API key.  Falls back to ``ANTHROPIC_API_KEY`` env var.
    default_prompt:
        RACTO prompt used as the ``system`` message for every batch item.

    Methods
    -------
    submit_batch / asubmit_batch:
        Create a batch job → returns :class:`BatchJobInfo`.
    poll_status / apoll_status:
        Fetch current job state → returns updated :class:`BatchJobInfo`.
    get_results / aget_results:
        Stream and parse completed job results → ``list[BatchResult]``.
    submit_and_wait / asubmit_and_wait:
        Convenience: submit + poll until done + return results.
    """

    provider: str = "anthropic"

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        *,
        api_key: str | None = None,
        default_prompt: RactoPrompt | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._default_prompt = default_prompt

    # ------------------------------------------------------------------
    # Client factories
    # ------------------------------------------------------------------

    def _client_kwargs(self) -> dict[str, Any]:
        key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
        return {"api_key": key} if key else {}

    def _sync_client(self) -> Any:
        return _require_anthropic().Anthropic(**self._client_kwargs())

    def _async_client(self) -> Any:
        return _require_anthropic().AsyncAnthropic(**self._client_kwargs())

    # ------------------------------------------------------------------
    # Provider calls (shared by sync and async)
    # ------------------------------------------------------------------

    def _payload(self, items: list[BatchItem], prompt: RactoPrompt) -> list[dict[str, Any]]:
        return _build_requests(items, prompt, self._model)

    def _submit_steps(
        self, client: Any, payload: Any, count: int, **options: Any
    ) -> Steps[BatchJobInfo]:
        batch = yield client.beta.messages.batches.create(requests=payload, **options)
        return _job_info(batch, count)

    def _poll_steps(self, client: Any, job_id: str) -> Steps[BatchJobInfo]:
        batch = yield client.beta.messages.batches.retrieve(job_id)
        rc = batch.request_counts
        total = (rc.processing + rc.succeeded + rc.errored + rc.canceled + rc.expired) if rc else 0
        return _job_info(batch, total)

    @staticmethod
    def _result_steps(client: Any, job_id: str) -> Steps[Any]:
        """The (sync or async) iterator over the job's results."""
        batch = yield client.beta.messages.batches.retrieve(job_id)
        if batch.processing_status != "ended":
            raise RuntimeError(
                f"Batch {job_id!r} is not completed yet "
                f"(processing_status={batch.processing_status!r})."
            )
        results = yield client.beta.messages.batches.results(job_id)
        return results

    # ------------------------------------------------------------------
    # Sync API
    # ------------------------------------------------------------------

    def submit_batch(
        self,
        items: list[BatchItem],
        *,
        prompt: RactoPrompt | None = None,
    ) -> BatchJobInfo:
        """Create an Anthropic Message Batch job.

        Returns immediately with a :class:`BatchJobInfo`
        (status = IN_PROGRESS).
        """
        return self._submit(items, prompt)

    def get_results(self, job_id: str) -> list[BatchResult]:
        """Stream and parse results for a completed batch job.

        Raises
        ------
        RuntimeError
            If the job is not yet completed.
        """
        client = self._sync_client()
        with provider_errors("anthropic"):
            results = drive(self._result_steps(client, job_id))
            return [_parse_anthropic_result(result) for result in results]

    def submit_and_wait(
        self,
        items: list[BatchItem],
        *,
        prompt: RactoPrompt | None = None,
        poll_interval_s: float = 60.0,
        max_wait_s: float = 86_400.0,
    ) -> list[BatchResult]:
        """Submit a batch and block until it completes, then return results.

        Parameters
        ----------
        poll_interval_s:
            Seconds between status-poll API calls.  Default ``60.0``.
        max_wait_s:
            Maximum total wait.  Default ``86400`` (24 h).
        """
        info = self.submit_batch(items, prompt=prompt)
        return self._wait(info, poll_interval_s, max_wait_s)

    # ------------------------------------------------------------------
    # Async API
    # ------------------------------------------------------------------

    async def asubmit_batch(
        self,
        items: list[BatchItem],
        *,
        prompt: RactoPrompt | None = None,
    ) -> BatchJobInfo:
        """Async variant of :meth:`submit_batch`."""
        return await self._asubmit(items, prompt)

    async def aget_results(self, job_id: str) -> list[BatchResult]:
        """Async variant of :meth:`get_results`."""
        client = self._async_client()
        with provider_errors("anthropic"):
            results = await adrive(self._result_steps(client, job_id))
            return [_parse_anthropic_result(result) async for result in results]

    async def asubmit_and_wait(
        self,
        items: list[BatchItem],
        *,
        prompt: RactoPrompt | None = None,
        poll_interval_s: float = 60.0,
        max_wait_s: float = 86_400.0,
    ) -> list[BatchResult]:
        """Async variant of :meth:`submit_and_wait`."""
        info = await self.asubmit_batch(items, prompt=prompt)
        return await self._await(info, poll_interval_s, max_wait_s)
