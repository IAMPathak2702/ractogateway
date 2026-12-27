"""Job handling shared by the tuners with an OpenAI-style ``fine_tuning.jobs`` API."""

from __future__ import annotations

import time
from typing import Any, ClassVar

from ractogateway.finetune.dataset import RactoDataset


class JobsTuner:
    """List, cancel and wait for jobs; run the whole pipeline."""

    #: Dataset format, as :meth:`RactoDataset.validate` names it.
    _FORMAT: ClassVar[str]
    _SUCCESS: ClassVar[frozenset[str]] = frozenset({"succeeded"})

    def _client(self) -> Any:  # pragma: no cover - tuners override
        raise NotImplementedError

    def get_status(self, job_id: str) -> dict[str, Any]:  # pragma: no cover
        """Current status of a job."""
        raise NotImplementedError

    def upload_dataset(self, dataset: RactoDataset) -> str:  # pragma: no cover
        """Upload *dataset* and return its file id."""
        raise NotImplementedError

    def _log(self, message: str, verbose: bool) -> None:
        if verbose:
            print(f"[{type(self).__name__}] {message}")

    def list_jobs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent fine-tuning jobs (newest first)."""
        page = self._client().fine_tuning.jobs.list(limit=limit)
        return [self.get_status(job.id) for job in page.data]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancel a running fine-tuning job."""
        job = self._client().fine_tuning.jobs.cancel(job_id)
        return {"id": job.id, "status": job.status}

    def _wait(self, job_id: str, poll_interval: int, verbose: bool) -> dict[str, Any]:
        """Poll until the job ends; raise ``RuntimeError`` unless it succeeded."""
        while True:
            status = self.get_status(job_id)
            state = status["status"]
            self._log(f"Job {job_id} → {state}", verbose)
            if state in self._SUCCESS:
                return status
            if state in {"failed", "cancelled"}:
                error = status.get("error") or "Unknown error"
                raise RuntimeError(
                    f"Fine-tuning job {job_id} ended with status '{state}': {error}"
                )
            time.sleep(poll_interval)

    def _upload_all(
        self, dataset: RactoDataset, validation: RactoDataset | None, verbose: bool
    ) -> tuple[str, str | None]:
        """Validate and upload the training set and the optional validation set."""
        errors = dataset.validate(self._FORMAT)
        if errors:
            raise ValueError("Dataset validation failed:\n" + "\n".join(errors))
        stats = dataset.summary()
        self._log(
            f"Uploading {stats['examples']} training examples "
            f"({stats['multimodal_examples']} multimodal)…",
            verbose,
        )
        training_file = self.upload_dataset(dataset)
        self._log(f"Training file: {training_file}", verbose)
        if not validation:
            return training_file, None
        self._log(f"Uploading {len(validation)} validation examples…", verbose)
        validation_file = self.upload_dataset(validation)
        self._log(f"Validation file: {validation_file}", verbose)
        return training_file, validation_file


__all__ = ["JobsTuner"]
