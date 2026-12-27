"""Fine-tuning datasets and the OpenAI / Anthropic tuners."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as Obj
from typing import Any
from unittest.mock import MagicMock

import pytest

from ractogateway.finetune import AnthropicFineTuner, OpenAIFineTuner, RactoDataset
from ractogateway.finetune.dataset import RactoTrainingExample, RactoTrainingMessage

PAIRS = [("What is 1+1?", "2"), ("What is 2+2?", "4")]


def _example(*turns: tuple[str, str]) -> RactoTrainingExample:
    return RactoTrainingExample([RactoTrainingMessage(role=r, content=c) for r, c in turns])


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_jsonl_round_trip(tmp_path: Path, provider: str) -> None:
    dataset = RactoDataset.from_pairs(PAIRS, system="Be brief.")
    path = tmp_path / "data.jsonl"
    path.write_text(dataset.to_jsonl_string(provider) + "\n\n", encoding="utf-8")
    loaded = RactoDataset.from_jsonl(path, provider)
    turns = [[(m.role, m.content) for m in ex.messages if m.role != "system"] for ex in loaded]
    assert turns == [[("user", q), ("assistant", a)] for q, a in PAIRS]


def test_validation_messages() -> None:
    assert RactoDataset().validate() == ["Dataset is empty."]
    assert RactoDataset.from_pairs(PAIRS).validate() == []
    dataset = RactoDataset(
        [
            _example(("system", "s")),
            _example(("user", " ")),
            _example(("user", "a"), ("assistant", "b"), ("user", "c")),
        ]
    )
    assert dataset.validate("openai") == [
        "[example 0] No user/assistant messages found.",
        "[example 1] Missing 'assistant' message.",
        "[example 1] Last message must be 'assistant', got 'user'.",
        "[example 1] Empty content in 'user' message.",
        "[example 2] Last message must be 'assistant', got 'user'.",
    ]
    assert dataset.validate("gemini") == [
        "[example 0] No user/assistant messages found.",
        "[example 1] Gemini needs at least one user+assistant pair.",
        "[example 1] Gemini requires equal user/assistant turns, got 1 user / 0 assistant.",
        "[example 2] Gemini requires equal user/assistant turns, got 2 user / 1 assistant.",
    ]


def _job(status: str, **fields: Any) -> Any:
    base = {"id": "job", "status": status, "model": "m", "created_at": 1, "error": None}
    return Obj(**{**base, "fine_tuned_model": "ft:m" if status == "succeeded" else None, **fields})


@pytest.fixture(params=[OpenAIFineTuner, AnthropicFineTuner])
def tuner(request: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr("ractogateway.finetune._jobs.time.sleep", lambda _s: None)
    made = request.param(api_key="k")
    client = MagicMock()
    client.files.create.return_value = Obj(id="file")
    client.beta.files.upload.return_value = Obj(id="file")
    client.fine_tuning.jobs.create.return_value = Obj(id="job")
    made._client = lambda: client
    made.jobs = client.fine_tuning.jobs
    return made


def test_run_pipeline(tuner: Any, capsys: Any) -> None:
    tuner.jobs.retrieve.side_effect = [_job("running"), _job("succeeded")]
    dataset = RactoDataset.from_pairs(PAIRS)
    model = tuner.run_pipeline(dataset, "base", validation_dataset=dataset, suffix="s")
    assert model == "ft:m"
    sent = tuner.jobs.create.call_args.kwargs
    assert (sent["training_file"], sent["validation_file"], sent["suffix"]) == (
        "file",
        "file",
        "s",
    )
    printed = capsys.readouterr().out
    assert f"[{type(tuner).__name__}] Uploading 2 training examples" in printed
    assert "Job job → running" in printed


def test_invalid_dataset_is_not_uploaded(tuner: Any) -> None:
    with pytest.raises(ValueError, match="Dataset is empty"):
        tuner.run_pipeline(RactoDataset(), verbose=False)
    tuner.jobs.create.assert_not_called()


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_job_that_ends_badly(tuner: Any, state: str) -> None:
    tuner.jobs.retrieve.return_value = _job(state, error="out of quota")
    with pytest.raises(RuntimeError, match=f"'{state}': out of quota"):
        tuner.wait_for_completion("job", verbose=False)


def test_job_without_a_model_name(tuner: Any) -> None:
    tuner.jobs.retrieve.return_value = _job("succeeded", fine_tuned_model=None)
    if isinstance(tuner, AnthropicFineTuner):
        assert tuner.wait_for_completion("job", verbose=False) == "job"
        return
    with pytest.raises(RuntimeError, match="no fine_tuned_model"):
        tuner.wait_for_completion("job", verbose=False)


def test_list_and_cancel(tuner: Any) -> None:
    tuner.jobs.list.return_value = Obj(data=[Obj(id="job")])
    tuner.jobs.retrieve.return_value = _job("running")
    tuner.jobs.cancel.return_value = Obj(id="job", status="cancelled")
    assert [j["status"] for j in tuner.list_jobs(limit=5)] == ["running"]
    assert tuner.cancel_job("job") == {"id": "job", "status": "cancelled"}


def test_openai_line_format() -> None:
    line = RactoDataset.from_pairs(PAIRS[:1], system="s").to_jsonl_string("openai")
    roles = [m["role"] for m in json.loads(line)["messages"]]
    assert roles == ["system", "user", "assistant"]
