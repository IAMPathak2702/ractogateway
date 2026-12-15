"""Run agents on a golden dataset ``n_trials`` times and report reliability.

:func:`evaluate_agent` / :func:`aevaluate_agent` (or :class:`AgentRunner`) actually
*execute* the agent — an ``AgentPipeline`` (``run`` / ``arun``), anything with a ``run``
method, or a plain (sync or async) callable — on every sample, normalise what it
returns into a :class:`Trajectory`, score it with the given metrics and aggregate:

* ``pass@k = 1 - C(n-c, k) / C(n, k)`` (at least one of k trials succeeds)
* ``pass^k = C(c, k) / C(n, k)`` (τ-bench: *all* k trials succeed)
* per-task success variance, mean steps / tokens / latency / cost, cost per success

An agent that raises is recorded as a failed trial; the run continues.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenDataset, GoldenSample
from ractogateway.evaluation._errors import DatasetError
from ractogateway.evaluation._judge import LLMJudge
from ractogateway.evaluation._report import EvaluationReport, SampleEvaluation
from ractogateway.evaluation._stats import mean, pass_at_k, pass_hat_k, stdev
from ractogateway.evaluation.agent._matching import CallMatcher, max_matching
from ractogateway.evaluation.agent._trajectory import (
    Trajectory,
    reference_trajectory,
    trajectory_from_sample,
)
from ractogateway.evaluation.llm._common import (
    JudgeCall,
    JudgedMetric,
    JudgePlan,
    as_bool,
    list_of_objects,
)

StateCheck = Callable[[Trajectory, GoldenSample], bool | float]


class TauReward(JudgedMetric):
    """τ²-bench style reward = **product** of the components in ``reward_basis``.

    * ``"state"`` / ``"db"`` — ``state_check(trajectory, sample) -> bool | float``: the
      gold standard (compare the environment after the run with the gold end state)
    * ``"env_assertion"`` — every callable in ``assertions`` returns True
    * ``"communicate"`` — every string in ``communicate_info`` (constructor or
      ``sample.metadata["communicate_info"]``) was conveyed in the final answer:
      τ-bench v1 substring check (case-insensitive, commas removed) or, with an
      ``llm``, a semantic judge (τ²-bench v2)
    * ``"action"`` — every reference call appears among the agent's calls (name equal,
      reference args a subset of the actual args)

    ``reward_basis=None`` uses every component that is configured / available.
    """

    name = "tau_reward"
    judge_required = False

    def __init__(
        self,
        llm: Any = None,
        *,
        state_check: StateCheck | None = None,
        assertions: Sequence[StateCheck] = (),
        communicate_info: Sequence[str] | None = None,
        action_match: bool = False,
        reward_basis: Iterable[str] | None = None,
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(llm, threshold=threshold)
        self.state_check = state_check
        self.assertions = list(assertions)
        self.communicate_info = list(communicate_info) if communicate_info is not None else None
        self.action_match = action_match
        self.reward_basis = None if reward_basis is None else {b.lower() for b in reward_basis}

    def _wanted(self, component: str, available: bool) -> bool:
        if self.reward_basis is None:
            return available
        alias = {"db": "state"}
        wanted = {alias.get(b, b) for b in self.reward_basis}
        if component in wanted and not available:
            raise DatasetError(f"TauReward component {component!r} is not configured")
        return component in wanted

    def _plan(self, sample: GoldenSample) -> JudgePlan:
        traj = trajectory_from_sample(sample)
        comps: dict[str, float] = {}
        if self._wanted("state", self.state_check is not None) and self.state_check is not None:
            comps["state"] = float(self.state_check(traj, sample))
        if self._wanted("env_assertion", bool(self.assertions)):
            comps["env_assertion"] = float(all(a(traj, sample) for a in self.assertions))
        if self._wanted("action", self.action_match):
            ref = reference_trajectory(sample)
            if ref is None:
                raise DatasetError("TauReward action component needs reference_tool_calls")
            matched = len(max_matching(ref.calls, traj.calls, _gold_action_match))
            comps["action"] = float(matched == len(ref.calls))
        info = (
            self.communicate_info
            if self.communicate_info is not None
            else sample.metadata.get("communicate_info")
        )
        communicated: list[dict[str, Any]] = []
        if self._wanted("communicate", bool(info)) and info:
            answer = traj.final_answer or ""
            if self.judge is None:
                flat = answer.lower().replace(",", "")
                communicated = [
                    {"info": i, "communicated": str(i).lower().replace(",", "") in flat}
                    for i in info
                ]
            else:
                communicated = yield JudgeCall(
                    LLMJudge.build_prompt(
                        "For each required piece of information decide whether the agent's "
                        "messages to the user conveyed it (same meaning; wording may differ).",
                        {"Agent messages": answer, "Required information": list(info)},
                        '{"items": [{"info": "...", "communicated": true|false}]}',
                    ),
                    list_of_objects("items", "info", "communicated"),
                )
            comps["communicate"] = float(all(as_bool(c["communicated"]) for c in communicated))
        if not comps:
            return self.result(None, reason="no reward components configured")
        reward = 1.0
        for v in comps.values():
            reward *= max(0.0, min(1.0, v))
        return self.result(
            reward,
            reason=", ".join(f"{k}={v:g}" for k, v in comps.items()),
            components=comps,
            communicated=communicated,
        )


_GOLD = CallMatcher("superset")


def _gold_action_match(gold: Any, actual: Any) -> bool:
    return _GOLD(actual, gold)


# ── report models ─────────────────────────────────────────────────────────


class TrialResult(BaseModel):
    """One execution of the agent on one task."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    trial: int
    success: bool
    results: dict[str, MetricResult] = Field(default_factory=dict)
    trajectory: Trajectory | None = None
    error: str | None = None
    latency_ms: float | None = None


class TaskResult(BaseModel):
    """All trials of one golden sample."""

    sample_id: str
    trials: list[TrialResult] = Field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.trials)

    @property
    def successes(self) -> int:
        return sum(1 for t in self.trials if t.success)

    @property
    def success_rate(self) -> float | None:
        return self.successes / self.n if self.n else None

    def pass_at(self, k: int) -> float | None:
        return pass_at_k(self.n, self.successes, k) if 0 < k <= self.n else None

    def pass_hat(self, k: int) -> float | None:
        return pass_hat_k(self.n, self.successes, k) if 0 < k <= self.n else None


def _trial_values(tasks: Sequence[TaskResult], attr: str) -> list[float]:
    out: list[float] = []
    for task in tasks:
        for t in task.trials:
            if t.trajectory is None:
                continue
            value = getattr(t.trajectory, attr)
            if value is not None:
                out.append(float(value))
    return out


class AgentEvaluationReport(BaseModel):
    """Reliability report: pass@k, pass^k, variance and cost/latency aggregates."""

    name: str = "agent_evaluation"
    n_trials: int = 1
    tasks: list[TaskResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def ks(self) -> list[int]:
        return list(range(1, self.n_trials + 1))

    def pass_at_k(self, k: int) -> float | None:
        vals = [v for t in self.tasks if (v := t.pass_at(k)) is not None]
        return mean(vals)

    def pass_hat_k(self, k: int) -> float | None:
        vals = [v for t in self.tasks if (v := t.pass_hat(k)) is not None]
        return mean(vals)

    @property
    def success_rate(self) -> float | None:
        total = sum(t.n for t in self.tasks)
        return sum(t.successes for t in self.tasks) / total if total else None

    @property
    def success_variance(self) -> float | None:
        """Mean within-task Bernoulli variance ``p(1 - p)`` (0 = perfectly consistent)."""
        rates = [r for t in self.tasks if (r := t.success_rate) is not None]
        return mean([r * (1 - r) for r in rates])

    def summary(self) -> dict[str, Any]:
        rates = [r for t in self.tasks if (r := t.success_rate) is not None]
        costs = _trial_values(self.tasks, "cost")
        successes = sum(t.successes for t in self.tasks)
        metric_names: list[str] = []
        for task in self.tasks:
            for trial in task.trials:
                metric_names.extend(n for n in trial.results if n not in metric_names)
        metric_means = {
            n: mean(
                [
                    res.score
                    for task in self.tasks
                    for trial in task.trials
                    if (res := trial.results.get(n)) is not None and res.score is not None
                ]
            )
            for n in metric_names
        }
        return {
            "tasks": len(self.tasks),
            "n_trials": self.n_trials,
            "success_rate": self.success_rate,
            "pass_at_k": {k: self.pass_at_k(k) for k in self.ks},
            "pass_hat_k": {k: self.pass_hat_k(k) for k in self.ks},
            "success_variance": self.success_variance,
            "task_success_rate_stdev": stdev(rates),
            "errors": sum(1 for t in self.tasks for tr in t.trials if tr.error),
            "mean_steps": mean(_trial_values(self.tasks, "n_calls")),
            "mean_tokens": mean(_trial_values(self.tasks, "tokens")),
            "mean_latency_ms": mean(_trial_values(self.tasks, "latency_ms")),
            "mean_cost": mean(costs),
            "cost_per_success": (sum(costs) / successes) if costs and successes else None,
            "metrics": metric_means,
        }

    def to_evaluation_report(self) -> EvaluationReport:
        """Flatten trials (``<sample_id>#t<i>``) into a core :class:`EvaluationReport`."""
        samples = [
            SampleEvaluation(
                sample_id=f"{task.sample_id}#t{trial.trial}",
                results=trial.results,
                latency_ms=trial.latency_ms,
            )
            for task in self.tasks
            for trial in task.trials
        ]
        return EvaluationReport(name=self.name, samples=samples, metadata=self.metadata)

    def to_json(self) -> str:
        data = {"name": self.name, "summary": self.summary(), **self.model_dump(mode="json")}
        return json.dumps(data, ensure_ascii=False, indent=2, default=str)

    def to_markdown(self) -> str:
        s = self.summary()

        def f(v: Any) -> str:
            return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

        lines = [
            f"# {self.name}",
            "",
            f"Tasks: {s['tasks']} | trials per task: {s['n_trials']} | "
            f"success rate: {f(s['success_rate'])} | errors: {s['errors']}",
            "",
            "| k | pass@k | pass^k |",
            "|---|---|---|",
            *(f"| {k} | {f(s['pass_at_k'][k])} | {f(s['pass_hat_k'][k])} |" for k in self.ks),
            "",
            f"Mean steps: {f(s['mean_steps'])} | mean tokens: {f(s['mean_tokens'])} | "
            f"mean latency ms: {f(s['mean_latency_ms'])} | cost/success: "
            f"{f(s['cost_per_success'])}",
        ]
        if s["metrics"]:
            lines += ["", "| metric | mean |", "|---|---|"]
            lines += [f"| {n} | {f(v)} |" for n, v in s["metrics"].items()]
        return "\n".join(lines) + "\n"


# ── runner ────────────────────────────────────────────────────────────────

SuccessFn = Callable[[TrialResult], bool]


def _default_success(trial: TrialResult) -> bool:
    if trial.error is not None:
        return False
    if trial.results:
        return all(r.error is None and r.passed is not False for r in trial.results.values())
    return bool(trial.trajectory is not None and trial.trajectory.finished)


class AgentRunner:
    """Execute an agent on each golden sample ``n_trials`` times and score each run.

    Parameters
    ----------
    agent:
        ``AgentPipeline`` / ``AsyncAgentPipeline`` / any object with ``run`` (and
        optionally ``arun``), or a callable.  The return value may be an
        ``AgentResult``, ``LLMResponse``, :class:`Trajectory`, message list, call list,
        dict or plain string.
    metrics:
        Metrics scored on every trial (deterministic and/or judged).
    n_trials:
        Runs per sample (``n`` in pass@k / pass^k).
    input_fn:
        Builds the agent input from a sample (default: ``sample.user_input``); with
        ``pass_sample=True`` the whole sample is passed.
    success_fn:
        Decides trial success (default: every metric passed, no error; with no
        metrics, the run finished).
    max_concurrency:
        Trials in flight (threads for sync, a semaphore for async).
    timeout:
        Per-trial timeout in seconds (async only).
    """

    def __init__(
        self,
        agent: Any,
        metrics: Sequence[BaseMetric] = (),
        *,
        n_trials: int = 1,
        input_fn: Callable[[GoldenSample], Any] | None = None,
        pass_sample: bool = False,
        success_fn: SuccessFn | None = None,
        max_concurrency: int = 4,
        timeout: float | None = None,
        raise_exceptions: bool = False,
        name: str | None = None,
    ) -> None:
        if n_trials < 1:
            raise ValueError("n_trials must be >= 1")
        self.agent = agent
        self.metrics = list(metrics)
        self.n_trials = n_trials
        self.input_fn = input_fn
        self.pass_sample = pass_sample
        self.success_fn = success_fn or _default_success
        self.max_concurrency = max(1, max_concurrency)
        self.timeout = timeout
        self.raise_exceptions = raise_exceptions
        self.name = name

    # ── agent invocation ─────────────────────────────────────────────────
    def _input(self, sample: GoldenSample) -> Any:
        if self.input_fn is not None:
            return self.input_fn(sample)
        if self.pass_sample:
            return sample
        if not sample.user_input:
            raise DatasetError(f"Sample {sample.id!r} has no user_input to give the agent")
        return sample.user_input

    def _call_sync(self, payload: Any) -> Any:
        fn = self.agent.run if hasattr(self.agent, "run") else self.agent
        out = fn(payload)
        if inspect.isawaitable(out):
            return asyncio.run(_await(out))
        return out

    async def _call_async(self, payload: Any) -> Any:
        if hasattr(self.agent, "arun"):
            return await self.agent.arun(payload)
        fn = self.agent.run if hasattr(self.agent, "run") else self.agent
        if inspect.iscoroutinefunction(fn):
            return await fn(payload)
        out = await asyncio.to_thread(fn, payload)
        return await out if inspect.isawaitable(out) else out

    # ── scoring ──────────────────────────────────────────────────────────
    @staticmethod
    def scored_sample(sample: GoldenSample, traj: Trajectory) -> GoldenSample:
        """A copy of *sample* carrying the run's trajectory and final answer."""
        return sample.model_copy(
            update={
                "response": traj.final_answer,
                "tool_calls": traj.to_tool_call_dicts(),
                "metadata": {**sample.metadata, "trajectory": traj},
            }
        )

    def _failure(self, metric: BaseMetric, exc: Exception) -> MetricResult:
        if self.raise_exceptions:
            raise exc
        return MetricResult(name=metric.name, score=None, error=f"{type(exc).__name__}: {exc}")

    def _finish_trial(
        self,
        trial: int,
        traj: Trajectory | None,
        results: dict[str, MetricResult],
        error: str | None,
        latency: float,
    ) -> TrialResult:
        res = TrialResult(
            trial=trial,
            success=False,
            results=results,
            trajectory=traj,
            error=error,
            latency_ms=latency,
        )
        res.success = bool(self.success_fn(res))
        return res

    @staticmethod
    def _to_traj(raw: Any, latency: float) -> Trajectory:
        traj = Trajectory.coerce(raw)
        if traj.latency_ms is None:
            traj = traj.model_copy(update={"latency_ms": latency})
        return traj

    def _run_trial(self, sample: GoldenSample, trial: int) -> TrialResult:
        t0 = time.perf_counter()
        try:
            raw = self._call_sync(self._input(sample))
            latency = (time.perf_counter() - t0) * 1000
            traj = self._to_traj(raw, latency)
        except Exception as exc:  # boundary: cleaned up / converted, then re-raised
            if self.raise_exceptions:
                raise
            latency = (time.perf_counter() - t0) * 1000
            return self._finish_trial(trial, None, {}, f"{type(exc).__name__}: {exc}", latency)
        scored = self.scored_sample(sample, traj)
        results: dict[str, MetricResult] = {}
        for m in self.metrics:
            try:
                results[m.name] = m.score(scored)
            except Exception as exc:  # noqa: BLE001 - metric isolation: one failing metric is recorded, not fatal
                results[m.name] = self._failure(m, exc)
        return self._finish_trial(trial, traj, results, traj.error, latency)

    async def _arun_trial(self, sample: GoldenSample, trial: int) -> TrialResult:
        t0 = time.perf_counter()
        try:
            coro = self._call_async(self._input(sample))
            raw = await (asyncio.wait_for(coro, self.timeout) if self.timeout else coro)
            latency = (time.perf_counter() - t0) * 1000
            traj = self._to_traj(raw, latency)
        except Exception as exc:  # boundary: cleaned up / converted, then re-raised
            if self.raise_exceptions:
                raise
            latency = (time.perf_counter() - t0) * 1000
            return self._finish_trial(trial, None, {}, f"{type(exc).__name__}: {exc}", latency)
        scored = self.scored_sample(sample, traj)

        async def one(m: BaseMetric) -> MetricResult:
            try:
                return await m.ascore(scored)
            except Exception as exc:  # noqa: BLE001 - metric isolation: one failing metric is recorded, not fatal
                return self._failure(m, exc)

        values = await asyncio.gather(*(one(m) for m in self.metrics))
        results = {m.name: v for m, v in zip(self.metrics, values, strict=True)}
        return self._finish_trial(trial, traj, results, traj.error, latency)

    def _report(
        self, ds: GoldenDataset, trials: dict[tuple[int, int], TrialResult]
    ) -> AgentEvaluationReport:
        tasks = [
            TaskResult(
                sample_id=s.id or str(i),
                trials=[trials[(i, t)] for t in range(self.n_trials)],
            )
            for i, s in enumerate(ds.samples)
        ]
        return AgentEvaluationReport(
            name=self.name or ds.name,
            n_trials=self.n_trials,
            tasks=tasks,
            metadata={
                "metrics": [m.name for m in self.metrics],
                "dataset_size": len(ds),
                "agent": type(self.agent).__name__,
            },
        )

    def run(
        self, dataset: Any, *, field_map: dict[str, str] | None = None
    ) -> AgentEvaluationReport:
        ds = GoldenDataset.load(dataset, field_map=field_map)
        jobs = [(i, t) for i in range(len(ds)) for t in range(self.n_trials)]
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            done = list(pool.map(lambda j: self._run_trial(ds.samples[j[0]], j[1]), jobs))
        return self._report(ds, dict(zip(jobs, done, strict=True)))

    async def arun(
        self, dataset: Any, *, field_map: dict[str, str] | None = None
    ) -> AgentEvaluationReport:
        ds = GoldenDataset.load(dataset, field_map=field_map)
        sem = asyncio.Semaphore(self.max_concurrency)
        jobs = [(i, t) for i in range(len(ds)) for t in range(self.n_trials)]

        async def guarded(i: int, t: int) -> TrialResult:
            async with sem:
                return await self._arun_trial(ds.samples[i], t)

        done = await asyncio.gather(*(guarded(i, t) for i, t in jobs))
        return self._report(ds, dict(zip(jobs, done, strict=True)))


async def _await(aw: Any) -> Any:
    return await aw


def evaluate_agent(
    agent: Any,
    dataset: Any,
    metrics: Sequence[BaseMetric] = (),
    *,
    n_trials: int = 1,
    **kwargs: Any,
) -> AgentEvaluationReport:
    """Run *agent* on every sample ``n_trials`` times (sync).  See :class:`AgentRunner`."""
    field_map = kwargs.pop("field_map", None)
    return AgentRunner(agent, metrics, n_trials=n_trials, **kwargs).run(
        dataset, field_map=field_map
    )


async def aevaluate_agent(
    agent: Any,
    dataset: Any,
    metrics: Sequence[BaseMetric] = (),
    *,
    n_trials: int = 1,
    **kwargs: Any,
) -> AgentEvaluationReport:
    """Async :func:`evaluate_agent` (uses ``arun`` / async callables when available)."""
    field_map = kwargs.pop("field_map", None)
    return await AgentRunner(agent, metrics, n_trials=n_trials, **kwargs).arun(
        dataset, field_map=field_map
    )


def score_trajectory(
    trajectory: Any, metrics: Sequence[BaseMetric], sample: GoldenSample | None = None
) -> dict[str, MetricResult]:
    """Score one already-recorded trajectory (anything :meth:`Trajectory.coerce` takes)."""
    traj = Trajectory.coerce(trajectory)
    base = sample or GoldenSample(id="0")
    scored = AgentRunner.scored_sample(base, traj)
    out: dict[str, MetricResult] = {}
    for m in metrics:
        try:
            out[m.name] = m.score(scored)
        except Exception as exc:  # noqa: BLE001 - metric isolation: one failing metric is recorded, not fatal
            out[m.name] = MetricResult(
                name=m.name, score=None, error=f"{type(exc).__name__}: {exc}"
            )
    return out
