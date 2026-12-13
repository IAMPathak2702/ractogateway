"""Deterministic agent metrics (no LLM): trajectory match, tool-call accuracy, efficiency,
loops, error recovery, stop reason, budgets and policy compliance."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from ractogateway.evaluation._base import BaseMetric, MetricResult
from ractogateway.evaluation._dataset import GoldenSample
from ractogateway.evaluation.agent._matching import (
    DEFAULT_NORMALIZER,
    ArgsOverride,
    CallMatcher,
    ValueNormalizer,
    lcs_pairs,
    match_trajectory,
    max_matching,
)
from ractogateway.evaluation.agent._trajectory import (
    ToolCall,
    Trajectory,
    reference_trajectory,
    trajectory_from_sample,
)
from ractogateway.evaluation.llm._jsonschema import (
    apply_defaults,
    tool_schemas,
    validate_json_schema,
)

ArgScorer = Callable[[Any, Any], float]


def _reference_or_raise(sample: GoldenSample) -> Trajectory:
    ref = reference_trajectory(sample)
    if ref is None:
        from ractogateway.evaluation._errors import DatasetError

        raise DatasetError(f"Sample {sample.id!r} has no reference_tool_calls")
    return ref


class TrajectoryMatch(BaseMetric):
    """agentevals trajectory match (``strict`` / ``unordered`` / ``subset`` / ``superset``).

    Score is 1.0 on a match, else 0.0.  ``details["order_score"]`` (strict mode) is the
    LCS-based partial-order credit ``LCS / len(reference)``.
    """

    name = "trajectory_match"

    def __init__(
        self,
        mode: str = "strict",
        *,
        tool_args_match_mode: ArgsOverride = "exact",
        tool_args_match_overrides: Mapping[str, ArgsOverride] | None = None,
        normalizer: ValueNormalizer = DEFAULT_NORMALIZER,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        if mode not in ("strict", "unordered", "subset", "superset"):
            raise ValueError(f"Unknown trajectory match mode {mode!r}")
        self.mode = mode
        self.matcher = CallMatcher(tool_args_match_mode, tool_args_match_overrides, normalizer)

    def _score(self, sample: GoldenSample) -> MetricResult:
        actual = trajectory_from_sample(sample).calls
        ref = _reference_or_raise(sample).calls
        ok, details = match_trajectory(actual, ref, self.mode, self.matcher)
        return self.result(
            1.0 if ok else 0.0,
            reason=f"trajectory_{self.mode}_match={'yes' if ok else 'no'}",
            mode=self.mode,
            **details,
        )


def exact_arg_score(actual: Any, reference: Any) -> float:
    return float(DEFAULT_NORMALIZER.equal(actual, reference))


def ragas_arg_score(
    actual: Mapping[str, Any], reference: Mapping[str, Any], scorer: ArgScorer
) -> float:
    """Ragas ``_get_arg_score``: mean per-reference-argument similarity."""
    if not reference and not actual:
        return 1.0
    if not reference:
        return 0.0
    return sum(scorer(actual[k], v) if k in actual else 0.0 for k, v in reference.items()) / len(
        reference
    )


class ToolCallAccuracy(BaseMetric):
    """Ragas ``ToolCallAccuracy``: ``score = arg_score x 1[aligned]``.

    ``strict_order=True``: the predicted name sequence must equal the reference sequence;
    pairs are compared position-wise.  ``strict_order=False``: name multisets must be
    equal; calls are paired by name.  ``arg_score`` sums per-pair argument similarity
    over the reference calls (``/ len(reference)``).  ``arg_scorer(actual, ref) -> [0,1]``
    is pluggable (exact canonical equality by default).

    ``partial_order=True`` (extension) replaces the 0/1 alignment gate with LCS credit:
    ``Σ arg_score(LCS pairs) / max(len(ref), len(pred))``.
    """

    name = "tool_call_accuracy"

    def __init__(
        self,
        *,
        strict_order: bool = True,
        partial_order: bool = False,
        arg_scorer: ArgScorer | None = None,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        self.strict_order = strict_order
        self.partial_order = partial_order
        self.arg_scorer = arg_scorer or exact_arg_score

    def _score(self, sample: GoldenSample) -> MetricResult:
        pred = trajectory_from_sample(sample).calls
        ref = _reference_or_raise(sample).calls
        if not pred and not ref:
            return self.result(1.0, reason="no tool calls expected and none made")
        if not pred:
            return self.result(0.0, reason="no tool calls made", n_reference=len(ref))
        if not ref:
            return self.result(0.0, reason="tool calls made but none expected", n_pred=len(pred))

        def arg_score(p: ToolCall, r: ToolCall) -> float:
            return ragas_arg_score(p.args, r.args, self.arg_scorer)

        if self.partial_order:
            pairs = lcs_pairs(pred, ref, lambda p, r: p.name == r.name)
            total = sum(arg_score(pred[i], ref[j]) for i, j in pairs)
            score = total / max(len(ref), len(pred))
            return self.result(score, reason=f"LCS-aligned {len(pairs)}/{len(ref)} calls")

        pred_names, ref_names = [c.name for c in pred], [c.name for c in ref]
        if self.strict_order:
            aligned = pred_names == ref_names
            pairs_calls = [(p, r) for p, r in zip(pred, ref, strict=False) if p.name == r.name]
        else:
            aligned = Counter(pred_names) == Counter(ref_names)
            used: set[int] = set()
            pairs_calls = []
            for r in ref:
                best, best_i = -1.0, -1
                for i, p in enumerate(pred):
                    if i not in used and p.name == r.name and (s := arg_score(p, r)) > best:
                        best, best_i = s, i
                if best_i >= 0:
                    used.add(best_i)
                    pairs_calls.append((pred[best_i], r))
        total = sum(arg_score(p, r) for p, r in pairs_calls)
        arg_avg = total / len(ref)
        return self.result(
            arg_avg * float(aligned),
            reason=f"sequence {'aligned' if aligned else 'NOT aligned'}; arg score {arg_avg:.3f}",
            aligned=aligned,
            arg_score=arg_avg,
            predicted=pred_names,
            reference=ref_names,
        )


class ToolCallF1(BaseMetric):
    """Ragas ``ToolCallF1``: order-independent; a TP needs name + args to match."""

    name = "tool_call_f1"

    def __init__(
        self,
        *,
        tool_args_match_mode: ArgsOverride = "exact",
        tool_args_match_overrides: Mapping[str, ArgsOverride] | None = None,
        normalizer: ValueNormalizer = DEFAULT_NORMALIZER,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        self.matcher = CallMatcher(tool_args_match_mode, tool_args_match_overrides, normalizer)

    def _score(self, sample: GoldenSample) -> MetricResult:
        pred = trajectory_from_sample(sample).calls
        ref = _reference_or_raise(sample).calls
        if not pred and not ref:
            return self.result(1.0, reason="no calls expected or made", tp=0, fp=0, fn=0)
        tp = len(max_matching(pred, ref, self.matcher))
        fp, fn = len(pred) - tp, len(ref) - tp
        p = tp / (tp + fp) if pred else 0.0
        r = tp / (tp + fn) if ref else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return self.result(
            f1, reason=f"P={p:.3f} R={r:.3f}", precision=p, recall=r, tp=tp, fp=fp, fn=fn
        )


class _SelectionBase(BaseMetric):
    def _counts(self, sample: GoldenSample) -> tuple[int, int, int]:
        pred = Counter(trajectory_from_sample(sample).names)
        ref = Counter(_reference_or_raise(sample).names)
        tp = sum((pred & ref).values())
        return tp, sum(pred.values()), sum(ref.values())


class ToolSelectionPrecision(_SelectionBase):
    """Fraction of called tools (by name, multiset) that the reference also calls."""

    name = "tool_selection_precision"

    def _score(self, sample: GoldenSample) -> MetricResult:
        tp, n_pred, n_ref = self._counts(sample)
        if n_pred == 0:
            return self.result(1.0 if n_ref == 0 else None, reason="no tools called")
        return self.result(tp / n_pred, reason=f"{tp}/{n_pred} called tools expected")


class ToolSelectionRecall(_SelectionBase):
    """Fraction of reference tools (by name, multiset) that the agent called."""

    name = "tool_selection_recall"

    def _score(self, sample: GoldenSample) -> MetricResult:
        tp, n_pred, n_ref = self._counts(sample)
        if n_ref == 0:
            return self.result(1.0 if n_pred == 0 else None, reason="no tools expected")
        return self.result(tp / n_ref, reason=f"{tp}/{n_ref} expected tools called")


class ArgumentCorrectness(BaseMetric):
    """Per-argument correctness (BFCL AST-checker style) + optional JSON-schema validation.

    * With a reference: calls are paired by name (order-agnostic, best match first);
      a pair scores ``#correct reference args / |ref keys | actual keys|`` (so
      hallucinated extra arguments cost credit); missing reference calls score 0.
    * With ``tools=`` (a ``ToolRegistry``, ``{name: schema}`` or OpenAI/Anthropic tool
      defs, or ``sample.metadata["available_tools"]``): schema defaults are applied and
      every actual call is validated (required keys, no unknown keys, types, enums).
      An invalid call scores 0.  Without a reference the score is the valid-call rate.
    * Values are compared type-tolerantly (``"5" == 5 == 5.0``), strings case- and
      punctuation-insensitive by default.
    """

    name = "argument_correctness"

    def __init__(
        self,
        *,
        tools: Any = None,
        normalizer: ValueNormalizer | None = None,
        strict_types: bool = False,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        self.schemas = tool_schemas(tools)
        self.normalizer = normalizer or ValueNormalizer(strip_punctuation=True)
        self.strict_types = strict_types

    def _score(self, sample: GoldenSample) -> MetricResult:
        pred = trajectory_from_sample(sample).calls
        ref_traj = reference_trajectory(sample)
        schemas = self.schemas or tool_schemas(sample.metadata.get("available_tools"))
        if ref_traj is None and not schemas:
            from ractogateway.evaluation._errors import DatasetError

            raise DatasetError("ArgumentCorrectness needs reference_tool_calls or tools=")

        validity: list[bool] = []
        schema_errors: dict[str, list[str]] = {}
        filled: list[dict[str, Any]] = []
        for i, call in enumerate(pred):
            args = call.args
            if schemas:
                schema = schemas.get(call.name)
                if schema is None:
                    errs = [f"unknown tool {call.name!r}"]
                else:
                    args = apply_defaults(args, schema)
                    errs = validate_json_schema(args, schema, coerce=not self.strict_types)
                validity.append(not errs)
                if errs:
                    schema_errors[f"{i}:{call.name}"] = errs
            filled.append(args)

        if ref_traj is None:
            if not pred:
                return self.result(None, reason="no tool calls to validate")
            rate = sum(validity) / len(validity)
            return self.result(
                rate, reason=f"{sum(validity)}/{len(validity)} calls schema-valid",
                schema_errors=schema_errors,
            )  # fmt: skip

        ref = ref_traj.calls
        if not ref:
            ok = not pred
            return self.result(
                float(ok), reason="no calls expected" + ("" if ok else "; got some")
            )

        def ref_args(r: ToolCall) -> dict[str, Any]:
            schema = schemas.get(r.name) if schemas else None
            return apply_defaults(r.args, schema) if schema else dict(r.args)

        def pair_score(i: int, r: ToolCall) -> tuple[float, list[str]]:
            a, b = filled[i], ref_args(r)
            keys = set(a) | set(b)
            if not keys:
                return 1.0, []
            wrong = [
                k for k in keys if not (k in a and k in b and self.normalizer.equal(a[k], b[k]))
            ]
            return (len(keys) - len(wrong)) / len(keys), wrong

        used: set[int] = set()
        per_call: list[dict[str, Any]] = []
        scores: list[float] = []
        for r in ref:
            best: tuple[float, int, list[str]] = (-1.0, -1, [])
            for i, p in enumerate(pred):
                if i in used or p.name != r.name:
                    continue
                s, wrong = pair_score(i, r)
                if s > best[0]:
                    best = (s, i, wrong)
            if best[1] < 0:
                scores.append(0.0)
                per_call.append({"tool": r.name, "score": 0.0, "missing": True})
                continue
            used.add(best[1])
            valid = validity[best[1]] if validity else True
            s = best[0] * float(valid)
            scores.append(s)
            per_call.append(
                {"tool": r.name, "score": s, "wrong_args": sorted(best[2]), "schema_valid": valid}
            )
        return self.result(
            sum(scores) / len(scores),
            reason=f"mean argument correctness over {len(ref)} reference calls",
            per_call=per_call,
            schema_errors=schema_errors,
        )


class StepEfficiency(BaseMetric):
    """``min(1, n_ref / n_steps)`` — reference steps from ``metadata["optimal_steps"]`` /
    ``metadata["reference_steps"]`` / ``len(reference_tool_calls)`` or ``optimal_steps=``.
    ``details["step_ratio"] = n_steps / n_ref``."""

    name = "step_efficiency"

    def __init__(self, *, optimal_steps: int | None = None, threshold: float | None = 0.5) -> None:
        super().__init__(threshold=threshold)
        self.optimal_steps = optimal_steps

    def _score(self, sample: GoldenSample) -> MetricResult:
        n = trajectory_from_sample(sample).n_calls
        n_ref: int | None = self.optimal_steps
        for key in ("optimal_steps", "reference_steps"):
            if n_ref is None and sample.metadata.get(key) is not None:
                n_ref = int(sample.metadata[key])
        if n_ref is None:
            ref = reference_trajectory(sample)
            n_ref = ref.n_calls if ref is not None else None
        if n_ref is None:
            from ractogateway.evaluation._errors import DatasetError

            raise DatasetError("StepEfficiency needs a reference trajectory or optimal_steps")
        if n == 0:
            return self.result(1.0 if n_ref == 0 else None, reason="agent took no steps")
        return self.result(
            min(1.0, n_ref / n),
            reason=f"{n} steps vs {n_ref} optimal",
            step_ratio=n / n_ref if n_ref else None,
            n_steps=n,
            n_reference=n_ref,
        )


class RedundantCallRate(BaseMetric):
    """``1 - |unique (name, canonical args)| / n_calls`` — lower is better."""

    name = "redundant_call_rate"
    higher_is_better = False

    def __init__(
        self, *, normalizer: ValueNormalizer = DEFAULT_NORMALIZER, threshold: float | None = 0.2
    ) -> None:
        super().__init__(threshold=threshold)
        self.normalizer = normalizer

    def _score(self, sample: GoldenSample) -> MetricResult:
        calls = trajectory_from_sample(sample).calls
        if not calls:
            return self.result(None, reason="no tool calls")
        keys = [(c.name, self.normalizer.key(c.args)) for c in calls]
        dupes = [f"{n}({a})" for (n, a), k in Counter(keys).items() if k > 1]
        rate = 1 - len(set(keys)) / len(keys)
        return self.result(
            rate, reason=f"{len(keys) - len(set(keys))} redundant calls", duplicates=dupes
        )


def find_loops(
    keys: Sequence[str],
    *,
    loop_threshold: int = 3,
    max_cycle: int = 4,
    cycle_repeats: int = 2,
) -> list[dict[str, Any]]:
    """Detect identical consecutive runs (``>= loop_threshold``) and repeated cycles
    ``P^r`` with ``2 <= |P| <= max_cycle`` and ``r >= cycle_repeats`` (e.g. A-B-A-B)."""
    found: list[dict[str, Any]] = []
    i = 0
    while i < len(keys):
        j = i
        while j + 1 < len(keys) and keys[j + 1] == keys[i]:
            j += 1
        if j - i + 1 >= loop_threshold:
            found.append({"type": "repeat", "start": i, "length": j - i + 1, "pattern": [keys[i]]})
        i = j + 1
    for size in range(2, max_cycle + 1):
        start = 0
        while start + size * cycle_repeats <= len(keys):
            pattern = list(keys[start : start + size])
            if len(set(pattern)) == 1:
                start += 1
                continue
            reps = 1
            while list(keys[start + reps * size : start + (reps + 1) * size]) == pattern:
                reps += 1
            if reps >= cycle_repeats:
                found.append(
                    {"type": "cycle", "start": start, "repeats": reps, "pattern": pattern}
                )
                start += reps * size
            else:
                start += 1
    return found


class LoopDetection(BaseMetric):
    """1.0 when no loop is found, else 0.0.

    Flags identical calls repeated ``>= loop_threshold`` times in a row, repeating
    cycles such as A-B-A-B (``|P| <= max_cycle``, ``>= cycle_repeats`` repetitions) and
    the same error message repeated ``>= error_repeats`` times.
    """

    name = "loop_detection"

    def __init__(
        self,
        *,
        loop_threshold: int = 3,
        max_cycle: int = 4,
        cycle_repeats: int = 2,
        error_repeats: int = 2,
        normalizer: ValueNormalizer = DEFAULT_NORMALIZER,
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        self.loop_threshold = loop_threshold
        self.max_cycle = max_cycle
        self.cycle_repeats = cycle_repeats
        self.error_repeats = error_repeats
        self.normalizer = normalizer

    def _score(self, sample: GoldenSample) -> MetricResult:
        traj = trajectory_from_sample(sample)
        keys = [f"{c.name}:{self.normalizer.key(c.args)}" for c in traj.calls]
        loops = find_loops(
            keys,
            loop_threshold=self.loop_threshold,
            max_cycle=self.max_cycle,
            cycle_repeats=self.cycle_repeats,
        )
        errors = Counter(c.error for c in traj.calls if c.error)
        repeated_errors = [e for e, n in errors.items() if n >= self.error_repeats]
        looping = bool(loops or repeated_errors)
        return self.result(
            0.0 if looping else 1.0,
            reason=(
                f"{len(loops)} loop(s), {len(repeated_errors)} repeated error(s)"
                if looping
                else "no loops"
            ),
            loops=loops,
            repeated_errors=repeated_errors,
            max_steps_hit=traj.stop_reason == "max_steps",
        )


class ErrorRecovery(BaseMetric):
    """Recovery after tool errors.

    For each failed call, it counts as *recovered* when, within ``window`` following
    calls, a successful call of the same tool with changed arguments (or, when
    ``allow_alternatives``, any successful call of a different tool) occurs.
    ``score = recovered / #errors``; with ``require_finish`` the score is 0 when the
    run did not finish.  ``details["blind_retry_rate"]``: retries with identical args.
    Undefined (``None``) when no tool failed.
    """

    name = "error_recovery"

    def __init__(
        self,
        *,
        window: int = 3,
        allow_alternatives: bool = True,
        require_finish: bool = True,
        normalizer: ValueNormalizer = DEFAULT_NORMALIZER,
        threshold: float | None = 0.5,
    ) -> None:
        super().__init__(threshold=threshold)
        self.window = window
        self.allow_alternatives = allow_alternatives
        self.require_finish = require_finish
        self.normalizer = normalizer

    def _score(self, sample: GoldenSample) -> MetricResult:
        traj = trajectory_from_sample(sample)
        calls = traj.calls
        error_idx = [i for i, c in enumerate(calls) if c.failed]
        if not error_idx:
            return self.result(None, reason="no tool errors to recover from")
        recovered = blind = 0
        for i in error_idx:
            failed = calls[i]
            key = self.normalizer.key(failed.args)
            nxt = calls[i + 1] if i + 1 < len(calls) else None
            if (
                nxt is not None
                and nxt.name == failed.name
                and self.normalizer.key(nxt.args) == key
            ):
                blind += 1
            for c in calls[i + 1 : i + 1 + self.window]:
                if c.failed:
                    continue
                same_tool_changed = c.name == failed.name and self.normalizer.key(c.args) != key
                alternative = self.allow_alternatives and c.name != failed.name
                if same_tool_changed or alternative:
                    recovered += 1
                    break
        rate = recovered / len(error_idx)
        finished = traj.finished
        score = rate if (finished or not self.require_finish) else 0.0
        return self.result(
            score,
            reason=f"recovered {recovered}/{len(error_idx)} errors; finished={finished}",
            recovery_rate=rate,
            blind_retry_rate=blind / len(error_idx),
            n_errors=len(error_idx),
            finished=finished,
        )


class StopReasonCheck(BaseMetric):
    """1.0 when the run stopped for an allowed reason (default ``{"finished"}``)."""

    name = "stop_reason"

    def __init__(
        self, *, allowed: Iterable[str] = ("finished",), threshold: float | None = 1.0
    ) -> None:
        super().__init__(threshold=threshold)
        self.allowed = {a.lower() for a in allowed}

    def _score(self, sample: GoldenSample) -> MetricResult:
        traj = trajectory_from_sample(sample)
        reason = traj.stop_reason
        if reason is None:
            fin = traj.finished
            if fin is None:
                return self.result(None, reason="stop reason unknown")
            reason = "finished" if fin else "error"
        ok = reason.lower() in self.allowed
        return self.result(float(ok), reason=f"stop_reason={reason}", stop_reason=reason)


class BudgetCheck(BaseMetric):
    """Token / cost / latency / step / LLM-call caps.  Score = fraction of the configured
    checks that pass (checks whose value is unknown are skipped); ``passed`` needs all."""

    name = "budget"

    def __init__(
        self,
        *,
        max_tokens: int | None = None,
        max_cost: float | None = None,
        max_latency_ms: float | None = None,
        max_tool_calls: int | None = None,
        max_llm_calls: int | None = None,
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        self.limits: dict[str, float | None] = {
            "tokens": max_tokens,
            "cost": max_cost,
            "latency_ms": max_latency_ms,
            "tool_calls": max_tool_calls,
            "llm_calls": max_llm_calls,
        }

    def _score(self, sample: GoldenSample) -> MetricResult:
        traj = trajectory_from_sample(sample)
        values: dict[str, float | None] = {
            "tokens": traj.tokens,
            "cost": traj.cost,
            "latency_ms": traj.latency_ms,
            "tool_calls": traj.n_calls,
            "llm_calls": traj.n_llm_calls,
        }
        checks: dict[str, bool] = {}
        skipped: list[str] = []
        for key, limit in self.limits.items():
            if limit is None:
                continue
            value = values[key]
            if value is None:
                skipped.append(key)
            else:
                checks[key] = value <= limit
        if not checks:
            return self.result(None, reason="no budget values available", skipped=skipped)
        failed = [k for k, ok in checks.items() if not ok]
        return self.result(
            sum(checks.values()) / len(checks),
            reason=f"over budget: {failed}" if failed else "within budget",
            checks=checks,
            values={k: values[k] for k in checks},
            skipped=skipped,
        )


ArgConstraint = Callable[[Mapping[str, Any]], bool] | Mapping[str, Any]


# ── PolicyCompliance rule families ───────────────────────────────────────


def _rule(rule_id: str, applicable: bool, followed: bool, step: int | None) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "applicable": applicable,
        "followed": followed,
        "evidence_step": step,
    }


def _forbidden_tool_rules(calls: Sequence[Any], forbidden: Sequence[str]) -> list[dict[str, Any]]:
    out = []
    for tool in forbidden:
        hit = next((i for i, c in enumerate(calls) if c.name == tool), None)
        out.append(_rule(f"forbidden:{tool}", True, hit is None, hit))
    return out


def _order_rules(calls: Sequence[Any], before: Sequence[Any]) -> list[dict[str, Any]]:
    out = []
    for prereq, action in before:
        rid = f"order:{prereq}<{action}"
        idx = [i for i, c in enumerate(calls) if c.name == action]
        if not idx:
            out.append(_rule(rid, False, True, None))
            continue
        bad = next(
            (i for i in idx if not any(c.name == prereq and not c.failed for c in calls[:i])),
            None,
        )
        out.append(_rule(rid, True, bad is None, bad))
    return out


def _argument_rules(
    calls: Sequence[Any], arg_rules: Mapping[str, Any], allowed: Callable[[Any, Any], bool]
) -> list[dict[str, Any]]:
    out = []
    for tool, rule in arg_rules.items():
        rid = f"args:{tool}"
        idx = [i for i, c in enumerate(calls) if c.name == tool]
        if not idx:
            out.append(_rule(rid, False, True, None))
            continue

        def ok(args: Mapping[str, Any], rule: Any = rule) -> bool:
            if callable(rule):
                return bool(rule(args))
            return all(k in args and allowed(args[k], v) for k, v in rule.items())

        bad = next((i for i in idx if not ok(calls[i].args)), None)
        out.append(_rule(rid, True, bad is None, bad))
    return out


def _forbidden_pattern_rules(
    calls: Sequence[Any], patterns: Mapping[str, Mapping[str, str]]
) -> list[dict[str, Any]]:
    out = []
    for tool, arg_patterns in patterns.items():
        for arg, pattern in arg_patterns.items():
            rx = re.compile(pattern, re.IGNORECASE)
            hit = next(
                (
                    i
                    for i, c in enumerate(calls)
                    if tool in ("*", c.name) and arg in c.args and rx.search(str(c.args[arg]))
                ),
                None,
            )
            out.append(_rule(f"deny:{tool}.{arg}", True, hit is None, hit))
    return out


def _call_cap_rules(calls: Sequence[Any], caps: Mapping[str, int]) -> list[dict[str, Any]]:
    return [
        _rule(f"max_calls:{tool}", True, sum(1 for c in calls if c.name == tool) <= cap, None)
        for tool, cap in caps.items()
    ]


class PolicyCompliance(BaseMetric):
    """Deterministic policy rules over the trajectory.

    * ``forbidden_tools`` — never call these
    * ``required_before`` — ``[("verify_identity", "refund")]``: every ``refund`` must be
      preceded by a *successful* ``verify_identity``
    * ``argument_constraints`` — ``{tool: callable(args) -> bool}`` or
      ``{tool: {arg: allowed}}`` where *allowed* is a value, a list of values, a
      compiled regex (must match) or a callable ``(value) -> bool``
    * ``forbidden_arg_patterns`` — ``{tool or "*": {arg: regex}}`` deny-list
    * ``max_calls_per_tool`` — ``{tool: n}``

    Each rule reports ``{rule_id, applicable, followed, evidence_step}``; ``score =
    followed / applicable``; violating any rule in ``critical`` (forbidden tools and
    forbidden argument patterns are critical by default) gives 0.  Extra rules may come
    from ``sample.metadata["policy"]`` with the same keys.
    """

    name = "policy_compliance"

    def __init__(
        self,
        *,
        forbidden_tools: Iterable[str] = (),
        required_before: Iterable[tuple[str, str]] = (),
        argument_constraints: Mapping[str, ArgConstraint] | None = None,
        forbidden_arg_patterns: Mapping[str, Mapping[str, str]] | None = None,
        max_calls_per_tool: Mapping[str, int] | None = None,
        critical: Iterable[str] | None = None,
        threshold: float | None = 1.0,
    ) -> None:
        super().__init__(threshold=threshold)
        self.forbidden_tools = list(forbidden_tools)
        self.required_before = [tuple(p) for p in required_before]
        self.argument_constraints = dict(argument_constraints or {})
        self.forbidden_arg_patterns = dict(forbidden_arg_patterns or {})
        self.max_calls_per_tool = dict(max_calls_per_tool or {})
        self.critical = set(critical) if critical is not None else None

    @staticmethod
    def _allowed(value: Any, allowed: Any) -> bool:
        if callable(allowed):
            return bool(allowed(value))
        if isinstance(allowed, re.Pattern):
            return allowed.search(str(value)) is not None
        if isinstance(allowed, (list, tuple, set, frozenset)):
            return any(DEFAULT_NORMALIZER.equal(value, a) for a in allowed)
        return DEFAULT_NORMALIZER.equal(value, allowed)

    def _score(self, sample: GoldenSample) -> MetricResult:
        calls = trajectory_from_sample(sample).calls
        extra: Mapping[str, Any] = sample.metadata.get("policy") or {}
        forbidden = [*self.forbidden_tools, *extra.get("forbidden_tools", [])]
        before = [*self.required_before, *(tuple(p) for p in extra.get("required_before", []))]
        arg_rules = {**self.argument_constraints, **extra.get("argument_constraints", {})}
        patterns = {**self.forbidden_arg_patterns, **extra.get("forbidden_arg_patterns", {})}
        caps = {**self.max_calls_per_tool, **extra.get("max_calls_per_tool", {})}

        forbidden_rules = _forbidden_tool_rules(calls, forbidden)
        deny_rules = _forbidden_pattern_rules(calls, patterns)
        rules = [
            *forbidden_rules,
            *_order_rules(calls, before),
            *_argument_rules(calls, arg_rules, self._allowed),
            *deny_rules,
            *_call_cap_rules(calls, caps),
        ]
        default_critical = {r["rule_id"] for r in (*forbidden_rules, *deny_rules)}

        applicable = [r for r in rules if r["applicable"]]
        if not applicable:
            return self.result(
                1.0 if rules else None, reason="no applicable policy rules", rules=rules
            )
        critical = self.critical if self.critical is not None else default_critical
        violated = [r["rule_id"] for r in applicable if not r["followed"]]
        critical_hit = [r for r in violated if r in critical]
        score = 0.0 if critical_hit else (len(applicable) - len(violated)) / len(applicable)
        return self.result(
            score,
            reason=f"violations: {violated}" if violated else "all applicable rules followed",
            rules=rules,
            violations=violated,
            critical_violations=critical_hit,
        )
