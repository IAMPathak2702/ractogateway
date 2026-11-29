"""Tests for RactoPrompt dynamic constraint / example editing."""

from __future__ import annotations

import pytest

from ractogateway._cot import _COT_CONSTRAINT, apply_chain_of_thought
from ractogateway.prompts.engine import RactoPrompt


def _prompt(*constraints: str) -> RactoPrompt:
    return RactoPrompt(
        role="You are a tester.",
        aim="Test things.",
        constraints=list(constraints) or ["Rule A"],
        tone="Neutral.",
        output_format="text",
    )


# --------------------------------------------------------------------- add


class TestAddConstraint:
    def test_append_and_chain(self) -> None:
        p = _prompt("A")
        result = p.add_constraint("B").add_constraint("C")
        assert result is p
        assert p.constraints == ["A", "B", "C"]
        assert "- C" in p.compile()

    def test_strips_whitespace(self) -> None:
        p = _prompt("A").add_constraint("   B  \n")
        assert p.constraints == ["A", "B"]

    @pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
    def test_blank_rejected(self, bad: str) -> None:
        with pytest.raises(ValueError):
            _prompt("A").add_constraint(bad)

    @pytest.mark.parametrize("bad", [None, 1, ["x"], b"x"])
    def test_non_string_rejected(self, bad: object) -> None:
        with pytest.raises(TypeError):
            _prompt("A").add_constraint(bad)  # type: ignore[arg-type]

    def test_duplicates_skipped_case_and_whitespace_insensitive(self) -> None:
        p = _prompt("Be concise.")
        p.add_constraint("be   CONCISE.")
        assert p.constraints == ["Be concise."]

    def test_allow_duplicate(self) -> None:
        p = _prompt("A").add_constraint("A", allow_duplicate=True)
        assert p.constraints == ["A", "A"]

    def test_insert_at_index(self) -> None:
        p = _prompt("A", "C").add_constraint("B", index=1)
        assert p.constraints == ["A", "B", "C"]
        p.add_constraint("Z", index=0)
        assert p.constraints[0] == "Z"
        p.add_constraint("END", index=len(p.constraints))
        assert p.constraints[-1] == "END"

    def test_insert_negative_index(self) -> None:
        p = _prompt("A", "C").add_constraint("B", index=-1)
        assert p.constraints == ["A", "B", "C"]

    @pytest.mark.parametrize("idx", [3, -3, 99])
    def test_insert_out_of_range(self, idx: int) -> None:
        with pytest.raises(IndexError):
            _prompt("A", "B").add_constraint("X", index=idx)

    def test_when_false_is_noop(self) -> None:
        p = _prompt("A").add_constraint("B", when=False)
        assert p.constraints == ["A"]

    def test_when_callable(self) -> None:
        p = _prompt("A")
        p.add_constraint("B", when=lambda: True).add_constraint("C", when=lambda: False)
        assert p.constraints == ["A", "B"]

    def test_when_must_be_bool_or_callable(self) -> None:
        with pytest.raises(TypeError):
            _prompt("A").add_constraint("B", when="yes")  # type: ignore[arg-type]

    def test_add_constraints_atomic(self) -> None:
        p = _prompt("A")
        with pytest.raises(ValueError):
            p.add_constraints(["B", "  ", "C"])
        assert p.constraints == ["A"]  # untouched

    def test_add_constraints_dedupes_within_batch(self) -> None:
        p = _prompt("A").add_constraints(["B", "b", "A", "C"])
        assert p.constraints == ["A", "B", "C"]

    def test_add_constraints_rejects_plain_string(self) -> None:
        with pytest.raises(TypeError):
            _prompt("A").add_constraints("BC")


# -------------------------------------------------------------------- drop


class TestDropConstraint:
    def test_drop_by_index_like_list(self) -> None:
        p = _prompt("A", "B", "C", "D")
        p.drop_constraint(2)
        assert p.constraints == ["A", "B", "D"]

    def test_drop_negative_index(self) -> None:
        p = _prompt("A", "B", "C").drop_constraint(-1)
        assert p.constraints == ["A", "B"]

    @pytest.mark.parametrize("idx", [3, -4, 100])
    def test_drop_out_of_range(self, idx: int) -> None:
        with pytest.raises(IndexError, match="out of range"):
            _prompt("A", "B", "C").drop_constraint(idx)

    def test_drop_out_of_range_missing_ok(self) -> None:
        p = _prompt("A", "B").drop_constraint(10, missing_ok=True)
        assert p.constraints == ["A", "B"]

    def test_drop_by_text(self) -> None:
        p = _prompt("Be concise.", "Cite sources.").drop_constraint("  cite SOURCES. ")
        assert p.constraints == ["Be concise."]

    def test_drop_missing_text(self) -> None:
        with pytest.raises(ValueError, match="not found"):
            _prompt("A", "B").drop_constraint("Z")
        assert _prompt("A", "B").drop_constraint("Z", missing_ok=True).constraints == ["A", "B"]

    def test_cannot_drop_last_constraint(self) -> None:
        p = _prompt("Only")
        with pytest.raises(ValueError, match="last remaining"):
            p.drop_constraint(0)
        assert p.constraints == ["Only"]

    @pytest.mark.parametrize("bad", [True, False, 1.0, None, [0]])
    def test_bad_index_types(self, bad: object) -> None:
        with pytest.raises(TypeError):
            _prompt("A", "B").drop_constraint(bad)  # type: ignore[arg-type]

    def test_integer_like_index_accepted(self) -> None:
        class IntLike:
            def __index__(self) -> int:
                return 1

        p = _prompt("A", "B").drop_constraint(IntLike())  # type: ignore[arg-type]
        assert p.constraints == ["A"]

    def test_conditional_drop(self) -> None:
        p = _prompt("A", "B").drop_constraint(0, when=False)
        assert p.constraints == ["A", "B"]
        p.drop_constraint(0, when=lambda: True)
        assert p.constraints == ["B"]

    def test_drop_constraints_resolves_before_removing(self) -> None:
        p = _prompt("A", "B", "C", "D").drop_constraints(0, 1)
        assert p.constraints == ["C", "D"]

    def test_drop_constraints_mixed_and_aliased(self) -> None:
        p = _prompt("A", "B", "C", "D").drop_constraints(0, -4, "c")
        assert p.constraints == ["B", "D"]

    def test_drop_constraints_atomic_on_error(self) -> None:
        p = _prompt("A", "B", "C")
        with pytest.raises(IndexError):
            p.drop_constraints(0, 9)
        assert p.constraints == ["A", "B", "C"]

    def test_drop_constraints_cannot_empty(self) -> None:
        p = _prompt("A", "B")
        with pytest.raises(ValueError):
            p.drop_constraints(0, 1)
        assert p.constraints == ["A", "B"]

    def test_pop_constraint(self) -> None:
        p = _prompt("A", "B", "C")
        assert p.pop_constraint() == "C"
        assert p.pop_constraint(0) == "A"
        assert p.constraints == ["B"]
        with pytest.raises(ValueError):
            p.pop_constraint()


# ---------------------------------------------------------- replace / set


class TestReplaceAndSet:
    def test_replace_by_index_and_text(self) -> None:
        p = _prompt("A", "B")
        p.replace_constraint(0, "A2").replace_constraint("b", "B2")
        assert p.constraints == ["A2", "B2"]

    def test_replace_validates(self) -> None:
        p = _prompt("A")
        with pytest.raises(ValueError):
            p.replace_constraint(0, " ")
        with pytest.raises(IndexError):
            p.replace_constraint(5, "X")

    def test_set_constraints(self) -> None:
        p = _prompt("A").set_constraints(("X", "Y"))
        assert p.constraints == ["X", "Y"]
        with pytest.raises(ValueError):
            p.set_constraints([])
        with pytest.raises(TypeError):
            p.set_constraints("XY")
        assert p.constraints == ["X", "Y"]

    def test_has_constraint(self) -> None:
        p = _prompt("Be concise.")
        assert p.has_constraint("BE CONCISE.")
        assert not p.has_constraint("Other")
        assert not p.has_constraint("   ")


# ------------------------------------------------------ copy / isolation


class TestIsolation:
    def test_shallow_model_copy_not_corrupted(self) -> None:
        """model_copy() shares the list; mutators must rebind, not mutate."""
        original = _prompt("A")
        clone = original.model_copy()
        clone.add_constraint("B")
        clone.drop_constraint(0)
        assert original.constraints == ["A"]
        assert clone.constraints == ["B"]

    def test_with_and_without_are_pure(self) -> None:
        p = _prompt("A", "B")
        p2 = p.with_constraint("C")
        p3 = p.without_constraint(0)
        assert p.constraints == ["A", "B"]
        assert p2.constraints == ["A", "B", "C"]
        assert p3.constraints == ["B"]
        assert p2 is not p

    def test_chain_of_thought_is_idempotent_and_pure(self) -> None:
        p = _prompt("A")
        once = apply_chain_of_thought(p)
        twice = apply_chain_of_thought(once)
        assert p.constraints == ["A"]
        assert twice.constraints.count(_COT_CONSTRAINT) == 1

    def test_compile_reflects_edits(self) -> None:
        p = _prompt("A", "B", "C")
        p.drop_constraint(1).add_constraint("D")
        compiled = p.compile()
        assert "- B" not in compiled
        assert "- A\n- C\n- D" in compiled


# ---------------------------------------------------------------- examples


class TestExamples:
    def test_add_and_drop_examples(self) -> None:
        p = _prompt("A").add_example("hi", "hello").add_example("bye", "goodbye")
        assert p.examples == [
            {"input": "hi", "output": "hello"},
            {"input": "bye", "output": "goodbye"},
        ]
        p.drop_example(0).drop_example(-1)
        assert p.examples is None
        assert "[EXAMPLES]" not in p.compile()

    def test_example_errors(self) -> None:
        p = _prompt("A")
        with pytest.raises(IndexError):
            p.drop_example(0)
        with pytest.raises(TypeError):
            p.add_example("x", 1)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            p.add_example("x", "y").drop_example(True)


# ------------------------------------------------------------ field editing

from pydantic import BaseModel

from ractogateway.prompts import PromptLockedError


class _Answer(BaseModel):
    answer: str
    confidence: float


class TestFieldEditing:
    def test_set_role_aim_tone_and_aliases(self) -> None:
        p = _prompt("A")
        p.set_role("  You are a SQL expert. ").update_aim("Write SQL.").set_tone("Terse.")
        assert (p.role, p.aim, p.tone) == ("You are a SQL expert.", "Write SQL.", "Terse.")
        assert "[ROLE]\nYou are a SQL expert." in p.compile()

    @pytest.mark.parametrize("field", ["role", "aim", "tone"])
    def test_required_text_fields_reject_blank_and_non_str(self, field: str) -> None:
        p = _prompt("A")
        before = getattr(p, field)
        with pytest.raises(ValueError):
            p.update(**{field: "   "})
        with pytest.raises(TypeError):
            p.update(**{field: 123})
        assert getattr(p, field) == before

    def test_append_role_and_aim(self) -> None:
        p = _prompt("A").append_role("Specialised in Postgres.").append_aim("")
        assert p.role == "You are a tester. Specialised in Postgres."
        assert p.aim == "Test things."  # empty append is a no-op

    def test_context_lifecycle(self) -> None:
        p = _prompt("A").append_context("First.")
        assert p.context == "First."
        p.append_context("Second.")
        assert p.context == "First.\n\nSecond."
        p.set_context("   ")
        assert p.context is None
        p.set_context("X").clear_context()
        assert p.context is None
        assert "[CONTEXT]" not in p.compile()

    def test_set_output_pydantic_class(self) -> None:
        p = _prompt("A").set_output(_Answer)
        assert p.output_format is _Answer
        assert '"confidence"' in p.compile()
        p.set_output_format("json")
        assert p.output_format == "json"

    def test_set_output_rejects_instance_and_bad_types(self) -> None:
        p = _prompt("A")
        with pytest.raises(TypeError, match="CLASS, not an instance"):
            p.set_output(_Answer(answer="x", confidence=1.0))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            p.set_output(dict)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            p.set_output(42)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            p.set_output(" ")
        assert p.output_format == "text"

    def test_update_is_atomic(self) -> None:
        p = _prompt("A")
        with pytest.raises(ValueError):
            p.update(role="New role", tone="")
        assert p.role == "You are a tester."

    def test_update_unknown_field_suggests(self) -> None:
        p = _prompt("A")
        with pytest.raises(AttributeError, match="output_format"):
            p.update(output="json")
        with pytest.raises(AttributeError, match="role"):
            p.update(rol="x")

    def test_update_constraints_and_examples_validated(self) -> None:
        p = _prompt("A")
        with pytest.raises(ValueError):
            p.update(constraints=[])
        with pytest.raises(ValueError):
            p.update(examples=[{"input": "only input"}])
        p.update(constraints=["X", " Y "])
        assert p.constraints == ["X", "Y"]

    def test_conditional_update(self) -> None:
        p = _prompt("A").set_tone("Formal.", when=False).set_tone("Casual.", when=lambda: True)
        assert p.tone == "Casual."

    def test_with_updates_is_pure(self) -> None:
        p = _prompt("A")
        q = p.with_updates(role="Other.", output_format=_Answer)
        assert p.role == "You are a tester." and p.output_format == "text"
        assert q.role == "Other." and q.output_format is _Answer

    def test_anti_hallucination_toggle(self) -> None:
        p = _prompt("A").set_anti_hallucination(False)
        assert "[GUARDRAILS]" not in p.compile()
        with pytest.raises(TypeError):
            p.set_anti_hallucination("no")  # type: ignore[arg-type]


class TestLocking:
    def test_locked_prompt_rejects_all_mutation(self) -> None:
        p = _prompt("A", "B").lock()
        assert p.is_locked
        for action in (
            lambda: p.add_constraint("C"),
            lambda: p.drop_constraint(0),
            lambda: p.set_role("x"),
            lambda: p.set_output(_Answer),
            lambda: p.add_example("i", "o"),
            lambda: setattr(p, "tone", "direct assignment"),
        ):
            with pytest.raises(PromptLockedError):
                action()
        assert p.constraints == ["A", "B"]
        assert p.tone == "Neutral."

    def test_locked_prompt_copies_are_editable(self) -> None:
        p = _prompt("A").lock()
        q = p.with_constraint("B").with_updates(tone="Warm.")
        assert not q.is_locked
        assert q.constraints == ["A", "B"] and q.tone == "Warm."
        assert apply_chain_of_thought(p).constraints[-1] == _COT_CONSTRAINT

    def test_unlock(self) -> None:
        p = _prompt("A").lock().unlock()
        p.add_constraint("B")
        assert p.constraints == ["A", "B"]

    def test_noop_when_false_on_locked_prompt_does_not_raise(self) -> None:
        p = _prompt("A").lock()
        p.add_constraint("B", when=False)  # condition short-circuits before any write
