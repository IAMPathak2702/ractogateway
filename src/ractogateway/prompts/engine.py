"""RACTO Prompt Engine — structured, anti-hallucination prompt compilation.

The ``RactoPrompt`` model enforces the RACTO principle:

    **R** ole  — Who the model is.
    **A** im   — What it must accomplish.
    **C** onstraints — Hard boundaries it must never violate.
    **T** one  — Communication style.
    **O** utput — The exact shape of the expected response.
"""

from __future__ import annotations

import base64
import difflib
import json
import mimetypes
import operator
import textwrap
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Union, cast

from pydantic import BaseModel, Field, PrivateAttr, model_validator
from typing_extensions import Self

# ---------------------------------------------------------------------------
# Sentinel for "no default"
# ---------------------------------------------------------------------------


class _Unset:
    """Internal sentinel — distinguishes 'user passed None' from 'not set'."""


# ---------------------------------------------------------------------------
# File attachment support
# ---------------------------------------------------------------------------

#: MIME types treated as images by every provider.
_IMAGE_MIMES: frozenset[str] = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp"}
)


class RactoFile:
    """A file attachment that can be passed to :meth:`RactoPrompt.to_messages`.

    Create from a file path (MIME type is auto-detected) or directly from
    raw bytes with an explicit MIME type.

    Parameters
    ----------
    data:
        Raw bytes of the file.
    mime_type:
        MIME type string, e.g. ``"image/jpeg"`` or ``"application/pdf"``.
    name:
        Optional filename hint used for display / debugging.

    Examples
    --------
    >>> # From a file path
    >>> img = RactoFile.from_path("/tmp/photo.jpg")

    >>> # From bytes
    >>> img = RactoFile.from_bytes(open("photo.jpg", "rb").read(), "image/jpeg")
    """

    def __init__(self, data: bytes, mime_type: str, name: str = "") -> None:
        self.data = data
        self.mime_type = mime_type
        self.name = name

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_path(cls, path: str | Path) -> RactoFile:
        """Load a file from *path* and auto-detect its MIME type.

        Parameters
        ----------
        path:
            Absolute or relative path to the file on disk.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        """
        p = Path(path)
        mime_type, _ = mimetypes.guess_type(str(p))
        if mime_type is None:
            mime_type = "application/octet-stream"
        return cls(data=p.read_bytes(), mime_type=mime_type, name=p.name)

    @classmethod
    def from_bytes(cls, data: bytes, mime_type: str, name: str = "") -> RactoFile:
        """Create a :class:`RactoFile` directly from *data* bytes.

        Parameters
        ----------
        data:
            Raw file bytes.
        mime_type:
            MIME type of the data, e.g. ``"image/png"``.
        name:
            Optional filename string (no file I/O is performed).
        """
        return cls(data=data, mime_type=mime_type, name=name)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def base64_data(self) -> str:
        """Return file bytes encoded as a base-64 ASCII string."""
        return base64.b64encode(self.data).decode("ascii")

    @property
    def is_image(self) -> bool:
        """True when the MIME type is a supported image type."""
        return self.mime_type in _IMAGE_MIMES

    @property
    def is_pdf(self) -> bool:
        return self.mime_type == "application/pdf"

    @property
    def is_text(self) -> bool:
        return self.mime_type.startswith("text/")

    def __repr__(self) -> str:
        label = self.name or "<unnamed>"
        return f"RactoFile(name={label!r}, mime_type={self.mime_type!r}, bytes={len(self.data)})"


# ---------------------------------------------------------------------------
# Provider-specific content-block builders
# ---------------------------------------------------------------------------


def _build_openai_content(
    user_message: str,
    attachments: list[RactoFile],
) -> str | list[dict[str, Any]]:
    """Return OpenAI-compatible user content with optional file attachments.

    Images become ``image_url`` blocks using an inline ``data:`` URI.
    Text files are embedded as ``text`` blocks.
    All other file types are embedded as a ``data:`` URI so vision-capable
    models can still attempt to process them.
    """
    if not attachments:
        return user_message

    parts: list[dict[str, Any]] = []
    for f in attachments:
        if f.is_image or not (f.is_text or f.is_pdf):
            # Images *and* any binary non-text file → data URI image_url block.
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{f.mime_type};base64,{f.base64_data}"},
                }
            )
        else:
            # Plain-text / unknown text: decode and embed as a text block.
            parts.append(
                {
                    "type": "text",
                    "text": f.data.decode("utf-8", errors="replace"),
                }
            )
    parts.append({"type": "text", "text": user_message})
    return parts


def _build_anthropic_content(
    user_message: str,
    attachments: list[RactoFile],
) -> str | list[dict[str, Any]]:
    """Return Anthropic-compatible user content with optional file attachments.

    * Images  → ``image`` content blocks (base-64 source).
    * PDFs    → ``document`` content blocks (base-64 source).
    * Text    → ``text`` content blocks (decoded string).
    * Other   → ``text`` block containing the base-64 payload with a label.
    """
    if not attachments:
        return user_message

    parts: list[dict[str, Any]] = []
    for f in attachments:
        if f.is_image:
            parts.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": f.mime_type,
                        "data": f.base64_data,
                    },
                }
            )
        elif f.is_pdf:
            parts.append(
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": f.base64_data,
                    },
                }
            )
        elif f.is_text:
            parts.append(
                {"type": "text", "text": f.data.decode("utf-8", errors="replace")}
            )
        else:
            label = f.name or "attachment"
            parts.append(
                {
                    "type": "text",
                    "text": (
                        f"[File: {label} ({f.mime_type}) — base64 encoded]\n{f.base64_data}"
                    ),
                }
            )
    parts.append({"type": "text", "text": user_message})
    return parts


def _build_google_content(
    user_message: str,
    attachments: list[RactoFile],
) -> str | list[dict[str, Any]]:
    """Return Google Gemini-compatible user content with optional file attachments.

    Text files become ``text`` parts; all other files become ``inline_data``
    parts with base-64 encoded bytes and their MIME type.
    """
    if not attachments:
        return user_message

    parts: list[dict[str, Any]] = []
    for f in attachments:
        if f.is_text:
            parts.append({"text": f.data.decode("utf-8", errors="replace")})
        else:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": f.mime_type,
                        "data": f.base64_data,
                    }
                }
            )
    parts.append({"text": user_message})
    return parts


# ---------------------------------------------------------------------------
# Output format helpers
# ---------------------------------------------------------------------------


def _schema_from_model(model: type[BaseModel]) -> dict[str, Any]:
    """Extract a clean JSON Schema dict from a Pydantic v2 model.

    Strips only pydantic-internal bookkeeping keywords that carry no semantic
    meaning for the LLM (``title``, ``$schema``, ``default``,
    ``contentEncoding``, ``contentMediaType``).

    Constraint keywords such as ``minimum``/``maximum``/``minLength``/
    ``maxLength``/``pattern``/``minItems``/``maxItems``/``uniqueItems``/
    ``multipleOf``/``exclusiveMinimum``/``exclusiveMaximum`` are intentionally
    **kept** so the LLM can see the exact numeric and string bounds it must
    respect.  The separate :func:`~ractogateway.adapters._openai_schema.sanitize_for_openai`
    function strips those keywords for the OpenAI API wire format — a distinct
    concern.
    """
    _prompt_strip: frozenset[str] = frozenset(
        {
            "title",
            "$schema",
            "default",
            "contentEncoding",
            "contentMediaType",
        }
    )

    def _strip(node: Any) -> Any:
        if isinstance(node, list):
            return [_strip(item) for item in node]
        if isinstance(node, dict):
            return {k: _strip(v) for k, v in node.items() if k not in _prompt_strip}
        return node

    result = _strip(model.model_json_schema())
    if not isinstance(result, dict):
        raise TypeError("model_json_schema() must return a JSON object at the root")
    return cast("dict[str, Any]", result)


def _render_output_block(output_format: str | type[BaseModel]) -> str:
    """Return the OUTPUT section content for the compiled prompt."""
    if isinstance(output_format, type) and issubclass(output_format, BaseModel):
        schema = _schema_from_model(output_format)
        schema_json = json.dumps(schema, indent=2)
        return (
            "Respond ONLY with valid JSON that conforms exactly to the "
            "following JSON Schema. Do NOT wrap the JSON in markdown code "
            "fences or add any text before or after it.\n\n"
            f"JSON Schema:\n{schema_json}"
        )

    tag = output_format.strip().lower()

    if tag == "json":
        return (
            "Respond ONLY with valid JSON. Do NOT wrap the response in "
            "markdown code fences (```json … ```) or add any commentary "
            "before or after the JSON object."
        )

    if tag == "markdown":
        return "Respond in well-structured Markdown."

    if tag == "text":
        return "Respond in plain text with no special formatting."

    # Free-form format description provided by the user.
    return f"Respond using the following format:\n{output_format}"


# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------


class PromptLockedError(RuntimeError):
    """Raised when a locked :class:`RactoPrompt` is modified in place."""


#: Common wrong field names → the real RactoPrompt field.
_FIELD_ALIASES: dict[str, str] = {
    "output": "output_format",
    "format": "output_format",
    "response_format": "output_format",
    "instructions": "aim",
    "goal": "aim",
    "task": "aim",
    "constraint": "constraints",
    "rules": "constraints",
    "persona": "role",
    "style": "tone",
    "example": "examples",
}

#: Text fields that must be non-blank strings.
_REQUIRED_TEXT_FIELDS: frozenset[str] = frozenset({"role", "aim", "tone"})


class RactoPrompt(BaseModel):
    """A strictly validated RACTO prompt definition.

    Parameters
    ----------
    role:
        A sentence (or short paragraph) describing **who** the LLM is.
    aim:
        A clear statement of the task objective.
    constraints:
        Hard rules the model must obey.  At least one is required.
    tone:
        The desired communication style (e.g. "Professional and concise").
    output_format:
        Either a format keyword (``"json"``, ``"text"``, ``"markdown"``),
        a free-form format description, or a **Pydantic model class** whose
        JSON Schema will be embedded in the prompt.
    context:
        Optional extra context paragraph injected between AIM and
        CONSTRAINTS.  Useful for passing domain-specific background
        knowledge that the model needs to reason about.
    examples:
        Optional list of example input/output pairs that are included in
        the prompt to steer the model via few-shot learning.
    anti_hallucination:
        When *True* (the default), the compiler appends explicit
        anti-hallucination directives at the end of the prompt.

    Notes
    -----
    Legacy compatibility:
        Older RactoGateway versions accepted ``instructions`` without the
        full RACTO field set. That shape is still accepted and mapped to
        ``aim`` with sensible defaults for missing RACTO fields.
    """

    role: str = Field(
        ...,
        min_length=1,
        description="Who the model is (e.g. 'You are a senior Python engineer').",
    )
    aim: str = Field(
        ...,
        min_length=1,
        description="A clear statement of the task objective.",
    )
    constraints: list[str] = Field(
        ...,
        min_length=1,
        description="Hard rules the model must obey. Minimum one constraint.",
    )
    tone: str = Field(
        ...,
        min_length=1,
        description="Desired communication style.",
    )
    output_format: Union[str, type[BaseModel]] = Field(  # noqa: UP007
        ...,
        description=(
            "A format keyword ('json', 'text', 'markdown'), a free-form "
            "description, or a Pydantic BaseModel class."
        ),
    )
    context: str | None = Field(
        default=None,
        description="Optional domain-specific background knowledge.",
    )
    examples: list[dict[str, str]] | None = Field(
        default=None,
        description=(
            "Optional few-shot examples. Each dict should have 'input' and 'output' keys."
        ),
    )
    anti_hallucination: bool = Field(
        default=True,
        description="Append anti-hallucination directives to the prompt.",
    )

    # Allow arbitrary types so that `type[BaseModel]` passes validation.
    model_config = {"arbitrary_types_allowed": True}

    _locked: bool = PrivateAttr(default=False)

    def __setattr__(self, name: str, value: Any) -> None:
        private = getattr(self, "__pydantic_private__", None) or {}
        if private.get("_locked") and name in type(self).model_fields:
            raise PromptLockedError(
                f"Cannot set {name!r}: this RactoPrompt is locked. Use the "
                "copy-returning with_*() methods / copy_prompt(), or call unlock()."
            )
        super().__setattr__(name, value)

    # ------------------------------------------------------------------
    # Locking (protect shared prompts from accidental in-place edits)
    # ------------------------------------------------------------------

    def lock(self) -> Self:
        """Make this prompt read-only; in-place edits raise :class:`PromptLockedError`."""
        self._locked = True
        return self

    def unlock(self) -> Self:
        """Re-enable in-place edits."""
        self._locked = False
        return self

    @property
    def is_locked(self) -> bool:
        return self._locked

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        payload = dict(data)
        legacy_instructions = payload.pop("instructions", None)
        if isinstance(legacy_instructions, str):
            payload.setdefault("aim", legacy_instructions)
            payload.setdefault("role", "You are a helpful assistant.")
            payload.setdefault("constraints", ["Do not fabricate information."])
            payload.setdefault("tone", "Clear and concise.")
        return payload

    @model_validator(mode="after")
    def _validate_constraints_not_empty_strings(self) -> RactoPrompt:
        for idx, c in enumerate(self.constraints):
            if not c.strip():
                raise ValueError(
                    f"constraints[{idx}] is blank. Every constraint must be a non-empty string."
                )
        return self

    @model_validator(mode="after")
    def _validate_examples_shape(self) -> RactoPrompt:
        if self.examples is not None:
            for idx, ex in enumerate(self.examples):
                if "input" not in ex or "output" not in ex:
                    raise ValueError(
                        f"examples[{idx}] must contain both 'input' and "
                        f"'output' keys. Got: {sorted(ex.keys())}"
                    )
        return self

    # ------------------------------------------------------------------
    # Dynamic constraint editing
    # ------------------------------------------------------------------
    #
    # Design notes (edge cases handled):
    #
    # * Every mutator *rebinds* ``self.constraints`` to a fresh list instead of
    #   mutating the existing one in place.  ``model_copy()`` is shallow, so two
    #   prompts produced by it share the same list object — in-place mutation
    #   would silently leak edits into the "other" prompt.
    # * Bulk operations validate everything first and apply atomically; a bad
    #   item leaves the prompt untouched.
    # * Indices follow Python list semantics (negative indices allowed) but are
    #   bounds-checked — ``list.insert`` silently clamps, we raise instead.
    # * ``bool`` is rejected as an index (``True`` is an ``int`` in Python and
    #   ``drop_constraint(True)`` is almost always a bug).
    # * A RACTO prompt must always keep at least one constraint.
    # * Duplicates (case/whitespace-insensitive) are skipped by default so
    #   conditional code that re-adds the same rule on every call is idempotent.
    # * ``when=`` accepts a bool or a zero-arg callable for conditional edits.

    @staticmethod
    def _check_when(when: bool | Callable[[], bool]) -> bool:
        if callable(when):
            return bool(when())
        if not isinstance(when, bool):
            raise TypeError(
                f"'when' must be a bool or a zero-argument callable, got {type(when).__name__!r}."
            )
        return when

    @staticmethod
    def _clean_constraint(constraint: object) -> str:
        if not isinstance(constraint, str):
            raise TypeError(f"A constraint must be a str, got {type(constraint).__name__!r}.")
        cleaned = constraint.strip()
        if not cleaned:
            raise ValueError("A constraint must be a non-empty, non-whitespace string.")
        return cleaned

    @staticmethod
    def _constraint_key(constraint: str) -> str:
        """Normalised form used for duplicate detection and lookup by text."""
        return " ".join(constraint.split()).casefold()

    @staticmethod
    def _normalise_index(index: object, *, size: int, for_insert: bool = False) -> int:
        # bool is an int subclass — reject it explicitly. operator.index() also
        # accepts integer-likes such as numpy.int64.
        try:
            if isinstance(index, bool):
                raise TypeError
            pos = operator.index(index)  # type: ignore[arg-type]
        except TypeError:
            raise TypeError(
                f"Constraint index must be an int, got {type(index).__name__!r}."
            ) from None
        upper = size if for_insert else size - 1
        if not -size <= pos <= upper:
            raise IndexError(
                f"Constraint index {pos} is out of range for {size} constraint(s) "
                f"(valid: {-size}..{upper})."
            )
        return pos + size if pos < 0 else pos

    def _locate_constraint(self, target: int | str) -> int:
        """Return the positive list index of *target* (an index or constraint text)."""
        if isinstance(target, str):
            key = self._constraint_key(self._clean_constraint(target))
            for i, existing in enumerate(self.constraints):
                if self._constraint_key(existing) == key:
                    return i
            raise ValueError(f"Constraint not found: {target!r}.")
        return self._normalise_index(target, size=len(self.constraints))

    def has_constraint(self, constraint: str) -> bool:
        """Return ``True`` if *constraint* exists (case/whitespace-insensitive)."""
        try:
            self._locate_constraint(self._clean_constraint(constraint))
        except ValueError:
            return False
        return True

    def add_constraint(
        self,
        constraint: str,
        *,
        index: int | None = None,
        when: bool | Callable[[], bool] = True,
        allow_duplicate: bool = False,
    ) -> Self:
        """Add a constraint in place and return ``self`` (chainable).

        Parameters
        ----------
        constraint:
            The rule text. Leading/trailing whitespace is stripped.
        index:
            Insert position (list semantics, negatives allowed). ``None``
            appends to the end.
        when:
            Condition gate — a bool or zero-arg callable. When falsy the call
            is a no-op, which keeps conditional prompt building on one line.
        allow_duplicate:
            By default an equivalent constraint (case/whitespace-insensitive)
            is not added twice. Set ``True`` to force it.

        Examples
        --------
        >>> prompt.add_constraint("Cite sources.").add_constraint(
        ...     "Answer in French.", when=user.locale == "fr"
        ... )
        """
        if not self._check_when(when):
            return self
        cleaned = self._clean_constraint(constraint)
        if not allow_duplicate and self.has_constraint(cleaned):
            return self
        items = list(self.constraints)
        if index is None:
            items.append(cleaned)
        else:
            items.insert(self._normalise_index(index, size=len(items), for_insert=True), cleaned)
        self.constraints = items
        return self

    def add_constraints(
        self,
        constraints: Iterable[str],
        *,
        when: bool | Callable[[], bool] = True,
        allow_duplicate: bool = False,
    ) -> Self:
        """Append several constraints atomically (all validated before any is added)."""
        if isinstance(constraints, str):
            raise TypeError(
                "add_constraints() expects an iterable of strings, not a single str. "
                "Use add_constraint() for one constraint."
            )
        if not self._check_when(when):
            return self
        cleaned = [self._clean_constraint(c) for c in constraints]
        items = list(self.constraints)
        seen = {self._constraint_key(c) for c in items}
        for c in cleaned:
            key = self._constraint_key(c)
            if not allow_duplicate and key in seen:
                continue
            seen.add(key)
            items.append(c)
        self.constraints = items
        return self

    def drop_constraint(
        self,
        target: int | str,
        *,
        when: bool | Callable[[], bool] = True,
        missing_ok: bool = False,
    ) -> Self:
        """Remove one constraint by list index or by its text; returns ``self``.

        Parameters
        ----------
        target:
            An ``int`` index (negatives allowed, like a list) or the
            constraint text (matched case/whitespace-insensitively).
        when:
            Condition gate — a bool or zero-arg callable.
        missing_ok:
            When ``True`` an out-of-range index or unknown text is ignored
            instead of raising.

        Raises
        ------
        IndexError
            Index out of range (unless *missing_ok*).
        ValueError
            Text not found (unless *missing_ok*), or the drop would leave the
            prompt with zero constraints.
        TypeError
            *target* is neither ``int`` nor ``str`` (``bool`` is rejected).
        """
        if not self._check_when(when):
            return self
        try:
            pos = self._locate_constraint(target)
        except (IndexError, ValueError):
            if missing_ok:
                return self
            raise
        self._ensure_can_remove(1)
        self.constraints = [c for i, c in enumerate(self.constraints) if i != pos]
        return self

    def drop_constraints(
        self,
        *targets: int | str,
        when: bool | Callable[[], bool] = True,
        missing_ok: bool = False,
    ) -> Self:
        """Remove several constraints atomically.

        All targets are resolved against the *current* list before anything is
        removed, so ``drop_constraints(0, 1)`` removes the first two original
        constraints (no index shifting surprises). Targets that resolve to the
        same item (e.g. ``0`` and ``-len``) are removed once.
        """
        if not self._check_when(when):
            return self
        positions: set[int] = set()
        for t in targets:
            try:
                positions.add(self._locate_constraint(t))
            except (IndexError, ValueError):
                if not missing_ok:
                    raise
        if not positions:
            return self
        self._ensure_can_remove(len(positions))
        self.constraints = [c for i, c in enumerate(self.constraints) if i not in positions]
        return self

    def pop_constraint(self, index: int = -1) -> str:
        """Remove and return the constraint at *index* (default: last)."""
        pos = self._normalise_index(index, size=len(self.constraints))
        self._ensure_can_remove(1)
        removed = self.constraints[pos]
        self.constraints = [c for i, c in enumerate(self.constraints) if i != pos]
        return removed

    def replace_constraint(self, target: int | str, constraint: str) -> Self:
        """Replace the constraint at *target* (index or text) with *constraint*."""
        pos = self._locate_constraint(target)
        cleaned = self._clean_constraint(constraint)
        items = list(self.constraints)
        items[pos] = cleaned
        self.constraints = items
        return self

    def set_constraints(self, constraints: Iterable[str]) -> Self:
        """Replace the whole constraint list atomically (must stay non-empty)."""
        if isinstance(constraints, str):
            raise TypeError("set_constraints() expects an iterable of strings, not a str.")
        cleaned = [self._clean_constraint(c) for c in constraints]
        if not cleaned:
            raise ValueError("A RactoPrompt requires at least one constraint.")
        self.constraints = cleaned
        return self

    def _ensure_can_remove(self, count: int) -> None:
        if len(self.constraints) - count < 1:
            raise ValueError(
                "Cannot drop the last remaining constraint — a RactoPrompt requires at "
                "least one. Use replace_constraint() or set_constraints() instead."
            )

    # --- whole-field editing (role / aim / tone / context / output ...) --

    @classmethod
    def _resolve_field_name(cls, name: str) -> str:
        fields = cls.model_fields
        if name in fields:
            return name
        hint = _FIELD_ALIASES.get(name) or next(
            iter(difflib.get_close_matches(name, list(fields), n=1)), None
        )
        suggestion = f" Did you mean {hint!r}?" if hint else ""
        raise AttributeError(
            f"RactoPrompt has no field {name!r}.{suggestion} "
            f"Valid fields: {', '.join(fields)}."
        )

    @staticmethod
    def _precheck_value(name: str, value: Any) -> Any:
        """Field-specific checks that give clearer errors than pydantic's."""
        if name in _REQUIRED_TEXT_FIELDS:
            if not isinstance(value, str):
                raise TypeError(f"{name!r} must be a str, got {type(value).__name__!r}.")
            if not value.strip():
                raise ValueError(f"{name!r} must be a non-empty string.")
            return value.strip()
        if name == "context":
            if value is None:
                return None
            if not isinstance(value, str):
                raise TypeError(f"'context' must be a str or None, got {type(value).__name__!r}.")
            return value.strip() or None  # blank context == no context
        if name == "output_format":
            if isinstance(value, BaseModel):
                raise TypeError(
                    "output_format expects a Pydantic model CLASS, not an instance. "
                    f"Pass {type(value).__name__} instead of {type(value).__name__}(...)."
                )
            if isinstance(value, type):
                if not issubclass(value, BaseModel):
                    raise TypeError(
                        f"output_format class must subclass pydantic.BaseModel, got {value!r}."
                    )
                return value
            if not isinstance(value, str):
                raise TypeError(
                    "output_format must be a format keyword/description (str) or a "
                    f"Pydantic BaseModel subclass, got {type(value).__name__!r}."
                )
            if not value.strip():
                raise ValueError("output_format must be a non-empty string.")
            return value.strip()
        if name == "constraints":
            if isinstance(value, str):
                raise TypeError("'constraints' must be a list of strings, not a single str.")
            return [RactoPrompt._clean_constraint(c) for c in value]
        if name == "anti_hallucination" and not isinstance(value, bool):
            raise TypeError("'anti_hallucination' must be a bool.")
        return value

    def update(self, *, when: bool | Callable[[], bool] = True, **changes: Any) -> Self:
        """Atomically update one or more fields with full validation.

        All model validators re-run on the merged result; if anything is
        invalid nothing is changed. Unknown field names raise
        :class:`AttributeError` with a suggestion.

        >>> prompt.update(role="You are a SQL expert.", output_format=QueryPlan)
        """
        if not self._check_when(when) or not changes:
            return self
        resolved: dict[str, Any] = {}
        for raw_name, value in changes.items():
            name = self._resolve_field_name(raw_name)
            resolved[name] = self._precheck_value(name, value)
        data = {name: getattr(self, name) for name in type(self).model_fields}
        data.update(resolved)
        validated = type(self).model_validate(data)
        for name in resolved:
            setattr(self, name, getattr(validated, name))
        return self

    def with_updates(self, *, when: bool | Callable[[], bool] = True, **changes: Any) -> Self:
        """Copy-returning variant of :meth:`update`; ``self`` is untouched."""
        return self.copy_prompt().update(when=when, **changes)

    def set_role(self, role: str, *, when: bool | Callable[[], bool] = True) -> Self:
        """Replace the ROLE text."""
        return self.update(role=role, when=when)

    def set_aim(self, aim: str, *, when: bool | Callable[[], bool] = True) -> Self:
        """Replace the AIM text."""
        return self.update(aim=aim, when=when)

    def set_tone(self, tone: str, *, when: bool | Callable[[], bool] = True) -> Self:
        """Replace the TONE text."""
        return self.update(tone=tone, when=when)

    def set_context(self, context: str | None, *, when: bool | Callable[[], bool] = True) -> Self:
        """Replace the CONTEXT block (``None`` or blank removes it)."""
        return self.update(context=context, when=when)

    def clear_context(self, *, when: bool | Callable[[], bool] = True) -> Self:
        """Remove the CONTEXT block."""
        return self.update(context=None, when=when)

    def set_output_format(
        self,
        output_format: str | type[BaseModel],
        *,
        when: bool | Callable[[], bool] = True,
    ) -> Self:
        """Set OUTPUT to a keyword (``"json"``/``"text"``/``"markdown"``), a
        free-form description, or a Pydantic model **class** whose JSON Schema
        is embedded in the prompt (kits also validate responses against it).
        """
        return self.update(output_format=output_format, when=when)

    def set_anti_hallucination(
        self, enabled: bool, *, when: bool | Callable[[], bool] = True
    ) -> Self:
        """Toggle the [GUARDRAILS] footer."""
        return self.update(anti_hallucination=enabled, when=when)

    def _append_text(
        self, name: str, text: str, separator: str, when: bool | Callable[[], bool]
    ) -> Self:
        if not self._check_when(when):
            return self
        if not isinstance(text, str):
            raise TypeError(f"Text to append must be a str, got {type(text).__name__!r}.")
        addition = text.strip()
        if not addition:
            return self  # appending nothing is a no-op, not an error
        current = getattr(self, name)
        change: dict[str, Any] = {name: f"{current}{separator}{addition}" if current else addition}
        return self.update(**change)

    def append_role(
        self, text: str, *, separator: str = " ", when: bool | Callable[[], bool] = True
    ) -> Self:
        """Append *text* to the ROLE (e.g. add a specialisation)."""
        return self._append_text("role", text, separator, when)

    def append_aim(
        self, text: str, *, separator: str = " ", when: bool | Callable[[], bool] = True
    ) -> Self:
        """Append *text* to the AIM."""
        return self._append_text("aim", text, separator, when)

    def append_context(
        self, text: str, *, separator: str = "\n\n", when: bool | Callable[[], bool] = True
    ) -> Self:
        """Append a paragraph to CONTEXT (creates it when absent)."""
        return self._append_text("context", text, separator, when)

    # Friendly aliases.
    update_role = set_role
    update_aim = set_aim
    update_tone = set_tone
    update_context = set_context
    set_output = set_output_format
    update_output_format = set_output_format

    # --- immutable (copy-returning) variants -----------------------------

    def copy_prompt(self) -> Self:
        """Return an independent deep copy (safe to edit without side effects)."""
        clone = self.model_copy(deep=True)
        clone._locked = False
        return clone

    def with_constraint(
        self,
        constraint: str,
        *,
        index: int | None = None,
        when: bool | Callable[[], bool] = True,
        allow_duplicate: bool = False,
    ) -> Self:
        """Like :meth:`add_constraint` but returns a new prompt; ``self`` is untouched.

        Prefer this for prompts shared across threads / requests (e.g. a kit's
        ``default_prompt``).
        """
        return self.copy_prompt().add_constraint(
            constraint, index=index, when=when, allow_duplicate=allow_duplicate
        )

    def without_constraint(
        self,
        target: int | str,
        *,
        when: bool | Callable[[], bool] = True,
        missing_ok: bool = False,
    ) -> Self:
        """Like :meth:`drop_constraint` but returns a new prompt; ``self`` is untouched."""
        return self.copy_prompt().drop_constraint(target, when=when, missing_ok=missing_ok)

    # --- few-shot examples ------------------------------------------------

    def add_example(self, input: str, output: str) -> Self:
        """Append a few-shot example ``{"input": ..., "output": ...}``."""
        if not isinstance(input, str) or not isinstance(output, str):
            raise TypeError("Example 'input' and 'output' must both be str.")
        self.examples = [*(self.examples or []), {"input": input, "output": output}]
        return self

    def drop_example(self, index: int) -> Self:
        """Remove the few-shot example at *index*; ``examples`` becomes ``None`` when empty."""
        current = list(self.examples or [])
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"Example index must be an int, got {type(index).__name__!r}.")
        if not -len(current) <= index < len(current):
            raise IndexError(f"Example index {index} out of range for {len(current)} example(s).")
        del current[index]
        self.examples = current or None
        return self

    # ------------------------------------------------------------------
    # Compilation
    # ------------------------------------------------------------------

    def compile(self) -> str:
        """Compile the RACTO fields into an optimized system prompt string.

        The resulting prompt is structured into clearly delimited sections
        so that the LLM can parse each instruction block unambiguously.

        Returns
        -------
        str
            A ready-to-use system prompt.
        """
        sections: list[str] = []

        # --- ROLE ---
        sections.append(f"[ROLE]\n{self.role}")

        # --- AIM ---
        sections.append(f"[AIM]\n{self.aim}")

        # --- CONTEXT (optional) ---
        if self.context:
            sections.append(f"[CONTEXT]\n{self.context}")

        # --- CONSTRAINTS ---
        constraint_lines = "\n".join(f"- {c}" for c in self.constraints)
        sections.append(f"[CONSTRAINTS]\n{constraint_lines}")

        # --- TONE ---
        sections.append(f"[TONE]\n{self.tone}")

        # --- OUTPUT ---
        output_block = _render_output_block(self.output_format)
        sections.append(f"[OUTPUT]\n{output_block}")

        # --- EXAMPLES (optional) ---
        if self.examples:
            example_parts: list[str] = []
            for i, ex in enumerate(self.examples, start=1):
                example_parts.append(
                    f"Example {i}:\n  Input:  {ex['input']}\n  Output: {ex['output']}"
                )
            sections.append("[EXAMPLES]\n" + "\n\n".join(example_parts))

        # --- ANTI-HALLUCINATION FOOTER ---
        if self.anti_hallucination:
            sections.append(
                textwrap.dedent(
                    """\
                    [GUARDRAILS]
                    - If you are unsure or lack sufficient information, state it explicitly rather than guessing.
                    - Do NOT fabricate facts, citations, URLs, statistics, or code that you cannot verify.
                    - Stick strictly to what is asked. Do not add unrequested information.
                    - If the answer requires assumptions, list each assumption explicitly before proceeding."""
                )
            )

        return "\n\n".join(sections) + "\n"

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def to_messages(
        self,
        user_message: str,
        *,
        attachments: list[RactoFile] | None = None,
        provider: str = "generic",
    ) -> list[dict[str, Any]]:
        """Return a ready-to-send message list for a given LLM provider.

        Parameters
        ----------
        user_message:
            The end-user's query or input.
        attachments:
            Optional list of :class:`RactoFile` objects to send alongside
            the text message.  Accepted inputs per file:

            * **File path** — use :meth:`RactoFile.from_path`::

                RactoFile.from_path("/tmp/diagram.png")

            * **Raw bytes** — use :meth:`RactoFile.from_bytes`::

                RactoFile.from_bytes(img_bytes, "image/png")

            Each file is re-encoded into the content-block schema expected
            by the target provider (``image_url`` for OpenAI, ``image`` /
            ``document`` for Anthropic, ``inline_data`` for Google,
            ``images`` list for Ollama).
        provider:
            One of ``"openai"``, ``"anthropic"``, ``"google"``,
            ``"ollama"``, or ``"generic"``.  Controls the system-role key
            name and the content-block format used for attachments.

        Returns
        -------
        list[dict[str, Any]]
            A list of message dicts suitable for the provider's API.
        """
        system_prompt = self.compile()
        files = attachments or []

        if provider in ("openai", "generic"):
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _build_openai_content(user_message, files)},
            ]

        if provider == "anthropic":
            # Anthropic uses "system" as a top-level param, but for message
            # list representation we use the same structure — the adapter
            # will unpack it.
            return [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": _build_anthropic_content(user_message, files),
                },
            ]

        if provider == "google":
            # Gemini separates system_instruction from contents.
            # The adapter will split this; we use a marker role.
            return [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _build_google_content(user_message, files)},
            ]

        if provider == "ollama":
            # Ollama vision models accept a top-level ``images`` list of
            # raw base-64 strings alongside the text ``content`` field.
            # Non-image attachments are appended as text in the content.
            images: list[str] = [f.base64_data for f in files if f.is_image]
            text_parts: list[str] = [
                f.data.decode("utf-8", errors="replace") for f in files if f.is_text
            ]
            combined_content = user_message
            if text_parts:
                combined_content = "\n\n".join(text_parts) + "\n\n" + user_message
            user_msg: dict[str, Any] = {"role": "user", "content": combined_content}
            if images:
                user_msg["images"] = images
            return [
                {"role": "system", "content": system_prompt},
                user_msg,
            ]

        raise ValueError(
            f"Unknown provider {provider!r}. "
            f"Expected one of: 'openai', 'anthropic', 'google', 'ollama', 'generic'."
        )

    def __str__(self) -> str:
        """Return the compiled prompt when cast to str."""
        return self.compile()
