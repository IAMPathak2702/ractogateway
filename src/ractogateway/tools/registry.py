"""Tool Registry — convert Python functions and Pydantic models into tool schemas.

Users should never hand-write nested JSON dicts for function-calling. Instead,
they decorate plain Python functions with ``@tool`` or register Pydantic models
directly.  Each LLM adapter then translates the registry's canonical schema
into the provider-specific format it needs.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from enum import Enum
from typing import Any, get_args, get_origin, get_type_hints

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, create_model

# ---------------------------------------------------------------------------
# Canonical parameter / tool schema models
# ---------------------------------------------------------------------------


class ParamSchema(BaseModel):
    """Schema for a single function parameter."""

    name: str
    type: str  # JSON Schema type string
    description: str = ""
    required: bool = True
    enum: list[str] | None = None
    default: Any = None
    json_schema: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Full JSON Schema for this parameter derived from its type annotation "
            "(enum for Literal, items for list, anyOf for Union, format for datetime, "
            "nested properties for models). Used by ``ToolSchema.to_json_schema``."
        ),
    )

    model_config = {"arbitrary_types_allowed": True}


class ToolSchema(BaseModel):
    """Provider-agnostic canonical representation of a callable tool."""

    name: str
    description: str
    parameters: list[ParamSchema] = Field(default_factory=list)

    # --- JSON Schema export ---------------------------------------------------

    def to_json_schema(self) -> dict[str, Any]:
        """Return an OpenAI-compatible JSON Schema ``parameters`` object."""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for p in self.parameters:
            prop: dict[str, Any] = dict(p.json_schema) if p.json_schema else {"type": p.type}
            if p.description:
                prop["description"] = p.description
            if p.enum is not None and "enum" not in prop:
                prop["enum"] = p.enum
            if not p.required and p.default is not None:
                prop["default"] = p.default
            properties[p.name] = prop
            if p.required:
                required.append(p.name)

        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        schema["additionalProperties"] = False
        return schema


# ---------------------------------------------------------------------------
# Python type → JSON Schema type mapping
# ---------------------------------------------------------------------------

_PYTHON_TO_JSON_TYPE: dict[type | None, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
    None: "string",
}


def _resolve_json_type(annotation: Any) -> tuple[str, list[str] | None]:
    """Map a Python type annotation to a JSON Schema type string.

    Returns
    -------
    tuple[str, list[str] | None]
        (json_type, enum_values_or_none)
    """
    # Unwrap Optional[X] / X | None
    origin = get_origin(annotation)
    if origin is type(int | str):  # types.UnionType (3.10+)
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _resolve_json_type(args[0])

    # Handle typing.Union
    if origin is __import__("typing").Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _resolve_json_type(args[0])

    # Enum → string with enum list
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return "string", [e.value for e in annotation]

    # list[X] → array
    if origin is list:
        return "array", None

    # dict[K, V] → object
    if origin is dict:
        return "object", None

    # Direct lookup
    json_type = _PYTHON_TO_JSON_TYPE.get(annotation, "string")
    return json_type, None


def _inline_refs(node: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    """Replace ``$ref`` pointers with their definitions and drop ``title`` keys."""
    if depth > 20:
        return {"type": "object"}
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = defs.get(ref.split("/")[-1], {})
            merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
            return _inline_refs(merged, defs, depth + 1)
        return {
            k: _inline_refs(v, defs, depth + 1)
            for k, v in node.items()
            if k not in ("title", "$defs")
        }
    if isinstance(node, list):
        return [_inline_refs(v, defs, depth + 1) for v in node]
    return node


def _strip_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin is type(int | str) or origin is __import__("typing").Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _param_json_schema(annotation: Any) -> dict[str, Any] | None:
    """Full JSON Schema for one annotation via pydantic, or ``None`` if unsupported."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return None
    try:
        raw = TypeAdapter(_strip_optional(annotation)).json_schema()
    except (TypeError, ValueError):  # PydanticSchemaGenerationError / PydanticUserError
        return None
    inlined = _inline_refs(raw, raw.get("$defs", {}))
    return inlined if isinstance(inlined, dict) else None


def _arguments_model(fn: Callable[..., Any]) -> type[BaseModel] | None:
    """Pydantic model mirroring *fn*'s keyword parameters, used to validate arguments."""
    try:
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)
    except (TypeError, ValueError, NameError):
        return None
    fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            return None
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            return None
        ann = hints.get(pname, Any)
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (ann, default)
    try:
        return create_model(f"{getattr(fn, '__name__', 'tool')}_args", **fields)
    except (TypeError, ValueError, NameError):  # unsupported / unresolved annotation
        return None


# ---------------------------------------------------------------------------
# Function introspection → ToolSchema
# ---------------------------------------------------------------------------


def _schema_from_function(fn: Callable[..., Any]) -> ToolSchema:
    """Introspect a Python function and build a ``ToolSchema``."""
    sig = inspect.signature(fn)
    hints = get_type_hints(fn)
    doc = inspect.getdoc(fn) or ""

    # Parse numpy/google-style parameter descriptions from the docstring.
    param_docs = _parse_param_docs(doc)

    params: list[ParamSchema] = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue

        annotation = hints.get(name, str)
        json_type, enum_values = _resolve_json_type(annotation)
        has_default = param.default is not inspect.Parameter.empty
        desc = param_docs.get(name, "")

        params.append(
            ParamSchema(
                name=name,
                type=json_type,
                description=desc,
                required=not has_default,
                enum=enum_values,
                default=param.default if has_default else None,
                json_schema=_param_json_schema(annotation),
            )
        )

    # Use first line of docstring as tool description.
    description = doc.split("\n")[0].strip() if doc else fn.__name__

    return ToolSchema(
        name=fn.__name__,
        description=description,
        parameters=params,
    )


def _schema_from_model(model: type[BaseModel]) -> ToolSchema:
    """Introspect a Pydantic model and build a ``ToolSchema``."""
    schema = model.model_json_schema()
    properties = schema.get("properties", {})
    required_set = set(schema.get("required", []))

    params: list[ParamSchema] = []
    for field_name, field_info in properties.items():
        json_type = field_info.get("type", "string")
        desc = field_info.get("description", "")
        enum_values = field_info.get("enum")
        default = field_info.get("default")
        full = _inline_refs(field_info, schema.get("$defs", {}))

        params.append(
            ParamSchema(
                name=field_name,
                type=json_type,
                description=desc,
                required=field_name in required_set,
                enum=enum_values,
                default=default,
                json_schema=full if isinstance(full, dict) else None,
            )
        )

    doc = inspect.getdoc(model) or model.__name__
    description = doc.split("\n")[0].strip()

    return ToolSchema(
        name=model.__name__,
        description=description,
        parameters=params,
    )


# ---------------------------------------------------------------------------
# Docstring param parsing (lightweight)
# ---------------------------------------------------------------------------


def _parse_param_docs(docstring: str) -> dict[str, str]:
    """Extract parameter descriptions from a docstring.

    Supports simple formats::

        :param name: description
        Args:
            name: description
            name (type): description
    """
    result: dict[str, str] = {}
    if not docstring:
        return result

    lines = docstring.splitlines()
    for line in lines:
        stripped = line.strip()

        # Sphinx-style  :param name: description
        if stripped.startswith(":param "):
            rest = stripped[7:]
            if ":" in rest:
                pname, desc = rest.split(":", 1)
                result[pname.strip()] = desc.strip()

        # Google-style   name: description  or  name (type): description
        elif ":" in stripped and not stripped.startswith(("Returns", "Raises", "Args")):
            candidate = stripped.split(":", 1)
            pname = candidate[0].strip()
            # Strip optional (type) suffix
            if "(" in pname:
                pname = pname.split("(")[0].strip()
            # Only accept single-word param names (avoid matching sentences)
            if pname.isidentifier() and len(pname) < 40:
                desc = candidate[1].strip()
                if desc:
                    result[pname] = desc

    return result


# ---------------------------------------------------------------------------
# @tool decorator
# ---------------------------------------------------------------------------


def tool(
    fn: Callable[..., Any] | ToolRegistry | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    registry: ToolRegistry | None = None,
) -> Callable[..., Any]:
    """Decorator that marks a function as an LLM-callable tool.

    Can be used bare (``@tool``) or with overrides
    (``@tool(name="my_tool", description="…")``).

    You can also bind registration directly:
    ``@tool(registry)`` or ``@tool(registry=registry)``.

    The decorated function gains a ``_tool_schema`` attribute containing
    the canonical ``ToolSchema``.
    """
    bound_registry = registry
    if fn is not None and not callable(fn):
        maybe_registry = fn
        if not isinstance(maybe_registry, ToolRegistry):
            raise TypeError("tool() first argument must be a callable or ToolRegistry instance.")
        if bound_registry is not None and maybe_registry is not bound_registry:
            raise TypeError(
                "tool() received different registries via positional and keyword args."
            )
        bound_registry = maybe_registry
        fn = None

    def _wrap(f: Callable[..., Any]) -> Callable[..., Any]:
        schema = _schema_from_function(f)
        if name is not None:
            schema.name = name
        if description is not None:
            schema.description = description
        f._tool_schema = schema  # type: ignore[attr-defined]
        if bound_registry is not None:
            bound_registry.register(f)
        return f

    if fn is not None:
        # Bare @tool usage (no parentheses)
        return _wrap(fn)
    # @tool(...) usage — return the decorator
    return _wrap


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------


class ToolArgumentError(ValueError):
    """Model-supplied tool arguments do not match the tool's signature."""


class ToolRegistry:
    """A registry that collects tools and exposes them as canonical schemas.

    Usage::

        registry = ToolRegistry()

        @registry.register
        def get_weather(city: str, unit: str = "celsius") -> str:
            '''Get the current weather for a city.'''
            ...

        # Or register a Pydantic model:
        registry.register(WeatherRequest)

        # Iterate schemas:
        for schema in registry.schemas:
            print(schema.name)
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolSchema] = {}
        self._callables: dict[str, Callable[..., Any]] = {}
        self._arg_models: dict[str, type[BaseModel] | None] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        target: Callable[..., Any] | type[BaseModel] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Callable[..., Any] | type[BaseModel]:
        """Register a function or Pydantic model as a tool.

        Works as a decorator (``@registry.register``) or as a direct call
        (``registry.register(MyModel)``).
        """

        def _do_register(
            t: Callable[..., Any] | type[BaseModel],
        ) -> Callable[..., Any] | type[BaseModel]:
            if isinstance(t, type) and issubclass(t, BaseModel):
                schema = _schema_from_model(t)
            elif callable(t):
                # Check if already decorated with @tool
                existing: ToolSchema | None = getattr(t, "_tool_schema", None)
                schema = existing if existing is not None else _schema_from_function(t)
            else:
                raise TypeError(
                    f"Expected a callable or Pydantic BaseModel subclass, got {type(t)}"
                )

            if name is not None:
                schema.name = name
            if description is not None:
                schema.description = description

            self._tools[schema.name] = schema
            if callable(t) and not (isinstance(t, type) and issubclass(t, BaseModel)):
                self._callables[schema.name] = t
                self._arg_models[schema.name] = _arguments_model(t)
            return t

        if target is not None:
            return _do_register(target)
        # Decorator with arguments: @registry.register(name="x")
        return _do_register

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------

    @property
    def schemas(self) -> list[ToolSchema]:
        """Return all registered tool schemas."""
        return list(self._tools.values())

    @property
    def tools(self) -> dict[str, ToolSchema]:
        """Backward-compatible mapping of tool name -> schema."""
        return self._tools

    def get_schema(self, name: str) -> ToolSchema | None:
        """Look up a single tool schema by name."""
        return self._tools.get(name)

    def get_callable(self, name: str) -> Callable[..., Any] | None:
        """Look up the original callable by tool name."""
        return self._callables.get(name)

    def validate_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and coerce model-supplied *arguments* against the tool's signature.

        Returns the coerced keyword arguments.  Raises
        :class:`ToolArgumentError` with a readable message when they do not fit
        (missing / unknown / wrongly typed arguments).  Tools whose signature
        cannot be modelled (``*args``, ``**kwargs``) are passed through unchanged.
        """
        model = self._arg_models.get(name)
        if model is None:
            return dict(arguments)
        unknown = set(arguments) - set(model.model_fields)
        if unknown:
            raise ToolArgumentError(f"unknown argument(s): {', '.join(sorted(unknown))}")
        try:
            validated = model.model_validate(arguments)
        except ValidationError as exc:
            parts = [
                f"{'.'.join(str(x) for x in e.get('loc', ()))}: {e.get('msg')}"
                for e in exc.errors()
            ]
            raise ToolArgumentError("; ".join(parts)) from exc
        return {k: getattr(validated, k) for k in model.model_fields}

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
