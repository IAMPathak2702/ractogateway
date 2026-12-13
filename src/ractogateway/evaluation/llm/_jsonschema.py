"""A small, dependency-free JSON-Schema validator (the subset used by tool / output schemas).

Supported keywords: ``type`` (string or list), ``enum``, ``const``, ``properties``,
``required``, ``additionalProperties`` (bool or schema), ``items``, ``minItems`` /
``maxItems``, ``uniqueItems``, ``minLength`` / ``maxLength``, ``pattern``,
``minimum`` / ``maximum`` / ``exclusiveMinimum`` / ``exclusiveMaximum``, ``anyOf`` /
``oneOf`` / ``allOf``, ``nullable`` and local ``$ref`` (``#/$defs/...``,
``#/definitions/...``).  Errors carry JSON paths such as ``$.items[2].price``.

With ``coerce=True`` the validator is *type tolerant*: ``"5"`` is accepted for
``integer`` / ``number`` and ``"true"`` / ``"false"`` for ``boolean`` — LLM tool
arguments are frequently stringified.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

_NUM_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def _is_number(value: Any, coerce: bool) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return coerce and isinstance(value, str) and bool(_NUM_RE.match(value.strip()))


def _as_number(value: Any) -> float:
    return float(value.strip()) if isinstance(value, str) else float(value)


def _type_ok(value: Any, typ: str, coerce: bool) -> bool:
    if typ == "null":
        return value is None
    if typ == "boolean":
        return isinstance(value, bool) or (
            coerce and isinstance(value, str) and value.strip().lower() in ("true", "false")
        )
    if typ == "integer":
        return _is_number(value, coerce) and float(_as_number(value)).is_integer()
    if typ == "number":
        return _is_number(value, coerce)
    if typ == "string":
        return isinstance(value, str)
    if typ == "array":
        return isinstance(value, (list, tuple))
    if typ == "object":
        return isinstance(value, Mapping)
    return True  # unknown type keyword: be permissive


def _resolve(schema: Mapping[str, Any], root: Mapping[str, Any]) -> Mapping[str, Any]:
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return schema
    node: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(node, Mapping) or part not in node:
            return schema
        node = node[part]
    return node if isinstance(node, Mapping) else schema


class _Ctx:
    """Shared arguments for one validation walk."""

    __slots__ = ("coerce", "root")

    def __init__(self, coerce: bool, root: Mapping[str, Any]) -> None:
        self.coerce = coerce
        self.root = root

    def sub(self, instance: Any, schema: Mapping[str, Any], path: str) -> list[str]:
        return validate_json_schema(
            instance, schema, coerce=self.coerce, path=path, root=self.root
        )


def _check_enum_const(
    instance: Any, schema: Mapping[str, Any], path: str, coerce: bool
) -> list[str]:
    errors: list[str] = []
    if "enum" in schema and instance not in schema["enum"]:
        allowed = schema["enum"]
        if not (coerce and str(instance).strip().lower() in {str(a).lower() for a in allowed}):
            errors.append(f"{path}: {instance!r} is not one of {allowed!r}")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected constant {schema['const']!r}")
    return errors


def _check_combinators(
    instance: Any, schema: Mapping[str, Any], path: str, ctx: _Ctx
) -> list[str]:
    errors: list[str] = []
    for key in ("allOf", "anyOf", "oneOf"):
        subs = schema.get(key)
        if not isinstance(subs, list):
            continue
        results = [ctx.sub(instance, s, path) for s in subs]
        n_ok = sum(1 for r in results if not r)
        if key == "allOf":
            for r in results:
                errors.extend(r)
        elif key == "anyOf" and n_ok == 0:
            errors.append(f"{path}: does not match any allowed schema")
        elif key == "oneOf" and n_ok != 1:
            errors.append(f"{path}: must match exactly one schema (matched {n_ok})")
    return errors


def _check_object(
    instance: Mapping[str, Any], schema: Mapping[str, Any], path: str, ctx: _Ctx
) -> list[str]:
    props: Mapping[str, Any] = schema.get("properties") or {}
    errors = [
        f"{path}.{name}: required property missing"
        for name in schema.get("required") or []
        if name not in instance
    ]
    extra = schema.get("additionalProperties", True)
    for name, value in instance.items():
        sub_path = f"{path}.{name}"
        if name in props:
            errors.extend(ctx.sub(value, props[name], sub_path))
        elif extra is False:
            errors.append(f"{sub_path}: unexpected property")
        elif isinstance(extra, Mapping):
            errors.extend(ctx.sub(value, extra, sub_path))
    return errors


def _check_array(
    instance: list[Any] | tuple[Any, ...], schema: Mapping[str, Any], path: str, ctx: _Ctx
) -> list[str]:
    errors: list[str] = []
    items = schema.get("items")
    if isinstance(items, Mapping):
        for i, value in enumerate(instance):
            errors.extend(ctx.sub(value, items, f"{path}[{i}]"))
    if "minItems" in schema and len(instance) < schema["minItems"]:
        errors.append(f"{path}: fewer than {schema['minItems']} items")
    if "maxItems" in schema and len(instance) > schema["maxItems"]:
        errors.append(f"{path}: more than {schema['maxItems']} items")
    if schema.get("uniqueItems"):
        seen = [repr(v) for v in instance]
        if len(set(seen)) != len(seen):
            errors.append(f"{path}: items are not unique")
    return errors


def _check_string(instance: str, schema: Mapping[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    if "minLength" in schema and len(instance) < schema["minLength"]:
        errors.append(f"{path}: shorter than {schema['minLength']}")
    if "maxLength" in schema and len(instance) > schema["maxLength"]:
        errors.append(f"{path}: longer than {schema['maxLength']}")
    pattern = schema.get("pattern")
    if isinstance(pattern, str) and re.search(pattern, instance) is None:
        errors.append(f"{path}: does not match pattern {pattern!r}")
    return errors


def _check_number(instance: Any, schema: Mapping[str, Any], path: str) -> list[str]:
    num = _as_number(instance)
    checks: tuple[tuple[str, Callable[[float], bool], str], ...] = (
        ("minimum", lambda b: num < b, "<"),
        ("maximum", lambda b: num > b, ">"),
        ("exclusiveMinimum", lambda b: num <= b, "<="),
        ("exclusiveMaximum", lambda b: num >= b, ">="),
    )
    errors: list[str] = []
    for key, bad, op in checks:
        bound = schema.get(key)
        if isinstance(bound, (int, float)) and not isinstance(bound, bool) and bad(bound):
            errors.append(f"{path}: {num} {op} {key} {bound}")
    return errors


def validate_json_schema(
    instance: Any,
    schema: Mapping[str, Any],
    *,
    coerce: bool = False,
    path: str = "$",
    root: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return a list of human-readable errors (empty list = valid)."""
    root = root if root is not None else schema
    schema = _resolve(schema, root)
    if instance is None and schema.get("nullable"):
        return []

    typ = schema.get("type")
    if typ is not None:
        types = [typ] if isinstance(typ, str) else list(typ)
        if not any(_type_ok(instance, t, coerce) for t in types):
            return [f"{path}: expected {'/'.join(types)}, got {type(instance).__name__}"]

    ctx = _Ctx(coerce, root)
    errors = _check_enum_const(instance, schema, path, coerce)
    errors += _check_combinators(instance, schema, path, ctx)
    if isinstance(instance, Mapping):
        errors += _check_object(instance, schema, path, ctx)
    elif isinstance(instance, (list, tuple)):
        errors += _check_array(instance, schema, path, ctx)
    elif isinstance(instance, str):
        errors += _check_string(instance, schema, path)
    if _is_number(instance, coerce) and not isinstance(instance, bool):
        errors += _check_number(instance, schema, path)
    return errors


def schema_from_tool(tool: Any) -> tuple[str, dict[str, Any]] | None:
    """``(name, parameters JSON schema)`` from a ToolSchema / OpenAI / Anthropic tool def."""
    if hasattr(tool, "to_json_schema") and hasattr(tool, "name"):
        return str(tool.name), dict(tool.to_json_schema())
    if not isinstance(tool, Mapping):
        return None
    if isinstance(tool.get("function"), Mapping):  # OpenAI {"type": "function", "function": ...}
        fn = tool["function"]
        return str(fn.get("name")), dict(fn.get("parameters") or {"type": "object"})
    if "name" in tool:
        for key in ("input_schema", "parameters", "inputSchema", "schema"):
            if isinstance(tool.get(key), Mapping):
                return str(tool["name"]), dict(tool[key])
        return str(tool["name"]), {"type": "object"}
    return None


def tool_schemas(tools: Any) -> dict[str, dict[str, Any]]:
    """Normalise a ToolRegistry, ``{name: schema}`` mapping or a list of tool defs."""
    if tools is None:
        return {}
    if hasattr(tools, "schemas") and not isinstance(tools, Mapping):  # ToolRegistry
        tools = list(tools.schemas)
    out: dict[str, dict[str, Any]] = {}
    if isinstance(tools, Mapping):
        for name, spec in tools.items():
            parsed = schema_from_tool(spec)
            if parsed is not None and parsed[0] == str(name):
                out[str(name)] = parsed[1]
            elif isinstance(spec, Mapping):
                out[str(name)] = dict(spec)
            elif hasattr(spec, "to_json_schema"):
                out[str(name)] = dict(spec.to_json_schema())
        return out
    for tool in tools:
        parsed = schema_from_tool(tool)
        if parsed is not None:
            out[parsed[0]] = parsed[1]
    return out


def apply_defaults(args: Mapping[str, Any], schema: Mapping[str, Any]) -> dict[str, Any]:
    """Fill missing top-level arguments with their schema ``default`` values."""
    out = dict(args)
    for name, prop in (schema.get("properties") or {}).items():
        if name not in out and isinstance(prop, Mapping) and "default" in prop:
            out[name] = prop["default"]
    return out
