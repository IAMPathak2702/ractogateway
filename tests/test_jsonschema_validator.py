"""Keyword-by-keyword behaviour of the dependency-free JSON-Schema validator."""

from __future__ import annotations

from typing import Any

import pytest

from ractogateway.evaluation.llm._jsonschema import validate_json_schema as v

OBJ = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
    "required": ["a"],
}


@pytest.mark.parametrize(
    ("instance", "schema", "kwargs", "expected"),
    [
        (5, {"type": "integer"}, {}, []),
        ("5", {"type": "integer"}, {}, ["$: expected integer, got str"]),
        ("5", {"type": "integer"}, {"coerce": True}, []),
        (None, {"type": "string", "nullable": True}, {}, []),
        (3, {"type": ["string", "integer"]}, {}, []),
        ("x", {"enum": ["a", "b"]}, {}, ["$: 'x' is not one of ['a', 'b']"]),
        ("A", {"enum": ["a"]}, {"coerce": True}, []),
        (2, {"const": 1}, {}, ["$: expected constant 1"]),
        (1, {"anyOf": [{"type": "string"}, {"type": "integer"}]}, {}, []),
        (
            1.5,
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            {},
            ["$: does not match any allowed schema"],
        ),
        (
            1,
            {"oneOf": [{"type": "integer"}, {"type": "number"}]},
            {},
            ["$: must match exactly one schema (matched 2)"],
        ),
        (1, {"allOf": [{"type": "integer"}, {"minimum": 2}]}, {}, ["$: 1.0 < minimum 2"]),
        ({"b": "x"}, OBJ, {}, ["$.a: required property missing"]),
        (
            {"a": 1, "z": 2},
            {**OBJ, "additionalProperties": False},
            {},
            ["$.z: unexpected property"],
        ),
        (
            {"a": 1, "z": "s"},
            {**OBJ, "additionalProperties": {"type": "integer"}},
            {},
            ["$.z: expected integer, got str"],
        ),
        ({"a": "no"}, OBJ, {}, ["$.a: expected integer, got str"]),
        (
            [1, "x"],
            {"type": "array", "items": {"type": "integer"}},
            {},
            ["$[1]: expected integer, got str"],
        ),
        ([], {"type": "array", "minItems": 1}, {}, ["$: fewer than 1 items"]),
        ([1, 2], {"type": "array", "maxItems": 1}, {}, ["$: more than 1 items"]),
        ([1, 1], {"type": "array", "uniqueItems": True}, {}, ["$: items are not unique"]),
        ("ab", {"type": "string", "minLength": 3}, {}, ["$: shorter than 3"]),
        ("abcd", {"type": "string", "maxLength": 3}, {}, ["$: longer than 3"]),
        (
            "abc",
            {"type": "string", "pattern": "^[0-9]+$"},
            {},
            ["$: does not match pattern '^[0-9]+$'"],
        ),
        (5, {"maximum": 4}, {}, ["$: 5.0 > maximum 4"]),
        (4, {"exclusiveMinimum": 4}, {}, ["$: 4.0 <= exclusiveMinimum 4"]),
        (4, {"exclusiveMaximum": 4}, {}, ["$: 4.0 >= exclusiveMaximum 4"]),
        (True, {"maximum": 0}, {}, []),
        (
            {"x": {"y": 1}},
            {
                "$defs": {"Y": {"type": "object", "properties": {"y": {"type": "string"}}}},
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/Y"}},
            },
            {},
            ["$.x.y: expected string, got int"],
        ),
    ],
)
def test_validator(
    instance: Any, schema: dict[str, Any], kwargs: dict[str, Any], expected: list[str]
) -> None:
    assert v(instance, schema, **kwargs) == expected
