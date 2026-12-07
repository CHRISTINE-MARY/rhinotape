"""Offline tests for JSON Schema constraints in synthesized values and cassettes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    Cassette,
    synthesize_cassette_from_schema,
    synthesize_json_value,
    validate_json_schema,
)


def _valid(schema: dict[str, object], *, seed: int = 0) -> object:
    value = synthesize_json_value(schema, seed=seed)
    assert validate_json_schema(value, schema) == []
    return value


@pytest.mark.parametrize(
    ("items", "count"),
    [
        ({"type": "boolean"}, 2),
        ({"enum": ["alpha", "beta"]}, 2),
        ({"type": "integer", "minimum": 1, "maximum": 3}, 3),
        ({"type": "boolean"}, 1),
    ],
)
def test_unique_arrays_fill_small_domains(items: dict[str, object], count: int) -> None:
    value = _valid(
        {"type": "array", "minItems": count, "maxItems": count, "uniqueItems": True, "items": items}
    )
    assert isinstance(value, list) and len(value) == count


def test_unique_items_respects_json_equality_and_seed() -> None:
    schema = {
        "type": "array",
        "minItems": 4,
        "maxItems": 4,
        "uniqueItems": True,
        "items": {"enum": [True, 1, 1.0, False, 0]},
    }
    value = _valid(schema, seed=17)
    assert isinstance(value, list)
    assert sum(isinstance(item, bool) for item in value) == 2
    assert json.dumps(value) == json.dumps(synthesize_json_value(schema, seed=17))


def test_unique_items_in_sparse_integer_domain() -> None:
    schema = {
        "type": "array",
        "minItems": 3,
        "uniqueItems": True,
        "items": {"type": "integer", "minimum": 0, "maximum": 2048, "multipleOf": 1024},
    }
    value = _valid(schema)
    assert isinstance(value, list) and sorted(value) == [0, 1024, 2048]


def test_unique_items_with_unrestricted_item_schema() -> None:
    _valid({"type": "array", "minItems": 2, "uniqueItems": True, "items": True})


def test_impossible_unique_boolean_array_raises() -> None:
    schema = {"type": "array", "minItems": 3, "uniqueItems": True, "items": {"type": "boolean"}}
    with pytest.raises(ValueError):
        synthesize_json_value(schema)


def test_min_properties_allows_new_keys() -> None:
    _valid(
        {
            "type": "object",
            "minProperties": 3,
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": True,
        }
    )


def test_min_properties_creates_typed_values() -> None:
    value = _valid(
        {
            "type": "object",
            "minProperties": 3,
            "properties": {"label": {"type": "string"}},
            "additionalProperties": {"type": "integer"},
        }
    )
    assert isinstance(value, dict)
    assert sum(type(item) is int for key, item in value.items() if key != "label") >= 2


def test_min_properties_forbids_new_keys() -> None:
    schema = {
        "type": "object",
        "minProperties": 2,
        "properties": {"single": {"type": "integer"}},
        "additionalProperties": False,
    }
    with pytest.raises(ValueError):
        synthesize_json_value(schema)


def test_min_properties_already_met() -> None:
    _valid(
        {
            "type": "object",
            "minProperties": 2,
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
    )


def test_required_key_allowed_by_pattern_properties() -> None:
    _valid(
        {
            "type": "object",
            "required": ["id"],
            "patternProperties": {"^id$": {"type": "string"}},
            "additionalProperties": False,
        }
    )


def test_anchored_literal_and_classes() -> None:
    _valid({"type": "string", "pattern": r"^[A-Z]{3}-[0-9]{4}$", "minLength": 8, "maxLength": 8})


def test_existing_sample_satisfies_pattern_with_lookahead() -> None:
    schema = {"type": "string", "pattern": r"^sample_(?=\d)\d{3}$"}
    sample = synthesize_json_value({"type": "string"}, seed=0)
    assert validate_json_schema(sample, schema) == []
    _valid(schema, seed=0)


def test_cassette_roundtrip_with_nested_constraints(tmp_path: Path) -> None:
    schema = {
        "type": "object",
        "minProperties": 4,
        "required": ["version", "flags"],
        "properties": {
            "version": {"type": "string", "pattern": r"^v\d+\.\d+\.\d+$"},
            "flags": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "uniqueItems": True,
                "items": {"enum": ["on", "off"]},
            },
        },
        "additionalProperties": {"type": "integer"},
    }
    path = tmp_path / "schema.tape.json"
    synthesize_cassette_from_schema(path, schema, seed=0)
    cassette = Cassette.load(path)
    assert len(cassette.interactions) == 1
    assert cassette.validate() == []
    payload = json.loads(cassette.interactions[0].llm.text)
    assert validate_json_schema(payload, schema) == []
    extras = {key: item for key, item in payload.items() if key not in {"version", "flags"}}
    assert len(extras) >= 2
    assert all(type(item) is int for item in extras.values())


def test_seed_deterministic_without_extra_constraints() -> None:
    schema = {"type": "array", "items": {"type": "integer"}, "minItems": 3}
    assert synthesize_json_value(schema, seed=17) == synthesize_json_value(schema, seed=17)


def test_existing_email_format() -> None:
    schema = {"type": "string", "format": "email"}
    assert (
        validate_json_schema(synthesize_json_value(schema, seed=4), schema, check_formats=True)
        == []
    )
