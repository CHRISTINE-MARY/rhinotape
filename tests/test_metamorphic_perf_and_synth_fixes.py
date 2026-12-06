from __future__ import annotations

from pathlib import Path

from rhinotape.jsonschema_validator import validate_json_schema
from rhinotape.metamorphic import PERTURBATION_TRANSFORMS, generate_metamorphic_cassette
from rhinotape.mock import CassetteBuilder
from rhinotape.synth import synthesize_cassette_from_schema, synthesize_json_value


def test_metamorphic_copy_on_write_leaves_source_messages_and_response_intact(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder(tmp_path / "src.tape.json")
    tools = [
        {"type": "function", "function": {"name": "a", "parameters": {}}},
        {"type": "function", "function": {"name": "b", "parameters": {}}},
    ]
    builder.add_openai_chat(
        [
            {"role": "system", "content": "Follow policy."},
            {"role": "user", "content": "Check order 12"},
        ],
        reply="Order 12 shipped.",
        extra_request_body={"tools": tools},
    )
    cas = builder.build()

    for transform in PERTURBATION_TRANSFORMS:
        perturbed = generate_metamorphic_cassette(cas, transform, seed=11)
        assert perturbed.interactions[0].response is cas.interactions[0].response
        assert perturbed.interactions[0].llm is cas.interactions[0].llm
        assert cas.interactions[0].request.body["messages"][1]["content"] == "Check order 12"


def test_synth_supports_prefix_items_draft07_exclusive_bounds_and_zero_max_items(
    tmp_path: Path,
) -> None:
    schema = {
        "type": "object",
        "required": ["coord", "score", "empty_tuple"],
        "properties": {
            "coord": {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "boolean"}],
                "items": False,
            },
            "score": {
                "type": "integer",
                "minimum": 10,
                "exclusiveMinimum": True,
                "maximum": 13,
                "exclusiveMaximum": True,
            },
            "empty_tuple": {
                "type": "array",
                "items": [{"type": "integer"}],
                "maxItems": 0,
            },
        },
    }
    val = synthesize_json_value(schema, seed=3)
    assert validate_json_schema(val, schema) == []
    assert isinstance(val["coord"][0], int) and not isinstance(val["coord"][0], bool)
    assert isinstance(val["coord"][1], bool)
    assert val["score"] in {11, 12}
    assert val["empty_tuple"] == []

    cas = synthesize_cassette_from_schema(tmp_path / "synth.tape.json", schema, seed=3)
    assert len(cas.interactions) == 1
