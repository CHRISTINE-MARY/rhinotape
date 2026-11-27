"""Tests for OpenAPI 3.1.0 schema inference and contract generation from cassettes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    OPENAPI_SPEC_VERSION,
    generate_openapi_spec,
    infer_schema_from_samples,
    render_openapi_json,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_infer_schema_from_samples_merges_required_optional_and_numeric() -> None:
    schema = infer_schema_from_samples(
        [
            {"id": 1, "score": 10, "tags": ["a"], "active": True},
            {"id": 2, "score": 9.5, "tags": ["b"], "active": False, "nickname": "neo"},
        ]
    )
    assert schema["type"] == "object"
    assert schema["required"] == ["active", "id", "score", "tags"]
    assert schema["properties"]["id"] == {"type": "integer"}
    assert schema["properties"]["score"] == {"type": "number"}
    assert schema["properties"]["active"] == {"type": "boolean"}
    assert schema["properties"]["tags"] == {"type": "array", "items": {"type": "string"}}
    assert schema["properties"]["nickname"] == {"type": "string"}


def test_generate_openapi_spec_paths_auth_query_and_sse(tmp_path: Path) -> None:
    cas_path = tmp_path / "api_contract.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Say hi",
        reply="Hello",
        url="https://api.openai.com/v1/chat/completions?api-version=2025",
    )
    b.add_anthropic_message("Stream", reply="Streaming...", stream=True)
    cas = b.build()
    i0 = cas.interactions[0]
    hdr0 = dict(i0.request.headers)
    hdr0["authorization"] = "Bearer sk-placeholder"
    cas.interactions[0] = replace(i0, request=replace(i0.request, headers=hdr0))
    i1 = cas.interactions[1]
    hdr1 = dict(i1.request.headers)
    hdr1["x-api-key"] = "ant-placeholder"
    cas.interactions[1] = replace(i1, request=replace(i1.request, headers=hdr1))
    cas.save()

    spec = generate_openapi_spec(cas_path, title="Agent Gateway", version="2.1.0")
    assert spec["openapi"] == OPENAPI_SPEC_VERSION == "3.1.0"
    assert spec["info"] == {"title": "Agent Gateway", "version": "2.1.0"}
    assert "bearerAuth" in spec["components"]["securitySchemes"]
    assert "apiKeyAuth" in spec["components"]["securitySchemes"]

    chat_op = spec["paths"]["/v1/chat/completions"]["post"]
    assert chat_op["parameters"][0]["name"] == "api-version"
    assert "application/json" in chat_op["requestBody"]["content"]
    assert "application/json" in chat_op["responses"]["200"]["content"]

    ant_op = spec["paths"]["/v1/messages"]["post"]
    assert "text/event-stream" in ant_op["responses"]["200"]["content"]
    assert json.loads(render_openapi_json(spec))["openapi"] == "3.1.0"


def test_openapi_cli_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_openapi.tape.json"
    CassetteBuilder(cas_path).add_gemini_generate("Hi", reply="There").build().save()

    out_file = tmp_path / "openapi.json"
    rc = main(
        [
            "openapi",
            str(cas_path),
            "--title",
            "Gemini API",
            "--spec-version",
            "0.5.0",
            "-o",
            str(out_file),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["info"] == {"title": "Gemini API", "version": "0.5.0"}
    assert written["openapi"] == "3.1.0"
    assert "generate_openapi_spec" in rhinotape.__all__
