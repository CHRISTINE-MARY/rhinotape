"""Tests for Promptfoo, LangSmith/Langfuse, and VCR.py evaluation bridges."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.eval_bridges import (
    export_to_langsmith_jsonl,
    export_to_promptfoo,
    export_to_vcrpy,
    import_from_vcrpy,
    render_promptfoo_yaml,
)
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeMode
from rhinotape.session import tape


def _sample_cassette(path: Path) -> Cassette:
    return (
        CassetteBuilder(path)
        .add_openai_chat(
            "What is the capital of France?",
            reply='{"capital": "Paris"}',
            model="gpt-4o",
            input_tokens=20,
            output_tokens=10,
        )
        .add_openai_chat(
            "Fetch weather for Paris.",
            reply="",
            tool_calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}],
            model="gpt-4o",
            input_tokens=30,
            output_tokens=15,
        )
        .build()
    )


def test_export_promptfoo_and_yaml_emitter(tmp_path: Path) -> None:
    cas = _sample_cassette(tmp_path / "pf.tape.json")
    cfg = export_to_promptfoo([cas], min_similarity=0.85, include_cost_assert=True)
    assert cfg["prompts"] == ["{{prompt}}"]
    assert cfg["providers"] == ["openai:gpt-4o"]
    assert len(cfg["tests"]) == 2

    first_asserts = cfg["tests"][0]["assert"]
    types_0 = {item["type"] for item in first_asserts}
    assert {"is-json", "icontains", "cost"} <= types_0

    second_asserts = cfg["tests"][1]["assert"]
    assert {"type": "contains", "value": "get_weather"} in second_asserts

    yaml_text = render_promptfoo_yaml(cfg)
    assert "prompts:" in yaml_text
    assert '- "{{prompt}}"' in yaml_text
    assert 'type: "is-json"' in yaml_text


def test_export_langsmith_and_langfuse_jsonl(tmp_path: Path) -> None:
    cas = _sample_cassette(tmp_path / "ls.tape.json")
    ls_lines = [
        json.loads(line)
        for line in export_to_langsmith_jsonl([cas], dialect="langsmith").splitlines()
        if line.strip()
    ]
    assert len(ls_lines) == 2
    assert ls_lines[0]["inputs"]["prompt"] == "What is the capital of France?"
    assert ls_lines[0]["outputs"]["output"] == '{"capital": "Paris"}'
    assert ls_lines[1]["outputs"]["tool_calls"][0]["name"] == "get_weather"

    lf_lines = [
        json.loads(line)
        for line in export_to_langsmith_jsonl([cas], dialect="langfuse").splitlines()
        if line.strip()
    ]
    assert len(lf_lines) == 2
    assert lf_lines[0]["input"]["prompt"] == "What is the capital of France?"
    assert lf_lines[0]["expectedOutput"]["output"] == '{"capital": "Paris"}'

    with pytest.raises(ValueError, match="Unsupported dialect"):
        export_to_langsmith_jsonl([cas], dialect="unknown")


def test_vcrpy_roundtrip_preserves_fingerprint_and_replay(tmp_path: Path) -> None:
    src = (
        CassetteBuilder(tmp_path / "src.tape.json")
        .add_openai_chat(
            "Say pong.",
            reply="pong",
            model="gpt-4o",
            input_tokens=12,
            output_tokens=3,
        )
        .build()
    )
    vcr_dict = export_to_vcrpy(src)
    assert vcr_dict["version"] == 1
    assert len(vcr_dict["interactions"]) == 1

    reimported_path = tmp_path / "reimported.tape.json"
    reimported = import_from_vcrpy(json.dumps(vcr_dict), output_path=reimported_path)
    assert len(reimported.interactions) == 1
    assert reimported.interactions[0].request.fingerprint == src.interactions[0].request.fingerprint
    assert reimported.interactions[0].llm.text == "pong"
    assert reimported.interactions[0].llm.usage.input_tokens == 12
    reimported.save()

    with tape(reimported_path, mode=TapeMode.REPLAY):
        with httpx.Client() as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Say pong."}],
                },
            )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "pong"


def test_import_from_vcrpy_reconstructs_sse_stream_chunks(tmp_path: Path) -> None:
    stream_cas = (
        CassetteBuilder(tmp_path / "stream.tape.json")
        .add_openai_chat("Stream hi", reply="Hello world", stream=True)
        .build()
    )
    vcr_payload = export_to_vcrpy(stream_cas)
    imported = import_from_vcrpy(vcr_payload)
    inter = imported.interactions[0]
    assert inter.response.stream_chunks is not None
    assert inter.llm.is_stream is True
    assert inter.llm.text == "Hello world"


def test_import_from_vcrpy_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported VCR.py cassette version"):
        import_from_vcrpy({"version": 99, "interactions": []})
    with pytest.raises(ValueError, match="Invalid VCR.py JSON"):
        import_from_vcrpy("{not-valid-json")
    with pytest.raises(ValueError, match="missing 'interactions'"):
        import_from_vcrpy({"version": 1})


def test_eval_bridge_cli_export_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_bridge.tape.json"
    _sample_cassette(cas_path).save()

    pf_out = tmp_path / "promptfooconfig.yaml"
    assert (
        cli_main(
            ["eval-bridge", "export", str(cas_path), "--format", "promptfoo", "-o", str(pf_out)]
        )
        == 0
    )
    assert "providers:" in pf_out.read_text(encoding="utf-8")

    ls_out = tmp_path / "langsmith.jsonl"
    assert (
        cli_main(
            ["eval-bridge", "export", str(cas_path), "--format", "langsmith", "-o", str(ls_out)]
        )
        == 0
    )
    assert len(ls_out.read_text(encoding="utf-8").splitlines()) == 2

    _ = capsys.readouterr()
    vcr_out = tmp_path / "vcr.json"
    assert (
        cli_main(
            [
                "eval-bridge",
                "export",
                str(cas_path),
                "--format",
                "vcrpy",
                "-o",
                str(vcr_out),
                "--json",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["format"] == "vcrpy"
    assert summary["records_count"] == 2


def test_eval_bridge_cli_import_vcr_and_exports(tmp_path: Path) -> None:
    cas = _sample_cassette(tmp_path / "src_vcr.tape.json")
    vcr_file = tmp_path / "raw_vcr.json"
    vcr_file.write_text(json.dumps(export_to_vcrpy(cas)), encoding="utf-8")

    tape_out = tmp_path / "from_vcr.tape.json"
    assert cli_main(["eval-bridge", "import-vcr", str(vcr_file), "-o", str(tape_out)]) == 0
    loaded = Cassette.load(tape_out)
    assert len(loaded.interactions) == 2

    for sym in (
        "EvalBridgeSummary",
        "SUPPORTED_BRIDGE_FORMATS",
        "export_to_langsmith_jsonl",
        "export_to_promptfoo",
        "export_to_vcrpy",
        "import_from_vcrpy",
        "render_promptfoo_yaml",
    ):
        assert sym in rhinotape.__all__
