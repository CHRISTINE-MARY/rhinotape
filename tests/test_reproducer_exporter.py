"""Tests for sanitized cURL, HAR 1.2, and standalone httpx reproducer exporters."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    export_to_curl,
    export_to_har,
    export_to_httpx_script,
    import_from_har,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder
from rhinotape.scrubbing import REDACTED


def test_export_curl_and_httpx_scrub_secrets_and_parse_cleanly(tmp_path: Path) -> None:
    cas_path = tmp_path / "secret_repro.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "My secret key is sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        reply="Received.",
        stream=True,
    )
    cas = b.build()
    inter = cas.interactions[0]
    hdrs = dict(inter.request.headers)
    hdrs["Authorization"] = "Bearer sk-live-secret-token-value-9999999999"
    cas.interactions[0] = replace(inter, request=replace(inter.request, headers=hdrs))
    cas.save()

    curl_script = export_to_curl(cas_path)
    assert "sk-live-secret-token-value" not in curl_script
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in curl_script
    assert "OPENAI_API_KEY" in curl_script
    assert "--no-buffer" in curl_script
    assert REDACTED in curl_script

    py_script = export_to_httpx_script(cas_path)
    ast.parse(py_script)
    assert "sk-live-secret-token-value" not in py_script
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in py_script
    assert "httpx.Client" in py_script


def test_export_har_roundtrips_through_import_from_har(tmp_path: Path) -> None:
    cas_path = tmp_path / "roundtrip.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat("Hello HAR", reply="HAR reply", model="gpt-4o")
    b.add_anthropic_message("Stream HAR", reply="Streamed chunk", stream=True)
    b.build().save()

    har_all = export_to_har(cas_path)
    assert har_all["log"]["version"] == "1.2"
    assert len(har_all["log"]["entries"]) == 2

    reimported = import_from_har(har_all, output_path=tmp_path / "reimported.tape.json")
    assert len(reimported.interactions) == 2
    assert reimported.interactions[0].llm.provider == "openai"
    assert reimported.interactions[0].llm.text == "HAR reply"
    assert reimported.interactions[1].llm.provider == "anthropic"
    assert reimported.interactions[1].llm.is_stream is True

    har_turn1 = export_to_har(cas_path, turn=1)
    assert len(har_turn1["log"]["entries"]) == 1


def test_turn_bounds_and_repro_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_repro.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Ping", reply="Pong").build().save()

    with pytest.raises(IndexError):
        export_to_curl(cas_path, turn=5)

    rc = main(["repro", str(cas_path), "--format", "har"])
    assert rc == 0
    har_json = json.loads(capsys.readouterr().out)
    assert har_json["log"]["entries"][0]["response"]["status"] == 200

    out_py = tmp_path / "repro.py"
    rc_py = main(["repro", str(cas_path), "--format", "httpx", "-o", str(out_py)])
    assert rc_py == 0
    ast.parse(out_py.read_text(encoding="utf-8"))
    assert "export_to_curl" in rhinotape.__all__
