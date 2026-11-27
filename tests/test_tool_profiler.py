"""Tests for per-tool invocation, error-rate, result size, and duplicate profiler."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    ToolProfileReport,
    profile_tool_usage,
    render_tool_profile_markdown,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse
from rhinotape.scrubbing import fingerprint_request


def test_profiles_llm_tool_errors_result_sizes_and_duplicates(tmp_path: Path) -> None:
    cas_path = tmp_path / "tools_prof.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Search users",
        reply="",
        tool_calls=[
            {"id": "c1", "name": "lookup_user", "arguments": {"user_id": "u42"}},
        ],
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Search users"},
            {"role": "tool", "tool_call_id": "c1", "content": "Error: timeout after 30s"},
        ],
        reply="",
        tool_calls=[
            {"id": "c2", "name": "lookup_user", "arguments": {"user_id": "u42"}},
            {"id": "c3", "name": "fetch_profile", "arguments": {"user_id": "u42"}},
        ],
    )
    b.add_openai_chat(
        [
            {"role": "tool", "tool_call_id": "c2", "content": '{"name":"Alice"}'},
            {"role": "tool", "tool_call_id": "c3", "content": '{"tier":"pro","active":true}'},
        ],
        reply="Alice is on pro tier.",
    )
    b.build().save()

    rep = profile_tool_usage(cas_path, max_duplicate_calls=0, max_tool_error_rate=0.10)
    assert isinstance(rep, ToolProfileReport)
    assert rep.passed is False
    assert rep.total_tool_calls == 3
    assert rep.unique_tools == 2
    assert rep.duplicate_calls == 1
    assert rep.error_results == 1

    by_name = {t.tool_name: t for t in rep.tools}
    assert by_name["lookup_user"].invocations == 2
    assert by_name["lookup_user"].duplicate_invocations == 1
    assert by_name["lookup_user"].error_results == 1
    assert by_name["lookup_user"].error_rate == 0.5
    assert by_name["fetch_profile"].avg_result_chars > 0.0
    assert "Tool Execution Profile" in render_tool_profile_markdown(rep)


def test_includes_mcp_tool_calls_and_cli_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "mcp_tools.tape.json"
    url = "https://mcp.example.com/rpc"
    hdrs = {"content-type": "application/json"}
    req1 = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "ping", "arguments": {}},
    }
    req2 = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "ping", "arguments": {}},
    }
    i1 = Interaction(
        request=RecordedRequest("POST", url, hdrs, req1, fingerprint_request("POST", url, req1)),
        response=RecordedResponse(200, hdrs, {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}),
    )
    i2 = Interaction(
        request=RecordedRequest("POST", url, hdrs, req2, fingerprint_request("POST", url, req2)),
        response=RecordedResponse(200, hdrs, {"jsonrpc": "2.0", "id": 2, "result": {"ok": True}}),
    )
    Cassette(path=cas_path, interactions=[i1, i2]).save()

    rc_json = main(["tool-profile", str(cas_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["duplicate_calls"] == 1
    assert payload["passed"] is False

    rc_strict = main(["tool-profile", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "profile_tool_usage" in rhinotape.__all__
