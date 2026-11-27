"""Tests for tool result JSON bloat profiler and deterministic projection slimmer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
)
from rhinotape.scrubbing import fingerprint_request
from rhinotape.session import tape
from rhinotape.tool_diet import analyze_tool_output_bloat, slim_cassette_tool_outputs


def _bloated_github_payload() -> str:
    return json.dumps(
        {
            "id": 101,
            "login": "octocat",
            "bio": None,
            "location": "",
            "tags": [],
            "meta": {},
            "avatar_url": "https://avatars.githubusercontent.com/u/583231?v=4",
            "gravatar_id": "",
            "node_id": "MDQ6VXNlcjU4MzIzMQ==",
            "events_url": "https://api.github.com/users/octocat/events{/privacy}",
            "followers_url": "https://api.github.com/users/octocat/followers",
            "following_url": "https://api.github.com/users/octocat/following{/other_user}",
            "repos_url": "https://api.github.com/users/octocat/repos",
        },
        indent=2,
    )


def test_lean_tool_output_passes(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "lean.tape.json")
        .add_openai_chat(
            [
                {"role": "user", "content": "Lookup user"},
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_user",
                    "content": '{"id": 101, "login": "octocat", "plan": "enterprise"}',
                },
            ],
            reply="octocat is on enterprise.",
        )
        .build()
    )
    report = analyze_tool_output_bloat(cas)
    assert report.passed is True
    assert report.tool_results_analyzed == 1
    assert report.findings == []


def test_bloated_tool_output_fails_and_slim_fixes_it(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "bloat.tape.json")
        .add_openai_chat(
            [
                {"role": "user", "content": "Lookup octocat"},
                {
                    "role": "tool",
                    "tool_call_id": "call_gh",
                    "name": "github_user",
                    "content": _bloated_github_payload(),
                },
            ],
            reply="Found octocat.",
        )
        .build()
    )
    orig_fp = cas.interactions[0].request.fingerprint
    bad_rep = analyze_tool_output_bloat(cas, max_waste_ratio=0.40)
    assert bad_rep.passed is False
    assert bad_rep.findings[0].tool_name == "github_user"
    assert bad_rep.findings[0].noise_key_count >= 5

    slimmed, summary = slim_cassette_tool_outputs(cas)
    assert summary.turns_modified == 1
    assert summary.chars_after < summary.chars_before
    assert slimmed.interactions[0].request.fingerprint != orig_fp

    good_rep = analyze_tool_output_bloat(slimmed, max_waste_ratio=0.40)
    assert good_rep.passed is True


def test_max_string_chars_truncation(tmp_path: Path) -> None:
    long_desc = "x" * 200
    cas = (
        CassetteBuilder(tmp_path / "long_leaf.tape.json")
        .add_openai_chat(
            [
                {"role": "user", "content": "Go"},
                {"role": "tool", "name": "doc_fetch", "content": json.dumps({"body": long_desc})},
            ],
            reply="ok",
        )
        .build()
    )
    slimmed, _ = slim_cassette_tool_outputs(cas, max_string_chars=40)
    parsed = json.loads(slimmed.interactions[0].request.body["messages"][1]["content"])
    assert len(parsed["body"]) == 40
    assert parsed["body"].endswith("...")


def test_anthropic_tool_result_block_detection(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "anth_diet.tape.json")
        .add_anthropic_message(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_9",
                            "content": _bloated_github_payload(),
                        }
                    ],
                }
            ],
            reply="Done.",
        )
        .build()
    )
    report = analyze_tool_output_bloat(cas, max_waste_ratio=0.40)
    assert report.passed is False
    assert report.findings[0].tool_name == "tu_9"


def test_tape_session_assert_lean_tool_outputs(tmp_path: Path) -> None:
    cas_path = tmp_path / "session_diet.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        [
            {"role": "user", "content": "Go"},
            {"role": "tool", "name": "gh", "content": _bloated_github_payload()},
        ],
        reply="ok",
    ).save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="Tool JSON bloat"):
            session.assert_lean_tool_outputs(max_waste_ratio=0.40)


def test_tool_diet_cli_write_slimmed_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_diet.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        [
            {"role": "user", "content": "Go"},
            {"role": "tool", "name": "gh", "content": _bloated_github_payload()},
        ],
        reply="ok",
    ).save()

    assert cli_main(["tool-diet", str(cas_path), "--json"]) == 1
    out_pre = json.loads(capsys.readouterr().out)
    assert out_pre["passed"] is False

    slim_path = tmp_path / "slimmed.tape.json"
    md_path = tmp_path / "diet.md"
    assert (
        cli_main(
            [
                "tool-diet",
                str(cas_path),
                "--write-slimmed",
                str(slim_path),
                "--markdown",
                "-o",
                str(md_path),
            ]
        )
        == 0
    )
    assert slim_path.exists()
    assert "PASS" in md_path.read_text(encoding="utf-8")

    for sym in (
        "ToolDietReport",
        "ToolDietSlimSummary",
        "ToolOutputBloatFinding",
        "analyze_tool_output_bloat",
        "render_tool_diet_markdown",
        "render_tool_diet_text",
        "slim_cassette_tool_outputs",
    ):
        assert sym in rhinotape.__all__


def test_mcp_response_slimming_and_validation_errors(tmp_path: Path) -> None:
    req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "gh_user", "arguments": {"u": "octo"}},
    }
    resp = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": json.loads(_bloated_github_payload()),
    }
    url = "https://mcp.example.com/rpc"
    headers = {"content-type": "application/json"}
    cas = Cassette(
        path=tmp_path / "mcp_diet.tape.json",
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=url,
                    headers=headers,
                    body=req,
                    fingerprint=fingerprint_request("POST", url, req, headers=headers),
                ),
                response=RecordedResponse(status_code=200, headers=headers, body=resp),
            )
        ],
    )
    slimmed, summary = slim_cassette_tool_outputs(cas)
    assert summary.turns_modified == 1
    assert "avatar_url" not in slimmed.interactions[0].response.body["result"]

    with pytest.raises(ValueError, match="max_waste_ratio"):
        analyze_tool_output_bloat(cas, max_waste_ratio=1.5)
    with pytest.raises(ValueError, match="max_string_chars"):
        slim_cassette_tool_outputs(cas, max_string_chars=0)
