"""Tests for prompt prefix-cache busting debugger and Anthropic breakpoint optimizer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.prefix_optimizer import (
    analyze_prefix_cache,
    optimize_cassette_prefix_cache,
)
from rhinotape.session import tape


def test_clean_append_only_multiturn_passes(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "clean_prefix.tape.json")
        .add_openai_chat(
            [
                {"role": "system", "content": "You are a concise SQL assistant."},
                {"role": "user", "content": "List tables."},
            ],
            reply="users, orders",
            input_tokens=100,
            cached_input_tokens=0,
        )
        .add_openai_chat(
            [
                {"role": "system", "content": "You are a concise SQL assistant."},
                {"role": "user", "content": "List tables."},
                {"role": "assistant", "content": "users, orders"},
                {"role": "user", "content": "Count rows in users."},
            ],
            reply="42",
            input_tokens=140,
            cached_input_tokens=100,
        )
        .build()
    )
    report = analyze_prefix_cache(cas)
    assert report.passed is True
    assert report.prefix_bust_count == 0
    assert report.comparable_turn_pairs == 1
    assert report.mean_shared_prefix_ratio >= 0.99
    assert report.observed_cache_hit_ratio == pytest.approx(100 / 240)


def test_detects_volatile_timestamp_and_uuid_in_system_prompt(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "volatile_sys.tape.json")
        .add_openai_chat(
            [
                {
                    "role": "system",
                    "content": "Time=2026-11-28T04:00:00Z Rules: always cite facts carefully.",
                },
                {"role": "user", "content": "Turn 1"},
            ],
            reply="ok",
        )
        .add_openai_chat(
            [
                {
                    "role": "system",
                    "content": "Time=2026-11-28T04:01:00Z Rules: always cite facts carefully.",
                },
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "Turn 2"},
            ],
            reply="ok2",
        )
        .add_openai_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "ID=550e8400-e29b-41d4-a716-446655440000 "
                        "Rules: always cite facts carefully."
                    ),
                },
                {"role": "user", "content": "Turn 3"},
            ],
            reply="ok3",
        )
        .add_openai_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "ID=661f9511-f3ac-52e5-b827-557766551111 "
                        "Rules: always cite facts carefully."
                    ),
                },
                {"role": "user", "content": "Turn 4"},
            ],
            reply="ok4",
        )
        .build()
    )
    report = analyze_prefix_cache(cas)
    assert report.passed is False
    assert report.prefix_bust_count >= 2
    kinds = {ev.volatile_kind for ev in report.events}
    assert "timestamp" in kinds
    assert "uuid" in kinds
    assert report.estimated_recoverable_tokens > 0


def test_shuffled_tools_detected_and_fixed_by_optimizer(tmp_path: Path) -> None:
    tool_alpha = {
        "type": "function",
        "function": {"name": "alpha_tool", "description": "Alpha tool.", "parameters": {}},
    }
    tool_zeta = {
        "type": "function",
        "function": {"name": "zeta_tool", "description": "Zeta tool.", "parameters": {}},
    }
    cas = (
        CassetteBuilder(tmp_path / "shuffled_tools.tape.json")
        .add_openai_chat(
            [{"role": "system", "content": "Helper"}, {"role": "user", "content": "Go"}],
            reply="done",
            extra_request_body={"tools": [tool_zeta, tool_alpha]},
        )
        .add_openai_chat(
            [
                {"role": "system", "content": "Helper"},
                {"role": "user", "content": "Go"},
                {"role": "assistant", "content": "done"},
                {"role": "user", "content": "Next"},
            ],
            reply="done 2",
            extra_request_body={"tools": [tool_alpha, tool_zeta]},
        )
        .build()
    )
    pre_report = analyze_prefix_cache(cas)
    assert pre_report.passed is False
    assert pre_report.events[0].volatile_kind == "tool_order"

    optimized, mutations = optimize_cassette_prefix_cache(cas, sort_tools=True)
    assert mutations == 1
    post_report = analyze_prefix_cache(optimized)
    assert post_report.passed is True
    assert post_report.prefix_bust_count == 0


def test_anthropic_breakpoint_injection_respects_four_breakpoint_cap(tmp_path: Path) -> None:
    long_system = "Policy guidance " + ("detail " * 50)
    tools = [
        {"name": "b_tool", "description": "Second " * 30, "input_schema": {"type": "object"}},
        {"name": "a_tool", "description": "First " * 30, "input_schema": {"type": "object"}},
    ]
    cas = (
        CassetteBuilder(tmp_path / "anth_bp.tape.json")
        .add_anthropic_message(
            "Analyze architecture.",
            reply="Looks solid.",
            system=long_system,
            extra_request_body={"tools": tools},
        )
        .build()
    )
    orig_fp = cas.interactions[0].request.fingerprint
    opt_cas, mutations = optimize_cassette_prefix_cache(
        cas, sort_tools=True, inject_anthropic_breakpoints=True, min_breakpoint_chars=100
    )
    assert mutations == 3
    body = opt_cas.interactions[0].request.body
    assert body["tools"][0]["name"] == "a_tool"
    assert body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert isinstance(body["system"], list)
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert opt_cas.interactions[0].request.fingerprint != orig_fp


def test_tape_session_assert_stable_prompt_prefix(tmp_path: Path) -> None:
    clean_path = tmp_path / "session_clean_p.tape.json"
    CassetteBuilder(clean_path).add_openai_chat(
        [{"role": "system", "content": "Stable"}, {"role": "user", "content": "Q1"}],
        reply="A1",
    ).add_openai_chat(
        [
            {"role": "system", "content": "Stable"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ],
        reply="A2",
    ).save()

    with tape(clean_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        s_ok.assert_stable_prompt_prefix()

    bad_path = tmp_path / "session_bad_p.tape.json"
    CassetteBuilder(bad_path).add_openai_chat(
        [
            {"role": "system", "content": "2026-11-28T04:00:00Z A"},
            {"role": "user", "content": "Q1"},
        ],
        reply="A1",
    ).add_openai_chat(
        [
            {"role": "system", "content": "2026-11-28T04:01:00Z A"},
            {"role": "user", "content": "Q1"},
        ],
        reply="A2",
    ).save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="timestamp"):
            s_bad.assert_stable_prompt_prefix()


def test_optimize_prefix_cli_reports_and_write_optimized(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_prefix.tape.json"
    t1 = {"type": "function", "function": {"name": "first", "parameters": {}}}
    t2 = {"type": "function", "function": {"name": "second", "parameters": {}}}
    CassetteBuilder(cas_path).add_openai_chat(
        "Q1", reply="A1", extra_request_body={"tools": [t2, t1]}
    ).add_openai_chat(
        [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ],
        reply="A2",
        extra_request_body={"tools": [t1, t2]},
    ).save()

    assert cli_main(["optimize-prefix", str(cas_path), "--json"]) == 1
    out_pre = json.loads(capsys.readouterr().out)
    assert out_pre["passed"] is False

    opt_out = tmp_path / "optimized.tape.json"
    md_report = tmp_path / "prefix_report.md"
    assert (
        cli_main(
            [
                "optimize-prefix",
                str(cas_path),
                "--write-optimized",
                str(opt_out),
                "--markdown",
                "-o",
                str(md_report),
            ]
        )
        == 0
    )
    assert opt_out.exists()
    assert "PASS" in md_report.read_text(encoding="utf-8")


def test_prefix_single_turn_validation_and_exports(tmp_path: Path) -> None:
    single = (
        CassetteBuilder(tmp_path / "single.tape.json").add_openai_chat("Hi", reply="Yo").build()
    )
    report = analyze_prefix_cache(single)
    assert report.passed is True
    assert report.comparable_turn_pairs == 0

    with pytest.raises(ValueError, match="min_shared_prefix_ratio"):
        analyze_prefix_cache(single, min_shared_prefix_ratio=1.5)

    for sym in (
        "PrefixBustEvent",
        "PrefixCacheAuditReport",
        "analyze_prefix_cache",
        "optimize_cassette_prefix_cache",
        "render_prefix_cache_markdown",
        "render_prefix_cache_text",
    ):
        assert sym in rhinotape.__all__
