"""Tests for Wave 20 agentic trajectory analyzer and loop detector."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    TrajectoryReport,
    analyze_trajectory,
    render_trajectory_markdown,
    render_trajectory_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    ToolCall,
    Usage,
)


def _make_oai_turn(
    url: str,
    messages: list[dict[str, object]],
    *,
    declared_tools: list[str] | None = None,
    invoked: list[tuple[str, str, dict[str, object]]] | None = None,
    reply_text: str = "",
    input_tokens: int = 100,
    output_tokens: int = 20,
    cached_tokens: int = 0,
    status_code: int = 200,
) -> Interaction:
    req_body: dict[str, object] = {"model": "gpt-4o", "messages": messages}
    if declared_tools is not None:
        req_body["tools"] = [
            {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
            for name in declared_tools
        ]
    tcs = tuple(ToolCall(name=n, arguments=args, call_id=cid) for cid, n, args in (invoked or []))
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={},
            body=req_body,
            fingerprint=f"fp_{len(messages)}_{input_tokens}_{reply_text}",
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers={"content-type": "application/json"},
            body={"id": "x"},
        ),
        latency_ms=42.0,
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o",
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_tokens,
            ),
            estimated_cost_usd=0.001,
            tool_calls=tcs,
            text=reply_text,
        ),
    )


def test_trajectory_clean_multi_turn_agentic_run(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    t0 = _make_oai_turn(
        url,
        [{"role": "user", "content": "Weather in Paris?"}],
        declared_tools=["get_weather", "format_summary"],
        invoked=[("call_1", "get_weather", {"city": "Paris"})],
        input_tokens=200,
        cached_tokens=100,
    )
    t1 = _make_oai_turn(
        url,
        [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "tool", "tool_call_id": "call_1", "content": "21C Sunny"},
        ],
        declared_tools=["get_weather", "format_summary"],
        invoked=[],
        reply_text="It is 21C and sunny in Paris.",
        input_tokens=260,
        cached_tokens=200,
    )
    cas_path = tmp_path / "clean_agent.tape.json"
    CassetteBuilder(cas_path).build().save()
    from rhinotape import Cassette

    cas = Cassette(path=cas_path, interactions=[t0, t1])
    report = analyze_trajectory(cas)
    assert isinstance(report, TrajectoryReport)
    assert report.passed is True
    assert report.total_turns == 2
    assert report.tool_turns == 1
    assert report.total_tool_calls == 1
    assert report.unique_tools_declared == ("get_weather", "format_summary")
    assert report.unique_tools_used == ("get_weather",)
    assert report.cache_efficiency_pct == round((300 / 460) * 100.0, 2)
    assert report.anomalies == ()
    assert "PASS" in render_trajectory_text(report)
    assert "Trajectory Report" in render_trajectory_markdown(report)


def test_trajectory_detects_loop_undeclared_unanswered_and_bloat(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    t0 = _make_oai_turn(
        url,
        [{"role": "user", "content": "Search DB"}],
        declared_tools=["search_db"],
        invoked=[("call_b", "hallucinated_tool", {}), ("call_a", "search_db", {"q": "users"})],
        input_tokens=250,
    )
    # Only call_a answered in turn 1 -> call_b is unanswered; repeat identical search_db call
    t1 = _make_oai_turn(
        url,
        [{"role": "tool", "tool_call_id": "call_a", "content": "ok"}],
        declared_tools=["search_db"],
        invoked=[("call_c", "search_db", {"q": "users"})],
        input_tokens=600,
    )
    t2 = _make_oai_turn(
        url,
        [{"role": "tool", "tool_call_id": "call_c", "content": "ok"}],
        declared_tools=["search_db"],
        invoked=[("call_d", "search_db", {"q": "users"})],
        input_tokens=1500,
    )
    from rhinotape import Cassette

    cas = Cassette(path=tmp_path / "broken.tape.json", interactions=[t0, t1, t2])
    report = analyze_trajectory(cas, max_repeat_streak=3, bloat_ratio_threshold=5.0)
    assert report.passed is False
    kinds = {a.kind for a in report.anomalies}
    assert "undeclared_tool_call" in kinds
    assert "unanswered_tool_call" in kinds
    assert "tool_retry_loop" in kinds
    assert "context_bloat" in kinds
    assert "empty_final_response" not in kinds  # t2 invoked a tool, didn't end empty
    assert report.max_identical_tool_streak == 3


def test_session_trajectory_assertions_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "loop_sess.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "run",
            reply="",
            tool_calls=[{"name": "lookup", "arguments": {"id": 1}}],
            extra_request_body={
                "tools": [{"type": "function", "function": {"name": "allowed_only"}}]
            },
        )
        .add_openai_chat(
            "run2",
            reply="",
            tool_calls=[{"name": "lookup", "arguments": {"id": 1}}],
            extra_request_body={
                "tools": [{"type": "function", "function": {"name": "allowed_only"}}]
            },
        )
        .build()
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            for _ in range(2):
                client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "run"}]},
                )
        with pytest.raises(TapeAssertionError):
            session.assert_only_declared_tools()
        with pytest.raises(TapeAssertionError):
            session.assert_no_tool_loops(max_repeat_streak=2)

    rc = cli_main(["trajectory", str(cas_path), "--max-repeat-streak", "2", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["max_identical_tool_streak"] == 2
