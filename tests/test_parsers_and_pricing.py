"""Tests for provider-aware LLM payload parsing and token pricing."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import rhinotape
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks
from rhinotape.pricing import (
    DEFAULT_PRICING,
    PRICING_FILE_ENV,
    ModelPrice,
    _resolve_model_price,
    estimate_cost_usd,
    resolve_model_price,
)
from rhinotape.scrubbing import redact_text


def test_parse_openai_chat_completions_with_tools() -> None:
    req = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Weather in Hanoi?"}]}
    resp = {
        "id": "chatcmpl-123",
        "model": "gpt-4o-mini-2024-07-18",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Hanoi"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }
    summary = parse_llm_interaction("https://api.openai.com/v1/chat/completions", req, resp)
    assert summary.provider == "openai"
    assert summary.model == "gpt-4o-mini-2024-07-18"
    assert summary.usage.input_tokens == 100
    assert summary.usage.output_tokens == 50
    assert summary.usage.total_tokens == 150
    assert len(summary.tool_calls) == 1
    assert summary.tool_calls[0].name == "get_weather"
    assert summary.tool_calls[0].arguments == {"city": "Hanoi"}
    assert summary.estimated_cost_usd == pytest.approx((100 * 0.15 + 50 * 0.60) / 1_000_000)


def test_parse_openai_responses_api() -> None:
    resp = {
        "model": "gpt-4.1-mini",
        "output": [
            {
                "type": "function_call",
                "call_id": "fc_1",
                "name": "search_docs",
                "arguments": '{"query": "pytest"}',
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Done searching."}],
            },
        ],
        "usage": {"input_tokens": 200, "output_tokens": 40},
    }
    summary = parse_llm_interaction("https://api.openai.com/v1/responses", {}, resp)
    assert summary.provider == "openai"
    assert summary.usage.total_tokens == 240
    assert [tc.name for tc in summary.tool_calls] == ["search_docs"]
    assert summary.text == "Done searching."


def test_parse_anthropic_messages() -> None:
    resp = {
        "id": "msg_1",
        "type": "message",
        "model": "claude-3-5-sonnet-20241022",
        "content": [
            {"type": "text", "text": "Let me look that up."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "query_db",
                "input": {"sql": "SELECT 1"},
            },
        ],
        "usage": {"input_tokens": 300, "output_tokens": 120},
    }
    summary = parse_llm_interaction("https://api.anthropic.com/v1/messages", {}, resp)
    assert summary.provider == "anthropic"
    assert summary.model == "claude-3-5-sonnet-20241022"
    assert summary.usage.total_tokens == 420
    assert summary.text == "Let me look that up."
    assert len(summary.tool_calls) == 1
    assert summary.tool_calls[0].name == "query_db"
    assert summary.tool_calls[0].arguments == {"sql": "SELECT 1"}
    assert summary.estimated_cost_usd > 0


def test_parse_gemini_generate_content() -> None:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Checking stock price."},
                        {"functionCall": {"name": "get_price", "args": {"ticker": "GOOG"}}},
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 80},
    }
    summary = parse_llm_interaction(url, {}, resp)
    assert summary.provider == "gemini"
    assert summary.model == "gemini-2.5-flash"
    assert summary.usage.input_tokens == 500
    assert summary.usage.output_tokens == 80
    assert summary.text == "Checking stock price."
    assert summary.tool_calls[0].name == "get_price"
    assert summary.tool_calls[0].arguments == {"ticker": "GOOG"}
    assert summary.estimated_cost_usd > 0


def test_custom_pricing_override() -> None:
    cost = estimate_cost_usd(
        "my-local-model-v2",
        input_tokens=1_000_000,
        output_tokens=500_000,
        custom_pricing={"my-local-model": ModelPrice(1.0, 2.0)},
    )
    assert cost == pytest.approx(2.0)


@pytest.mark.parametrize("event_type", ["response.created", "response.in_progress"])
def test_responses_stream_prices_model_from_lifecycle_event(event_type: str) -> None:
    stream = (
        f'data: {{"type":"{event_type}","response":{{"model":"gpt-4o-mini"}}}}\n\n'
        'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
        'data: {"type":"response.completed","response":{"output":[],'
        '"usage":{"input_tokens":100,"output_tokens":20}}}\n\n'
    )
    summary = parse_llm_interaction(
        "https://api.openai.com/v1/responses",
        None,
        None,
        stream_chunks=[stream],
        content_type="text/event-stream",
    )
    assert summary.model == "gpt-4o-mini"
    assert summary.usage.total_tokens == 120
    assert summary.estimated_cost_usd == pytest.approx(0.000027)
    assert summary.text == "hi"


@pytest.mark.parametrize(
    ("initial_input", "fragments", "expected"),
    [
        ({"city": "Paris"}, [""], {"city": "Paris"}),
        ({"city": "Paris"}, ["", ""], {"city": "Paris"}),
        ({"city": "Paris"}, ["", '{"city":', '"London"}', ""], {"city": "London"}),
        ({}, [""], {}),
    ],
)
def test_anthropic_empty_input_delta_preserves_initial_arguments(
    initial_input: dict[str, str], fragments: list[str], expected: dict[str, str]
) -> None:
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "synthetic-tool",
                "name": "get_weather",
                "input": initial_input,
            },
        },
        *[
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": fragment},
            }
            for fragment in fragments
        ],
    ]
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    summary = parse_llm_interaction(
        url="https://api.anthropic.com/v1/messages",
        request_body={"model": "claude-sonnet-4"},
        response_body=None,
        stream_chunks=[stream],
        content_type="text/event-stream",
    )
    assert summary.tool_calls[0].arguments == expected
    assert summary.tool_calls[0].call_id == "synthetic-tool"


@pytest.mark.parametrize(
    "event_type", ["response.completed", "response.incomplete", "response.failed"]
)
@pytest.mark.parametrize("terminal_model", [None, "gpt-4o-mini"])
def test_responses_terminal_events_preserve_usage_and_output(
    event_type: str, terminal_model: str | None
) -> None:
    response = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "Partial answer"}]},
            {"type": "function_call", "name": "lookup", "call_id": "call_1", "arguments": "{}"},
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 10},
            "output_tokens_details": {"reasoning_tokens": 5},
        },
    }
    if terminal_model is not None:
        response["model"] = terminal_model
    stream = (
        'data: {"type":"response.created","response":{"model":"gpt-4o-mini"}}\n\n'
        'data: {"type":"response.output_text.delta","delta":"Partial answer"}\n\n'
        f"data: {json.dumps({'type': event_type, 'response': response})}\n\n"
    )
    summary = parse_llm_interaction(
        "https://api.openai.com/v1/responses",
        None,
        None,
        stream_chunks=[stream],
        content_type="text/event-stream",
    )
    assert summary.provider == "openai"
    assert summary.model == "gpt-4o-mini"
    assert summary.is_stream
    assert summary.usage.input_tokens == 100
    assert summary.usage.output_tokens == 20
    assert summary.usage.total_tokens == 120
    assert summary.usage.cached_input_tokens == 10
    assert summary.usage.reasoning_tokens == 5
    assert summary.estimated_cost_usd == pytest.approx((90 * 0.15 + 10 * 0.075 + 20 * 0.6) / 1e6)
    assert summary.text == "Partial answer"
    assert summary.tool_calls[0].name == "lookup"
    assert summary.tool_calls[0].call_id == "call_1"
    assert summary.tool_calls[0].arguments == {}


@pytest.mark.parametrize(
    "event_type", ["response.completed", "response.incomplete", "response.failed"]
)
def test_responses_terminal_events_without_usage_keep_streamed_content(event_type: str) -> None:
    events = [
        {"type": "response.created", "response": {"model": "gpt-4o-mini"}},
        {"type": "response.output_text.delta", "delta": "Partial answer"},
        {"type": "response.reasoning_summary_text.delta", "delta": "Working"},
        {"type": event_type, "response": {"output": [], "usage": None}},
    ]
    stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    summary = parse_llm_interaction(
        "https://api.openai.com/v1/responses",
        None,
        None,
        stream_chunks=[stream],
        content_type="text/event-stream",
    )
    assert summary.model == "gpt-4o-mini"
    assert summary.usage.total_tokens == 0
    assert summary.estimated_cost_usd == 0
    assert summary.text == "Partial answer"
    assert summary.thinking == "Working"
    assert summary.is_stream


def test_redact_stream_chunks_keeps_chunk_count_when_match_spans_chunks() -> None:
    patterns = [re.compile(r"[a-z]+@[a-z]+\.com")]
    ndjson = ['{"msg":"alice@ex', 'ample.com"}\n', '{"msg":"bob"}\n']
    redacted = redact_stream_chunks(ndjson, patterns)
    assert redacted == ['{"msg":"[REDACTED]', '"}\n', '{"msg":"bob"}\n']
    assert "".join(redacted) == redact_text("".join(ndjson), patterns)

    sse = ["data: alice@ex", "ample.com\n\n", "data: ok\n\n"]
    assert len(redact_stream_chunks(sse, patterns)) == len(sse)

    contained = ['{"a":"x@y.com"}\n', '{"a":"z"}\n']
    assert redact_stream_chunks(contained, patterns) == ['{"a":"[REDACTED]"}\n', '{"a":"z"}\n']


def test_resolve_model_price_opus_4_5_not_billed_as_opus_4() -> None:
    # claude-opus-4-5 has its own rate; it must not longest-prefix match claude-opus-4 ($15/M).
    price = resolve_model_price("claude-opus-4-5-20251101")
    assert price is not None
    assert price.input_per_million == 5.00
    assert price.output_per_million == 25.00


def test_resolve_model_price_builtin_exact_and_prefix() -> None:
    assert rhinotape.resolve_model_price is resolve_model_price
    assert _resolve_model_price is resolve_model_price

    exact = resolve_model_price("gpt-4o-mini")
    assert exact == DEFAULT_PRICING["gpt-4o-mini"]
    assert resolve_model_price("  GPT-4O-MINI  ") == exact

    # Boundary-safe prefix match for dated snapshots and provider/Bedrock prefixes.
    assert resolve_model_price("gpt-4o-mini-2024-07-18") == exact
    assert resolve_model_price("openai/gpt-4o-mini-2024-07-18") == exact
    assert (
        resolve_model_price("us.anthropic.claude-sonnet-4-20250514-v1:0")
        == DEFAULT_PRICING["claude-sonnet-4"]
    )
    # Non-boundary suffix must not match.
    assert resolve_model_price("gpt-4ox") is None


def test_resolve_model_price_custom_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_price = ModelPrice(input_per_million=1.25, output_per_million=5.0)
    assert (
        resolve_model_price("custom-model-v2", custom_pricing={"  Custom-Model  ": custom_price})
        == custom_price
    )
    # custom_pricing overrides built-in pricing.
    override = ModelPrice(input_per_million=9.99, output_per_million=19.99)
    assert resolve_model_price("gpt-4o-mini", custom_pricing={"gpt-4o-mini": override}) == override

    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(
        json.dumps({"acme-llm": {"input_per_million": 2.5, "output_per_million": 7.5}}),
        encoding="utf-8",
    )
    monkeypatch.setenv(PRICING_FILE_ENV, str(pricing_file))
    assert resolve_model_price("acme-llm-2026") == ModelPrice(
        input_per_million=2.5, output_per_million=7.5
    )
    # Explicit custom_pricing takes precedence over RHINOTAPE_PRICING_FILE.
    assert (
        resolve_model_price("acme-llm", custom_pricing={"acme-llm": custom_price}) == custom_price
    )


@pytest.mark.parametrize("model", [None, "", "unknown-model-xyz"])
def test_resolve_model_price_unknown_or_empty(model: str | None) -> None:
    assert resolve_model_price(model) is None
    assert _resolve_model_price(model) is None
