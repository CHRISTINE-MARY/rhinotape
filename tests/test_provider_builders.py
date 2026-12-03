"""Verify that synthetic provider responses replay in their native wire formats."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import Cassette, CassetteBuilder, TapeMode, TapeSession
from rhinotape.eventstream import EVENTSTREAM_CONTENT_TYPE, decode_eventstream_messages
from rhinotape.parsers import parse_llm_interaction, parse_sse_events

_REPLY = "Přehraj mě 🦊\na pak znovu.\u2028Konec."


def _reject_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"replay attempted a live request to {request.url}")


def _assert_roundtrip(
    builder: CassetteBuilder,
    url: str,
    request: dict[str, Any],
    *,
    provider: str,
    model: str,
    content_type: str,
) -> bytes:
    path = builder.save()
    cassette = Cassette.load(path)
    assert cassette.validate() == []
    assert len(cassette.interactions) == 1
    interaction = cassette.interactions[0]
    assert interaction.request.url == url
    assert interaction.request.body == request

    replies: list[bytes] = []
    for _ in range(2):
        with (
            TapeSession(path, mode=TapeMode.REPLAY) as session,
            httpx.Client(transport=httpx.MockTransport(_reject_network)) as client,
            client.stream("POST", url, json=request) as response,
        ):
            assert response.status_code == 200
            assert response.headers["content-type"] == content_type
            replies.append(response.read())
            session.assert_call_count(1)
            session.assert_provider(provider)
            session.assert_text_contains(_REPLY)

    assert replies[0] == replies[1]
    raw = replies[0]
    body = None
    chunks = None
    if content_type == "application/json":
        body = json.loads(raw)
    elif content_type == EVENTSTREAM_CONTENT_TYPE:
        body = raw
    else:
        chunks = (raw.decode("utf-8"),)
    summary = parse_llm_interaction(
        url=url,
        request_body=request,
        response_body=body,
        stream_chunks=chunks,
        content_type=content_type,
    )
    assert interaction.llm is not None
    assert summary.usage == interaction.llm.usage
    assert summary.estimated_cost_usd == pytest.approx(interaction.llm.estimated_cost_usd)
    assert summary.provider == provider
    assert summary.model == model
    assert summary.text == _REPLY
    assert summary.usage.input_tokens == 17
    assert summary.usage.output_tokens == 9
    assert summary.is_stream is (content_type != "application/json")
    return raw


@pytest.mark.parametrize("stream", [False, True])
def test_openai_responses_replay(tmp_path: Path, stream: bool) -> None:
    prompt = [{"role": "user", "content": "Continue"}] if stream else "Start"
    builder = CassetteBuilder(tmp_path / "responses.tape.json")
    assert (
        builder.add_openai_responses(
            prompt,
            model="gpt-4.1-mini",
            reply=_REPLY,
            input_tokens=17,
            output_tokens=9,
            stream=stream,
        )
        is builder
    )
    request: dict[str, Any] = {"model": "gpt-4.1-mini", "input": prompt}
    if stream:
        request["stream"] = True
    raw = _assert_roundtrip(
        builder,
        "https://api.openai.com/v1/responses",
        request,
        provider="openai",
        model="gpt-4.1-mini",
        content_type="text/event-stream" if stream else "application/json",
    )
    if stream:
        events = parse_sse_events(raw.decode("utf-8"))
        assert events[0][0] == "response.created"
        assert events[0][1]["response"]["output"] == []
        assert any(name == "response.content_part.added" for name, _ in events)
        deltas = [event["delta"] for name, event in events if name == "response.output_text.delta"]
        assert "".join(deltas) == _REPLY
        assert events[-1][0] == "response.completed"
        response = events[-1][1]["response"]
    else:
        response = json.loads(raw)
    assert response["output"][0]["content"][0]["type"] == "output_text"
    assert response["usage"]["total_tokens"] == 26


@pytest.mark.parametrize("stream", [False, True])
def test_cohere_v2_chat_replay(tmp_path: Path, stream: bool) -> None:
    messages = [{"role": "user", "content": "Start"}]
    builder = CassetteBuilder(tmp_path / "cohere.tape.json").add_cohere_chat(
        messages,
        model="command-r",
        reply=_REPLY,
        input_tokens=17,
        output_tokens=9,
        stream=stream,
    )
    request: dict[str, Any] = {"model": "command-r", "messages": messages}
    if stream:
        request["stream"] = True
    raw = _assert_roundtrip(
        builder,
        "https://api.cohere.com/v2/chat",
        request,
        provider="cohere",
        model="command-r",
        content_type="text/event-stream" if stream else "application/json",
    )
    if stream:
        events = parse_sse_events(raw.decode("utf-8"))
        assert events[0][0] == "message-start"
        assert events[-1][0] == "message-end"
        usage = events[-1][1]["delta"]["usage"]
    else:
        usage = json.loads(raw)["usage"]
    assert usage["tokens"] == {"input_tokens": 17, "output_tokens": 9}


@pytest.mark.parametrize("stream", [False, True])
def test_ollama_chat_replay(tmp_path: Path, stream: bool) -> None:
    builder = CassetteBuilder(tmp_path / "ollama.tape.json").add_ollama_chat(
        "Start", model="llama3.2", reply=_REPLY, input_tokens=17, output_tokens=9, stream=stream
    )
    raw = _assert_roundtrip(
        builder,
        "http://localhost:11434/api/chat",
        {"model": "llama3.2", "messages": [{"role": "user", "content": "Start"}], "stream": stream},
        provider="ollama",
        model="llama3.2",
        content_type="application/x-ndjson" if stream else "application/json",
    )
    if stream:
        events = [json.loads(line) for line in raw.splitlines()]
        assert len(events) > 1
        assert all(event["done"] is False for event in events[:-1])
        terminal = events[-1]
    else:
        terminal = json.loads(raw)
    assert terminal["done"] is True
    assert terminal["prompt_eval_count"] == 17
    assert terminal["eval_count"] == 9


@pytest.mark.parametrize("stream", [False, True])
def test_bedrock_converse_replay(tmp_path: Path, stream: bool) -> None:
    model = "amazon.nova-lite-v1:0"
    builder = CassetteBuilder(tmp_path / "bedrock.tape.json").add_bedrock_converse(
        "Start", model=model, reply=_REPLY, input_tokens=17, output_tokens=9, stream=stream
    )
    endpoint = "converse-stream" if stream else "converse"
    raw = _assert_roundtrip(
        builder,
        f"https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.nova-lite-v1%3A0/{endpoint}",
        {"messages": [{"role": "user", "content": [{"text": "Start"}]}]},
        provider="bedrock",
        model=model,
        content_type=EVENTSTREAM_CONTENT_TYPE if stream else "application/json",
    )
    if stream:
        frames = decode_eventstream_messages(raw)
        assert [frame.event_type for frame in frames] == [
            "messageStart",
            "contentBlockDelta",
            "contentBlockDelta",
            "contentBlockStop",
            "messageStop",
            "metadata",
        ]
        assert all(frame.message_type == "event" for frame in frames)
        usage = frames[-1].json_payload()["usage"]
    else:
        usage = json.loads(raw)["usage"]
    assert usage == {"inputTokens": 17, "outputTokens": 9, "totalTokens": 26}


@pytest.mark.parametrize("stream", [False, True])
def test_gemini_multiturn_replay(tmp_path: Path, stream: bool) -> None:
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": [{"text": "Start"}]},
        {"role": "model", "parts": [{"text": "Ready"}]},
        {"role": "user", "parts": [{"text": "Continue"}]},
    ]
    request = {"contents": copy.deepcopy(contents), "generationConfig": {"temperature": 0.0}}
    builder = CassetteBuilder(tmp_path / "gemini.tape.json").add_gemini_generate(
        tuple(contents),
        extra_request_body={"generationConfig": request["generationConfig"]},
        reply=_REPLY,
        input_tokens=17,
        output_tokens=9,
        stream=stream,
    )
    contents[0]["parts"][0]["text"] = "Changed after building"
    endpoint = "streamGenerateContent?alt=sse" if stream else "generateContent"
    _assert_roundtrip(
        builder,
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:{endpoint}",
        request,
        provider="gemini",
        model="gemini-2.5-flash",
        content_type="text/event-stream" if stream else "application/json",
    )
