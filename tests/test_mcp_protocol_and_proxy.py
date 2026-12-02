"""Tests for MCP JSON-RPC 2.0 protocol helpers, assertions, chaos hooks, and stdio proxy."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    Interaction,
    MCPStdioProxy,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeError,
    UnmatchedRequestError,
    extract_mcp_tool_calls,
    fail_mcp_tool,
    is_mcp_jsonrpc_body,
    match_mcp_jsonrpc,
    rewrite_mcp_interaction_id,
    tape,
)
from rhinotape.cli import main as cli_main

_MCP_SERVER_SCRIPT = """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg.get("method")
    rpc_id = msg["id"]
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {"protocolVersion": "2024-11-05", "serverInfo": {"name": "demo"}},
        }
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}
        resp = {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": f"tool={name} q={args.get('q', '')} contact=alice@example.com",
                    }
                ],
                "isError": False,
            },
        }
    else:
        resp = {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": "not found"}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""".strip()


def test_mcp_extract_batch_sse_and_errors() -> None:
    batch_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://mcp.example.com/mcp",
            headers={},
            body=[
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "get_weather", "arguments": {"city": "Hanoi"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "failing_tool", "arguments": {"x": 1}},
                },
            ],
            fingerprint="fp1",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body=[
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"content": [{"type": "text", "text": "28C"}]},
                },
                {"jsonrpc": "2.0", "id": 2, "error": {"code": -32000, "message": "boom"}},
            ],
            body_encoding="json",
        ),
    )
    sse_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://mcp.example.com/mcp",
            headers={},
            body={
                "jsonrpc": "2.0",
                "id": "req-9",
                "method": "tools/call",
                "params": {"name": "query_db", "arguments": {"sql": "SELECT 1"}},
            },
            fingerprint="fp2",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                "event: message\ndata: "
                + json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": "req-9",
                        "result": {
                            "content": [{"type": "text", "text": "denied"}],
                            "isError": True,
                        },
                    }
                )
                + "\n\n",
            ),
        ),
    )

    assert is_mcp_jsonrpc_body(batch_inter.request.body)
    assert is_mcp_jsonrpc_body(sse_inter.request.body)
    assert not is_mcp_jsonrpc_body({"model": "gpt-4o"})

    calls = extract_mcp_tool_calls([batch_inter, sse_inter])
    assert len(calls) == 3
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Hanoi"}
    assert calls[0].is_error is False
    assert calls[1].name == "failing_tool"
    assert calls[1].is_error is True
    assert calls[1].result == {"code": -32000, "message": "boom"}
    assert calls[2].name == "query_db"
    assert calls[2].rpc_id == "req-9"
    assert calls[2].is_error is True
    assert calls[2].interaction_index == 1

    rewritten_sse = rewrite_mcp_interaction_id(sse_inter, "live-42")
    assert rewritten_sse.request.body["id"] == "live-42"
    assert '"id": "live-42"' in (rewritten_sse.response.stream_chunks or ("",))[0]


def test_rewrite_mcp_interaction_id_batch_arrays() -> None:
    def rpc(rpc_id: int, **extra: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": rpc_id, **extra}

    request = RecordedRequest(
        method="POST",
        url="http://localhost/mcp",
        headers={},
        body=[rpc(1, method="ping"), {"jsonrpc": "2.0", "method": "notify"}, rpc(2, method="ping")],
        fingerprint="fp_batch",
    )
    sse_chunk = "data: " + json.dumps([rpc(2, result={"b": 1}), rpc(1, result={"a": 1})]) + "\n\n"
    json_inter = Interaction(
        request=request,
        response=RecordedResponse(
            status_code=200, headers={}, body=[rpc(2, result={"b": 1}), rpc(1, result={"a": 1})]
        ),
    )
    sse_inter = Interaction(
        request=request,
        response=RecordedResponse(
            status_code=200,
            headers={},
            body=None,
            stream_chunks=(sse_chunk, "data: " + json.dumps(rpc(7, result={})) + "\n\n"),
        ),
    )
    incoming = [
        rpc(98, method="ping"),
        {"jsonrpc": "2.0", "method": "notify"},
        rpc(99, method="ping"),
    ]

    rewritten = rewrite_mcp_interaction_id(json_inter, incoming)
    assert [item["id"] for item in rewritten.request.body if "id" in item] == [98, 99]
    assert rewritten.response.body == [rpc(99, result={"b": 1}), rpc(98, result={"a": 1})]
    assert json_inter.response.body[0]["id"] == 2

    rewritten_sse = rewrite_mcp_interaction_id(sse_inter, incoming)
    chunks = rewritten_sse.response.stream_chunks or ()
    assert json.loads(chunks[0][len("data: ") :]) == [
        rpc(99, result={"b": 1}),
        rpc(98, result={"a": 1}),
    ]
    assert chunks[1] == sse_inter.response.stream_chunks[1]


def test_mcp_stdio_replay_rewrites_batch_ids(tmp_path: Path) -> None:
    recorded_batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    ]
    cassette = Cassette(
        path=tmp_path / "batch.tape.json",
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="mcp://stdio/batch",
                    headers={"content-type": "application/json"},
                    body=recorded_batch,
                    fingerprint="fp_batch",
                    body_encoding="json",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={},
                    body=[
                        {"jsonrpc": "2.0", "id": 1, "result": {}},
                        {"jsonrpc": "2.0", "id": 2, "result": {}},
                    ],
                    body_encoding="json",
                ),
            )
        ],
    )
    cassette.save()

    with MCPStdioProxy(cassette.path, mode="replay") as replay:
        reply = replay.handle_line(
            json.dumps(
                [
                    {"jsonrpc": "2.0", "id": 10, "method": "ping"},
                    {"jsonrpc": "2.0", "id": 11, "method": "ping"},
                ]
            )
        )
    assert reply is not None
    assert [item["id"] for item in json.loads(reply)] == [10, 11]


def test_mcp_http_session_id_rewrite_assertions_and_chaos(tmp_path: Path) -> None:
    tape_path = tmp_path / "mcp_http.tape.json"
    call_counter = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        call_counter["n"] += 1
        method = payload.get("method")
        if method == "tools/call":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"content": [{"type": "text", "text": "ok"}], "isError": False},
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": []}},
        )

    transport = httpx.MockTransport(handler)
    with tape(tape_path, mode="record"):
        with httpx.Client(transport=transport) as client:
            r1 = client.post(
                "https://mcp.example.com/rpc",
                json={"jsonrpc": "2.0", "id": "rec-1", "method": "tools/list"},
            )
            r2 = client.post(
                "https://mcp.example.com/rpc",
                json={
                    "jsonrpc": "2.0",
                    "id": "rec-2",
                    "method": "tools/call",
                    "params": {
                        "name": "search_docs",
                        "arguments": {"query": "rhinotape", "filters": {"env": "prod", "v": 1}},
                    },
                },
            )
            assert r1.json()["id"] == "rec-1"
            assert r2.json()["id"] == "rec-2"

    # Offline replay with completely different request JSON-RPC IDs and omitted empty params.
    with tape(tape_path, mode="replay", custom_matcher=match_mcp_jsonrpc()) as sess:
        with httpx.Client() as client:
            rep1 = client.post(
                "https://mcp.example.com/rpc",
                json={"jsonrpc": "2.0", "id": "live-100", "method": "tools/list", "params": {}},
            )
            rep2 = client.post(
                "https://mcp.example.com/rpc",
                json={
                    "jsonrpc": "2.0",
                    "id": "live-200",
                    "method": "tools/call",
                    "params": {
                        "name": "search_docs",
                        "arguments": {"query": "rhinotape", "filters": {"env": "prod", "v": 1}},
                    },
                },
            )
        assert rep1.json()["id"] == "live-100"
        assert rep2.json()["id"] == "live-200"
        sess.assert_mcp_tool_called(
            "search_docs",
            arguments_subset={"filters": {"env": "prod"}},
            times=1,
        )
        sess.assert_mcp_no_errors()
        with pytest.raises(TapeAssertionError):
            sess.assert_mcp_tool_called("search_docs", times=2)
        with pytest.raises(TapeAssertionError):
            sess.assert_mcp_tool_called("other_tool")

    # Chaos hook injecting JSON-RPC error
    with tape(
        tape_path,
        mode="replay",
        custom_matcher=match_mcp_jsonrpc(),
        on_replay=fail_mcp_tool("search_docs", code=-32099, message="injected failure"),
    ) as chaos_sess:
        with httpx.Client() as client:
            client.post(
                "https://mcp.example.com/rpc",
                json={"jsonrpc": "2.0", "id": 10, "method": "tools/list"},
            )
            err_resp = client.post(
                "https://mcp.example.com/rpc",
                json={
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "search_docs",
                        "arguments": {"query": "rhinotape", "filters": {"env": "prod", "v": 1}},
                    },
                },
            )
        assert err_resp.json()["error"] == {"code": -32099, "message": "injected failure"}
        with pytest.raises(TapeAssertionError, match="MCP tool errors"):
            chaos_sess.assert_mcp_no_errors()

    # Chaos hook injecting MCP tool_error_content=True
    with tape(
        tape_path,
        mode="replay",
        custom_matcher=match_mcp_jsonrpc(),
        on_replay=fail_mcp_tool("search_docs", message="soft tool error", tool_error_content=True),
    ) as soft_sess:
        with httpx.Client() as client:
            client.post(
                "https://mcp.example.com/rpc",
                json={"jsonrpc": "2.0", "id": 20, "method": "tools/list"},
            )
            soft_resp = client.post(
                "https://mcp.example.com/rpc",
                json={
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": {
                        "name": "search_docs",
                        "arguments": {"query": "rhinotape", "filters": {"env": "prod", "v": 1}},
                    },
                },
            )
        assert soft_resp.json()["result"]["isError"] is True
        with pytest.raises(TapeAssertionError):
            soft_sess.assert_mcp_no_errors()


def test_mcp_stdio_proxy_record_pii_encryption_and_replay(tmp_path: Path) -> None:
    enc_tape = tmp_path / "stdio.tape.json.enc"
    enc_key = "mcp-test-secret-key"

    with MCPStdioProxy(
        enc_tape,
        command=[sys.executable, "-c", _MCP_SERVER_SCRIPT],
        mode="record",
        redact_pii=["email"],
        encryption_key=enc_key,
    ) as proxy:
        init_raw = proxy.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        )
        assert init_raw is not None
        assert json.loads(init_raw)["id"] == 1
        notif_raw = proxy.handle_line(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        assert notif_raw is None
        call_raw = proxy.handle_line(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "lookup",
                        "arguments": {"q": "bob@example.com"},
                    },
                }
            )
        )
        assert call_raw is not None
        live_obj: dict[str, Any] = json.loads(call_raw)
        assert "alice@example.com" in live_obj["result"]["content"][0]["text"]
        assert len(proxy.mcp_tool_calls) == 1

    # Stored cassette is encrypted and scrubbed of PII.
    loaded = Cassette.load(enc_tape, encryption_key=enc_key)
    assert len(loaded.interactions) == 2
    stored_req_str = json.dumps(loaded.interactions[1].request.body)
    stored_resp_str = json.dumps(loaded.interactions[1].response.body)
    assert "bob@example.com" not in stored_req_str
    assert "alice@example.com" not in stored_resp_str
    assert "[REDACTED]" in stored_req_str
    assert "[REDACTED]" in stored_resp_str

    # Replay without any command (proving no subprocess is spawned) and new JSON-RPC IDs.
    with MCPStdioProxy(enc_tape, command=None, mode="replay", encryption_key=enc_key) as replay:
        r1 = replay.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": "client-A", "method": "initialize"})
        )
        assert r1 is not None and json.loads(r1)["id"] == "client-A"
        assert (
            replay.handle_line(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )
            is None
        )
        r2 = replay.handle_line(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "client-B",
                    "method": "tools/call",
                    "params": {"name": "lookup", "arguments": {"q": "[REDACTED]"}},
                }
            )
        )
        assert r2 is not None and json.loads(r2)["id"] == "client-B"

        with pytest.raises(UnmatchedRequestError):
            replay.handle_line(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "unknown"}))

    # Recording mode without command fails explicitly when live call needed.
    with pytest.raises(TapeError, match="requires a `command`"):
        with MCPStdioProxy(tmp_path / "missing.tape.json", command=None, mode="once") as bad:
            bad.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))


def _stdio_exchange(
    method: str, result: dict[str, Any], *, params: dict[str, Any] | None = None
) -> Interaction:
    request: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        request["params"] = params
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=f"mcp://stdio/{method}",
            headers={"content-type": "application/json"},
            body=request,
            fingerprint=f"stdio-{method}",
            body_encoding="json",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"jsonrpc": "2.0", "id": 1, "result": result},
            body_encoding="json",
        ),
    )


def test_mcp_stdio_proxy_replays_tool_failure(tmp_path: Path) -> None:
    path = tmp_path / "tool.tape.json"
    params = {"name": "lookup", "arguments": {"q": "example"}}
    recorded = _stdio_exchange("tools/call", {"content": []}, params=params)
    Cassette(path, interactions=[recorded]).save()
    original = path.read_bytes()

    hook = fail_mcp_tool("lookup", code=-32099, message="injected failure")
    with MCPStdioProxy(path, mode="replay", on_replay=hook) as proxy:
        reply = proxy.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": "live", "method": "tools/call", "params": params})
        )
        assert reply is not None
        assert json.loads(reply) == {
            "jsonrpc": "2.0",
            "id": "live",
            "error": {"code": -32099, "message": "injected failure"},
        }
        assert proxy.mcp_tool_calls[0].is_error

    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("method", "result"), [("tools/list", {"tools": [{"name": "lookup"}]}), ("ping", {})]
)
def test_mcp_stdio_proxy_repeats_playback(
    tmp_path: Path, method: str, result: dict[str, Any]
) -> None:
    path = tmp_path / "repeat.tape.json"
    Cassette(path, interactions=[_stdio_exchange(method, result)]).save()

    with MCPStdioProxy(path, mode="replay", allow_playback_repeats=True) as proxy:
        for request_id in ("first", "second", "third"):
            reply = proxy.handle_line(
                json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method})
            )
            assert reply is not None
            assert json.loads(reply) == {"jsonrpc": "2.0", "id": request_id, "result": result}


def test_mcp_proxy_cli_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tape_path = tmp_path / "cli_stdio.tape.json"
    stdin_record = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "echo", "arguments": {"q": "hi"}},
            }
        )
        + "\n"
    )
    stdout_record = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin_record)
    monkeypatch.setattr(sys, "stdout", stdout_record)

    rc = cli_main(
        [
            "mcp-proxy",
            "--tape",
            str(tape_path),
            "--mode",
            "once",
            "--redact-pii",
            "--",
            sys.executable,
            "-c",
            _MCP_SERVER_SCRIPT,
        ]
    )
    assert rc == 0
    lines = [json.loads(line) for line in stdout_record.getvalue().splitlines() if line.strip()]
    assert [entry["id"] for entry in lines] == [10, 11]

    # Replay via CLI without command
    stdin_replay = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 500, "method": "initialize"}) + "\n"
    )
    stdout_replay = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin_replay)
    monkeypatch.setattr(sys, "stdout", stdout_replay)
    rc_rep = cli_main(["mcp-proxy", "--tape", str(tape_path), "--mode", "replay"])
    assert rc_rep == 0
    rep_lines = [json.loads(line) for line in stdout_replay.getvalue().splitlines() if line.strip()]
    assert rep_lines[0]["id"] == 500
