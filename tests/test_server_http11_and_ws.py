"""Tests for HTTP/1.1 keep-alive and RFC 6455 WebSocket record/replay in TapeReplayServer."""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import socket
import struct
import threading
import time
from pathlib import Path

import httpx

from rhinotape import CassetteBuilder, TapeMode, TapeReplayServer, WSCassette
from rhinotape.websocket_tape import (
    compute_ws_accept_key,
    encode_ws_wire_frame,
    read_ws_wire_frame,
)


def _ws_client_connect(
    host: str, port: int, path: str = "/v1/realtime"
) -> tuple[socket.socket, io.BufferedReader]:
    sock = socket.create_connection((host, port), timeout=5.0)
    sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = compute_ws_accept_key(sec_key)
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {sec_key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode()
    sock.sendall(req)
    rfile = sock.makefile("rb")
    status = rfile.readline(4096).decode("latin-1")
    assert " 101 " in status, f"Expected 101 Switching Protocols, got {status!r}"
    headers: dict[str, str] = {}
    while True:
        line = rfile.readline(4096).decode("latin-1")
        if not line or line in {"\r\n", "\n"}:
            break
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    assert headers.get("sec-websocket-accept") == expected_accept
    return sock, rfile


def test_http11_keepalive_reuses_single_tcp_connection_and_stops_fast(tmp_path: Path) -> None:
    cas_path = tmp_path / "keepalive.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("ping", reply="pong").save()

    # Keep httpx.Client open OUTSIDE TapeReplayServer context to prove idle HTTP/1.1 sockets
    # do not stall srv.stop()!
    with httpx.Client() as client:
        t_stop_elapsed = 0.0
        with TapeReplayServer(cas_path, allow_playback_repeats=True) as srv:
            # Verify raw HTTP/1.1 socket reuses the exact same TCP connection across 5 requests
            s = socket.create_connection(("127.0.0.1", srv.port), timeout=3.0)
            try:
                body = b'{"model":"gpt-4o","messages":[{"role":"user","content":"ping"}]}'
                req_bytes = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode("ascii") + body
                rf = s.makefile("rb")
                for _ in range(5):
                    s.sendall(req_bytes)
                    status_line = rf.readline().decode("latin-1")
                    assert status_line.startswith("HTTP/1.1 200")
                    content_len = 0
                    while True:
                        hl = rf.readline().decode("latin-1")
                        if hl in {"\r\n", "\n", ""}:
                            break
                        if hl.lower().startswith("content-length:"):
                            content_len = int(hl.split(":", 1)[1].strip())
                    resp_payload = rf.read(content_len)
                    assert b"pong" in resp_payload
            finally:
                s.close()

            # Also leave an active pooled httpx.Client connection open when exiting `with srv:`
            r = client.get(f"{srv.url}/__tape__/health")
            assert r.status_code == 200
            assert r.http_version == "HTTP/1.1"
            t0 = time.perf_counter()
        t_stop_elapsed = time.perf_counter() - t0
        assert t_stop_elapsed < 0.25, (
            f"Server stop() with idle HTTP/1.1 socket took {t_stop_elapsed:.3f}s"
        )


def test_websocket_proxy_live_record_and_offline_replay(tmp_path: Path) -> None:
    # 1. Start a mock upstream RFC 6455 Realtime WebSocket server
    class _UpstreamWSHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_GET(self) -> None:
            self.close_connection = True
            key = self.headers.get("Sec-WebSocket-Key", "")
            accept = compute_ws_accept_key(key)
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            self.end_headers()
            self.wfile.flush()

            # Greeting server frame
            greeting = json.dumps(
                {"type": "session.created", "model": "gpt-4o-realtime-preview"}
            ).encode()
            self.wfile.write(encode_ws_wire_frame(0x1, greeting))
            self.wfile.flush()

            frame = read_ws_wire_frame(self.rfile)
            assert frame is not None
            op, data = frame
            assert op == 0x1
            msg = json.loads(data.decode("utf-8"))
            reply = json.dumps(
                {
                    "type": "response.done",
                    "response": {
                        "output": [{"content": [{"transcript": f"Echo: {msg['text']}"}]}],
                        "usage": {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
                    },
                }
            ).encode()
            self.wfile.write(encode_ws_wire_frame(0x1, reply))
            self.wfile.write(encode_ws_wire_frame(0x8, struct.pack("!H", 1000)))
            self.wfile.flush()

    up_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamWSHandler)
    up_port = up_srv.server_address[1]
    up_thread = threading.Thread(
        target=up_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    up_thread.start()

    ws_tape_path = tmp_path / "realtime.ws.tape.json"
    try:
        # 2. Record live WebSocket session through TapeReplayServer
        with TapeReplayServer(
            ws_tape_path,
            mode=TapeMode.RECORD,
            upstream_url=f"ws://127.0.0.1:{up_port}",
            redact_pii=True,
        ) as rec_srv:
            assert rec_srv.ws_url.startswith("ws://127.0.0.1:")
            ws_sock, rf = _ws_client_connect("127.0.0.1", rec_srv.port, "/v1/realtime?model=gpt-4o")
            try:
                g_op, g_bytes = read_ws_wire_frame(rf)  # type: ignore[misc]
                assert g_op == 0x1
                assert json.loads(g_bytes)["type"] == "session.created"

                user_msg = json.dumps(
                    {"type": "response.create", "text": "Reach me at alice@example.com"}
                ).encode()
                ws_sock.sendall(encode_ws_wire_frame(0x1, user_msg, mask_key=b"\x01\x02\x03\x04"))

                r_op, r_bytes = read_ws_wire_frame(rf)  # type: ignore[misc]
                assert r_op == 0x1
                assert (
                    "Echo:"
                    in json.loads(r_bytes)["response"]["output"][0]["content"][0]["transcript"]
                )
            finally:
                ws_sock.close()
    finally:
        up_srv.shutdown()
        up_srv.server_close()

    # Upstream is now SHUT DOWN! Verify recorded .ws.tape.json has scrubbed PII and replays offline!
    saved_ws = WSCassette.load(ws_tape_path)
    assert len(saved_ws.frames) == 3
    assert "alice@example.com" not in saved_ws.to_json()

    with TapeReplayServer(ws_tape_path, mode=TapeMode.REPLAY) as rep_srv:
        ws_sock2, rf2 = _ws_client_connect("127.0.0.1", rep_srv.port, "/v1/realtime?model=gpt-4o")
        try:
            g2_op, g2_bytes = read_ws_wire_frame(rf2)  # type: ignore[misc]
            assert g2_op == 0x1
            assert json.loads(g2_bytes)["type"] == "session.created"

            # Ping -> Pong works offline
            ws_sock2.sendall(encode_ws_wire_frame(0x9, b"hb", mask_key=b"1234"))
            p_op, p_bytes = read_ws_wire_frame(rf2)  # type: ignore[misc]
            assert (p_op, p_bytes) == (0xA, b"hb")

            # Send same client prompt -> receives replayed response with upstream offline!
            user_msg2 = json.dumps(
                {"type": "response.create", "text": "Reach me at [REDACTED]"}
            ).encode()
            ws_sock2.sendall(encode_ws_wire_frame(0x1, user_msg2, mask_key=b"\x05\x06\x07\x08"))
            r2_op, r2_bytes = read_ws_wire_frame(rf2)  # type: ignore[misc]
            assert r2_op == 0x1
            assert (
                "Echo:" in json.loads(r2_bytes)["response"]["output"][0]["content"][0]["transcript"]
            )
        finally:
            ws_sock2.close()
        assert rep_srv.stats()["served_requests"] == 1


def test_websocket_proxy_coalesced_frame_scrubs_secrets_and_subprotocol(tmp_path: Path) -> None:
    import pytest

    from rhinotape.models import CorruptCassetteError
    from rhinotape.scrubbing import REDACTED

    seen_client_proto: list[str | None] = []

    class _ImmediateUpstreamWSHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_GET(self) -> None:
            self.close_connection = True
            seen_client_proto.append(self.headers.get("Sec-WebSocket-Protocol"))
            accept = compute_ws_accept_key(self.headers.get("Sec-WebSocket-Key", ""))
            self.send_response(101, "Switching Protocols")
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept)
            if self.headers.get("Sec-WebSocket-Protocol"):
                self.send_header("Sec-WebSocket-Protocol", "realtime-v1")
            self.end_headers()
            self.wfile.flush()

            # Do NOT send a greeting first: wait directly for the client's coalesced frame.
            frame = read_ws_wire_frame(self.rfile)
            assert frame is not None
            op, data = frame
            assert op == 0x1
            msg = json.loads(data.decode("utf-8"))
            reply = json.dumps({"echo": msg["text"]}).encode("utf-8")
            self.wfile.write(encode_ws_wire_frame(0x1, reply))
            self.wfile.write(encode_ws_wire_frame(0x8, struct.pack("!H", 1000)))
            self.wfile.flush()

    up_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ImmediateUpstreamWSHandler)
    up_port = up_srv.server_address[1]
    up_thread = threading.Thread(
        target=up_srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    up_thread.start()

    ws_tape_path = tmp_path / "coalesced.ws.tape.json"
    demo_bearer = "demo-ws-token-alpha"
    demo_api_key = "demo-ws-key-beta"
    try:
        with TapeReplayServer(
            ws_tape_path,
            mode=TapeMode.RECORD,
            upstream_url=f"ws://127.0.0.1:{up_port}",
        ) as rec_srv:
            sock = socket.create_connection(("127.0.0.1", rec_srv.port), timeout=2.5)
            try:
                sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
                expected_accept = compute_ws_accept_key(sec_key)
                upgrade_hdrs = (
                    "GET /v1/realtime HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{rec_srv.port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {sec_key}\r\n"
                    "Sec-WebSocket-Version: 13\r\n"
                    "Sec-WebSocket-Protocol: realtime-v1\r\n"
                    f"Authorization: Bearer {demo_bearer}\r\n"
                    f"X-Api-Key: {demo_api_key}\r\n\r\n"
                ).encode()
                first_msg = json.dumps({"text": "coalesced-hello"}).encode()
                first_frame = encode_ws_wire_frame(0x1, first_msg, mask_key=b"\x11\x22\x33\x44")
                # Coalesce HTTP Upgrade and initial WebSocket frame into one TCP send!
                sock.sendall(upgrade_hdrs + first_frame)

                rf = sock.makefile("rb")
                try:
                    status = rf.readline(4096).decode("latin-1")
                    assert " 101 " in status
                    resp_headers: dict[str, str] = {}
                    while True:
                        hl = rf.readline(4096).decode("latin-1")
                        if not hl or hl in {"\r\n", "\n"}:
                            break
                        if ":" in hl:
                            k, v = hl.split(":", 1)
                            resp_headers[k.strip().lower()] = v.strip()
                    assert resp_headers.get("sec-websocket-accept") == expected_accept
                    assert resp_headers.get("sec-websocket-protocol") == "realtime-v1"

                    r_op, r_bytes = read_ws_wire_frame(rf)  # type: ignore[misc]
                    assert r_op == 0x1
                    assert json.loads(r_bytes) == {"echo": "coalesced-hello"}
                finally:
                    rf.close()
            finally:
                sock.close()
    finally:
        up_srv.shutdown()
        up_srv.server_close()

    assert seen_client_proto == ["realtime-v1"]
    saved_ws = WSCassette.load(ws_tape_path)
    assert demo_bearer not in saved_ws.to_json()
    assert demo_api_key not in saved_ws.to_json()
    lower_hdrs = {k.lower(): v for k, v in saved_ws.headers.items()}
    assert lower_hdrs.get("authorization") == REDACTED
    assert lower_hdrs.get("x-api-key") == REDACTED

    # Mid-fragmentation control frame must preserve prior fragments in read_ws_wire_frame
    wire_stream = io.BytesIO(
        bytes([0x01, 0x03])
        + b"hel"
        + encode_ws_wire_frame(0x9, b"hb")
        + encode_ws_wire_frame(0x0, b"lo")
    )
    assert read_ws_wire_frame(wire_stream) == (0x9, b"hb")
    assert read_ws_wire_frame(wire_stream) == (0x1, b"hello")

    # Control frame larger than 125 bytes must raise CorruptCassetteError
    oversized_ping = encode_ws_wire_frame(0x9, b"x" * 126)
    with pytest.raises(CorruptCassetteError, match="<= 125"):
        read_ws_wire_frame(io.BytesIO(oversized_ping))
