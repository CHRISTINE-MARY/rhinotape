"""Tests for Live Interactive Web Console (/ui, /chaos, /interactions/<idx>, /events, --ui)."""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import rhinotape
from rhinotape import Cassette, CassetteBuilder, TapeReplayServer
from rhinotape.cli import build_parser
from rhinotape.cli import main as cli_main


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln and not ln.startswith(":")]
        if not lines:
            continue
        ev_type = "message"
        data_parts: list[str] = []
        for ln in lines:
            if ln.startswith("event:"):
                ev_type = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                data_parts.append(ln.split(":", 1)[1].strip())
        if data_parts:
            events.append((ev_type, json.loads("\n".join(data_parts))))
    return events


def test_render_live_console_html_and_ui_endpoint_security(tmp_path: Path) -> None:
    render_fn = rhinotape.render_live_console_html
    assert "render_live_console_html" in rhinotape.__all__

    html_doc = render_fn(title='Console </title><script>alert("xss")</script>\'&')
    assert "<!DOCTYPE html>" in html_doc
    assert "<script>alert(" not in html_doc
    assert "</title><script>" not in html_doc
    assert "&lt;/title&gt;&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_doc
    # Zero external CDN URLs and zero unsafe DOM sinks
    assert re.search(r"https?://", html_doc, flags=re.IGNORECASE) is None
    for forbidden in ("innerHTML", "outerHTML", "document.write", "insertAdjacentHTML"):
        assert forbidden not in html_doc
    for endpoint in (
        "/__tape__/stats",
        "/__tape__/interactions",
        "/__tape__/chaos",
        "/__tape__/events",
        "/__tape__/reset",
        "/__tape__/save",
    ):
        assert endpoint in html_doc

    cassette_path = tmp_path / "ui_demo.tape.json"
    CassetteBuilder(cassette_path).add_openai_chat("hello", reply="world").save()

    # Disabled by default -> 404 JSON explaining enable_ui=True / --ui
    with TapeReplayServer(cassette_path) as srv_disabled:
        for path in ("/__tape__/ui", "/__tape__/ui/"):
            r404 = httpx.get(f"{srv_disabled.url}{path}")
            assert r404.status_code == 404
            body = r404.json()
            assert "enable_ui" in body.get("detail", "") or "--ui" in body.get("detail", "")

    # Enabled -> 200 HTML with CSP, X-Content-Type-Options, Cache-Control
    with TapeReplayServer(cassette_path, enable_ui=True) as srv_ui:
        for path in ("/__tape__/ui", "/__tape__/ui/"):
            r200 = httpx.get(f"{srv_ui.url}{path}")
            assert r200.status_code == 200
            assert "text/html" in r200.headers["content-type"]
            assert "charset=utf-8" in r200.headers["content-type"].lower()
            assert r200.headers["x-content-type-options"] == "nosniff"
            assert r200.headers["cache-control"] == "no-store"
            csp = r200.headers["content-security-policy"]
            assert "default-src 'none'" in csp
            assert "https:" not in csp
            assert "<!DOCTYPE html>" in r200.text

        r_head = httpx.head(f"{srv_ui.url}/__tape__/ui")
        assert r_head.status_code == 200
        assert r_head.content == b""


def test_live_chaos_control_plane_faults_seed_latency_and_validation(tmp_path: Path) -> None:
    cassette_path = tmp_path / "chaos.tape.json"
    (
        CassetteBuilder(cassette_path)
        .add_openai_chat("ping", reply="pong")
        .add_openai_chat("stream-me", reply="chunk-one chunk-two", stream=True)
        .save()
    )

    with TapeReplayServer(cassette_path, allow_playback_repeats=True) as srv:
        with httpx.Client() as client:
            # 1. Initial GET /__tape__/chaos
            c0 = client.get(f"{srv.url}/__tape__/chaos").json()
            assert c0["enabled"] is False
            assert c0["fail_status"] is None
            assert c0["fail_rate"] == 1.0
            assert c0["extra_latency_ms"] == 0.0
            assert c0["corrupt_json"] is False
            assert c0["truncate_stream_chunks"] is None

            # 2. 429 fault includes Retry-After: 1
            r_set_429 = client.post(
                f"{srv.url}/__tape__/chaos",
                json={"enabled": True, "fail_status": 429},
            )
            assert r_set_429.status_code == 200
            r_429 = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert r_429.status_code == 429
            assert r_429.headers.get("retry-after") == "1"

            # 3. 503 fault + seeded fail_rate determinism
            def _run_seeded_sequence() -> list[int]:
                res = client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "fail_status": 503, "fail_rate": 0.5, "seed": 1337},
                )
                assert res.status_code == 200
                return [
                    client.post(
                        f"{srv.url}/v1/chat/completions",
                        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
                    ).status_code
                    for _ in range(12)
                ]

            seq_a = _run_seeded_sequence()
            seq_b = _run_seeded_sequence()
            assert seq_a == seq_b
            assert 200 in seq_a and 503 in seq_a

            # 4. extra_latency_ms
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "extra_latency_ms": 45.0},
                ).status_code
                == 200
            )
            t0 = time.perf_counter()
            r_lat = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert r_lat.status_code == 200
            assert elapsed_ms >= 35.0

            # 5. corrupt_json
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "corrupt_json": True},
                ).status_code
                == 200
            )
            r_corrupt = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert r_corrupt.status_code == 200
            with pytest.raises(json.JSONDecodeError):
                r_corrupt.json()

            # 6. truncate_stream_chunks on SSE response
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "truncate_stream_chunks": 1},
                ).status_code
                == 200
            )
            r_trunc = client.post(
                f"{srv.url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "stream-me"}],
                    "stream": True,
                },
            )
            assert r_trunc.status_code == 200
            sse_blocks = [b for b in r_trunc.text.split("\n\n") if b.strip()]
            assert len(sse_blocks) == 1

            # 7. DELETE /__tape__/chaos resets & disables all faults
            r_del = client.delete(f"{srv.url}/__tape__/chaos")
            assert r_del.status_code == 200
            assert r_del.json()["enabled"] is False
            r_clean = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert r_clean.status_code == 200
            assert r_clean.json()["choices"][0]["message"]["content"] == "pong"
            r_full_sse = client.post(
                f"{srv.url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "stream-me"}],
                    "stream": True,
                },
            )
            assert len([b for b in r_full_sse.text.split("\n\n") if b.strip()]) > 1

            # 8. 400 validation errors (bool for int/float, NaN/Inf, out-of-range, unknown keys)
            bad_payloads: list[dict[str, Any]] = [
                {"enabled": "yes"},
                {"fail_status": True},
                {"fail_status": 200},
                {"fail_status": 600},
                {"fail_rate": True},
                {"fail_rate": -0.1},
                {"fail_rate": 1.1},
                {"seed": False},
                {"seed": 1.5},
                {"extra_latency_ms": True},
                {"extra_latency_ms": -1.0},
                {"corrupt_json": 1},
                {"truncate_stream_chunks": True},
                {"truncate_stream_chunks": -1},
                {"unknown_chaos_key": 123},
            ]
            for bad in bad_payloads:
                rb = client.post(f"{srv.url}/__tape__/chaos", json=bad)
                assert rb.status_code == 400, f"Expected 400 for {bad!r}, got {rb.status_code}"

            r_nan = client.post(
                f"{srv.url}/__tape__/chaos",
                content=b'{"fail_rate": NaN}',
                headers={"Content-Type": "application/json"},
            )
            assert r_nan.status_code == 400

    # Interruptible extra_latency_ms wait on server.stop()
    srv_slow = TapeReplayServer(cassette_path).start()
    httpx.post(
        f"{srv_slow.url}/__tape__/chaos",
        json={"enabled": True, "extra_latency_ms": 10000.0},
    )

    def _slow_req() -> None:
        try:
            httpx.post(
                f"{srv_slow.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
                timeout=5.0,
            )
        except httpx.HTTPError:
            pass

    req_thread = threading.Thread(target=_slow_req, daemon=True)
    req_thread.start()
    time.sleep(0.05)
    t_stop = time.perf_counter()
    srv_slow.stop()
    assert (time.perf_counter() - t_stop) < 1.0
    req_thread.join(timeout=1.0)


def test_inline_interaction_patching_without_disk_mutation(tmp_path: Path) -> None:
    cassette_path = tmp_path / "patchable.tape.json"
    (
        CassetteBuilder(cassette_path)
        .add_openai_chat("q1", reply="original-answer", input_tokens=10, output_tokens=5)
        .save()
    )
    orig_disk_bytes = cassette_path.read_bytes()

    edited_openai_body = {
        "id": "chatcmpl-patched",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "patched-live-answer"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }

    with TapeReplayServer(cassette_path, allow_playback_repeats=True, auto_save=True) as srv:
        with httpx.Client() as client:
            # Patch interaction 0 via PATCH
            r_patch = client.patch(
                f"{srv.url}/__tape__/interactions/0",
                json={
                    "status_code": 201,
                    "body": edited_openai_body,
                    "headers": {"Content-Type": "application/json", "X-Patched": "yes"},
                    "latency_ms": 12.5,
                },
            )
            assert r_patch.status_code == 200
            assert r_patch.json()["index"] == 0

            # Next replay immediately serves patched status_code, body, headers & reparsed LLM stats
            r_replay = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "q1"}]},
            )
            assert r_replay.status_code == 201
            assert r_replay.headers["x-patched"] == "yes"
            assert r_replay.json()["choices"][0]["message"]["content"] == "patched-live-answer"

            st = client.get(f"{srv.url}/__tape__/stats").json()
            assert st["total_tokens"] == 150

            # POST /__tape__/interactions/0 also works (e.g. plain string body + 500 status)
            r_post_patch = client.post(
                f"{srv.url}/__tape__/interactions/0",
                json={"status_code": 500, "body": "simulated server failure"},
            )
            assert r_post_patch.status_code == 200
            r_err_replay = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "q1"}]},
            )
            assert r_err_replay.status_code == 500
            assert r_err_replay.text == "simulated server failure"

            # Out-of-range -> 404
            assert (
                client.patch(
                    f"{srv.url}/__tape__/interactions/5", json={"status_code": 200}
                ).status_code
                == 404
            )
            assert (
                client.patch(
                    f"{srv.url}/__tape__/interactions/-1", json={"status_code": 200}
                ).status_code
                == 404
            )

            # Invalid index / payload -> 400
            assert (
                client.patch(
                    f"{srv.url}/__tape__/interactions/notanint", json={"status_code": 200}
                ).status_code
                == 400
            )
            for bad_patch in (
                {"status_code": 99},
                {"status_code": 600},
                {"status_code": True},
                {"latency_ms": -1.0},
                {"latency_ms": False},
                {"headers": ["not", "a", "dict"]},
                {"headers": {"X-Bad": 123}},
                {"unknown_field": "nope"},
            ):
                assert (
                    client.patch(f"{srv.url}/__tape__/interactions/0", json=bad_patch).status_code
                    == 400
                )

            # Disk file STILL untouched prior to /__tape__/save
            assert cassette_path.read_bytes() == orig_disk_bytes

    # Even after srv.stop() with auto_save=True, source disk file MUST remain untouched!
    assert cassette_path.read_bytes() == orig_disk_bytes

    # Explicit POST /__tape__/save persists patched interaction to disk
    saved_copy = tmp_path / "explicit_saved.tape.json"
    Cassette(path=saved_copy, interactions=Cassette.load(cassette_path).interactions).save()
    with TapeReplayServer(saved_copy) as srv2:
        httpx.patch(
            f"{srv2.url}/__tape__/interactions/0",
            json={"status_code": 202, "body": edited_openai_body},
        )
        assert httpx.post(f"{srv2.url}/__tape__/save").status_code == 200
    reloaded = Cassette.load(saved_copy)
    assert reloaded.interactions[0].response.status_code == 202
    assert reloaded.interactions[0].llm.usage.total_tokens == 150


def test_sse_events_stream_realtime_history_cap_and_non_hanging_stop(tmp_path: Path) -> None:
    cassette_path = tmp_path / "events.tape.json"
    CassetteBuilder(cassette_path).add_openai_chat("hello", reply="hi there").save()

    with TapeReplayServer(cassette_path, allow_playback_repeats=True) as srv:
        collected_chunks: list[str] = []
        connected_evt = threading.Event()

        def _sse_reader() -> None:
            with httpx.Client(timeout=5.0) as c:
                with c.stream("GET", f"{srv.url}/__tape__/events?max_events=4") as resp:
                    assert resp.status_code == 200
                    assert "text/event-stream" in resp.headers["content-type"]
                    connected_evt.set()
                    for text in resp.iter_text():
                        collected_chunks.append(text)

        reader_thread = threading.Thread(target=_sse_reader, daemon=True)
        reader_thread.start()
        assert connected_evt.wait(timeout=2.0)

        with httpx.Client() as client:
            # Trigger 4 events: chaos, interaction, patch, reset
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos", json={"enabled": True, "extra_latency_ms": 1.0}
                ).status_code
                == 200
            )
            assert (
                client.post(
                    f"{srv.url}/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
                ).status_code
                == 200
            )
            assert (
                client.patch(
                    f"{srv.url}/__tape__/interactions/0", json={"status_code": 200}
                ).status_code
                == 200
            )
            assert client.post(f"{srv.url}/__tape__/reset").status_code == 200

        reader_thread.join(timeout=3.0)
        assert not reader_thread.is_alive()

        events = _parse_sse_events("".join(collected_chunks))
        assert [ev_type for ev_type, _ in events] == ["chaos", "interaction", "patch", "reset"]
        assert events[1][1]["status_code"] == 200

        # Replay buffered history deterministically with ?replay_history=1&max_events=4
        hist_resp = httpx.get(
            f"{srv.url}/__tape__/events?replay_history=1&max_events=4", timeout=3.0
        )
        assert hist_resp.status_code == 200
        hist_events = _parse_sse_events(hist_resp.text)
        assert [ev_type for ev_type, _ in hist_events] == ["chaos", "interaction", "patch", "reset"]

        # Invalid max_events query -> 400 (including 0, negative, float, empty, non-int)
        for bad_q in ("0", "-1", "abc", "1.5", ""):
            assert httpx.get(f"{srv.url}/__tape__/events?max_events={bad_q}").status_code == 400

        # HEAD /__tape__/events returns 200 with empty body and releases subscriber slot
        r_head_ev = httpx.head(f"{srv.url}/__tape__/events")
        assert r_head_ev.status_code == 200
        assert r_head_ev.content == b""
        assert srv._active_sse_subscribers == 0

    # CRITICAL: Open persistent SSE listener(s) WITHOUT max_events and verify server.stop()
    # wakes & terminates all SSE listener threads immediately without hanging!
    srv_live = TapeReplayServer(cassette_path).start()
    sse_ready = threading.Event()
    sse_finished = threading.Event()

    def _persistent_listener() -> None:
        try:
            with httpx.Client(timeout=10.0) as c:
                with c.stream("GET", f"{srv_live.url}/__tape__/events") as resp:
                    assert resp.status_code == 200
                    sse_ready.set()
                    for _ in resp.iter_bytes():
                        pass
        except httpx.HTTPError:
            pass
        finally:
            sse_finished.set()

    t_sse = threading.Thread(target=_persistent_listener, daemon=True)
    t_sse.start()
    assert sse_ready.wait(timeout=2.0)

    stop_start = time.perf_counter()
    srv_live.stop()
    stop_elapsed = time.perf_counter() - stop_start
    assert stop_elapsed < 1.0, f"server.stop() hung for {stop_elapsed:.2f}s with active SSE client!"
    assert sse_finished.wait(timeout=1.0)
    t_sse.join(timeout=1.0)
    assert not t_sse.is_alive()


def test_sse_subscriber_cap_returns_503(tmp_path: Path) -> None:
    cassette_path = tmp_path / "cap.tape.json"
    CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").save()

    srv = TapeReplayServer(cassette_path).start()
    ready_events = [threading.Event() for _ in range(16)]
    threads: list[threading.Thread] = []

    def _hold_slot(ev: threading.Event) -> None:
        try:
            with httpx.Client(timeout=10.0) as c:
                with c.stream("GET", f"{srv.url}/__tape__/events") as resp:
                    if resp.status_code == 200:
                        ev.set()
                        for _ in resp.iter_bytes():
                            pass
        except httpx.HTTPError:
            pass

    try:
        for ev in ready_events:
            th = threading.Thread(target=_hold_slot, args=(ev,), daemon=True)
            th.start()
            threads.append(th)
        for ev in ready_events:
            assert ev.wait(timeout=3.0)

        # 17th concurrent listener receives 503
        r503 = httpx.get(f"{srv.url}/__tape__/events", timeout=2.0)
        assert r503.status_code == 503
    finally:
        t0 = time.perf_counter()
        srv.stop()
        assert (time.perf_counter() - t0) < 1.5
        for th in threads:
            th.join(timeout=1.0)


def test_cli_serve_ui_flag_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    args_default = parser.parse_args(["serve", "demo.tape.json"])
    assert args_default.ui is False

    args_ui = parser.parse_args(["serve", "demo.tape.json", "--ui"])
    assert args_ui.ui is True

    cassette_path = tmp_path / "cli_ui.tape.json"
    CassetteBuilder(cassette_path).add_openai_chat("hi", reply="ok").save()

    observed_ui_status: list[int] = []
    orig_wait = threading.Event.wait

    def _fake_wait(self: threading.Event, timeout: float | None = None) -> bool:
        if timeout == 0.5 and not observed_ui_status:
            # Capture output so far to extract bound URL and probe /__tape__/ui while running
            captured = capsys.readouterr().out
            m = re.search(r"Live UI: (http://127\.0\.0\.1:\d+/__tape__/ui)", captured)
            assert m is not None, f"Expected Live UI banner in stdout, got: {captured!r}"
            ui_resp = httpx.get(m.group(1))
            observed_ui_status.append(ui_resp.status_code)
            return True
        return orig_wait(self, timeout)

    monkeypatch.setattr(threading.Event, "wait", _fake_wait)
    rc = cli_main(["serve", str(cassette_path), "--port", "0", "--ui"])
    assert rc == 0
    assert observed_ui_status == [200]


def test_live_proxy_chaos_pii_redaction_and_coalesced_sse_truncation(tmp_path: Path) -> None:
    """Verify chaos on live-proxied JSON & SSE responses, fail_rate=0.0, 413 cap, and PII scrub."""

    class _CoalescedSSEStream(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            # Yield 3 SSE events in a SINGLE coalesced bytes buffer!
            yield (
                b'data: {"id":"1","model":"gpt-4o-mini","choices":'
                b'[{"delta":{"content":"part-1 "}}]}\n\n'
                b'data: {"id":"1","model":"gpt-4o-mini","choices":'
                b'[{"delta":{"content":"part-2"}}]}\n\n'
                b"data: [DONE]\n\n"
            )

    def _upstream(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_CoalescedSSEStream(),
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/plain"},
            content=b'{"id":"1","model":"gpt-4o-mini","choices":[{"message":{"content":"clean"}}]}',
        )

    rec_cassette = tmp_path / "live_chaos.tape.json"
    with TapeReplayServer(
        rec_cassette,
        mode="record",
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(_upstream),
        redact_pii=True,
        redact_fields=("api_secret",),
        max_request_bytes=512,
        enable_cors=True,
        enable_ui=True,
        auto_save=False,
    ) as srv:
        with httpx.Client() as client:
            # 1. CORS OPTIONS preflight allows PATCH and DELETE
            for opt_path in ("/__tape__/chaos", "/__tape__/interactions/0", "/__tape__/ui"):
                r_opt = client.options(f"{srv.url}{opt_path}")
                assert r_opt.status_code == 204
                assert r_opt.headers["access-control-allow-origin"] == "*"
                allow_methods = r_opt.headers["access-control-allow-methods"]
                assert "PATCH" in allow_methods and "DELETE" in allow_methods

            # 2. Invalid JSON / oversized body on POST /__tape__/chaos
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    content=b"[1, 2, 3]",
                    headers={"Content-Type": "application/json"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    content=b'{"extra_latency_ms": Infinity}',
                    headers={"Content-Type": "application/json"},
                ).status_code
                == 400
            )
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    content=b'{"enabled": true, "pad": "' + (b"x" * 600) + b'"}',
                    headers={"Content-Type": "application/json"},
                ).status_code
                == 413
            )

            # 3. fail_rate=0.0 never injects faults even when fail_status is set
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "fail_status": 503, "fail_rate": 0.0},
                ).status_code
                == 200
            )
            for i in range(5):
                r_ok = client.post(f"{srv.url}/v1/chat/completions", json={"n": i})
                assert r_ok.status_code == 200

            # 4. Chaos fault event scrubs PII and redact_fields before publishing SSE event
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "fail_status": 429, "fail_rate": 1.0},
                ).status_code
                == 200
            )
            r_fault = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"prompt": "contact alice@example.com", "api_secret": "top-secret-xyz"},
            )
            assert r_fault.status_code == 429
            ev_resp = client.get(f"{srv.url}/__tape__/events?replay_history=1&max_events=8")
            chaos_int_events = [
                data
                for ev_type, data in _parse_sse_events(ev_resp.text)
                if ev_type == "interaction" and data.get("source") == "chaos"
            ]
            assert len(chaos_int_events) == 1
            req_body_logged = json.dumps(chaos_int_events[0]["request_body"])
            assert "alice@example.com" not in req_body_logged
            assert "top-secret-xyz" not in req_body_logged
            assert "[REDACTED]" in req_body_logged

            # 5. corrupt_json=True on live non-SSE AND live SSE responses:
            #    wire gets application/json + exact Content-Length, while cassette records clean!
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "corrupt_json": True},
                ).status_code
                == 200
            )
            for live_ep in ("/v1/chat/completions", "/v1/chat/sse"):
                rc_live = client.post(f"{srv.url}{live_ep}", json={"corrupt_test": live_ep})
                assert rc_live.status_code == 200
                assert rc_live.headers["content-type"] == "application/json"
                assert int(rc_live.headers["content-length"]) == len(rc_live.content)
                with pytest.raises(json.JSONDecodeError):
                    rc_live.json()

            # 6. truncate_stream_chunks=1 and 0 on live coalesced SSE stream
            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "truncate_stream_chunks": 1},
                ).status_code
                == 200
            )
            rt1 = client.post(f"{srv.url}/v1/chat/sse", json={"trunc": 1})
            assert len([b for b in rt1.text.split("\n\n") if b.strip()]) == 1

            assert (
                client.post(
                    f"{srv.url}/__tape__/chaos",
                    json={"enabled": True, "truncate_stream_chunks": 0},
                ).status_code
                == 200
            )
            rt0 = client.post(f"{srv.url}/v1/chat/sse", json={"trunc": 0})
            assert rt0.content == b""

            # Cleanly recorded interactions inside cassette were NOT corrupted or truncated!
            assert client.post(f"{srv.url}/__tape__/save").status_code == 200

    saved = Cassette.load(rec_cassette)
    assert saved.interactions[-1].llm.text == "part-1 part-2"


def test_patch_edge_cases_reset_preservation_and_abrupt_sse_disconnect_cleanup(
    tmp_path: Path,
) -> None:
    # 1. Empty cassette -> 404 on patch
    empty_path = tmp_path / "empty.tape.json"
    Cassette(path=empty_path, interactions=[]).save()
    with TapeReplayServer(empty_path) as srv_empty:
        assert (
            httpx.patch(
                f"{srv_empty.url}/__tape__/interactions/0", json={"status_code": 200}
            ).status_code
            == 404
        )

    # 2. Patching list / None bodies, CRLF header rejection, and /__tape__/reset in ONCE mode
    sse_path = tmp_path / "sse_patch.tape.json"
    (
        CassetteBuilder(sse_path)
        .add_openai_chat("hello", reply="streamed answer", stream=True)
        .save()
    )
    orig_sse_bytes = sse_path.read_bytes()

    with TapeReplayServer(
        sse_path, mode="once", allow_playback_repeats=False, auto_save=True
    ) as srv:
        # CRLF injection and invalid header names rejected with 400
        for bad_hdrs in (
            {"X-Evil": "ok\r\nSet-Cookie: bad=1"},
            {"X-Evil": "ok\ninjected: 1"},
            {"": "val"},
            {"Bad Header": "val"},
            {"Bad:Name": "val"},
        ):
            r_bad_h = httpx.patch(f"{srv.url}/__tape__/interactions/0", json={"headers": bad_hdrs})
            assert r_bad_h.status_code == 400

        # Invalid JSON body on PATCH endpoint -> 400; direct NaN body -> 400
        assert (
            httpx.patch(
                f"{srv.url}/__tape__/interactions/0",
                content=b"not-json",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 400
        )
        code_nan, _ = srv.patch_interaction(0, {"body": {"v": float("nan")}})
        assert code_nan == 400

        # Patch body=list -> json encoding + application/json
        r_list = httpx.patch(
            f"{srv.url}/__tape__/interactions/0", json={"status_code": 200, "body": ["a", "b"]}
        )
        assert r_list.status_code == 200
        rep_list = httpx.post(
            f"{srv.url}/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert rep_list.json() == ["a", "b"]
        assert "application/json" in rep_list.headers["content-type"]

        # Queue is now exhausted (allow_playback_repeats=False) -> 404 before reset,
        # then /__tape__/reset in ONCE mode preserves our in-memory patch without touching disk!
        assert (
            httpx.post(
                f"{srv.url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                },
            ).status_code
            == 404
        )
        assert httpx.post(f"{srv.url}/__tape__/reset").status_code == 200
        rep_after_reset = httpx.post(
            f"{srv.url}/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert rep_after_reset.status_code == 200
        assert rep_after_reset.json() == ["a", "b"]

        # Patch body=None -> empty encoding & clears content-type
        r_none = httpx.patch(
            f"{srv.url}/__tape__/interactions/0", json={"status_code": 204, "body": None}
        )
        assert r_none.status_code == 200
        assert r_none.json()["interaction"]["body_encoding"] == "empty"
        rep_none = httpx.post(
            f"{srv.url}/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert rep_none.status_code == 204
        assert rep_none.content == b""

        # Abrupt raw-socket SSE disconnect reclaims all 16 subscriber slots promptly!
        raw_socks: list[socket.socket] = []
        try:
            for _ in range(16):
                s = socket.create_connection(("127.0.0.1", srv.port), timeout=3.0)
                s.sendall(
                    f"GET /__tape__/events HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n\r\n".encode()
                )
                buf = b""
                while b": connected\n\n" not in buf:
                    chunk = s.recv(1024)
                    assert chunk
                    buf += chunk
                raw_socks.append(s)

            # Cap reached -> 503
            assert httpx.get(f"{srv.url}/__tape__/events", timeout=2.0).status_code == 503

            # Abruptly close all 16 client sockets with zero server events published
            for s in raw_socks:
                s.close()
            raw_socks.clear()

            deadline = time.perf_counter() + 1.0
            while srv._active_sse_subscribers > 0 and time.perf_counter() < deadline:
                time.sleep(0.02)
            assert srv._active_sse_subscribers == 0

            # New SSE listener now succeeds immediately
            assert httpx.head(f"{srv.url}/__tape__/events", timeout=2.0).status_code == 200
        finally:
            for s in raw_socks:
                s.close()

    assert sse_path.read_bytes() == orig_sse_bytes


def test_fast_shutdown_and_lazy_event_history_replay(tmp_path: Path) -> None:
    cas_path = tmp_path / "fast_stop.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("ping", reply="pong").save()

    t0 = time.perf_counter()
    for _ in range(5):
        with TapeReplayServer(cas_path) as srv:
            r = httpx.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert r.status_code == 200
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"5 start/stop cycles took {elapsed:.2f}s (expected < 1.0s)"

    with TapeReplayServer(cas_path, allow_playback_repeats=True) as srv:
        for _ in range(2):
            resp = httpx.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert resp.status_code == 200
        sse_resp = httpx.get(
            f"{srv.url}/__tape__/events?replay_history=1&max_events=2", timeout=2.0
        )
        assert sse_resp.status_code == 200
        parsed = _parse_sse_events(sse_resp.text)
        assert len(parsed) == 2
        assert parsed[0][0] == "interaction"
        assert parsed[0][1]["source"] == "replay"
        assert parsed[0][1]["text"] == "pong"
