"""Tests for TapeReplayServer upstream URL matching, X-Tape-Upstream base paths, and 413 drain."""

from __future__ import annotations

from pathlib import Path

import httpx

from rhinotape import CassetteBuilder
from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, LLMCallSummary, RecordedRequest, RecordedResponse, Usage
from rhinotape.scrubbing import fingerprint_request
from rhinotape.server import TapeReplayServer


def test_server_replays_when_match_on_includes_url_or_host_and_header_upstream_base_path(
    tmp_path: Path,
) -> None:
    cass_path = tmp_path / "url_match.tape.json"
    CassetteBuilder(cass_path).add_openai_chat(
        "Hello server",
        reply="Matched full upstream URL",
        model="gpt-4o",
    ).save()

    with TapeReplayServer(
        cass_path,
        upstream_url="https://api.openai.com",
        match_on=["method", "url", "body"],
    ) as srv:
        cass = Cassette.load(cass_path)
        resp = httpx.post(
            f"{srv.url}/v1/chat/completions",
            json=cass.interactions[0].request.body,
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "Matched full upstream URL"

    # X-Tape-Upstream with base path '/llm' must join base path during replay lookup
    gw_url = "https://gateway.internal/llm/v1/chat/completions"
    gw_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "via gateway"}]}
    gw_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url=gw_url,
            headers={"content-type": "application/json"},
            body=gw_body,
            fingerprint=fingerprint_request("POST", gw_url, gw_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"ok": True},
        ),
        latency_ms=5.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o", usage=Usage()),
    )
    gw_path = tmp_path / "gateway.tape.json"
    Cassette(path=gw_path, interactions=[gw_inter]).save()

    with TapeReplayServer(
        gw_path,
        allow_header_upstream=True,
        allowed_upstream_hosts=["gateway.internal"],
        match_on=["method", "url", "body"],
    ) as gw_srv:
        r_gw = httpx.post(
            f"{gw_srv.url}/v1/chat/completions",
            headers={"X-Tape-Upstream": "https://gateway.internal/llm"},
            json=gw_body,
        )
        assert r_gw.status_code == 200
        assert r_gw.json() == {"ok": True}


def test_server_oversized_413_drains_unread_bytes_cleanly_repeatedly(tmp_path: Path) -> None:
    cass_path = tmp_path / "small.tape.json"
    CassetteBuilder(cass_path).add_openai_chat("hi", reply="ok").save()

    with TapeReplayServer(cass_path, max_request_bytes=64) as srv:
        payload = b"x" * 2048
        for _ in range(15):
            r = httpx.post(f"{srv.url}/__tape__/reset", content=payload)
            assert r.status_code == 413
            assert r.json()["error"] == "payload_too_large"
