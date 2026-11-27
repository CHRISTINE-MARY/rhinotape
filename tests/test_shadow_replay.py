"""Tests for Wave 26 shadow / canary traffic replay verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    ShadowReplayReport,
    render_shadow_markdown,
    render_shadow_text,
    run_shadow_replay,
)
from rhinotape.cli import main as cli_main


def test_shadow_replay_json_sse_model_override_and_save_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas_path = tmp_path / "prod_baseline.tape.json"
    schema = {
        "type": "object",
        "required": ["answer"],
        "properties": {"answer": {"type": "string"}},
    }
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Capital of Japan?",
            reply='{"answer": "Tokyo"}',
            model="gpt-4o",
            extra_request_body={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "ans", "schema": schema},
                }
            },
        )
        .add_openai_chat(
            "Say hello streamed",
            reply="Hello canary!",
            model="gpt-4o",
            stream=True,
        )
        .build()
    )
    cas.save()

    seen_models: list[str] = []
    seen_auth: list[str] = []

    def _canary_handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "canary.internal"
        assert req.url.path.startswith("/proxy/v1/chat/completions")
        seen_auth.append(req.headers.get("authorization", ""))
        body = json.loads(req.content.decode("utf-8"))
        seen_models.append(body.get("model", ""))

        if body.get("response_format"):
            msg = {"role": "assistant", "content": '{"answer": "Tokyo"}'}
            return httpx.Response(
                200,
                json={
                    "id": "cmpl_s1",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": msg}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        ev = {
            "model": "gpt-4.1-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello canary!"},
                    "finish_reason": "stop",
                }
            ],
        }
        sse_body = f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    monkeypatch.setenv("SHADOW_TEST_KEY", "sk-canary-live-token")
    cand_out = tmp_path / "cand.tape.json"
    report = run_shadow_replay(
        cas_path,
        "https://canary.internal/proxy",
        auth_bearer_env="SHADOW_TEST_KEY",
        model_override="gpt-4.1-mini",
        min_similarity=0.9,
        save_candidate_to=cand_out,
        transport=httpx.MockTransport(_canary_handler),
    )
    assert isinstance(report, ShadowReplayReport)
    assert report.passed is True
    assert report.succeeded == 2
    assert seen_models == ["gpt-4.1-mini", "gpt-4.1-mini"]
    assert seen_auth == ["Bearer sk-canary-live-token", "Bearer sk-canary-live-token"]
    assert cand_out.is_file()
    saved_cas = Cassette.load(cand_out)
    assert len(saved_cas.interactions) == 2
    assert "PASS" in render_shadow_text(report)
    assert "Shadow Replay" in render_shadow_markdown(report)


def test_shadow_replay_detects_schema_mismatch_and_cli_against_replay_server(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "schema_req.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Need JSON",
            reply='{"count": 3}',
            extra_request_body={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "s",
                        "schema": {
                            "type": "object",
                            "required": ["count"],
                            "properties": {"count": {"type": "integer"}},
                        },
                    },
                }
            },
        )
        .build()
        .save()
    )

    def _bad_schema_handler(_req: httpx.Request) -> httpx.Response:
        msg = {"role": "assistant", "content": '{"count": "not_int"}'}
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "message": msg}]},
        )

    bad_report = run_shadow_replay(
        cas_path,
        "https://shadow.local",
        transport=httpx.MockTransport(_bad_schema_handler),
    )
    assert bad_report.passed is False
    assert bad_report.results[0].schema_valid is False

    from rhinotape import TapeReplayServer

    with TapeReplayServer(cas_path) as srv:
        rc = cli_main(
            [
                "shadow",
                str(cas_path),
                "--target-url",
                srv.url,
                "--min-similarity",
                "0.9",
                "--json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["passed"] is True
        assert out["succeeded"] == 1
