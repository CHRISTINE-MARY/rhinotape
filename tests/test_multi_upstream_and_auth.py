"""Tests for multi-upstream proxy routing, X-Tape-Name switching, SSRF guard, and auth."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    AUTO_PROVIDER_ROUTES,
    Cassette,
    CassetteBuilder,
    TapeMode,
    TapeReplayServer,
)
from rhinotape.cli import main as cli_main


def test_multi_upstream_recording_and_prefix_normalized_replay(tmp_path: Path) -> None:
    seen_targets: list[tuple[str, str]] = []

    def _mock_upstream(req: httpx.Request) -> httpx.Response:
        seen_targets.append((req.url.host, req.url.path))
        if req.url.host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"role": "assistant", "content": "from-openai"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                },
            )
        if req.url.host == "api.anthropic.com":
            return httpx.Response(
                200,
                json={
                    "type": "message",
                    "model": "claude-sonnet-4-20250514",
                    "content": [{"type": "text", "text": "from-anthropic"}],
                    "usage": {"input_tokens": 6, "output_tokens": 3},
                },
            )
        return httpx.Response(404)

    cass_path = tmp_path / "multi.tape.json"
    routes = {
        "/openai": "https://api.openai.com",
        "/anthropic": "https://api.anthropic.com",
    }
    with TapeReplayServer(
        cass_path,
        mode=TapeMode.RECORD,
        routes=routes,
        upstream_transport=httpx.MockTransport(_mock_upstream),
    ) as srv:
        r1 = httpx.post(
            f"{srv.url}/openai/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "from-openai"

        r2 = httpx.post(
            f"{srv.url}/anthropic/v1/messages",
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["content"][0]["text"] == "from-anthropic"

    assert seen_targets == [
        ("api.openai.com", "/v1/chat/completions"),
        ("api.anthropic.com", "/v1/messages"),
    ]
    recorded = Cassette.load(cass_path)
    assert len(recorded.interactions) == 2
    assert recorded.interactions[0].llm.provider == "openai"
    assert recorded.interactions[1].llm.provider == "anthropic"

    # Replay via multi-upstream route prefix AND direct unprefixed path interchangeably
    with TapeReplayServer(cass_path, mode=TapeMode.REPLAY, routes=routes) as rep_srv:
        rep1 = httpx.post(
            f"{rep_srv.url}/openai/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rep1.status_code == 200
        assert rep1.json()["choices"][0]["message"]["content"] == "from-openai"

        rep2 = httpx.post(
            f"{rep_srv.url}/v1/messages",
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert rep2.status_code == 200
        assert rep2.json()["content"][0]["text"] == "from-anthropic"


def test_control_plane_admin_token_ssrf_and_x_tape_name(tmp_path: Path) -> None:
    tapes_dir = tmp_path / "tapes"
    CassetteBuilder(tapes_dir / "alpha.tape.json").add_openai_chat(
        "hello alpha", reply="reply alpha", model="gpt-4o-mini"
    ).build().save()
    CassetteBuilder(tapes_dir / "beta.tape.json").add_openai_chat(
        "hello beta", reply="reply beta", model="gpt-4o-mini"
    ).build().save()

    def _allowed_up(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"host": req.url.host, "path": req.url.path})

    with TapeReplayServer(
        tapes_dir / "alpha.tape.json",
        mode=TapeMode.REPLAY,
        cassette_dir=tapes_dir,
        admin_token="secret-admin-tok",
        allow_header_upstream=True,
        allowed_upstream_hosts=("trusted.llm.local",),
        upstream_transport=httpx.MockTransport(_allowed_up),
    ) as srv:
        # /__tape__/health stays accessible without auth
        health = httpx.get(f"{srv.url}/__tape__/health")
        assert health.status_code == 200

        # Other /__tape__/* endpoints reject missing or wrong tokens with 401
        assert httpx.get(f"{srv.url}/__tape__/stats").status_code == 401
        assert (
            httpx.get(
                f"{srv.url}/__tape__/stats",
                headers={"Authorization": "Bearer wrong-tok"},
            ).status_code
            == 401
        )
        assert (
            httpx.get(
                f"{srv.url}/__tape__/stats",
                headers={"Authorization": "Bearer secret-admin-tok"},
            ).status_code
            == 200
        )
        assert (
            httpx.post(
                f"{srv.url}/__tape__/reset",
                headers={"X-Tape-Admin-Token": "secret-admin-tok"},
            ).status_code
            == 200
        )

        # SSRF guard blocks unallowed X-Tape-Upstream hosts
        ssrf = httpx.post(
            f"{srv.url}/v1/chat/completions",
            headers={"X-Tape-Upstream": "http://169.254.169.254"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello alpha"}]},
        )
        assert ssrf.status_code == 403
        assert ssrf.json()["error"] == "forbidden_upstream"

        # X-Tape-Name selects cassette cleanly and blocks path traversal
        bad_name = httpx.post(
            f"{srv.url}/v1/chat/completions",
            headers={"X-Tape-Name": "../escape"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello beta"}]},
        )
        assert bad_name.status_code == 400

        r_beta = httpx.post(
            f"{srv.url}/v1/chat/completions",
            headers={"X-Tape-Name": "beta"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello beta"}]},
        )
        assert r_beta.status_code == 200
        assert r_beta.json()["choices"][0]["message"]["content"] == "reply beta"

        r_alpha = httpx.post(
            f"{srv.url}/v1/chat/completions",
            headers={"X-Tape-Name": "alpha.tape.json"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello alpha"}]},
        )
        assert r_alpha.status_code == 200
        assert r_alpha.json()["choices"][0]["message"]["content"] == "reply alpha"

    # When allow_header_upstream=False, any X-Tape-Upstream is rejected
    with TapeReplayServer(
        tapes_dir / "alpha.tape.json",
        mode=TapeMode.RECORD,
        upstream_url="https://api.openai.com",
    ) as strict_srv:
        r_forbid = httpx.post(
            f"{strict_srv.url}/v1/chat/completions",
            headers={"X-Tape-Upstream": "https://api.openai.com"},
            json={},
        )
        assert r_forbid.status_code == 403

    # Recording mode X-Tape-Name flushes dirty active cassette without deadlock
    rec_dir = tmp_path / "rec_switch"
    rec_dir.mkdir()
    with TapeReplayServer(
        rec_dir / "one.tape.json",
        mode=TapeMode.RECORD,
        cassette_dir=rec_dir,
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"role": "assistant", "content": "recorded"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                },
            )
        ),
    ) as rec_srv:
        assert (
            httpx.post(
                f"{rec_srv.url}/v1/chat/completions",
                headers={"X-Tape-Name": "one"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "1"}]},
            ).status_code
            == 200
        )
        assert (
            httpx.post(
                f"{rec_srv.url}/v1/chat/completions",
                headers={"X-Tape-Name": "two"},
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "2"}]},
            ).status_code
            == 200
        )
    assert len(Cassette.load(rec_dir / "one.tape.json").interactions) == 1
    assert len(Cassette.load(rec_dir / "two.tape.json").interactions) == 1

    # Validation edge cases
    assert "/openai" in AUTO_PROVIDER_ROUTES
    with pytest.raises(ValueError):
        TapeReplayServer(tapes_dir / "alpha.tape.json", admin_token="")
    with pytest.raises(ValueError):
        TapeReplayServer(tapes_dir / "alpha.tape.json", routes={"/": "https://api.openai.com"})


def test_cli_run_auto_routes_and_env_injection(tmp_path: Path) -> None:
    cass_path = tmp_path / "auto_route.tape.json"
    CassetteBuilder(cass_path).add_openai_chat(
        "ping", reply="pong", model="gpt-4o-mini"
    ).build().save()

    script = (
        "import json, os, httpx; "
        "assert os.environ['OPENAI_BASE_URL'].endswith('/openai/v1'); "
        "assert os.environ['ANTHROPIC_BASE_URL'].endswith('/anthropic'); "
        "r = httpx.post(os.environ['OPENAI_BASE_URL'] + '/chat/completions', "
        "json={'model': 'gpt-4o-mini', 'messages': [{'role': 'user', 'content': 'ping'}]}); "
        "assert r.status_code == 200; "
        "assert r.json()['choices'][0]['message']['content'] == 'pong'"
    )
    rc = cli_main(
        [
            "run",
            str(cass_path),
            "--mode",
            "replay",
            "--auto-routes",
            "--admin-token",
            "cli-tok",
            "--quiet",
            "--",
            sys.executable,
            "-c",
            script,
        ]
    )
    assert rc == 0

    # Invalid --route fails cleanly with exit 1
    assert (
        cli_main(
            [
                "run",
                str(cass_path),
                "--route",
                "missing_equals",
                "--",
                sys.executable,
                "-c",
                "print(1)",
            ]
        )
        == 1
    )
    _ = json
