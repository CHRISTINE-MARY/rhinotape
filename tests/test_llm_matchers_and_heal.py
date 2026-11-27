"""Tests for LLM-aware structural prompt matchers and runtime/offline cassette healing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    RecordedRequest,
    TapeMode,
    TapeSession,
    UnmatchedRequestError,
    match_normalized_prompt,
    match_token_jaccard,
    match_user_messages,
    match_without_system_prompt,
    normalize_dynamic_prompt,
    rehash_cassette,
)
from rhinotape.cli import main as cli_main

pytest_plugins = ["pytester"]


def _req(body: Any, url: str = "https://api.openai.com/v1/chat/completions") -> RecordedRequest:
    return RecordedRequest(method="POST", url=url, headers={}, body=body, fingerprint="fp")


def test_structural_llm_matchers_across_providers() -> None:
    # 1. OpenAI chat: system prompt + tools + sampling changed, user prompt identical
    r1 = _req(
        {
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "tools": [{"type": "function", "function": {"name": "a"}}],
            "messages": [
                {"role": "system", "content": "Old system prompt v1."},
                {"role": "user", "content": "Summarize Tokyo weather"},
            ],
        }
    )
    r2 = _req(
        {
            "model": "gpt-4o-mini",
            "temperature": 0.7,
            "tools": [{"type": "function", "function": {"name": "b"}}],
            "messages": [
                {"role": "system", "content": "New system prompt v2 with extra rules."},
                {"role": "user", "content": "  Summarize   Tokyo\nweather "},
            ],
        }
    )
    assert match_user_messages()(r1, r2) is True
    assert match_without_system_prompt()(r1, r2) is False  # whitespace differs in strict compare
    r2_exact_ws = _req(
        {
            "model": "gpt-4o-mini",
            "temperature": 0.9,
            "messages": [
                {"role": "developer", "content": "Completely different system"},
                {"role": "user", "content": "Summarize Tokyo weather"},
            ],
        }
    )
    assert match_without_system_prompt()(r1, r2_exact_ws) is True

    # 2. Multi-turn last_n and dynamic UUID/ISO normalization
    m1 = _req(
        {
            "messages": [
                {"role": "user", "content": "Turn 1 old"},
                {
                    "role": "user",
                    "content": "Run 550e8400-e29b-41d4-a716-446655440000 at 2026-11-27T12:00:00Z",
                },
            ]
        }
    )
    m2 = _req(
        {
            "messages": [
                {"role": "user", "content": "Turn 1 edited"},
                {
                    "role": "user",
                    "content": (
                        "Run aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee at 2026-11-28T01:02:03+00:00"
                    ),
                },
            ]
        }
    )
    assert match_user_messages(last_n=1, strip_dynamic=True)(m1, m2) is True
    assert match_user_messages(strip_dynamic=True)(m1, m2) is False

    # 3. Anthropic, Gemini, Responses API, Cohere formats
    ant1 = _req(
        {
            "system": "sys A",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello Claude"}]}],
        },
        url="https://api.anthropic.com/v1/messages",
    )
    ant2 = _req(
        {
            "system": "sys B",
            "messages": [{"role": "user", "content": "Hello Claude"}],
        },
        url="https://api.anthropic.com/v1/messages",
    )
    assert match_user_messages()(ant1, ant2) is True

    gem1 = _req(
        {
            "systemInstruction": {"parts": [{"text": "Be terse"}]},
            "contents": [{"role": "user", "parts": [{"text": "Explain RAG"}]}],
        },
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
    )
    gem2 = _req(
        {
            "contents": [{"parts": [{"text": "Explain RAG"}]}],
        },
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
    )
    assert match_user_messages()(gem1, gem2) is True

    resp1 = _req({"instructions": "be helpful", "input": "ping"})
    resp2 = _req({"instructions": "different", "input": [{"role": "user", "content": "ping"}]})
    assert match_user_messages()(resp1, resp2) is True
    assert match_user_messages()(resp1, _req({"other": 1})) is False

    with pytest.raises(ValueError):
        match_user_messages(last_n=0)
    with pytest.raises(ValueError):
        match_user_messages(last_n=True)


def test_normalized_prompt_and_token_jaccard_matchers() -> None:
    norm = normalize_dynamic_prompt(
        "req=123e4567-e89b-12d3-a456-426614174000 ts=2026-11-27T15:00:00Z trace=tr_9981",
        extra_patterns=[r"trace=tr_\d+"],
    )
    assert norm == "req=<UUID> ts=<ISO_TS> <DYNAMIC>"

    np_matcher = match_normalized_prompt(extra_patterns=[r"req-\d+"])
    assert (
        np_matcher(
            _req(
                {
                    "messages": [
                        {"role": "user", "content": "Ticket req-101 at 2026-01-01T00:00:00Z"}
                    ]
                }
            ),
            _req(
                {
                    "messages": [
                        {"role": "user", "content": "Ticket req-202 at 2026-11-27T09:30:00Z"}
                    ]
                }
            ),
        )
        is True
    )

    jac = match_token_jaccard(threshold=0.6, ngram=2)
    doc_a = "the quick brown fox jumps over the lazy dog in london today"
    doc_b = "the quick brown fox leaps over the lazy dog in london today"
    assert jac(_req({"prompt": doc_a}), _req({"prompt": doc_b})) is True
    assert jac(_req({"prompt": "alpha beta"}), _req({"prompt": "zeta omega"})) is False

    with pytest.raises(ValueError):
        match_token_jaccard(threshold=1.5)
    with pytest.raises(ValueError):
        match_token_jaccard(ngram=0)


def test_runtime_auto_heal_and_failure_safety(tmp_path: Path) -> None:
    cass_path = tmp_path / "healable.tape.json"

    def _rec_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "Healed Tokyo reply"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    with TapeSession(cass_path, mode=TapeMode.RECORD) as rec:
        with httpx.Client(transport=httpx.MockTransport(_rec_handler)) as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "System v1"},
                        {"role": "user", "content": "What is the capital of Japan?"},
                    ],
                },
            )
        rec.assert_call_count(1)

    orig_fp = Cassette.load(cass_path).interactions[0].request.fingerprint

    # Without heal=True, editing the system prompt must fail replay
    with pytest.raises(UnmatchedRequestError):
        with TapeSession(cass_path, mode=TapeMode.REPLAY, heal=False):
            with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
                c.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "System v2 updated"},
                            {"role": "user", "content": "What is the capital of Japan?"},
                        ],
                    },
                )

    # With heal=True, if test raises an exception, cassette MUST NOT be mutated
    with pytest.raises(RuntimeError, match="boom"):
        with TapeSession(cass_path, mode=TapeMode.REPLAY, heal=True):
            with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
                c.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "System v2 failed"},
                            {"role": "user", "content": "What is the capital of Japan?"},
                        ],
                    },
                )
            raise RuntimeError("boom")
    assert Cassette.load(cass_path).interactions[0].request.fingerprint == orig_fp

    # With heal=True and passing session, cassette is replayed AND updated on disk
    with TapeSession(cass_path, mode=TapeMode.REPLAY, heal=True) as rep:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            r = c.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "System v2 updated"},
                        {"role": "user", "content": "What is the capital of Japan?"},
                    ],
                },
            )
            assert r.json()["choices"][0]["message"]["content"] == "Healed Tokyo reply"
        rep.assert_text_contains("Healed Tokyo reply")

    healed_cass = Cassette.load(cass_path)
    assert healed_cass.interactions[0].request.fingerprint != orig_fp

    # Now exact replay WITHOUT heal=True succeeds cleanly!
    with TapeSession(cass_path, mode=TapeMode.REPLAY, heal=False) as strict_rep:
        with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as c:
            r = c.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "System v2 updated"},
                        {"role": "user", "content": "What is the capital of Japan?"},
                    ],
                },
            )
            assert r.status_code == 200
        strict_rep.assert_call_count(1)


def test_offline_rehash_cli_heal_and_pytest_flag(
    tmp_path: Path,
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cass = (
        CassetteBuilder(tmp_path / "offline.tape.json")
        .add_openai_chat("hello", reply="world")
        .build()
    )
    cass.save()

    updated, count = rehash_cassette(cass, match_on=("method", "path"))
    assert count == 1
    assert updated.interactions[0].request.fingerprint != cass.interactions[0].request.fingerprint

    # Dry-run does not modify file
    capsys.readouterr()
    assert (
        cli_main(["heal", str(tmp_path), "--match-on", "method,path", "--dry-run", "--json"]) == 0
    )
    dry_info = json.loads(capsys.readouterr().out)
    assert dry_info["dry_run"] is True
    assert dry_info["updated_interactions"] == 1
    assert Cassette.load(tmp_path / "offline.tape.json").interactions[0].request.fingerprint == (
        cass.interactions[0].request.fingerprint
    )

    assert cli_main(["heal", str(tmp_path), "--match-on", "method,path"]) == 0
    assert Cassette.load(tmp_path / "offline.tape.json").interactions[0].request.fingerprint == (
        updated.interactions[0].request.fingerprint
    )

    # Pytest --tape-heal end-to-end
    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        """
        import os
        import httpx
        import pytest

        @pytest.mark.tape(name="heal_me")
        def test_auto_heal(rhinotape):
            sys_msg = os.environ.get("SYS_PROMPT", "v1")
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                    },
                )
            )
            with httpx.Client(transport=transport) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": "Ping"},
                        ],
                    },
                )
                assert r.status_code == 200
        """
    )
    res1 = pytester.runpytest("--tape-mode=record")
    res1.assert_outcomes(passed=1)

    monkeypatch.setenv("SYS_PROMPT", "v2-changed")
    res2 = pytester.runpytest("--tape-mode=replay", "--tape-heal")
    res2.assert_outcomes(passed=1)
    # Subsequent strict replay without --tape-heal passes because cassette was healed
    res3 = pytester.runpytest("--tape-mode=replay")
    res3.assert_outcomes(passed=1)
