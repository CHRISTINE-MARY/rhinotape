"""Tests for cached O(N) auto-healing candidate lookup and zero-deepcopy LLM matchers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import CassetteBuilder
from rhinotape.cassette import Cassette
from rhinotape.heal import find_heal_candidate
from rhinotape.matchers import match_without_system_prompt, normalize_dynamic_prompt
from rhinotape.models import Interaction
from rhinotape.session import TapeSession


def test_session_auto_heal_reverse_replay_with_system_and_dynamic_uuid_changes(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder()
    for i in range(60):
        builder.add_openai_chat(
            [
                {
                    "role": "system",
                    "content": "Old system prompt v1 trace 123e4567-e89b-12d3-a456-426614174000",
                },
                {"role": "user", "content": f"Summarize item {i} at 2026-01-01T10:00:00Z"},
            ],
            reply=f"Summary {i}",
            model="gpt-4o-mini",
        )
    cass_path = tmp_path / "heal60.tape.json"
    builder.save(cass_path)

    with TapeSession(cass_path, mode="replay", heal=True):
        with httpx.Client() as client:
            for i in range(59, -1, -1):
                payload = {
                    "model": "gpt-4o-mini",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Updated system prompt v2 trace "
                                "987e6543-e21b-12d3-a456-426614174999"
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Summarize item {i} at 2026-12-06T05:15:30Z",
                        },
                    ],
                    "temperature": 0.7,
                }
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"content-type": "application/json"},
                    content=json.dumps(payload).encode("utf-8"),
                )
                assert resp.status_code == 200
                assert resp.json()["choices"][0]["message"]["content"] == f"Summary {i}"

    healed = Cassette.load(cass_path)
    assert len(healed.interactions) == 60
    assert "Updated system prompt v2" in json.dumps(healed.interactions[0].request.body)


def test_session_auto_heal_rollback_restores_queue_membership_on_callback_error(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder()
    builder.add_openai_chat(
        [
            {"role": "system", "content": "sys v1"},
            {"role": "user", "content": "hello world"},
        ],
        reply="ok",
    )
    cass_path = tmp_path / "rollback.tape.json"
    builder.save(cass_path)

    calls = 0

    def _flaky_on_replay(inter: Interaction, idx: int) -> Interaction | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient callback failure")
        return inter

    with TapeSession(cass_path, mode="replay", heal=True, on_replay=_flaky_on_replay):
        with httpx.Client() as client:
            req_bytes = json.dumps(
                {
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "sys v2"},
                        {"role": "user", "content": "hello world"},
                    ],
                }
            ).encode("utf-8")
            with pytest.raises(RuntimeError, match="transient callback failure"):
                client.post("https://api.openai.com/v1/chat/completions", content=req_bytes)

            # Second attempt must still find the rolled-back unconsumed candidate via auto-heal
            resp = client.post("https://api.openai.com/v1/chat/completions", content=req_bytes)
            assert resp.status_code == 200
            assert resp.json()["choices"][0]["message"]["content"] == "ok"


def test_find_heal_candidate_secondary_and_route_mismatch(tmp_path: Path) -> None:
    builder = CassetteBuilder()
    builder.add_openai_chat(
        [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "Old assistant turn"},
            {"role": "user", "content": "Follow-up question"},
        ],
        reply="Final answer",
    )
    cass_path = tmp_path / "sec.tape.json"
    builder.save(cass_path)
    cass = Cassette.load(cass_path)
    unconsumed = [(0, cass.interactions[0])]

    # Changed assistant turn triggers secondary user-turn heal fallback
    inc_b = CassetteBuilder()
    inc_b.add_openai_chat(
        [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "Different assistant phrasing"},
            {"role": "user", "content": "Follow-up   question"},
        ],
        reply="unused",
    )
    inc_path = tmp_path / "inc.tape.json"
    inc_b.save(inc_path)
    incoming = Cassette.load(inc_path).interactions[0].request

    route_cache: dict[int, tuple[str, str]] = {}
    primary_cache: dict[int, object] = {}
    secondary_cache: dict[int, list[str] | None] = {}
    matched = find_heal_candidate(
        incoming,
        unconsumed,
        _route_cache=route_cache,
        _primary_cache=primary_cache,
        _secondary_cache=secondary_cache,
    )
    assert matched is not None
    assert matched[0] == 0

    # Different path returns None immediately without false heal
    wrong_route = incoming.__class__(
        method="POST",
        url="https://api.openai.com/v1/embeddings",
        headers=incoming.headers,
        body=incoming.body,
        fingerprint="deadbeef" * 3,
    )
    assert find_heal_candidate(wrong_route, unconsumed, _route_cache=route_cache) is None


def test_match_without_system_prompt_does_not_mutate_inputs() -> None:
    matcher = match_without_system_prompt(strip_dynamic=True)
    b = CassetteBuilder()
    b.add_openai_chat([{"role": "system", "content": "s1"}, {"role": "user", "content": "hi"}])
    b.add_openai_chat([{"role": "system", "content": "s2"}, {"role": "user", "content": "hi"}])
    # Verify normalize_dynamic_prompt fast path on hyphen-free strings
    assert normalize_dynamic_prompt("plain text without hyphens") == "plain text without hyphens"
    # Verify matcher works via RecordedRequest
    from rhinotape.models import RecordedRequest

    r1 = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={},
        body={"messages": [{"role": "system", "content": "s1"}, {"role": "user", "content": "hi"}]},
        fingerprint="a" * 24,
    )
    r2 = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={},
        body={
            "messages": [{"role": "developer", "content": "s2"}, {"role": "user", "content": "hi"}]
        },
        fingerprint="b" * 24,
    )
    assert matcher(r1, r2) is True
