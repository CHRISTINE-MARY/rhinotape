"""Tests for append-only streaming .tape.jsonl(.gz|.enc) cassette format and O(1) append."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mock import CassetteBuilder
from rhinotape.models import CorruptCassetteError, TapeMode
from rhinotape.session import TapeSession


def test_jsonl_cassette_save_load_gzip_encrypt_sign_and_iter(tmp_path: Path) -> None:
    plain_path = tmp_path / "run.tape.jsonl"
    cas = (
        CassetteBuilder(plain_path, metadata={"suite": "streaming-jsonl"})
        .add_openai_chat("turn 1", reply="reply 1")
        .add_anthropic_message("turn 2", reply="reply 2")
        .build()
    )
    cas.sign("test-signing-secret")
    cas.save()

    raw_lines = plain_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3  # 1 header + 2 interactions
    assert '"rhinotape_jsonl":1' in raw_lines[0]

    loaded = Cassette.load(plain_path)
    assert len(loaded.interactions) == 2
    assert [i.llm.text for i in loaded.interactions] == ["reply 1", "reply 2"]
    assert loaded.metadata["suite"] == "streaming-jsonl"
    assert loaded.verify_signature("test-signing-secret") is True

    # O(1) streaming iterator yields exact interactions
    streamed = list(Cassette.iter_jsonl(plain_path))
    assert [i.llm.text for i in streamed] == ["reply 1", "reply 2"]

    # Gzipped .tape.jsonl.gz roundtrip + iter_jsonl
    gz_path = tmp_path / "run.tape.jsonl.gz"
    loaded.clone(gz_path).save()
    assert gz_path.read_bytes()[:2] == b"\x1f\x8b"
    assert [i.llm.text for i in Cassette.iter_jsonl(gz_path)] == ["reply 1", "reply 2"]
    assert len(Cassette.load(gz_path).interactions) == 2

    # Encrypted .tape.jsonl.enc roundtrip + iter_jsonl
    enc_path = tmp_path / "run.tape.jsonl.enc"
    loaded.clone(enc_path).save(encryption_key="secret-passphrase")
    assert [
        i.llm.text for i in Cassette.iter_jsonl(enc_path, encryption_key="secret-passphrase")
    ] == [
        "reply 1",
        "reply 2",
    ]
    assert len(Cassette.load(enc_path, encryption_key="secret-passphrase").interactions) == 2

    # Directory discovery finds all .tape.jsonl* variants
    discovered = iter_cassette_files(tmp_path)
    assert set(discovered) == {plain_path, gz_path, enc_path}


def test_jsonl_incremental_append_and_new_episodes_preserve_prefix_bytes(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "agent.tape.jsonl"
    url = "https://api.openai.com/v1/chat/completions"

    def _upstream(req: httpx.Request) -> httpx.Response:
        import json

        prompt = json.loads(req.content.decode("utf-8"))["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "id": "cmpl_1",
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": f"ans:{prompt}"}}
                ],
            },
        )

    with TapeSession(jsonl_path, mode=TapeMode.RECORD):
        with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
            r1 = client.post(
                url, json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "q1"}]}
            )
            assert r1.status_code == 200

    prefix_bytes = jsonl_path.read_bytes()
    assert len(prefix_bytes.splitlines()) == 2

    # NEW_EPISODES appends a single JSONL line in O(1) without rewriting the existing prefix bytes!
    with TapeSession(jsonl_path, mode=TapeMode.NEW_EPISODES):
        with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
            # Replay q1 offline + record q2 live
            assert (
                client.post(
                    url,
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "q1"}]},
                ).json()["choices"][0]["message"]["content"]
                == "ans:q1"
            )
            assert (
                client.post(
                    url,
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "q2"}]},
                ).json()["choices"][0]["message"]["content"]
                == "ans:q2"
            )

    after_bytes = jsonl_path.read_bytes()
    assert after_bytes.startswith(prefix_bytes)
    assert len(after_bytes.splitlines()) == 3

    reloaded = Cassette.load(jsonl_path)
    assert [i.llm.text for i in reloaded.interactions] == ["ans:q1", "ans:q2"]

    # Reject non-JSONL target in append_jsonl_interactions
    json_path = tmp_path / "plain.tape.json"
    CassetteBuilder(json_path).add_openai_chat("a", reply="b").save()
    with pytest.raises(ValueError, match="plain '.tape.jsonl'"):
        Cassette.append_jsonl_interactions(json_path, reloaded.interactions)

    bad_jsonl = tmp_path / "bad.tape.jsonl"
    bad_jsonl.write_text('{"schema_version":2,"interactions":[]}\n', encoding="utf-8")
    with pytest.raises(CorruptCassetteError, match="non-JSONL"):
        Cassette.append_jsonl_interactions(bad_jsonl, reloaded.interactions)


def test_jsonl_append_supports_large_header_and_interaction_only_files(tmp_path: Path) -> None:
    import json

    sample = (
        CassetteBuilder(tmp_path / "seed.tape.jsonl")
        .add_openai_chat("hello", reply="world")
        .build()
        .interactions
    )

    # 1. Header metadata > 64 KiB should still be recognized as valid .tape.jsonl
    large_hdr_path = tmp_path / "large_hdr.tape.jsonl"
    Cassette(
        path=large_hdr_path,
        interactions=list(sample),
        metadata={"blob": "x" * 70_000},
    ).save()
    appended = Cassette.append_jsonl_interactions(large_hdr_path, sample)
    assert appended == 1
    assert len(Cassette.load(large_hdr_path).interactions) == 2

    # 2. Interaction-only JSONL files (without header line) should accept appends cleanly
    bare_path = tmp_path / "bare.tape.jsonl"
    bare_path.write_text(json.dumps(sample[0].to_dict()) + "\n", encoding="utf-8")
    assert Cassette.append_jsonl_interactions(bare_path, sample) == 1
    assert len(Cassette.load(bare_path).interactions) == 2
