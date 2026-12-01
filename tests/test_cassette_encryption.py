"""Tests for at-rest cassette encryption, key rotation, and HMAC integrity signing."""

from __future__ import annotations

import base64
import gzip
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    CorruptCassetteError,
    FileCassetteStore,
    MemoryCassetteStore,
    TapeConfig,
    TapeError,
    TapeMode,
    TapeReplayServer,
    TapeSession,
    decrypt_bytes,
    encrypt_bytes,
    is_encrypted_cassette_path,
    is_encrypted_envelope,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import ToolCall

pytest_plugins = ["pytester"]


@pytest.mark.parametrize(
    "name",
    [
        "encrypted.tape.json",
        "encrypted.tape.json.gz",
        "encrypted.tape.json.GZ",
        "encrypted.tape.json.gz.enc",
    ],
)
@pytest.mark.parametrize("algorithm", ["stdlib-etm-sha256", "auto"])
def test_encrypted_envelope_loads_independently_of_gzip_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, algorithm: str
) -> None:
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    path = tmp_path / name
    key = "synthetic-file-encryption-key"
    cassette = CassetteBuilder(path).add_openai_chat("sample", reply="stored response").build()
    cassette.save(encryption_key=key, encryption_alg=algorithm)
    raw = path.read_bytes()
    assert is_encrypted_envelope(raw)
    assert b"stored response" not in raw
    expected = Cassette.from_bytes(raw, path=path, encryption_key=key)
    assert Cassette.load(path, encryption_key=key).to_json() == expected.to_json()
    assert expected.to_json() == cassette.to_json()
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", key)
    assert Cassette.load(path).to_json() == expected.to_json()
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY")
    with pytest.raises(TapeError, match="Missing encryption key"):
        Cassette.load(path)
    with pytest.raises(CorruptCassetteError):
        Cassette.load(path, encryption_key="wrong-key")
    assert path.read_bytes() == raw

    envelope = json.loads(raw)
    tag = bytearray(base64.b64decode(envelope["tag"]))
    tag[0] ^= 1
    envelope["tag"] = base64.b64encode(tag).decode("ascii")
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(CorruptCassetteError):
        Cassette.load(path, encryption_key=key)


def test_encrypted_gzip_suffix_preserves_file_and_plaintext_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rhinotape.cassette as cassette_mod

    path = tmp_path / "bounded.tape.json.gz"
    cassette = Cassette(path=path, metadata={"padding": "x" * 8192})
    key = "synthetic-file-encryption-key"
    cassette.save(encryption_key=key, encryption_alg="stdlib-etm-sha256")
    raw_size = path.stat().st_size
    assert raw_size < len(cassette.to_json().encode("utf-8"))
    monkeypatch.setattr(cassette_mod, "MAX_CASSETTE_BYTES", raw_size - 1)
    with pytest.raises(CorruptCassetteError, match="safety size limit"):
        Cassette.load(path, encryption_key=key)
    monkeypatch.setattr(cassette_mod, "MAX_CASSETTE_BYTES", raw_size + 1)
    with pytest.raises(CorruptCassetteError, match="maximum allowed size"):
        Cassette.load(path, encryption_key=key)


def test_gzip_suffix_still_rejects_plain_json(tmp_path: Path) -> None:
    path = tmp_path / "not-compressed.tape.json.gz"
    path.write_text(Cassette(path=path).to_json(), encoding="utf-8")
    with pytest.raises(CorruptCassetteError, match="Failed to read cassette"):
        Cassette.load(path)


def test_encrypt_decrypt_bytes_roundtrip_and_tamper_detection() -> None:
    plaintext = b'{"schema_version":2,"interactions":[]}\n'
    ct = encrypt_bytes(plaintext, "super-secret-passphrase", iterations=10_000)
    assert is_encrypted_envelope(ct) is True
    assert decrypt_bytes(ct, "super-secret-passphrase") == plaintext

    # Tampering with EVERY envelope field must fail authentication cleanly
    env = json.loads(ct.decode("utf-8"))
    for field in ("salt", "nonce", "ciphertext", "tag"):
        bad = dict(env)
        raw = bytearray(base64.b64decode(bad[field]))
        raw[0] ^= 0xFF
        bad[field] = base64.b64encode(bytes(raw)).decode("ascii")
        with pytest.raises(CorruptCassetteError):
            decrypt_bytes(json.dumps(bad).encode("utf-8"), "super-secret-passphrase")

    # Tampering with AAD fields (e.g., downgrade iter or inner_encoding) must fail MAC
    bad_iter = dict(env, iter=10_001)
    with pytest.raises(CorruptCassetteError):
        decrypt_bytes(json.dumps(bad_iter).encode("utf-8"), "super-secret-passphrase")

    bad_enc = dict(env, inner_encoding="raw")
    with pytest.raises(CorruptCassetteError):
        decrypt_bytes(json.dumps(bad_enc).encode("utf-8"), "super-secret-passphrase")

    # Wrong key & missing key
    with pytest.raises(CorruptCassetteError):
        decrypt_bytes(ct, "wrong-key")
    with pytest.raises(TapeError):
        decrypt_bytes(ct, None)

    # Size cap and malformed envelope validation
    with pytest.raises(CorruptCassetteError, match="safety size limit"):
        decrypt_bytes(ct, "super-secret-passphrase", max_bytes=10)
    with pytest.raises(ValueError, match="Unsupported encryption algorithm"):
        encrypt_bytes(plaintext, "k", alg="rot13")
    with pytest.raises(ValueError, match="PBKDF2 iterations"):
        encrypt_bytes(plaintext, "k", iterations=100)
    with pytest.raises(TypeError):
        encrypt_bytes(plaintext, True)  # type: ignore[arg-type]
    with pytest.raises(TapeError, match="must not be empty"):
        encrypt_bytes(plaintext, "")

    # Invalid envelope JSON / non-finite / bad version / bad kdf / bad iter
    assert is_encrypted_envelope(b"not json") is False
    assert is_encrypted_envelope(b'{"schema_version": 2}') is False
    for bad_dict in (
        {"rhinotape_encrypted": True},
        {"rhinotape_encrypted": 99},
        {"rhinotape_encrypted": 1, "alg": "bad"},
        {"rhinotape_encrypted": 1, "alg": "stdlib-etm-sha256", "kdf": "bad"},
        {
            "rhinotape_encrypted": 1,
            "alg": "stdlib-etm-sha256",
            "kdf": "pbkdf2-hmac-sha256",
            "iter": 5,
        },
        {
            "rhinotape_encrypted": 1,
            "alg": "stdlib-etm-sha256",
            "kdf": "pbkdf2-hmac-sha256",
            "iter": 10000,
            "inner_encoding": "lzma",
        },
        {
            "rhinotape_encrypted": 1,
            "alg": "stdlib-etm-sha256",
            "kdf": "pbkdf2-hmac-sha256",
            "iter": 10000,
            "salt": "not_b64!",
        },
        {
            "rhinotape_encrypted": 1,
            "alg": "stdlib-etm-sha256",
            "kdf": "pbkdf2-hmac-sha256",
            "iter": 10000,
            "salt": "AAAA",
        },
    ):
        with pytest.raises(CorruptCassetteError):
            decrypt_bytes(json.dumps(bad_dict).encode("utf-8"), "k")
    with pytest.raises(CorruptCassetteError):
        decrypt_bytes(b"[]", "k")


def test_aes_256_gcm_optional_backend_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    plaintext = b'{"hello": "world"}\n'
    try:
        import cryptography  # noqa: F401

        has_crypto = True
    except ImportError:
        has_crypto = False

    if has_crypto:
        ct = encrypt_bytes(plaintext, "gcm-key", alg="aes-256-gcm", iterations=10_000)
        assert decrypt_bytes(ct, "gcm-key") == plaintext
        with pytest.raises(CorruptCassetteError):
            decrypt_bytes(ct, "wrong-gcm-key")
    else:
        with pytest.raises(TapeError, match="rhinotape\\[crypto\\]"):
            encrypt_bytes(plaintext, "gcm-key", alg="aes-256-gcm", iterations=10_000)

    # Simulate missing cryptography regardless of environment
    import rhinotape.crypto as crypto_mod

    real_import = crypto_mod.importlib.import_module

    def _block_crypto(name: str, package: str | None = None) -> Any:
        if name.startswith("cryptography"):
            raise ImportError("blocked cryptography for test")
        return real_import(name, package)

    monkeypatch.setattr(crypto_mod.importlib, "import_module", _block_crypto)
    with pytest.raises(TapeError, match="rhinotape\\[crypto\\]"):
        encrypt_bytes(plaintext, "gcm-key", alg="aes-256-gcm", iterations=10_000)


def test_legacy_signed_null_tool_arguments_round_trip(tmp_path: Path) -> None:
    key = "synthetic-legacy-signing-key"
    cassette = (
        CassetteBuilder(tmp_path / "legacy.tape.json")
        .add_openai_chat("sample", reply="done")
        .build()
    )
    interaction = cassette.interactions[0]
    legacy_arguments: Any = None
    legacy_call = ToolCall("lookup", legacy_arguments)
    cassette.interactions[0] = replace(
        interaction, llm=replace(interaction.llm, tool_calls=(legacy_call,))
    )
    signed_json = cassette.sign(key).to_json()

    loaded = Cassette.from_json(signed_json)
    arguments = loaded.interactions[0].llm.tool_calls[0].arguments
    assert isinstance(arguments, dict)
    assert arguments == {}
    assert loaded.verify_signature(key)
    assert loaded.to_json() == signed_json

    arguments["limit"] = 2
    assert not loaded.verify_signature(key)


def test_cassette_load_save_signing_and_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_encrypted_cassette_path("chat.tape.json.enc") is True
    assert is_encrypted_cassette_path("chat.tape.json.gz.enc") is True
    assert is_encrypted_cassette_path("chat.tape.json") is False

    enc_path = tmp_path / "secret.tape.json.enc"
    cass = (
        CassetteBuilder(enc_path)
        .add_openai_chat("Customer SSN 123-45-6789", reply="Acknowledged confidential payload")
        .build()
    )
    cass.sign("sig-secret-1")
    assert cass.verify_signature("sig-secret-1") is True
    assert cass.verify_signature("wrong-sig") is False

    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "env-key-123")
    cass.save()

    raw_disk = enc_path.read_text(encoding="utf-8")
    assert "confidential payload" not in raw_disk
    assert "123-45-6789" not in raw_disk
    assert '"rhinotape_encrypted": 1' in raw_disk

    loaded = Cassette.load(enc_path)
    assert loaded.interactions[0].llm.text == "Acknowledged confidential payload"
    assert loaded.verify_signature("sig-secret-1") is True

    # Tampered interactions invalidate signature
    tampered = Cassette(
        path=loaded.path,
        interactions=[],
        recorded_at=loaded.recorded_at,
        metadata=dict(loaded.metadata),
    )
    assert tampered.verify_signature("sig-secret-1") is False

    # Missing key on .enc load or save raises TapeError cleanly
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY")
    with pytest.raises(TapeError, match="Missing encryption key"):
        Cassette.load(enc_path)

    # Invalid .enc file containing plaintext fails with CorruptCassetteError
    bad_enc = tmp_path / "plain_as_enc.tape.json.enc"
    bad_enc.write_text('{"schema_version": 2, "interactions": []}', encoding="utf-8")
    with pytest.raises(CorruptCassetteError):
        Cassette.load(bad_enc)

    # Stores support encrypted keys seamlessly via explicit key or env key
    mem = MemoryCassetteStore(encryption_key="mem-enc-key")
    mem.save("agent.tape.json", cass)
    assert mem.load("agent.tape.json").interactions[0].llm.text == (
        "Acknowledged confidential payload"
    )

    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "env-mem-key")
    mem_env = MemoryCassetteStore()
    mem_env.save("agent.tape.json.enc", cass)
    assert mem_env.load("agent.tape.json.enc").verify_signature("sig-secret-1") is True

    fstore = FileCassetteStore(tmp_path / "fstore", encryption_key="fs-key")
    fstore.save("sub/c.tape.json.gz.enc", cass)
    assert fstore.load("sub/c.tape.json.gz.enc").interactions[0].llm.text == (
        "Acknowledged confidential payload"
    )

    # Inner gzip bomb protection works even inside an encrypted envelope
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "bomb-key")
    big_inner = gzip.compress(b"A" * 2048, mtime=0)
    assert len(big_inner) < 2048
    enc_bomb = encrypt_bytes(b"A" * 2048, "bomb-key", iterations=10_000)
    with pytest.raises(CorruptCassetteError, match="maximum allowed size"):
        decrypt_bytes(enc_bomb, "bomb-key", max_bytes=1024)


def test_session_config_server_and_cli_encryption_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cass_path = tmp_path / "session.tape.json.enc"

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "encrypted ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )

    transport = httpx.MockTransport(_handler)
    with TapeSession(
        cass_path,
        mode=TapeMode.RECORD,
        encryption_key="sess-key",
        signing_key="sess-sig",
    ) as rec:
        with httpx.Client(transport=transport) as client:
            r = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.status_code == 200
        rec.assert_text_contains("encrypted ok")

    assert "encrypted ok" not in cass_path.read_text(encoding="utf-8")
    loaded = Cassette.load(cass_path, encryption_key="sess-key")
    assert loaded.verify_signature("sess-sig") is True

    # Replay via TapeSession and TapeReplayServer
    with TapeSession(cass_path, mode=TapeMode.REPLAY, encryption_key="sess-key") as rep:
        with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500))) as client:
            r = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r.json()["choices"][0]["message"]["content"] == "encrypted ok"
        rep.assert_call_count(1)

    with TapeReplayServer(cass_path, mode=TapeMode.REPLAY, encryption_key="sess-key") as srv:
        r = httpx.post(
            f"{srv.url}/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "encrypted ok"

    # TapeConfig.from_env with RHINOTAPE_ENCRYPT=true
    monkeypatch.setenv("RHINOTAPE_ENCRYPT", "true")
    monkeypatch.setenv("RHINOTAPE_DIR", str(tmp_path / "cfg_tapes"))
    cfg = TapeConfig.from_env()
    assert cfg.encrypt is True
    assert cfg.resolve_path("demo").name == "demo.tape.json.enc"

    # CLI workflow: encrypt -> verify (--verify-signatures) -> convert skips .enc -> rekey/decrypt
    plain_dir = tmp_path / "cli_tapes"
    plain_file = plain_dir / "chat.tape.json"
    CassetteBuilder(plain_file).add_openai_chat("hello", reply="world").build().sign(
        "cli-sig-key"
    ).save()

    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "k1")
    monkeypatch.setenv("RHINOTAPE_NEW_ENCRYPTION_KEY", "k2")
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", "cli-sig-key")

    assert cli_main(["encrypt", str(plain_dir), "--delete-source"]) == 0
    capsys.readouterr()
    enc_cli = plain_dir / "chat.tape.json.enc"
    assert enc_cli.is_file()
    assert not plain_file.exists()

    # verify with valid signature succeeds; wrong signature fails cleanly with exit 1
    assert cli_main(["verify", str(plain_dir), "--verify-signatures", "--json"]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["ok"] is True
    assert ver_out["signature_errors"] == []

    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", "wrong-sig")
    capsys.readouterr()
    assert cli_main(["verify", str(plain_dir), "--verify-signatures", "--json"]) == 1
    ver_fail = json.loads(capsys.readouterr().out)
    assert ver_fail["ok"] is False
    assert len(ver_fail["signature_errors"]) == 1

    # convert --to json must NOT strip encryption off .enc files
    assert cli_main(["convert", str(plain_dir), "--to", "json"]) == 0
    assert not (plain_dir / "chat.tape.json").exists()

    # rekey k1 -> k2
    assert cli_main(["rekey", str(plain_dir)]) == 0
    with pytest.raises(CorruptCassetteError):
        Cassette.load(enc_cli, encryption_key="k1")
    assert Cassette.load(enc_cli, encryption_key="k2").interactions[0].llm.text == "world"

    # decrypt using k2
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "k2")
    assert cli_main(["decrypt", str(plain_dir), "--delete-source"]) == 0
    assert plain_file.is_file()
    assert not enc_cli.exists()


def test_pytest_tape_encrypt_flag(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "pytest-enc-secret")
    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        """
        import httpx
        import pytest

        @pytest.mark.tape(name="secret_test")
        def test_encrypted_fixture(rhinotape):
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "secret ok"}}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                    },
                )
            )
            with httpx.Client(transport=transport) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 200
            rhinotape.assert_text_contains("secret ok")
        """
    )
    res = pytester.runpytest("--tape-mode=record", "--tape-encrypt")
    res.assert_outcomes(passed=1)
    enc_files = list(pytester.path.rglob("*.tape.json.enc"))
    assert len(enc_files) == 1
    assert "secret ok" not in enc_files[0].read_text(encoding="utf-8")

    # Replay encrypted cassette offline
    res_rep = pytester.runpytest("--tape-mode=replay", "--tape-encrypt")
    res_rep.assert_outcomes(passed=1)
