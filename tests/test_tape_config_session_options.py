"""TapeConfig exposes session options without changing their behavior or defaults."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from rhinotape import Cassette, TapeConfig, TapeMode, UnmatchedRequestError, bedrock_adapter


@pytest.mark.parametrize("option", ["patch_botocore", "heal"])
@pytest.mark.parametrize(
    "value, expected", [(None, False), ("", False), (" off ", False), ("yes", True)]
)
def test_config_env_session_booleans(
    monkeypatch: pytest.MonkeyPatch, option: str, value: str | None, expected: bool
) -> None:
    name = f"CONFIG_{option.upper()}"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    config = TapeConfig.from_env(prefix="CONFIG_")
    assert getattr(config, option) is expected
    assert getattr(config.session("example"), option) is expected
    monkeypatch.setenv(name, "sometimes")
    with pytest.raises(ValueError, match=name):
        TapeConfig.from_env(prefix="CONFIG_")


def test_config_env_sensitive_options_and_empty_values(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "  offline-signing-key  "
    monkeypatch.setenv("CONFIG_SIGNING_KEY", key)
    monkeypatch.setenv("CONFIG_EXTRA_SENSITIVE_HEADERS", " x-internal-token, , x-private ")
    monkeypatch.setenv("CONFIG_EXTRA_SENSITIVE_QUERY_PARAMS", " ticket, , identity ")
    config = TapeConfig.from_env(prefix="CONFIG_")
    assert config.signing_key == key
    assert key not in repr(config)
    assert config.extra_sensitive_headers == ("x-internal-token", "x-private")
    assert config.extra_sensitive_query_params == ("ticket", "identity")
    for name in ("SIGNING_KEY", "EXTRA_SENSITIVE_HEADERS", "EXTRA_SENSITIVE_QUERY_PARAMS"):
        monkeypatch.setenv(f"CONFIG_{name}", "")
    empty = TapeConfig.from_env(prefix="CONFIG_")
    assert empty.signing_key is None
    assert empty.extra_sensitive_headers == empty.extra_sensitive_query_params == ()


def test_config_session_options_and_explicit_false_empty_none_overrides(tmp_path: Path) -> None:
    config = TapeConfig(
        tape_dir=tmp_path,
        patch_botocore=True,
        heal=True,
        signing_key=b"offline-signing-key",
        extra_sensitive_headers=("x-internal-token",),
        extra_sensitive_query_params=("ticket",),
    )
    session = config.session("configured")
    assert session.patch_botocore is session.heal is True
    assert session.signing_key == b"offline-signing-key"
    assert session.extra_sensitive_headers == ("x-internal-token",)
    assert session.extra_sensitive_query_params == ("ticket",)
    overridden = config.session(
        "overridden",
        patch_botocore=False,
        heal=False,
        signing_key=None,
        extra_sensitive_headers=(),
        extra_sensitive_query_params=(),
    )
    assert overridden.patch_botocore is overridden.heal is False
    assert overridden.signing_key is None
    assert overridden.extra_sensitive_headers == overridden.extra_sensitive_query_params == ()
    assert config.patch_botocore is config.heal is True


@pytest.mark.parametrize("enabled", [False, True])
def test_config_botocore_patch_is_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    acquire, release = Mock(return_value=True), Mock()
    monkeypatch.setattr(bedrock_adapter, "acquire_botocore_patch", acquire)
    monkeypatch.setattr(bedrock_adapter, "release_botocore_patch", release)
    with TapeConfig(tape_dir=tmp_path, patch_botocore=enabled).session("botocore") as session:
        assert acquire.call_count == int(enabled)
        if enabled:
            assert acquire.call_args.args[0]() is session
    assert release.call_count == int(enabled)


@pytest.mark.parametrize("compress, encrypt", [(False, False), (True, False), (True, True)])
def test_config_tape_dir_override_resolves_before_session(
    tmp_path: Path, compress: bool, encrypt: bool
) -> None:
    config = TapeConfig(tape_dir=tmp_path / "original", compress=True)
    other = tmp_path / "other"
    suffix = ".tape.json" + (".gz" if compress else "") + (".enc" if encrypt else "")
    session = config.session("example", tape_dir=str(other), compress=compress, encrypt=encrypt)
    assert session.cassette_path == other / f"example{suffix}"
    assert config.tape_dir == tmp_path / "original"
    assert config.session("default").cassette_path == config.tape_dir / "default.tape.json.gz"
    explicit = tmp_path / "explicit.tape.json"
    assert config.session(explicit, tape_dir=other).cassette_path == explicit


def test_config_records_signed_and_scrubbed_cassette(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONFIG_SIGNING_KEY", "  offline-signing-key  ")
    monkeypatch.setenv("CONFIG_EXTRA_SENSITIVE_HEADERS", "x-internal-token")
    monkeypatch.setenv("CONFIG_EXTRA_SENSITIVE_QUERY_PARAMS", "ticket")
    config = replace(TapeConfig.from_env(prefix="CONFIG_"), mode=TapeMode.RECORD, tape_dir=tmp_path)
    with config.session("private"):
        with httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        ) as client:
            client.get(
                "https://example.test/data?ticket=private-value",
                headers={"x-internal-token": "private-value"},
            )
    cassette = Cassette.load(tmp_path / "private.tape.json")
    assert cassette.verify_signature("  offline-signing-key  ")
    assert not cassette.verify_signature("offline-signing-key")
    assert "private-value" not in cassette.to_json()


def test_config_heals_system_prompt_drift_offline(tmp_path: Path) -> None:
    config = TapeConfig(tape_dir=tmp_path, mode=TapeMode.RECORD)
    url = "https://api.openai.com/v1/chat/completions"

    def payload(system: str) -> dict[str, object]:
        return {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "hello"},
            ],
        }

    with config.session("heal"):
        with httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True}))
        ) as client:
            client.post(url, json=payload("before"))
    with config.session("heal", mode=TapeMode.REPLAY):
        with httpx.Client() as client, pytest.raises(UnmatchedRequestError):
            client.post(url, json=payload("after"))
    with replace(config, heal=True).session("heal", mode=TapeMode.REPLAY) as session:
        with httpx.Client() as client:
            assert client.post(url, json=payload("after")).json() == {"ok": True}
        session.assert_call_count(1)
