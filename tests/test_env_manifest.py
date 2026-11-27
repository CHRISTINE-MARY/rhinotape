"""Tests for environment requirement inspector and CI template generator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    LOCKFILE_NAME,
    Cassette,
    CassetteBuilder,
    inspect_env_requirements,
    render_dotenv_template,
    render_github_workflow_yaml,
)
from rhinotape.cli import main


def test_env_manifest_detects_multiprovider_keys(tmp_path: Path) -> None:
    cas = tmp_path / "multi.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat("Hello", reply="Hi")
    b.add_anthropic_message("Bonjour", reply="Salut")
    b.save(cas)

    report = inspect_env_requirements(cas)
    assert report.cassettes_scanned == 1
    assert report.encrypted_cassettes == 0
    assert report.signed_cassettes == 0
    assert set(report.providers_detected) == {"anthropic", "openai"}
    names = {r.name for r in report.requirements}
    assert {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "RHINOTAPE_MODE"}.issubset(names)


def test_env_manifest_detects_encrypted_and_signed_cassettes(tmp_path: Path) -> None:
    plain_path = tmp_path / "base.tape.json"
    CassetteBuilder().add_openai_chat("secret query", reply="ok").save(plain_path)
    base = Cassette.load(plain_path)

    enc_path = tmp_path / "vault.tape.json.enc"
    Cassette(path=enc_path, interactions=list(base.interactions)).save(encryption_key="vault-pass")

    signed_path = tmp_path / "signed.tape.json"
    Cassette(path=signed_path, interactions=list(base.interactions)).sign("sig-secret").save()

    rep_unauth = inspect_env_requirements(tmp_path)
    assert rep_unauth.cassettes_scanned == 3
    assert rep_unauth.encrypted_cassettes == 1
    assert rep_unauth.signed_cassettes == 1
    names = {r.name for r in rep_unauth.requirements}
    assert "RHINOTAPE_ENCRYPTION_KEY" in names
    assert "RHINOTAPE_SIGNING_KEY" in names


def test_env_manifest_dotenv_modes_and_lockfile(tmp_path: Path) -> None:
    d = tmp_path / "fixtures"
    d.mkdir()
    CassetteBuilder().add_openai_chat("hi", reply="hello").save(d / "chat.tape.json")
    (d / LOCKFILE_NAME).write_text(
        json.dumps({"blobs": [{"url": "s3://my-bucket/tape.bin"}]}),
        encoding="utf-8",
    )

    rep = inspect_env_requirements(d)
    dotenv_all = render_dotenv_template(rep, mode="all")
    assert "# --- Replay / CI ---" in dotenv_all
    assert "# --- Live Recording Only ---" in dotenv_all
    assert "OPENAI_API_KEY=" in dotenv_all
    assert "AWS_ACCESS_KEY_ID=" in dotenv_all

    dotenv_replay = render_dotenv_template(rep, mode="replay")
    assert "AWS_ACCESS_KEY_ID=" in dotenv_replay
    assert "OPENAI_API_KEY=" not in dotenv_replay

    with pytest.raises(ValueError, match="Unsupported mode"):
        render_dotenv_template(rep, mode="invalid")


def test_env_manifest_github_workflow_wires_replay_secrets(tmp_path: Path) -> None:
    plain = tmp_path / "plain.tape.json"
    CassetteBuilder().add_openai_chat("hello", reply="world").save(plain)
    enc = tmp_path / "prod.tape.json.enc"
    Cassette(path=enc, interactions=list(Cassette.load(plain).interactions)).save(
        encryption_key="ci-pass"
    )

    rep = inspect_env_requirements(enc)
    yml = render_github_workflow_yaml(rep)
    assert "RHINOTAPE_MODE: replay" in yml
    assert "${{ secrets.RHINOTAPE_ENCRYPTION_KEY }}" in yml
    assert "uv run pytest -q" in yml


def test_env_template_cli_formats_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli.tape.json"
    CassetteBuilder().add_openai_chat("hi", reply="ok").save(cas)

    out_yml = tmp_path / "ci.yml"
    assert main(["env-template", str(cas), "--format", "github-workflow", "-o", str(out_yml)]) == 0
    assert "name: rhinotape CI" in out_yml.read_text(encoding="utf-8")

    assert main(["env-template", str(cas), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["providers_detected"] == ["openai"]

    for sym in (
        "EnvManifestReport",
        "EnvRequirement",
        "inspect_env_requirements",
        "render_dotenv_template",
        "render_github_workflow_yaml",
    ):
        assert sym in rhinotape.__all__
