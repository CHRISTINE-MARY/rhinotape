"""Tests for git pre-commit cassette gate, .gitattributes, and hook installer."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeNotFoundError,
    install_git_pre_commit_hook,
    render_gitattributes_snippet,
    render_pre_commit_config_yaml,
    validate_staged_cassettes,
)
from rhinotape.cli import main


def test_clean_and_encrypted_cassettes_pass_pre_commit_gate(tmp_path: Path) -> None:
    clean = tmp_path / "clean.tape.json"
    CassetteBuilder().add_openai_chat("Summarize docs", reply="Clean summary.").save(clean)

    enc = tmp_path / "secret.tape.json.enc"
    Cassette(path=enc, interactions=list(Cassette.load(clean).interactions)).save(
        encryption_key="vault-pass"
    )

    rep = validate_staged_cassettes([clean, enc, tmp_path / "README.md"])
    assert rep.passed is True
    assert rep.files_checked == 2
    assert rep.issues == ()


def test_catches_size_secret_pii_and_corrupt_schema(tmp_path: Path) -> None:
    big = tmp_path / "huge.tape.json"
    CassetteBuilder().add_openai_chat("Hi", reply="A" * 5000).save(big)

    leak = tmp_path / "leak.tape.json"
    CassetteBuilder().add_openai_chat(
        "Send email to alice@example.com",
        reply="Using token sk-proj-1234567890abcdefghijklmnop",
    ).save(leak)

    corrupt = tmp_path / "bad.tape.json"
    corrupt.write_text("{not valid json", encoding="utf-8")

    rep = validate_staged_cassettes([big, leak, corrupt], max_bytes=1024)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"SIZE_LIMIT", "UNREDACTED_SECRET", "UNREDACTED_PII", "SCHEMA_INVALID"}


def test_install_git_pre_commit_hook_permissions_and_overwrite_guard(
    tmp_path: Path,
) -> None:
    with pytest.raises(TapeNotFoundError):
        install_git_pre_commit_hook(tmp_path)

    (tmp_path / ".git").mkdir()
    hook_path = install_git_pre_commit_hook(tmp_path)
    assert hook_path.exists()
    mode = hook_path.stat().st_mode
    if os.name != "nt":
        assert bool(mode & stat.S_IXUSR)
    assert "rhinotape pre-commit" in hook_path.read_text(encoding="utf-8")

    # Re-installing over a managed hook succeeds cleanly
    install_git_pre_commit_hook(tmp_path)

    # Custom unmanaged hook is protected unless force=True
    hook_path.write_text("#!/bin/sh\necho custom\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        install_git_pre_commit_hook(tmp_path)
    install_git_pre_commit_hook(tmp_path, force=True)
    assert "# managed-by: rhinotape" in hook_path.read_text(encoding="utf-8")


def test_pre_commit_snippets_and_cli_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    yml = render_pre_commit_config_yaml()
    assert "id: rhinotape-cassette-gate" in yml
    attrs = render_gitattributes_snippet()
    assert "*.tape.json diff=rhinotape" in attrs

    assert main(["pre-commit", "--print-pre-commit-yaml"]) == 0
    assert "rhinotape pre-commit" in capsys.readouterr().out
    assert main(["pre-commit", "--print-gitattributes"]) == 0
    assert "*.tape.json.gz diff=rhinotape" in capsys.readouterr().out

    leak = tmp_path / "cli_leak.tape.json"
    CassetteBuilder().add_openai_chat("Contact bob@example.org", reply="ok").save(leak)
    assert main(["pre-commit", str(leak), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["issues"][0]["rule_id"] == "UNREDACTED_PII"
    assert main(["pre-commit", str(leak), "--allow-pii"]) == 0
    _ = capsys.readouterr()


def test_git_hooks_exports_in_all() -> None:
    for sym in (
        "PreCommitCheckReport",
        "PreCommitFileIssue",
        "install_git_pre_commit_hook",
        "render_gitattributes_snippet",
        "render_pre_commit_config_yaml",
        "validate_staged_cassettes",
    ):
        assert sym in rhinotape.__all__
