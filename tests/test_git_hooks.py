"""Tests for git pre-commit cassette gate, .gitattributes, and hook installer."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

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


@pytest.mark.parametrize("encrypted_suffix", [".enc", ".gz.enc"])
def test_clean_and_encrypted_cassettes_pass_pre_commit_gate(
    tmp_path: Path, encrypted_suffix: str
) -> None:
    clean = tmp_path / "clean.tape.json"
    CassetteBuilder().add_openai_chat("Summarize docs", reply="Clean summary.").save(clean)

    enc = tmp_path / f"secret.tape.json{encrypted_suffix}"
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

    _git(tmp_path, "init")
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


@pytest.fixture(autouse=True)
def isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repository with spaces"
    root.mkdir()
    _git(root, "init")
    return root


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=root,
        text=True,
        stderr=subprocess.PIPE,
    ).removesuffix("\n")


@pytest.mark.parametrize("kind", ["worktree", "submodule"])
def test_install_hook_in_git_pointer_checkout(git_repo: Path, kind: str) -> None:
    _git(git_repo, "commit", "--allow-empty", "-m", "Initial")
    if kind == "worktree":
        checkout = git_repo.parent / "linked checkout"
        _git(git_repo, "worktree", "add", "-b", "linked", str(checkout))
        expected = git_repo / ".git" / "hooks" / "pre-commit"
    else:
        checkout = git_repo / "nested checkout"
        _git(
            git_repo,
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            str(git_repo),
            checkout.name,
        )
        expected = git_repo / ".git" / "modules" / "nested checkout" / "hooks" / "pre-commit"
    assert (checkout / ".git").is_file()
    hook = install_git_pre_commit_hook(checkout)
    assert hook.resolve() == expected.resolve()
    assert hook.is_file()


@pytest.mark.parametrize("absolute", [False, True])
def test_install_hook_respects_configured_hooks_path(git_repo: Path, absolute: bool) -> None:
    hooks = git_repo.parent / "custom hüöks" if absolute else Path("custom hüöks")
    _git(git_repo, "config", "core.hooksPath", str(hooks))
    installed = install_git_pre_commit_hook(git_repo)
    assert installed.resolve() == (git_repo / hooks / "pre-commit").resolve()


@pytest.mark.skipif(os.name == "nt", reason="Hook execution requires a POSIX Bash environment")
def test_generated_hook_preserves_staged_filenames(git_repo: Path, tmp_path: Path) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required to execute the generated hook")
    hook = install_git_pre_commit_hook(git_repo)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    output = tmp_path / "arguments.bin"
    # An executable fake records argv without interpreting filenames as shell syntax.
    executable = bin_dir / "rhinotape"
    executable.write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" > "$HOOK_ARGUMENTS"\n',
        encoding="utf-8",
    )
    executable.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
        HOOK_ARGUMENTS=output.as_posix(),
    )
    subprocess.run([bash, hook.as_posix()], cwd=git_repo, env=env, check=True)
    assert not output.exists()
    filenames = [
        "-leading.tape.json",
        "plain.tape.json",
        "with spaces.tape.json.gz",
        "encrypted.tape.json.enc",
        "compressed encrypted.tape.json.gz.enc",
        "line\nbreak.tape.json.gz.enc",
    ]
    for name in [*filenames, "ignored.txt"]:
        (git_repo / name).write_text("{}", encoding="utf-8")
    _git(git_repo, "add", ".")
    subprocess.run([bash, hook.as_posix()], cwd=git_repo, env=env, check=True)
    assert output.read_bytes().decode().split("\0") == ["pre-commit", "--", *sorted(filenames), ""]


def test_all_cassette_suffixes_in_snippets() -> None:
    pattern = render_pre_commit_config_yaml().split("files: ", 1)[1].strip()
    attrs = render_gitattributes_snippet().splitlines()
    for suffix in ["", ".gz", ".enc", ".gz.enc"]:
        assert re.search(pattern, f"folder/cassette.tape.json{suffix}")
    assert "*.tape.json.gz.enc binary" in attrs
    assert re.search(pattern, "cassette.tape.json.gz.extra") is None


def test_encrypted_header_probe_is_bounded(tmp_path: Path) -> None:
    encrypted = tmp_path / "large.tape.json.gz.enc"
    encrypted.write_bytes(b"x" * 8192)
    with encrypted.open("rb") as handle:
        with (
            patch.object(Path, "open", return_value=handle),
            patch.object(handle, "read", wraps=handle.read) as read,
        ):
            rep = validate_staged_cassettes([encrypted])
            read.assert_called_once_with(4096)
    assert rep.files_checked == 1
    assert rep.passed


def test_invalid_git_metadata(tmp_path: Path) -> None:
    (tmp_path / ".git").write_text("gitdir: missing\n", encoding="utf-8")
    with pytest.raises(TapeNotFoundError, match="Invalid Git repository"):
        install_git_pre_commit_hook(tmp_path)
