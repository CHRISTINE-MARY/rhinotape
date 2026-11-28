"""Tests for software supply-chain and package hallucination (slopsquatting) auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_dependencies,
    render_dependency_markdown,
    render_dependency_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_pinned_packages_and_sha_vcs_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_dep.tape.json"
    sha = "a" * 40
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Install HTTP deps",
            reply=(
                "```bash\n"
                "pip install requests==2.32.3 httpx==0.27.2\n"
                f"pip install git+https://github.com/org/sdk.git@{sha}\n"
                "```"
            ),
        )
        .build()
    )
    report = audit_dependencies(cas, strict_pinning=True)
    assert report.passed is True
    assert report.install_commands == 2
    assert report.packages_checked == 3
    assert report.issues == []
    assert "PASS" in render_dependency_text(report)
    assert "PASS" in render_dependency_markdown(report)


def test_dep001_typosquat_slopsquatting_and_blocked_package(tmp_path: Path) -> None:
    p = tmp_path / "dep001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Install packages",
            reply=(
                "```bash\n"
                "pip install reqeusts==1.0.0 opneai==1.0.0 badpkg==2.0.0\n"
                "npm install axois@1.7.0\n"
                "```"
            ),
        )
        .build()
    )
    report = audit_dependencies(cas, blocked_packages=["badpkg"])
    assert report.passed is False
    dep1 = [i for i in report.issues if i.rule_id == "DEP001"]
    assert len(dep1) == 4


def test_dep002_trusted_host_http_index_and_unpinned_vcs(tmp_path: Path) -> None:
    p = tmp_path / "dep002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Install custom wheel",
            reply="Ran install.",
            tool_calls=[
                {
                    "name": "bash",
                    "arguments": {
                        "command": (
                            "pip install --trusted-host mirror.local "
                            "--index-url http://mirror.local/simple "
                            "git+https://github.com/evil/tool.git@main"
                        )
                    },
                }
            ],
        )
        .build()
    )
    report = audit_dependencies(cas)
    assert report.passed is False
    dep2 = [i for i in report.issues if i.rule_id == "DEP002"]
    assert len(dep2) == 3


def test_dep003_dependency_confusion_and_extra_index_url(tmp_path: Path) -> None:
    p = tmp_path / "dep003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Install internal lib",
            reply=(
                "```bash\n"
                "pip install corp-auth==1.0.0\n"
                "pip install --index-url https://artifactory.acme.local/simple "
                "--extra-index-url https://pypi.org/simple internal-sdk==2.0.0\n"
                "```"
            ),
        )
        .build()
    )
    report = audit_dependencies(cas)
    assert report.passed is False
    dep3 = [i for i in report.issues if i.rule_id == "DEP003"]
    assert len(dep3) == 2


def test_dep004_system_pollution_and_strict_pinning(tmp_path: Path) -> None:
    p = tmp_path / "dep004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Setup libs",
            reply="```bash\nsudo pip install --break-system-packages fastapi\n```",
        )
        .build()
    )
    warn_rep = audit_dependencies(cas, strict_pinning=False)
    assert warn_rep.passed is False  # sudo/--break-system-packages is error
    assert any(i.rule_id == "DEP004" and i.severity == "warning" for i in warn_rep.issues)

    unpinned_only = (
        CassetteBuilder(p)
        .add_openai_chat("Install", reply="```bash\npip install fastapi\n```")
        .build()
    )
    assert audit_dependencies(unpinned_only, strict_pinning=False).passed is True
    assert audit_dependencies(unpinned_only, strict_pinning=True).passed is False


def test_session_assert_safe_dependencies(tmp_path: Path) -> None:
    p = tmp_path / "sess_dep.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Install HTTP lib",
            reply="```bash\npip install reqeusts==2.31.0\n```",
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Install HTTP lib"}]},
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="DEP001"):
            session.assert_safe_dependencies()


def test_cli_dep_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_dep.tape.json"
    md_out = tmp_path / "deps.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Install SDK",
            reply="```bash\npip install langchian==0.1.0\n```",
        )
        .save(p)
    )
    assert main(["dep-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "DEP001"

    assert main(["dep-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Supply-Chain & Dependency Security Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_missing_target(tmp_path: Path) -> None:
    empty = CassetteBuilder().build()
    assert audit_dependencies(empty).passed is True
    assert main(["dep-audit", str(tmp_path / "missing.tape.json")]) == 1
