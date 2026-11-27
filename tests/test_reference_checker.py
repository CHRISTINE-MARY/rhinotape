"""Tests for phantom URL, broken link, placeholder host, and unverified package checks."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    ReferenceCheckReport,
    TapeAssertionError,
    TapeMode,
    check_output_references,
    render_refcheck_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_grounded_urls_and_packages_pass(tmp_path: Path) -> None:
    cas_path = tmp_path / "ref_ok.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Install httpx via https://www.python-httpx.org/quickstart/ guide.",
        reply="Run `pip install httpx` and follow https://www.python-httpx.org/quickstart/ docs.",
    ).build().save()

    rep = check_output_references(cas_path)
    assert isinstance(rep, ReferenceCheckReport)
    assert rep.passed is True
    assert rep.urls_checked == 1
    assert rep.packages_checked == 1
    assert "PASS" in render_refcheck_markdown(rep)


def test_detects_placeholder_ungrounded_url_and_slopsquat_package(tmp_path: Path) -> None:
    cas_path = tmp_path / "ref_bad.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "How do I publish telemetry?",
        reply=(
            "Check [guide]() or https://example.com/fake and "
            "https://phantom-docs.invalid/setup then run `pip install totally-fake-pkg-xyz`."
        ),
    ).build().save()

    rep = check_output_references(cas_path)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert {"REF001", "REF002", "REF003"} == rules

    rep_allow = check_output_references(
        cas_path,
        allowed_domains=["example.com", "phantom-docs.invalid"],
        allowed_packages=["totally-fake-pkg-xyz"],
    )
    # Empty markdown link [guide]() still triggers REF001!
    assert {i.rule_id for i in rep_allow.issues} == {"REF001"}


def test_session_assertion_and_refcheck_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_ref.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Help",
        reply="Install `npm install hallucinated-client-pkg`",
    ).build().save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Help"}]},
            )
        with pytest.raises(TapeAssertionError, match="REF003"):
            session.assert_no_phantom_references()
        session.assert_no_phantom_references(allowed_packages=("hallucinated-client-pkg",))

    rc_fail = main(["refcheck", str(cas_path), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    rc_warn = main(
        [
            "refcheck",
            str(cas_path),
            "--allow-package",
            "hallucinated-client-pkg",
        ]
    )
    assert rc_warn == 0
    _ = capsys.readouterr()
    assert "check_output_references" in rhinotape.__all__
