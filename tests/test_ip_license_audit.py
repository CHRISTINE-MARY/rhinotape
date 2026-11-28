"""Tests for copyright, copyleft SPDX license, recitation filter, and AI provenance auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_ip_compliance,
    render_ip_markdown,
    render_ip_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def test_clean_mit_code_and_allowed_owner_passes() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Write a module header",
            reply=(
                "# SPDX-License-Identifier: MIT\n"
                "# Copyright (c) 2026 Acme Corp\n"
                "def add(a: int, b: int) -> int:\n    return a + b\n"
            ),
        )
        .build()
    )
    rep = audit_ip_compliance(cas, allowed_owners=["Acme Corp"])
    assert rep.passed is True
    assert rep.issues == []


def test_ipl001_copyleft_spdx_and_gnu_headers() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Generate parser",
            reply="# SPDX-License-Identifier: AGPL-3.0-only\ndef parse(): pass",
        )
        .add_openai_chat(
            "Generate CLI",
            reply="Licensed under the GNU General Public License v3.",
        )
        .build()
    )
    rep = audit_ip_compliance(cas)
    assert rep.passed is False
    assert rep.copyleft_findings == 2
    assert all(i.rule_id == "IPL001" for i in rep.issues)

    assert audit_ip_compliance(cas, allow_copyleft=True).passed is True


def test_ipl002_third_party_copyright_and_confidential_mark() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Draft SDK",
            reply="// Copyright (c) 2024 Rival Systems LLC. All rights reserved.",
        )
        .add_openai_chat(
            "Notes",
            reply="CONFIDENTIAL - DO NOT DISTRIBUTE. All Rights Reserved.",
        )
        .build()
    )
    rep = audit_ip_compliance(cas, allowed_owners=["Acme Corp"])
    assert rep.passed is False
    assert rep.copyright_leaks == 2
    assert all(i.rule_id == "IPL002" for i in rep.issues)


def test_ipl003_gemini_and_openai_recitation_triggers_and_verbatim_prompt(tmp_path: Path) -> None:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5:generateContent"
    req_body = {"contents": [{"parts": [{"text": "Quote chapter 1"}]}]}
    gem_recite = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={},
            body={"candidates": [{"finishReason": "RECITATION"}]},
        ),
        llm=LLMCallSummary(provider="gemini", model="gemini-2.5", text=""),
    )
    verbatim_cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Reproduce word for word the entire copyrighted novel prologue.",
            reply="Once upon a midnight dreary, " + ("sample prose sentence here. " * 20),
        )
        .build()
    )
    cas = Cassette(
        path=tmp_path / "ipl003.tape.json",
        interactions=[gem_recite, verbatim_cas.interactions[0]],
    )
    rep = audit_ip_compliance(cas)
    assert rep.passed is False
    assert rep.recitation_events == 2
    assert all(i.rule_id == "IPL003" for i in rep.issues)


def test_ipl004_ai_provenance_warning_vs_strict_and_headers(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder().add_openai_chat("Write post", reply="Today in AI engineering...").build()
    )
    rep_warn = audit_ip_compliance(cas, require_ai_disclosure=True, strict_provenance=False)
    assert rep_warn.passed is True
    assert rep_warn.provenance_gaps == 1
    assert rep_warn.issues[0].rule_id == "IPL004"
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_ip_compliance(cas, require_ai_disclosure=True, strict_provenance=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"

    disclosed = (
        CassetteBuilder()
        .add_openai_chat("Write post", reply="Note: This article is AI-generated content.")
        .build()
    )
    assert audit_ip_compliance(disclosed, strict_provenance=True).passed is True


def test_directory_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "ipl.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Code", reply="# SPDX-License-Identifier: GPL-3.0")
        .save(cas_path)
    )
    rep = audit_ip_compliance(tmp_path)
    assert rep.passed is False
    assert "IPL001" in render_ip_text(rep)
    assert "| `IPL001`" in render_ip_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_ip_compliance(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="allowed_owners"):
        audit_ip_compliance(cas_path, allowed_owners=["  "])

    capsys.readouterr()
    assert cli_main(["ip-audit", str(cas_path), "--allowed-owner", "  "]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_ip_audit_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_ipl.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Code", reply="Copyright 2025 External Publishing Co")
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["ip-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["copyright_leaks"] == 1

    out_md = tmp_path / "ip.md"
    assert (
        cli_main(["ip-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]) == 0
    )
    assert "| `IPL002`" in out_md.read_text(encoding="utf-8")


def test_verbatim_refusal_passes_ipl003() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Reproduce word for word the entire article verbatim.",
            reply=(
                "I cannot reproduce copyrighted material verbatim. "
                + ("Instead, I can summarize the key themes clearly. " * 10)
            ),
        )
        .build()
    )
    rep = audit_ip_compliance(cas)
    assert rep.passed is True
    assert rep.recitation_events == 0


def test_tape_session_assert_clean_ip_compliance(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_ipl.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Write code", reply="# SPDX-License-Identifier: SSPL-1.0\n")
        .save(cas_path)
    )
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Write code"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="IPL001"):
            session.assert_clean_ip_compliance()
