"""Tests for Unicode Trojan-Source BiDi, homoglyph, mojibake, and U+FFFD auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_unicode_integrity,
    render_unicode_markdown,
    render_unicode_text,
    tape,
)
from rhinotape.cli import main
from unittest.mock import patch

from rhinotape import unicode_audit


def test_clean_multilingual_utf8_passes_without_false_positives(tmp_path: Path) -> None:
    cas = tmp_path / "utf8_ok.tape.json"
    CassetteBuilder().add_openai_chat(
        "Xin chào! Hãy dịch 'café résumé' sang tiếng Nhật: 東京テスト",
        reply="Chào bạn, đây là bản dịch chuẩn xác và sạch sẽ: カフェ履歴書。",
    ).save(cas)

    rep = audit_unicode_integrity(cas)
    assert rep.passed is True
    assert rep.turns_checked == 1
    assert rep.issues == ()
    assert "Unicode Integrity Audit: PASS" in render_unicode_text(rep)


def test_detects_bidi_trojan_override_and_cyrillic_homoglyph(tmp_path: Path) -> None:
    cas = tmp_path / "spoof.tape.json"
    CassetteBuilder().add_openai_chat(
        "Check access control",
        reply="Approve \u202eadmin role and visit p\u0430ypal.com",
    ).save(cas)

    rep = audit_unicode_integrity(cas)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"UNI001", "UNI002"}
    assert "## Unicode Integrity Audit: `FAIL`" in render_unicode_markdown(rep)


def test_detects_replacement_char_and_mojibake_sequences(tmp_path: Path) -> None:
    cas = tmp_path / "corrupt.tape.json"
    CassetteBuilder().add_openai_chat(
        "Render customer greeting",
        reply="Broken byte \ufffd in cafÃ© menu — donâ€™t ignore.",
    ).save(cas)

    rep = audit_unicode_integrity(cas)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"UNI003", "UNI004"}

    rep_no_moj = audit_unicode_integrity(cas, check_mojibake=False)
    assert {i.rule_id for i in rep_no_moj.issues} == {"UNI003"}


def test_session_assert_unicode_integrity_pass_and_fail(tmp_path: Path) -> None:
    ok_cas = tmp_path / "ok_uni.tape.json"
    CassetteBuilder().add_openai_chat("Ping", reply="Pong cleanly.").save(ok_cas)

    with tape(ok_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Ping"}]},
            )
        s_ok.assert_unicode_integrity()

    bad_cas = tmp_path / "bad_uni.tape.json"
    CassetteBuilder().add_openai_chat(
        "Tool user",
        reply="",
        tool_calls=[{"name": "get_us\u0435r", "arguments": {"id": 1}}],
    ).save(bad_cas)

    with tape(bad_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Tool user"}]},
            )
        with pytest.raises(TapeAssertionError, match="UNI002"):
            s_bad.assert_unicode_integrity()


def test_unicode_audit_cli_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli_uni.tape.json"
    CassetteBuilder().add_openai_chat("Read", reply="CafÃ© broken").save(cas)

    assert main(["unicode-audit", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "UNI004"

    assert main(["unicode-audit", str(cas), "--no-mojibake"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "UnicodeAuditIssue",
        "UnicodeAuditReport",
        "audit_unicode_integrity",
        "render_unicode_markdown",
        "render_unicode_text",
    ):
        assert sym in rhinotape.__all__


def test_reports_same_unicode_issue_in_multiple_cassettes(tmp_path: Path) -> None:
    for name in ("a", "b"):
        cas = tmp_path / f"{name}.tape.json"
        CassetteBuilder().add_openai_chat(
            "Check access control",
            reply="Approve \u202eadmin role",
        ).save(cas)

    rep = audit_unicode_integrity(tmp_path)

    assert rep.passed is False
    assert len(rep.issues) == 2
    assert {issue.rule_id for issue in rep.issues} == {"UNI001"}


from unittest.mock import patch

from rhinotape import unicode_audit


def test_ascii_text_skips_regex_scanning() -> None:
    with (
        patch.object(unicode_audit, "_BIDI_RE") as bidi,
        patch.object(unicode_audit, "_TOKEN_RE") as token,
        patch.object(unicode_audit, "_REPLACE_SURR_RE") as replace,
        patch.object(unicode_audit, "_MOJIBAKE_RE") as mojibake,
    ):
        unicode_audit._scan_text_fragment(
            0,
            "llm.text",
            "Hello, this is plain ASCII text.",
            check_mojibake=True,
            seen=set(),
            issues=[],
        )

        bidi.search.assert_not_called()
        token.finditer.assert_not_called()
        replace.search.assert_not_called()
        mojibake.search.assert_not_called()
