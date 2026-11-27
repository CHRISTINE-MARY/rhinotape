"""Tests for multilingual locale consistency, script-bleed, and code-switching auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.locale_audit import audit_locale_consistency, detect_text_language
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.session import tape


def test_detect_text_language_across_scripts_and_latin() -> None:
    assert detect_text_language("Hệ thống đang chạy rất ổn định và không có lỗi nào.")[0] == "vi"
    assert detect_text_language("This system is running smoothly and all checks passed.")[0] == "en"
    assert detect_text_language("这是中文回复内容用于测试脚本语言识别")[0] == "zh"
    assert detect_text_language("これは日本語のテストメッセージです")[0] == "ja"
    assert detect_text_language("안녕하세요 한국어 테스트 응답입니다")[0] == "ko"
    assert detect_text_language("Bonjour merci beaucoup pour votre aide")[0] == "fr"
    assert detect_text_language("Привет спасибо за вашу помощь с тестом")[0] == "ru"


def test_consistent_vietnamese_qa_passes(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "vi_clean.tape.json")
        .add_openai_chat(
            "Hãy giải thích cách hệ thống hoạt động với người dùng.",
            reply="Hệ thống xử lý yêu cầu và trả về kết quả chính xác cho người dùng.",
        )
        .build()
    )
    report = audit_locale_consistency(cas)
    assert report.passed is True
    assert report.dominant_user_language == "vi"
    assert report.observed_languages == ["vi"]


def test_loc001_detects_unprompted_cjk_script_bleed(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "cjk_bleed.tape.json")
        .add_openai_chat(
            "Explain the deployment status for all production services.",
            reply="All production services are healthy 状态正常 and ready.",
        )
        .build()
    )
    report = audit_locale_consistency(cas)
    assert report.passed is False
    assert report.issues[0].rule_id == "LOC001"


def test_loc002_language_switch_and_translation_intent_exception(tmp_path: Path) -> None:
    switched = (
        CassetteBuilder(tmp_path / "switch.tape.json")
        .add_openai_chat(
            "Hãy tóm tắt báo cáo tài chính của công ty trong quý này.",
            reply="The financial report for this quarter shows strong revenue growth and margin.",
        )
        .build()
    )
    bad_rep = audit_locale_consistency(switched)
    assert bad_rep.passed is False
    assert any(i.rule_id == "LOC002" for i in bad_rep.issues)

    translation = (
        CassetteBuilder(tmp_path / "translate_ok.tape.json")
        .add_openai_chat(
            "Hãy dịch sang tiếng Anh câu này: Xin chào bạn của tôi.",
            reply="Hello my friend and welcome to our platform.",
        )
        .build()
    )
    ok_rep = audit_locale_consistency(translation)
    assert ok_rep.passed is True


def test_code_blocks_do_not_trigger_false_locale_mismatch(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "vi_code.tape.json")
        .add_openai_chat(
            "Hãy viết một hàm Python tính tổng cho người dùng.",
            reply=(
                "Đây là đoạn mã Python tính tổng danh sách cho bạn:\n"
                "```python\n"
                "def calculate_total_revenue_for_user(items):\n"
                "    return sum(item.price for item in items)\n"
                "```\n"
            ),
        )
        .build()
    )
    report = audit_locale_consistency(cas)
    assert report.passed is True


def test_tape_session_assert_language_consistency(tmp_path: Path) -> None:
    bad_path = tmp_path / "session_loc.tape.json"
    CassetteBuilder(bad_path).add_openai_chat(
        "Hãy kiểm tra nhật ký hệ thống này.",
        reply="Everything looks healthy and all checks are complete.",
    ).save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="LOC002"):
            session.assert_language_consistency()


def test_locale_audit_cli_and_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_loc.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Describe this release for customers.",
        reply="All features shipped without issues 状态异常.",
    ).save()

    assert cli_main(["locale-audit", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "LOC001"

    md_out = tmp_path / "locale.md"
    assert (
        cli_main(["locale-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(md_out)])
        == 0
    )
    assert "LOC001" in md_out.read_text(encoding="utf-8")

    for sym in (
        "LocaleAuditIssue",
        "LocaleAuditReport",
        "audit_locale_consistency",
        "detect_text_language",
        "render_locale_markdown",
        "render_locale_text",
    ):
        assert sym in rhinotape.__all__
