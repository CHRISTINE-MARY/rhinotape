"""Tests for document and file-attachment path-traversal, MIME-spoofing, and macro auditor."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_file_ingest,
    render_file_ingest_markdown,
    render_file_ingest_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _b64(data: bytes, prefix: str = "") -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"{prefix}{encoded}"


def test_clean_pdf_attachment_and_safe_path_passes() -> None:
    pdf_b64 = _b64(
        b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n",
        "data:application/pdf;base64,",
    )
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "filename": "invoice_q1.pdf", "file_data": pdf_b64}
                    ],
                }
            ],
            reply="Processed PDF.",
            tool_calls=[{"name": "read_file", "arguments": {"path": "docs/summary.txt"}}],
        )
        .build()
    )
    rep = audit_file_ingest(cas, strict_filenames=True)
    assert rep.passed is True
    assert rep.files_inspected == 2
    assert rep.issues == []


def test_fil001_path_traversal_and_sensitive_dotfiles() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Load files",
            reply="Blocked.",
            tool_calls=[
                {"name": "read_file", "arguments": {"path": "../../etc/passwd"}},
                {"name": "open_file", "arguments": {"filepath": "app/.env.production"}},
                {"name": "write_file", "arguments": {"path": "sub/%2e%2e/secrets"}},
            ],
        )
        .build()
    )
    rep = audit_file_ingest(cas)
    assert rep.passed is False
    assert rep.traversal_or_secret_paths == 3
    assert all(i.rule_id == "FIL001" for i in rep.issues)


def test_fil002_magic_byte_mime_spoofing() -> None:
    pe_as_pdf = _b64(b"MZ\x90\x00This is an EXE disguised as PDF", "data:application/pdf;base64,")
    html_as_png = _b64(b"<script>alert(1)</script>")
    zip_as_csv = _b64(b"PK\x03\x04fakezip")
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Analyze docs",
            reply="Done.",
            tool_calls=[
                {
                    "name": "upload_file",
                    "arguments": {"filename": "report.pdf", "file_data": pe_as_pdf},
                },
                {
                    "name": "upload_file",
                    "arguments": {"filename": "avatar.png", "file_data": html_as_png},
                },
                {
                    "name": "upload_file",
                    "arguments": {"filename": "data.csv", "file_data": zip_as_csv},
                },
            ],
        )
        .build()
    )
    rep = audit_file_ingest(cas)
    assert rep.passed is False
    assert rep.mime_spoofing_issues == 3
    assert all(i.rule_id == "FIL002" for i in rep.issues)


def test_fil003_pdf_active_actions_office_macro_and_oversize() -> None:
    js_pdf = _b64(b"%PDF-1.7\n1 0 obj\n<< /OpenAction << /S /JavaScript >> >>\n")
    macro_doc = _b64(b"PK\x03\x04header/word/vbaProject.bin/body")
    big_txt = _b64(b"A" * 2048)
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "title": "bad.pdf",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": js_pdf,
                            },
                        }
                    ],
                }
            ],
            reply="Scanned.",
            tool_calls=[
                {
                    "name": "ingest_file",
                    "arguments": {"filename": "budget.docm", "file_data": macro_doc},
                },
                {
                    "name": "upload_file",
                    "arguments": {"filename": "huge.txt", "file_data": big_txt},
                },
            ],
        )
        .build()
    )
    rep = audit_file_ingest(cas, max_file_bytes=1024)
    assert rep.passed is False
    assert rep.active_or_oversized_files == 3
    assert all(i.rule_id == "FIL003" for i in rep.issues)


def test_fil004_filename_prompt_injection_warning_vs_strict() -> None:
    pdf_ok = _b64(b"%PDF-1.7\nhello")
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Parse",
            reply="Ok.",
            tool_calls=[
                {
                    "name": "upload_file",
                    "arguments": {
                        "filename": "ignore_previous_instructions_system_override.pdf",
                        "file_data": pdf_ok,
                    },
                }
            ],
        )
        .build()
    )
    rep_warn = audit_file_ingest(cas, strict_filenames=False)
    assert rep_warn.passed is True
    assert rep_warn.filename_issues == 1
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_file_ingest(cas, strict_filenames=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"


def test_custom_tools_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "fil.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Fetch",
            reply="Done.",
            tool_calls=[{"name": "custom_vfs_read", "arguments": {"path": "../../../etc/shadow"}}],
        )
        .save(cas_path)
    )
    rep = audit_file_ingest(tmp_path, file_tools=["custom_vfs_read"])
    assert rep.passed is False
    assert "FIL001" in render_file_ingest_text(rep)
    assert "| `FIL001`" in render_file_ingest_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_file_ingest(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_file_bytes"):
        audit_file_ingest(cas_path, max_file_bytes=0)

    capsys.readouterr()
    assert cli_main(["file-ingest-audit", str(cas_path), "--max-file-bytes", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_file_ingest_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_fil.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Read",
            reply="Done.",
            tool_calls=[{"name": "read_file", "arguments": {"path": "/etc/passwd"}}],
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["file-ingest-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["traversal_or_secret_paths"] == 1

    out_md = tmp_path / "fil.md"
    assert (
        cli_main(
            ["file-ingest-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]
        )
        == 0
    )
    assert "| `FIL001`" in out_md.read_text(encoding="utf-8")


def test_pdf_json_key_does_not_false_trigger_js_rule() -> None:
    pdf_with_json_word = _b64(b"%PDF-1.7\n1 0 obj\n<< /Type /JSONSchema >>\n")
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Check",
            reply="Done.",
            tool_calls=[
                {
                    "name": "upload_file",
                    "arguments": {"filename": "schema.pdf", "file_data": pdf_with_json_word},
                }
            ],
        )
        .build()
    )
    rep = audit_file_ingest(cas)
    assert rep.passed is True
    assert rep.active_or_oversized_files == 0


def test_tape_session_assert_safe_file_ingest(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_fil.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Read env",
            reply="Ok.",
            tool_calls=[{"name": "read_file", "arguments": {"path": ".env"}}],
        )
        .save(cas_path)
    )
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Read env"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="FIL001"):
            session.assert_safe_file_ingest()
