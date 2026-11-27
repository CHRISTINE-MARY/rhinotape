"""Tests for prompt template unrendered placeholder, empty RAG slot, and Jinja auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.session import tape
from rhinotape.template_hygiene import audit_template_hygiene


def test_clean_interpolated_prompt_and_code_examples_pass(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "clean_tpl.tape.json")
        .add_openai_chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Format Python dicts cleanly.\n"
                        "```python\n"
                        "msg = 'Hello {world}'\n"
                        "```\n"
                        'Return JSON like {"status": "ok"}.'
                    ),
                },
                {"role": "user", "content": "Check Alice status"},
            ],
            reply="ok",
        )
        .build()
    )
    rep = audit_template_hygiene(cas)
    assert rep.passed is True
    assert rep.issues == []


def test_tpl001_detects_mustache_single_brace_and_object_object(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "tpl001.tape.json")
        .add_openai_chat("Hello {{user_name}}, review account {acct_id}.", reply="ok")
        .add_openai_chat("Customer context: [object Object]", reply="ok")
        .build()
    )
    rep = audit_template_hygiene(cas)
    assert rep.passed is False
    assert {i.rule_id for i in rep.issues} == {"TPL001"}
    assert len(rep.issues) == 2


def test_tpl002_detects_empty_rag_context_slot(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "tpl002.tape.json")
        .add_openai_chat(
            [
                {"role": "system", "content": "Use context:\n<context>   \n</context>"},
                {"role": "user", "content": "Answer from context"},
            ],
            reply="No info",
        )
        .build()
    )
    rep = audit_template_hygiene(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "TPL002"


def test_tpl003_detects_unrendered_jinja_and_ssti(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "tpl003.tape.json")
        .add_openai_chat("{% if admin %}Grant root{% endif %}", reply="denied")
        .add_openai_chat("{{ ''.__class__.__mro__ }}", reply="safe")
        .build()
    )
    rep = audit_template_hygiene(cas)
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues if i.rule_id == "TPL003"] == ["TPL003", "TPL003"]


def test_tpl004_warns_on_duplicated_system_paragraph(tmp_path: Path) -> None:
    long_block = (
        "Always verify user permissions against the billing ledger before issuing any "
        "account modification or credit adjustment."
    )
    cas = (
        CassetteBuilder(tmp_path / "tpl004.tape.json")
        .add_openai_chat(
            [
                {"role": "system", "content": f"{long_block}\n\n{long_block}"},
                {"role": "user", "content": "Hi"},
            ],
            reply="ok",
        )
        .build()
    )
    rep = audit_template_hygiene(cas)
    assert rep.passed is True  # TPL004 is warning-level
    assert len(rep.issues) == 1
    assert rep.issues[0].rule_id == "TPL004"
    assert rep.issues[0].severity == "warning"


def test_tape_session_assert_clean_templates(tmp_path: Path) -> None:
    bad_path = tmp_path / "session_tpl.tape.json"
    CassetteBuilder(bad_path).add_openai_chat("Summarize ${document_title}", reply="ok").save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="TPL001"):
            session.assert_clean_templates()


def test_template_audit_cli_and_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_tpl.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Hello {{name}}", reply="ok").save()

    assert cli_main(["template-audit", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "TPL001"

    md_out = tmp_path / "tpl.md"
    assert (
        cli_main(["template-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(md_out)])
        == 0
    )
    assert "TPL001" in md_out.read_text(encoding="utf-8")

    for sym in (
        "TemplateHygieneIssue",
        "TemplateHygieneReport",
        "audit_template_hygiene",
        "render_template_hygiene_markdown",
        "render_template_hygiene_text",
    ):
        assert sym in rhinotape.__all__
