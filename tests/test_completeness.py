"""Tests for LLM lazy code-elision, unclosed fence, and completeness auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.completeness import audit_response_completeness
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.session import tape


def test_complete_code_and_prose_passes(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "clean_cmp.tape.json")
        .add_openai_chat(
            "Implement factorial in Python.",
            reply=(
                "Here is the full function:\n"
                "```python\n"
                "def fact(n: int) -> int:\n"
                "    return 1 if n <= 1 else n * fact(n - 1)\n"
                "```\n"
                "Done."
            ),
        )
        .build()
    )
    rep = audit_response_completeness(cas)
    assert rep.passed is True
    assert rep.issues == []


def test_cmp001_elision_and_explicit_stub_exception(tmp_path: Path) -> None:
    lazy = (
        CassetteBuilder(tmp_path / "lazy.tape.json")
        .add_openai_chat(
            "Write the full parser module.",
            reply=(
                "```python\ndef parse():\n    # ... rest of implementation goes here\n    pass\n```"
            ),
        )
        .build()
    )
    bad = audit_response_completeness(lazy)
    assert bad.passed is False
    assert bad.elision_count == 1
    assert bad.issues[0].rule_id == "CMP001"

    stub_ok = (
        CassetteBuilder(tmp_path / "stub.tape.json")
        .add_openai_chat(
            "Show a short skeleton outline only.",
            reply="```python\ndef parse():\n    # ... rest of parser\n```",
        )
        .build()
    )
    assert audit_response_completeness(stub_ok).passed is True


def test_cmp002_unclosed_code_fence(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "fence.tape.json")
        .add_openai_chat(
            "Write SQL",
            reply="Here is SQL:\n```sql\nSELECT * FROM users;",
        )
        .build()
    )
    rep = audit_response_completeness(cas)
    assert rep.passed is False
    assert rep.unclosed_fence_count == 1
    assert rep.issues[0].rule_id == "CMP002"


def test_cmp003_dangling_list_and_trailing_stopword(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "tail.tape.json")
        .add_openai_chat("Steps?", reply="1. Build\n2. Test\n3.")
        .add_openai_chat("Summary?", reply="First check logs and")
        .build()
    )
    rep = audit_response_completeness(cas)
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues] == ["CMP003", "CMP003"]


def test_cmp004_unanswered_numbered_subquestions(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "subq.tape.json")
        .add_openai_chat(
            "1. What is p95 latency?\n2. Why did errors spike?\n3. How do we mitigate?",
            reply="Everything looks okay.",
        )
        .build()
    )
    warn_rep = audit_response_completeness(cas, strict_subquestions=False)
    assert warn_rep.passed is True
    assert warn_rep.issues[0].rule_id == "CMP004"

    strict_rep = audit_response_completeness(cas, strict_subquestions=True)
    assert strict_rep.passed is False
    assert strict_rep.issues[0].severity == "error"


def test_tape_session_assert_complete_responses(tmp_path: Path) -> None:
    bad_path = tmp_path / "session_cmp.tape.json"
    CassetteBuilder(bad_path).add_openai_chat(
        "Full script",
        reply="```python\n# omitted for brevity\n```",
    ).save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="CMP001"):
            session.assert_complete_responses()


def test_completeness_cli_and_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_cmp.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Code", reply="```py\nx = 1\n").save()

    assert cli_main(["completeness", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "CMP002"

    for sym in (
        "CompletenessIssue",
        "CompletenessReport",
        "audit_response_completeness",
        "render_completeness_markdown",
        "render_completeness_text",
    ):
        assert sym in rhinotape.__all__
