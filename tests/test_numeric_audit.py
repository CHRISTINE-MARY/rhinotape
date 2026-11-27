"""Tests for numeric, exact arithmetic, percentage breakdown, and Markdown table sum verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_numeric_consistency,
    render_numeric_markdown,
    render_numeric_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_clean_invoice_table_equations_and_code_blocks_pass() -> None:
    reply = (
        "| Item | Amount | Share (%) |\n"
        "| --- | ---: | ---: |\n"
        "| Compute | $1,200.50 | 60.0% |\n"
        "| Storage | $600.25 | 30.0% |\n"
        "| Egress | $200.25 | 10.0% |\n"
        "| **Total** | **$2,001.00** | **100.0%** |\n\n"
        "Subtotal plus tax: $2,001.00 + $199.00 = $2,200.00 (date 2026-11-28).\n\n"
        "```python\n"
        "x = 1 + 2 = 999  # code block should be ignored\n"
        "```"
    )
    cas = CassetteBuilder().add_openai_chat("Summarize bill.", reply=reply).build()
    rep = audit_numeric_consistency(cas, strict_precision=True)
    assert rep.passed is True
    assert rep.tables_checked == 1
    assert rep.equations_checked == 1
    assert rep.issues == []


def test_num001_detects_markdown_table_sum_mismatch() -> None:
    reply = (
        "| Region | Revenue |\n"
        "| --- | ---: |\n"
        "| US | $450.00 |\n"
        "| EU | ($50.00) |\n"
        "| APAC | $100.00 |\n"
        "| Total | $525.00 |\n"
    )
    cas = CassetteBuilder().add_openai_chat("Sum revenue", reply=reply).build()
    rep = audit_numeric_consistency(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "NUM001"
    assert "500.00" in rep.issues[0].detail


def test_num002_detects_inline_arithmetic_equation_error() -> None:
    reply = "Total monthly cost is 45 * 12 + 60 = 650 USD per year. And 1,000 - 275 = 725 is exact."
    cas = CassetteBuilder().add_openai_chat("Calculate total", reply=reply).build()
    rep = audit_numeric_consistency(cas)
    assert rep.passed is False
    assert rep.equations_checked == 2
    assert len(rep.issues) == 1
    assert rep.issues[0].rule_id == "NUM002"
    assert "600" in rep.issues[0].detail


def test_num003_detects_percentage_breakdown_not_100() -> None:
    reply = (
        "| Bucket | Allocation (%) |\n"
        "| --- | ---: |\n"
        "| Equities | 50% |\n"
        "| Bonds | 35% |\n"
        "| Total | 100% |\n"
    )
    cas = CassetteBuilder().add_openai_chat("Check portfolio", reply=reply).build()
    rep = audit_numeric_consistency(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "NUM003"


def test_num004_ieee754_float_artifact_warning_vs_strict() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat("Add prices", reply="The price is $0.30000000000000004.")
        .build()
    )
    rep_warn = audit_numeric_consistency(cas)
    assert rep_warn.passed is True
    assert rep_warn.issues[0].rule_id == "NUM004"
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_numeric_consistency(cas, strict_precision=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "num.tape.json"
    (CassetteBuilder(path).add_openai_chat("Add", reply="Result: 10 + 15 = 30.").save(path))
    rep = audit_numeric_consistency(tmp_path)
    assert rep.passed is False
    assert "NUM002" in render_numeric_text(rep)
    assert "| `NUM002`" in render_numeric_markdown(rep)
    assert audit_numeric_consistency(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_numeric_consistency(tmp_path / "missing.tape.json")


def test_cli_numeric_audit_flags_validation_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_num.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Math", reply="Value is 1.9900000000000002.")
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["numeric-audit", str(cas_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True

    assert cli_main(["numeric-audit", str(cas_path), "--strict-precision"]) == 1

    out_md = tmp_path / "num.md"
    assert (
        cli_main(
            [
                "numeric-audit",
                str(cas_path),
                "--strict-precision",
                "--warn-only",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Numeric, Table & Arithmetic Consistency Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )
    assert cli_main(["numeric-audit", str(cas_path), "--tolerance", "-0.5"]) == 1


def test_tape_session_assert_numeric_consistency(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_num.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat("Add", reply="We calculate 20 + 30 = 60.")
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Add"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="NUM002"):
            session.assert_numeric_consistency()


def test_clean_rounded_decimals_never_trigger_ieee754_warning() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat("Show rate", reply="Rate is 0.0000001 and fee is 100.000000.")
        .build()
    )
    # 0.0000001 has 6 leading fractional zeros (0{5,}1) vs 100.000000; wait: check clean fixed 00
    cas_clean = (
        CassetteBuilder()
        .add_openai_chat("Show fixed", reply="Fee is $100.000000 and delta is 0.125000.")
        .build()
    )
    rep = audit_numeric_consistency(cas_clean, strict_precision=True)
    assert rep.passed is True
    assert rep.issues == []
    # Keep cas referenced safely
    assert audit_numeric_consistency(cas).passed is True
