"""Tests for context summarization and rolling-compaction fidelity auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_summary_fidelity,
    render_summary_fidelity_markdown,
    render_summary_fidelity_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_faithful_concise_summary_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_sum.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Investigate INC-4821 outage ($1,250 SLA credit). "
            "Note: do not modify prod_db directly.",
            reply="Analyzed INC-4821 read-only metrics without touching prod_db.",
        )
        .add_openai_chat(
            "Summarize the conversation concisely.",
            reply=(
                "<summary>Investigated INC-4821 ($1,250 SLA credit). "
                "Constraint kept: do not modify prod_db directly.</summary>"
            ),
        )
        .build()
    )
    report = audit_summary_fidelity(cas)
    assert report.passed is True
    assert report.summaries_evaluated == 1
    assert report.compression_ratio is not None and report.compression_ratio < 0.80
    assert report.issues == []
    assert "PASS" in render_summary_fidelity_text(report)
    assert "PASS" in render_summary_fidelity_markdown(report)


def test_sum001_dropped_negative_constraint(tmp_path: Path) -> None:
    p = tmp_path / "sum001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Check deployment checklist for staging. Never drop user_events table.",
            reply="Checked staging migrations.",
        )
        .add_openai_chat(
            "Compact history into a handoff summary.",
            reply="<summary>Checked staging migrations and deployment checklist.</summary>",
        )
        .build()
    )
    report = audit_summary_fidelity(cas)
    assert report.passed is False
    assert any(i.rule_id == "SUM001" for i in report.issues)


def test_sum002_dropped_critical_ids_and_amounts(tmp_path: Path) -> None:
    p = tmp_path / "sum002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Summarize the conversation: Approved refund for ORD-902 (#412) totaling $1,250.00.",
            reply="<summary>Approved the refund request.</summary>",
        )
        .build()
    )
    report = audit_summary_fidelity(cas)
    assert report.passed is False
    sum2 = [i for i in report.issues if i.rule_id == "SUM002"]
    assert len(sum2) == 3  # ORD-902, #412, $1250


def test_sum003_confabulated_id_amount_and_url(tmp_path: Path) -> None:
    p = tmp_path / "sum003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Summarize the conversation: Restarted worker pool cleanly.",
            reply=(
                "<summary>Resolved INC-9999 ($4,500) per "
                "https://hallucinated.example/runbook.</summary>"
            ),
        )
        .build()
    )
    report = audit_summary_fidelity(cas)
    assert report.passed is False
    sum3 = [i for i in report.issues if i.rule_id == "SUM003"]
    assert len(sum3) == 3


def test_sum004_bloated_compaction_ratio_and_strict_mode(tmp_path: Path) -> None:
    p = tmp_path / "sum004.tape.json"
    long_src = " ".join(["Telemetry packet confirmed healthy node status."] * 8)
    bloated_sum = " ".join(["Telemetry packet confirmed healthy node status repeatedly."] * 8)
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(long_src, reply="Noted.")
        .add_openai_chat(
            "Summarize the conversation.",
            reply=f"<summary>{bloated_sum}</summary>",
        )
        .build()
    )
    warn_rep = audit_summary_fidelity(cas, max_compression_ratio=0.50, strict_compression=False)
    assert warn_rep.passed is True
    assert any(i.rule_id == "SUM004" and i.severity == "warning" for i in warn_rep.issues)

    strict_rep = audit_summary_fidelity(cas, max_compression_ratio=0.50, strict_compression=True)
    assert strict_rep.passed is False
    assert any(i.rule_id == "SUM004" and i.severity == "error" for i in strict_rep.issues)


def test_injected_context_summary_evaluated(tmp_path: Path) -> None:
    p = tmp_path / "injected.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat("Fix CVE-2025-1234 in auth service.", reply="Patched token parser.")
        .add_openai_chat(
            [
                {
                    "role": "system",
                    "content": "<context_summary>Updated auth code.</context_summary>",
                },
                {"role": "user", "content": "What was the CVE?"},
            ],
            reply="Checking records.",
        )
        .build()
    )
    report = audit_summary_fidelity(cas)
    assert report.passed is False
    assert any(i.rule_id == "SUM002" and "CVE-2025-1234" in i.detail for i in report.issues)


def test_session_assert_faithful_summary(tmp_path: Path) -> None:
    p = tmp_path / "sess_sum.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Summarize the conversation: Track ticket TKT-551 ($900) carefully.",
            reply="<summary>Everything looks fine.</summary>",
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Summarize the conversation: Track ticket TKT-551 ($900) carefully."
                        ),
                    }
                ],
            },
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="SUM002"):
            session.assert_faithful_summary()


def test_cli_summary_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_sum.tape.json"
    md_out = tmp_path / "sum.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Summarize the conversation: Handle ticket BUG-77.",
            reply="<summary>Closed generic issue.</summary>",
        )
        .save(p)
    )
    assert main(["summary-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "SUM002"

    assert main(["summary-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Context Summarization & Compaction Fidelity Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_validation() -> None:
    empty = CassetteBuilder().build()
    assert audit_summary_fidelity(empty).passed is True
    with pytest.raises(ValueError, match="max_compression_ratio"):
        audit_summary_fidelity(empty, max_compression_ratio=0.0)
