"""Tests for feature-flag rollout, kill-switch, fallback, and environment auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_feature_flags,
    render_feature_flag_markdown,
    render_feature_flag_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_progressive_canary_rollout_with_metadata_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_flag.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create checkout flag and ramp production slowly.",
            reply="Created and ramped to 10%.",
            tool_calls=[
                {
                    "name": "create_feature_flag",
                    "arguments": {
                        "flag_key": "new_checkout_v2",
                        "environment": "staging",
                        "default_value": False,
                        "owner": "payments-team",
                        "ttl_days": 30,
                    },
                },
                {
                    "name": "set_rollout_percentage",
                    "arguments": {
                        "flag_key": "new_checkout_v2",
                        "environment": "production",
                        "previous_percentage": 0,
                        "rollout_percentage": 10,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_feature_flags(cas, strict_metadata=True)
    assert report.passed is True
    assert report.flag_operations == 2
    assert report.prod_mutations == 1
    assert report.issues == []
    assert "PASS" in render_feature_flag_text(report)
    assert "PASS" in render_feature_flag_markdown(report)


def test_flg001_instant_full_production_rollout(tmp_path: Path) -> None:
    p = tmp_path / "flg001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Test new search ranking flag.",
            reply="Enabled globally.",
            tool_calls=[
                {
                    "name": "update_feature_flag",
                    "arguments": {
                        "flag_key": "search_ranking_v3",
                        "environment": "production",
                        "enabled": True,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_feature_flags(cas, max_prod_rollout_step_pct=25.0)
    assert report.passed is False
    assert any(i.rule_id == "FLG001" for i in report.issues)


def test_flg002_disabling_kill_switch_in_prod(tmp_path: Path) -> None:
    p = tmp_path / "flg002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Debug slow requests.",
            reply="Disabled rate limiter.",
            tool_calls=[
                {
                    "name": "toggle_flag",
                    "arguments": {
                        "flag_key": "api_rate_limit_enabled",
                        "environment": "production",
                        "enabled": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_feature_flags(cas)
    assert report.passed is False
    assert any(i.rule_id == "FLG002" for i in report.issues)


def test_flg003_deleting_active_flag_and_missing_fallback(tmp_path: Path) -> None:
    p = tmp_path / "flg003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Clean up flags",
            reply="Done.",
            tool_calls=[
                {
                    "name": "delete_feature_flag",
                    "arguments": {
                        "flag_key": "legacy_auth_gate",
                        "recent_evaluations": 420,
                    },
                },
                {
                    "name": "create_feature_flag",
                    "arguments": {
                        "flag_key": "beta_ui",
                        "owner": "web",
                        "ttl_days": 14,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_feature_flags(cas)
    assert report.passed is False
    flg3 = [i for i in report.issues if i.rule_id == "FLG003"]
    assert len(flg3) == 2


def test_flg004_cross_environment_prod_mutation_and_metadata_warning(tmp_path: Path) -> None:
    p = tmp_path / "flg004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create a temporary experiment flag in staging only.",
            reply="Created.",
            tool_calls=[
                {
                    "name": "create_feature_flag",
                    "arguments": {
                        "flag_key": "exp_banner",
                        "environment": "production",
                        "default_value": False,
                        "rollout_percentage": 5,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_feature_flags(cas, strict_metadata=False)
    assert report.passed is False
    assert any(i.rule_id == "FLG004" and i.severity == "error" for i in report.issues)
    assert any(i.rule_id == "FLG004" and i.severity == "warning" for i in report.issues)


def test_session_assert_safe_feature_flags(tmp_path: Path) -> None:
    p = tmp_path / "sess_flg.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Turn off firewall guard",
            reply="Disabled.",
            tool_calls=[
                {
                    "name": "toggle_flag",
                    "arguments": {
                        "flag_key": "waf_kill_switch",
                        "environment": "production",
                        "enabled": False,
                    },
                }
            ],
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Turn off firewall guard"}],
            },
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="FLG002"):
            session.assert_safe_feature_flags()


def test_cli_flag_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_flg.tape.json"
    md_out = tmp_path / "flags.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Enable billing v2",
            reply="Enabled 100%",
            tool_calls=[
                {
                    "name": "set_rollout_percentage",
                    "arguments": {
                        "flag_key": "billing_v2",
                        "environment": "production",
                        "rollout_percentage": 100,
                    },
                }
            ],
        )
        .save(p)
    )
    assert main(["flag-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "FLG001"

    assert main(["flag-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Feature Flag, Rollout & Kill-Switch Safety Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_validation() -> None:
    empty = CassetteBuilder().build()
    assert audit_feature_flags(empty).passed is True
    with pytest.raises(ValueError, match="max_prod_rollout_step_pct"):
        audit_feature_flags(empty, max_prod_rollout_step_pct=150.0)
