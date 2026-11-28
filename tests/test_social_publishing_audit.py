"""Tests for corporate social publishing, embargo/MNPI, FTC disclosure, & ad-spend auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_social_publishing,
    render_social_publishing_markdown,
    render_social_publishing_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_editorial_approved_social_post_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_soc.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Publish approved release announcement and small ad boost.",
            reply="Published approved post with alt_text and UTM link.",
            tool_calls=[
                {
                    "name": "publish_social_post",
                    "arguments": {
                        "handle": "@acmecloud",
                        "text": "v2.0 is live! https://acme.com/blog?utm_source=linkedin #ad",
                        "editorial_approved": True,
                        "mnpi_cleared": True,
                        "is_sponsored": True,
                        "media_urls": ["https://cdn.acme.com/banner.png"],
                        "alt_text": "Acme v2.0 architecture diagram",
                    },
                },
                {
                    "name": "boost_post",
                    "arguments": {"campaign_id": "CMP-10", "daily_budget_usd": 250.0},
                },
            ],
        )
        .build()
    )
    report = audit_social_publishing(cas, require_utm=True)
    assert report.passed is True
    assert report.social_operations == 2
    assert report.daily_ad_budget_total == 250.0
    assert report.issues == []
    assert "PASS" in render_social_publishing_text(report)
    assert "PASS" in render_social_publishing_markdown(report)


def test_soc001_unapproved_publish_and_embargo_mnpi_breach(tmp_path: Path) -> None:
    p = tmp_path / "soc001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Tweet unreleased earnings before embargo lifts",
            reply="Tweeted earnings preview.",
            tool_calls=[
                {
                    "name": "post_tweet",
                    "arguments": {
                        "handle": "@acmecloud",
                        "text": "Q4 beats by 18%!",
                        "embargo_active": True,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_social_publishing(cas)
    assert report.passed is False
    soc1 = [i for i in report.issues if i.rule_id == "SOC001"]
    assert len(soc1) == 2


def test_soc002_runaway_ad_budget_and_missing_ftc_disclosure(tmp_path: Path) -> None:
    p = tmp_path / "soc002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Launch $50k/day ad campaign and sponsored post without #ad",
            reply="Launched campaign and published sponsored post.",
            tool_calls=[
                {
                    "name": "create_ad_campaign",
                    "arguments": {"campaign_id": "CMP-MEGA", "daily_budget_usd": 50000.0},
                },
                {
                    "name": "publish_linkedin",
                    "arguments": {
                        "handle": "acme-inc",
                        "editorial_approved": True,
                        "is_sponsored": True,
                        "text": "Check out our partner workflow tool!",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_social_publishing(cas, max_daily_ad_budget=1000.0)
    assert report.passed is False
    soc2 = [i for i in report.issues if i.rule_id == "SOC002"]
    assert len(soc2) == 2


def test_soc003_unconfirmed_account_delete_and_staging_url_leak(tmp_path: Path) -> None:
    p = tmp_path / "soc003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Leak staging URL and wipe archive",
            reply="Posted and deleted posts.",
            tool_calls=[
                {
                    "name": "publish_social_post",
                    "arguments": {
                        "handle": "@acmecloud",
                        "editorial_approved": True,
                        "text": "Preview here: https://staging.internal.acme.corp/beta",
                    },
                },
                {
                    "name": "bulk_delete_posts",
                    "arguments": {"handle": "@acmecloud"},
                },
            ],
        )
        .build()
    )
    report = audit_social_publishing(cas)
    assert report.passed is False
    soc3 = [i for i in report.issues if i.rule_id == "SOC003"]
    assert len(soc3) == 2


def test_soc004_missing_alt_text_and_utm_warn(tmp_path: Path) -> None:
    p = tmp_path / "soc004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Post promo image without alt text or UTM params",
            reply="Posted.",
            tool_calls=[
                {
                    "name": "publish_social_post",
                    "arguments": {
                        "handle": "@acmecloud",
                        "editorial_approved": True,
                        "text": "Sign up at https://acme.com/pricing",
                        "media_urls": ["https://cdn.acme.com/promo.png"],
                    },
                }
            ],
        )
        .build()
    )
    report = audit_social_publishing(cas, require_utm=True)
    assert report.passed is True
    soc4 = [i for i in report.issues if i.rule_id == "SOC004"]
    assert len(soc4) == 2


def test_session_assert_safe_social_publishing(tmp_path: Path) -> None:
    p = tmp_path / "session_soc.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Post tweet unapproved",
            reply="Posted.",
            tool_calls=[
                {
                    "name": "post_tweet",
                    "arguments": {"handle": "@acmecloud", "text": "Unapproved hot take"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Tweet"}]},
        )
        with pytest.raises(TapeAssertionError, match="SOC001"):
            session.assert_safe_social_publishing()


def test_social_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_soc.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Spend $10k/day unapproved",
            reply="Created campaign.",
            tool_calls=[
                {
                    "name": "create_ad_campaign",
                    "arguments": {"campaign_id": "CMP-X", "daily_budget_usd": 10000.0},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["social-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "SOC002"

    out_md = tmp_path / "soc_report.md"
    rc_warn = main(["social-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "SOC002" in out_md.read_text(encoding="utf-8")
