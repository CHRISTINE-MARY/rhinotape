"""Tests for Wave 13 declarative governance, budget, compliance, and security policy engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    CassetteBuilder,
    PolicyReport,
    PolicyViolation,
    TapeNotFoundError,
    evaluate_policy,
    load_policy,
    render_policy_markdown,
    render_policy_sarif,
    render_policy_text,
)
from rhinotape.cli import main as cli_main


def test_policy_engine_rules_encryption_signatures_pii_secrets_and_sarif(tmp_path: Path) -> None:
    tapes_dir = tmp_path / "tapes"
    tapes_dir.mkdir()

    # Plaintext cassette violating HTTP, model, cost, PII, secret, and text rules
    CassetteBuilder(tapes_dir / "bad.tape.json").add_openai_chat(
        "My secret sk-proj-abcdefghijklmnopqrstuvwxyz123456 email alice@example.com",
        reply="Password reset sent.",
        model="gpt-3.5-turbo-0301",
        input_tokens=5000,
        output_tokens=2000,
        latency_ms=250.0,
        url="http://api.openai.com/v1/chat/completions",
    ).add_openai_chat(
        "expensive call",
        reply="ok",
        model="gpt-4o",
        input_tokens=5000,
        output_tokens=2000,
    ).save(tapes_dir / "bad.tape.json")

    # Encrypted + signed compliant cassette under excluded pattern + compliant dir
    enc_dir = tmp_path / "compliant"
    enc_dir.mkdir()
    ok_cas = (
        CassetteBuilder(enc_dir / "ok.tape.json.enc")
        .add_openai_chat("hello", reply="world", model="gpt-4o", latency_ms=20.0)
        .build()
        .sign("pol-sig")
    )
    ok_cas.save(encryption_key="pol-enc")

    policy_toml = tmp_path / "policy.toml"
    policy_toml.write_text(
        """
name = "enterprise-guard"
allowed_providers = ["anthropic"]
forbidden_models = ["gpt-3.5*"]
forbid_deprecated_models = true
max_call_cost_usd = 0.0001
max_call_tokens = 100
max_call_latency_ms = 50.0
require_encryption = true
require_signature = true
forbid_pii = ["email"]
forbid_secrets = true
forbid_insecure_http = true
forbid_prompt_patterns = ["alice@"]
forbid_output_patterns = ["Password"]

[rule_severities]
POL003 = "warning"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    loaded = load_policy(policy_toml)
    assert loaded["name"] == "enterprise-guard"

    rep = evaluate_policy(tapes_dir, policy_toml)
    assert isinstance(rep, PolicyReport)
    assert rep.passed is False
    assert rep.cassettes_checked == 1
    assert all(isinstance(v, PolicyViolation) for v in rep.violations)
    rule_ids = {v.rule_id for v in rep.violations}
    assert {
        "POL001",
        "POL002",
        "POL003",
        "POL004",
        "POL005",
        "POL006",
        "POL008",
        "POL009",
        "POL010",
        "POL012",
        "POL013",
        "POL014",
        "POL015",
    } <= rule_ids
    assert any(v.rule_id == "POL003" and v.severity == "warning" for v in rep.violations)

    text_out = render_policy_text(rep)
    md_out = render_policy_markdown(rep)
    sarif_doc: dict[str, Any] = json.loads(render_policy_sarif(rep))
    assert "FAIL" in text_out
    assert "### rhinotape Policy: enterprise-guard" in md_out
    assert sarif_doc["version"] == "2.1.0"
    assert len(sarif_doc["runs"][0]["results"]) == len(rep.violations)

    # Compliant encrypted+signed folder passes strict security+provider policy
    strict_policy = {
        "name": "strict-ok",
        "allowed_providers": ["openai"],
        "require_encryption": True,
        "require_signature": True,
        "forbid_pii": True,
        "forbid_secrets": True,
        "forbid_insecure_http": True,
        "max_calls_per_cassette": 2,
    }
    ok_rep = evaluate_policy(
        enc_dir,
        strict_policy,
        encryption_key="pol-enc",
        signing_key="pol-sig",
    )
    assert ok_rep.passed is True
    assert ok_rep.error_count == 0
    assert ok_rep.to_dict()["passed"] is True

    # CLI execution (fail vs pass + output file + validation)
    sarif_out = tmp_path / "policy.sarif"
    assert (
        cli_main(
            [
                "policy",
                str(tapes_dir),
                "--config",
                str(policy_toml),
                "--format",
                "sarif",
                "-o",
                str(sarif_out),
            ]
        )
        == 1
    )
    assert sarif_out.is_file()

    strict_json = tmp_path / "strict.json"
    strict_json.write_text(json.dumps(strict_policy), encoding="utf-8")
    assert (
        cli_main(
            [
                "policy",
                str(enc_dir),
                "--config",
                str(strict_json),
                "--encryption-key",
                "pol-enc",
                "--signing-key",
                "pol-sig",
                "--format",
                "json",
            ]
        )
        == 0
    )

    with pytest.raises(TapeNotFoundError):
        load_policy(tmp_path / "missing.toml")
    with pytest.raises(ValueError):
        load_policy({"unknown_key": 1})
