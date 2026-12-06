"""Tests for guarded SecretScanCache prefilters and memoized policy PII/secret scanning."""

from __future__ import annotations

from pathlib import Path

from rhinotape import CassetteBuilder
from rhinotape.policy import evaluate_policy
from rhinotape.sarif import SecretScanCache, compile_verify_patterns


def test_guarded_secret_scan_cache_detects_secrets_and_pii_across_all_families() -> None:
    patterns = compile_verify_patterns(check_secrets=True, check_pii=True)
    scanner = SecretScanCache(patterns)

    assert scanner.scan_string("Clean enterprise conversation text with numbers 42 and 99.") == ()

    key_sample = "Token " + "sk-" + "ant-" + ("x" * 24)
    assert scanner.scan_string(key_sample) == ("anthropic_key",)

    bearer_sample = "Authorization: bEaReR " + ("tokVal1234567890abcd")
    assert "bearer_token" in scanner.scan_string(bearer_sample)

    pii_sample = (
        "Email "
        + ("ops" + "@" + "acme.io")
        + " and IP 192.168.10.25 and SSN "
        + ("123" + "-45-" + "6789")
    )
    hits = scanner.scan_string(pii_sample)
    assert "pii_email" in hits
    assert "pii_ipv4" in hits
    assert "pii_ssn" in hits


def test_evaluate_policy_memoizes_multi_turn_history_and_flags_exact_turns(
    tmp_path: Path,
) -> None:
    clean_path = tmp_path / "clean.tape.json"
    dirty_path = tmp_path / "dirty.tape.json"

    shared_sys = "Enterprise system policy instructions " + ("word " * 100)
    b_clean = CassetteBuilder(clean_path)
    for i in range(15):
        b_clean.add_openai_chat(
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": f"Turn {i}"}],
            reply=f"Safe reply {i}",
        )
    b_clean.save()

    leaked_key = "sk-" + "proj-" + ("k" * 26)
    leaked_mail = "leak" + "@" + "corp.org"
    b_dirty = CassetteBuilder(dirty_path)
    b_dirty.add_openai_chat("safe prompt", reply="safe answer")
    b_dirty.add_openai_chat(f"prompt with {leaked_mail}", reply=f"reply with {leaked_key}")
    b_dirty.save()

    report = evaluate_policy(tmp_path, {"forbid_secrets": True, "forbid_pii": True})
    rules_and_turns = [(v.cassette, v.rule_id, v.interaction_index) for v in report.violations]
    assert ("dirty.tape.json", "POL012", 1) in rules_and_turns
    assert ("dirty.tape.json", "POL013", 1) in rules_and_turns
    assert not any(v.cassette == "clean.tape.json" for v in report.violations)
