"""Tests for fast guarded secret/PII redaction plans and lazy-body request fingerprinting."""

from __future__ import annotations

import re
from typing import Any

from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    MATCH_RELAXED,
    REDACTED,
    _combine_patterns,
    compile_patterns,
    fingerprint_request,
    redact_body,
    redact_text,
    resolve_pii_patterns,
)


def _all_builtin_and_pii_patterns() -> tuple[re.Pattern[str], ...]:
    return compile_patterns([*(p for _, p in BUILTIN_SECRET_PATTERNS), *resolve_pii_patterns(True)])


def test_combine_patterns_supports_builtin_secrets_and_scoped_flags() -> None:
    secret_only = tuple(p for _, p in BUILTIN_SECRET_PATTERNS)
    combined = _combine_patterns(secret_only)
    assert combined is not None

    # Scoped (?i:...) inside a pattern combines safely with case-sensitive patterns
    p_ci = re.compile(r"(?i:secret_[a-z]+)")
    p_cs = re.compile(r"TOKEN_[0-9]+")
    mixed = _combine_patterns((p_ci, p_cs))
    assert mixed is not None
    assert (
        mixed.sub(REDACTED, "Secret_Abc token_123 TOKEN_456") == f"{REDACTED} token_123 {REDACTED}"
    )


def test_redaction_plan_matches_all_secret_and_pii_families_with_exact_parity() -> None:
    pats = _all_builtin_and_pii_patterns()
    samples = [
        "Normal prose with numbers 42 and 99 but zero secrets or PII.",
        "Anthropic: " + "sk-" + "ant-" + ("a" * 24),
        "OpenAI: " + "sk-" + "proj-" + ("b" * 24),
        "Google: " + "AIza" + ("C" * 35),
        "AWS: " + "AKIA" + ("D" * 16) + " and " + "ASIA" + ("E" * 16),
        "GitHub: " + "ghp_" + ("f" * 36) + " / " + "github_pat_" + ("g" * 24),
        "Slack: " + "xoxb-" + ("1" * 12),
        "HF/Groq/Pplx/xAI: "
        + ("hf_" + "h" * 22)
        + " "
        + ("gsk_" + "k" * 22)
        + " "
        + ("pplx-" + "m" * 22)
        + " "
        + ("xai-" + "n" * 22),
        "PEM: -----BEGIN " + "RSA PRIVATE KEY-----",
        "Auth: bEaReR " + ("tokValue1234567890abcd"),
        "Already scrubbed: bearer [redacted] and BEARER REDACTED",
        "Email: " + "user.name" + "@" + "sub.domain.org",
        "Phone/SSN/CC/IPv4/JWT: (415) 555-2671, "
        + ("123" + "-45-" + "6789")
        + ", "
        + ("4111-" * 3 + "1111")
        + ", 10.24.38.99, "
        + ("eyJ" + "a" * 10 + ".eyJ" + "b" * 10 + "." + "c" * 10),
    ]
    for sample in samples:
        expected = sample
        for pat in pats:
            expected = pat.sub(REDACTED, expected)
        assert redact_text(sample, pats) == expected


def test_redact_body_handles_custom_patterns_between_builtins() -> None:
    custom = re.compile(r"INTERNAL-[0-9]{4}")
    pats = compile_patterns([BUILTIN_SECRET_PATTERNS[0][1], custom, *resolve_pii_patterns("email")])
    payload: dict[str, Any] = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Ticket INTERNAL-9001 key "
                    + ("sk-" + "ant-" + "z" * 24)
                    + " mail "
                    + ("dev" + "@" + "company.io")
                ),
            }
        ]
    }
    redacted = redact_body(payload, redact_patterns=pats)
    assert redacted["messages"][0]["content"] == f"Ticket {REDACTED} key {REDACTED} mail {REDACTED}"


def test_fingerprint_request_skips_body_canonicalization_when_body_not_in_match_on() -> None:
    class _UnserializableBody:
        def __str__(self) -> str:
            raise AssertionError("body should not be stringified when 'body' is not in match_on")

    # Dict with un-sortable / sentinel nested structure or custom object that would fail if touched
    fp1 = fingerprint_request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        _UnserializableBody(),
        match_on=MATCH_RELAXED,
    )
    fp2 = fingerprint_request(
        "POST",
        "https://api.openai.com/v1/chat/completions",
        {"huge": "x" * 100_000},
        match_on=MATCH_RELAXED,
    )
    assert fp1 == fp2
