"""Tests for Wave 15 keyed deterministic format-preserving PII pseudonymizer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Pseudonymizer,
    TapeError,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.pseudonymize import PII_UUID_RE
from rhinotape.scrubbing import (
    PII_CREDIT_CARD,
    PII_EMAIL,
    PII_IPV4,
    PII_JWT,
    PII_PHONE,
    PII_SSN,
)


def _luhn_valid(number_str: str) -> bool:
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13:
        return False
    checksum = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = d * 2
            checksum += doubled - 9 if doubled > 9 else doubled
        else:
            checksum += d
    return checksum % 10 == 0


def test_pseudonymizer_determinism_format_preservation_and_luhn() -> None:
    sample_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiYWxpY2UifQ.secretSignature99"
    sample_uuid = "123e4567-e89b-12d3-a456-426614174000"
    raw = (
        f"Email Alice@example.com or alice@example.com, "
        f"phone +1-415-555-9876, ssn 123-45-6789, "
        f"card 4532-0151-1283-0366, ip 10.24.88.7, "
        f"jwt {sample_jwt}, uuid {sample_uuid}."
    )

    p1 = Pseudonymizer("salt-alpha")
    p2 = Pseudonymizer("salt-alpha")
    p_diff = Pseudonymizer("salt-beta")

    out1, count1 = p1.pseudonymize_text(raw)
    out2, count2 = p2.pseudonymize_text(raw)
    out_diff, _ = p_diff.pseudonymize_text(raw)

    assert count1 == 8 and count2 == 8
    assert out1 == out2
    assert out1 != out_diff

    # Case-insensitive email mapping ensures referential consistency
    emails = PII_EMAIL.findall(out1)
    assert len(emails) == 2 and emails[0] == emails[1] and emails[0].endswith("@example.invalid")

    assert len(PII_PHONE.findall(out1)) == 1 and "+1-202-555-01" in out1
    assert len(PII_SSN.findall(out1)) == 1 and "900-00-" in out1
    cards = PII_CREDIT_CARD.findall(out1)
    assert len(cards) == 1 and _luhn_valid(cards[0])
    ips = PII_IPV4.findall(out1)
    assert len(ips) == 1 and ips[0].startswith("198.51.100.")
    assert len(PII_JWT.findall(out1)) == 1 and ".pseudo" not in out1
    uuids = PII_UUID_RE.findall(out1)
    assert len(uuids) == 1 and re.match(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-5[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", uuids[0]
    )

    # Original PII gone
    for orig in (
        "alice@example.com",
        "415-555-9876",
        "123-45-6789",
        "4532-0151",
        "10.24.88.7",
        sample_jwt,
        sample_uuid,
    ):
        assert orig.lower() not in out1.lower()


def test_pseudonymize_cassette_sse_tools_replay_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "pii_agent.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Look up customer bob@corp.com (UUID 550e8400-e29b-41d4-a716-446655440000)",
        reply="Ticket updated for bob@corp.com at 10.0.1.9.",
        tool_calls=[
            {"name": "lookup", "arguments": {"email": "bob@corp.com", "ip": "10.0.1.9"}},
        ],
    ).add_openai_chat(
        "Stream email for bob@corp.com",
        reply="Sent mail to bob@corp.com",
        stream=True,
    ).save(cas_path)

    cas = Cassette.load(cas_path)
    p = Pseudonymizer("test-salt")
    updated, count = p.pseudonymize_cassette(cas, rehash=True)
    assert count >= 6
    updated.save()

    reloaded = Cassette.load(cas_path)
    assert "bob@corp.com" not in json.dumps(reloaded.interactions[0].request.body)
    assert "bob@corp.com" not in reloaded.interactions[0].llm.text
    pseudo_email = reloaded.interactions[0].llm.tool_calls[0].arguments["email"]
    assert pseudo_email.endswith("@example.invalid")
    # Same pseudonym across calls & turns!
    assert pseudo_email in reloaded.interactions[1].llm.text

    # Rehashed pseudonymized cassette replays cleanly offline with the pseudonymized request!
    req_prompt = reloaded.interactions[0].request.body["messages"][0]["content"]
    with tape(cas_path, mode="replay"):
        with httpx.Client() as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": req_prompt}]},
            )
            assert resp.status_code == 200
            assert pseudo_email in resp.json()["choices"][0]["message"]["content"]

    # CLI test with env salt + --categories + --dry-run + --json
    cli_cas = tmp_path / "cli.tape.json"
    CassetteBuilder(cli_cas).add_openai_chat(
        "Reach carol@example.org on 10.9.8.7",
        reply="Okay carol@example.org",
    ).save(cli_cas)
    monkeypatch.setenv("RHINOTAPE_PSEUDO_SALT", "cli-secret-salt")

    assert (
        cli_main(["pseudonymize", str(cli_cas), "--categories", "email", "--dry-run", "--json"])
        == 0
    )
    dry_res: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert dry_res["total_replacements"] >= 2
    assert "carol@example.org" in cli_cas.read_text(encoding="utf-8")

    assert cli_main(["pseudonymize", str(cli_cas), "--categories", "email"]) == 0
    assert "carol@example.org" not in cli_cas.read_text(encoding="utf-8")
    assert "10.9.8.7" in cli_cas.read_text(encoding="utf-8")

    # Errors: missing/empty salt, invalid category
    monkeypatch.delenv("RHINOTAPE_PSEUDO_SALT", raising=False)
    with pytest.raises(TapeError):
        Pseudonymizer()
    with pytest.raises(ValueError):
        Pseudonymizer("k", categories=("bogus",))
