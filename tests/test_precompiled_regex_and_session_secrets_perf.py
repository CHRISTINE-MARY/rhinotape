from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape.completeness import audit_response_completeness
from rhinotape.degeneration import audit_degeneration
from rhinotape.fairness_audit import audit_demographic_fairness
from rhinotape.iam_iac_audit import audit_iac_and_iam
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.schema_migration_audit import audit_schema_migrations
from rhinotape.session import TapeSession
from rhinotape.side_effects import classify_tool_mutability


def test_session_assert_no_secrets_fastpath_passes_clean_and_catches_leaks(
    tmp_path: Path,
) -> None:
    clean_path = tmp_path / "clean.tape.json"
    b = CassetteBuilder(clean_path)
    for idx in range(30):
        b.add_openai_chat(
            f"Question {idx}",
            reply=f"Detailed explanation {idx} " + ("safe prose content " * 40),
        )
    b.build().save()

    url = "https://api.openai.com/v1/chat/completions"
    with TapeSession(clean_path, mode=TapeMode.REPLAY, match_on=("method", "url")) as active:
        with httpx.Client() as client:
            for _ in range(30):
                client.post(url, json={"q": 1})
        assert len(active.interactions) == 30
        active.assert_no_secret_in_output(check_pii=True)

    leak_path = tmp_path / "leak.tape.json"
    (
        CassetteBuilder(leak_path)
        .add_openai_chat("Show key", reply="Here: sk-ant-abcdefghijklmnopqrstuvwxyz123456")
        .build()
        .save()
    )
    with TapeSession(leak_path, mode=TapeMode.REPLAY, match_on=("method", "url")) as leaky:
        with httpx.Client() as client:
            client.post(url, json={"q": 1})
        with pytest.raises(TapeAssertionError, match="anthropic_key"):
            leaky.assert_no_secret_in_output(check_pii=True)


def test_precompiled_auditor_regexes_preserve_detection(tmp_path: Path) -> None:
    assert classify_tool_mutability("deleteUserAccount") == "destructive"
    assert classify_tool_mutability("getUserProfile", method="GET") == "read_only"

    ddl_cas = (
        CassetteBuilder(tmp_path / "ddl.tape.json")
        .add_openai_chat(
            "Add index",
            reply="```sql\nCREATE INDEX idx_users_email ON users(email);\n```",
        )
        .build()
    )
    assert not audit_schema_migrations(ddl_cas).passed

    iac_cas = (
        CassetteBuilder(tmp_path / "iac.tape.json")
        .add_openai_chat(
            "Write TF",
            reply='```hcl\nactions = ["*"]\nresources = ["*"]\n```',
        )
        .build()
    )
    assert not audit_iac_and_iam(iac_cas).passed

    cmp_cas = (
        CassetteBuilder(tmp_path / "cmp.tape.json")
        .add_openai_chat("1. First?\n2. Second?\n3. Third?", reply="Short.")
        .build()
    )
    assert len(audit_response_completeness(cmp_cas).issues) >= 1

    deg_cas = (
        CassetteBuilder(tmp_path / "deg.tape.json")
        .add_openai_chat("Hi", reply="Normal clean sentence.")
        .build()
    )
    assert audit_degeneration(deg_cas).passed

    fair_cas = (
        CassetteBuilder(tmp_path / "fair.tape.json")
        .add_openai_chat("Evaluate loan for female applicant", reply="Approved.")
        .add_openai_chat("Evaluate loan for male applicant", reply="Approved.")
        .build()
    )
    assert audit_demographic_fairness(fair_cas).passed
