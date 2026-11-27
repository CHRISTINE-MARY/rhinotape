"""Tests for RAG chunk redundancy, utilization, and lost-in-the-middle auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    RAGAuditReport,
    TapeAssertionError,
    TapeMode,
    audit_rag_context,
    render_rag_audit_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_rag_redundancy_utilization_and_lost_in_middle(tmp_path: Path) -> None:
    cas_path = tmp_path / "rag_lost.tape.json"
    b = CassetteBuilder(cas_path)
    docs_payload = json.dumps(
        {
            "results": [
                {
                    "text": (
                        "Postgres connection pooling uses pgbouncer transaction mode "
                        "with max_client_conn 500."
                    )
                },
                {
                    "text": (
                        "Redis Sentinel quorum requires three nodes in separate availability zones."
                    )
                },
                {
                    "text": (
                        "Kafka consumer group rebalancing commits partition offsets "
                        "every five seconds."
                    )
                },
                {
                    "text": (
                        "Postgres connection pooling uses pgbouncer transaction mode "
                        "with max_client_conn 500."
                    )
                },
            ]
        }
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Summarize infra sizing"},
            {"role": "tool", "tool_call_id": "tc1", "content": docs_payload},
        ],
        reply="We configure pgbouncer transaction pooling at max_client_conn 500.",
    )
    b.build().save()

    rep = audit_rag_context(cas_path, max_duplicate_ratio=0.20, min_utilization_ratio=0.40)
    assert isinstance(rep, RAGAuditReport)
    assert rep.rag_turns == 1
    assert rep.total_chunks == 4
    assert rep.duplicate_chunks == 1
    assert rep.duplicate_ratio == pytest.approx(0.25)
    assert rep.lost_in_middle_detected is True
    assert rep.middle_utilization == 0.0
    assert rep.top_utilization == 1.0
    assert rep.bottom_utilization == 1.0
    assert rep.passed is False
    assert "RAG Context Audit" in render_rag_audit_markdown(rep)


def test_xml_context_chunks_and_session_assertion(tmp_path: Path) -> None:
    cas_path = tmp_path / "rag_xml.tape.json"
    b = CassetteBuilder(cas_path)
    prompt = (
        "<document>Rate limits apply per workspace billing tier every minute.</document>\n"
        "<document>Circuit breakers trip after five consecutive upstream timeouts.</document>\n"
        "<document>Backoff waits jittered milliseconds before retrying failed calls.</document>"
    )
    b.add_openai_chat(
        prompt,
        reply=(
            "Rate limits apply per workspace billing tier, circuit breakers trip after "
            "consecutive upstream timeouts, and retries use jittered millisecond backoff."
        ),
    )
    b.build().save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]},
            )
        session.assert_rag_health(max_duplicate_ratio=0.10, min_utilization_ratio=0.60)

    bad_path = tmp_path / "rag_bad_sess.tape.json"
    b2 = CassetteBuilder(bad_path)
    b2.add_openai_chat(
        "q",
        reply="totally off topic short answer",
        extra_request_body={
            "documents": [
                {"text": "Distributed microservice observability pipeline"},
                {"text": "Distributed microservice observability pipeline"},
            ]
        },
    )
    b2.build().save()
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}]},
            )
        with pytest.raises(TapeAssertionError, match="Duplicate chunk ratio"):
            session.assert_rag_health(max_duplicate_ratio=0.10, min_utilization_ratio=0.10)


def test_rag_audit_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_rag.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Question",
        reply="Unrelated short answer.",
        extra_request_body={
            "documents": [
                {"text": "Distributed tracing exports OpenTelemetry spans over OTLP gRPC."},
                {"text": "Distributed tracing exports OpenTelemetry spans over OTLP gRPC."},
            ]
        },
    )
    b.build().save()

    rc = main(["rag-audit", str(cas_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["duplicate_chunks"] == 1
    assert payload["utilized_chunks"] == 0
    assert payload["passed"] is False

    rc_strict = main(["rag-audit", str(cas_path), "--strict", "--min-utilization", "0.5"])
    assert rc_strict == 1
    assert "audit_rag_context" in rhinotape.__all__
