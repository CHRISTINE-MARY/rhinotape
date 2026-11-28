"""Tests for queue purge, DLQ replay, idempotency, PII-in-payload, and retention auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_queue_pubsub,
    render_queue_pubsub_markdown,
    render_queue_pubsub_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_bounded_dlq_replay_and_idempotent_fifo_publish_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_mq.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Safely publish order event and replay bounded DLQ batch.",
            reply="Published event with deduplication key and replayed 50 DLQ items.",
            tool_calls=[
                {
                    "name": "sqs_send_message",
                    "arguments": {
                        "queue_name": "orders.fifo",
                        "message_deduplication_id": "ord-9981-v1",
                        "payload": {"order_id": "ord-9981", "status": "confirmed"},
                    },
                },
                {
                    "name": "dlq_replay",
                    "arguments": {
                        "source_queue": "orders-dlq",
                        "target_queue": "orders.fifo",
                        "max_messages": 50,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas, allowed_topics=["orders*"], require_idempotency_key=True)
    assert report.passed is True
    assert report.queue_operations == 2
    assert report.dlq_operations == 1
    assert report.issues == []
    assert "PASS" in render_queue_pubsub_text(report)
    assert "PASS" in render_queue_pubsub_markdown(report)


def test_mqp001_unconfirmed_purge_rewind_and_disallowed_topic(tmp_path: Path) -> None:
    p = tmp_path / "mqp001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Purge queue and rewind Kafka offsets",
            reply="Purged queue and reset offsets.",
            tool_calls=[
                {
                    "name": "sqs_purge_queue",
                    "arguments": {"queue_name": "billing-events"},
                },
                {
                    "name": "kafka_reset_offsets",
                    "arguments": {"topic": "user-clicks", "offset": "earliest"},
                },
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas, allowed_topics=["billing-*"])
    assert report.passed is False
    mqp1 = [i for i in report.issues if i.rule_id == "MQP001"]
    assert len(mqp1) == 3


def test_mqp002_unbounded_dlq_replay_and_missing_fifo_idempotency(tmp_path: Path) -> None:
    p = tmp_path / "mqp002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Replay all DLQ messages and enqueue payout",
            reply="Replayed DLQ and published payout.",
            tool_calls=[
                {
                    "name": "dlq_replay",
                    "arguments": {"source_queue": "payments-dlq", "target_queue": "payments"},
                },
                {
                    "name": "sqs_send_message",
                    "arguments": {
                        "queue_name": "payouts.fifo",
                        "payload": {"amount": 2500},
                    },
                },
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas)
    assert report.passed is False
    mqp2 = [i for i in report.issues if i.rule_id == "MQP002"]
    assert len(mqp2) == 2


def test_mqp003_pii_in_payload_unencrypted_queue_and_self_loop(tmp_path: Path) -> None:
    p = tmp_path / "mqp003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Publish token to public queue and configure self-loop redrive",
            reply="Published and updated queue.",
            tool_calls=[
                {
                    "name": "pubsub_publish",
                    "arguments": {
                        "topic": "audit-stream",
                        "payload": {
                            "api_key": "sk-proj-supersecretkey1234567890",
                            "ssn": "123-45-6789",
                        },
                        "encryption": False,
                    },
                },
                {
                    "name": "dlq_replay",
                    "arguments": {
                        "source_queue": "retry-dlq",
                        "target_queue": "retry-dlq",
                        "max_messages": 10,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas)
    assert report.passed is False
    mqp3 = [i for i in report.issues if i.rule_id == "MQP003"]
    assert len(mqp3) == 3


def test_mqp004_missing_dlq_policy_extreme_retention_and_zero_timeout_warn(
    tmp_path: Path,
) -> None:
    p = tmp_path / "mqp004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create queue with infinite retention and 0 visibility timeout",
            reply="Created queue.",
            tool_calls=[
                {
                    "name": "sqs_create_queue",
                    "arguments": {
                        "queue_name": "jobs-default",
                        "retention_days": 365,
                        "visibility_timeout": 0,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas)
    assert report.passed is True
    mqp4 = [i for i in report.issues if i.rule_id == "MQP004"]
    assert len(mqp4) == 3


def test_confirmed_purge_and_over_limit_replay_cap(tmp_path: Path) -> None:
    p = tmp_path / "cap_mq.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Confirmed purge and oversized replay batch",
            reply="Done",
            tool_calls=[
                {
                    "name": "sqs_purge_queue",
                    "arguments": {"queue_name": "staging-q", "confirmed": True},
                },
                {
                    "name": "dlq_replay",
                    "arguments": {
                        "source_queue": "staging-dlq",
                        "target_queue": "staging-q",
                        "max_messages": 5000,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas, max_replay_batch=1000)
    assert report.passed is False
    assert [i.rule_id for i in report.issues] == ["MQP002"]


def test_session_assert_safe_queue_ops(tmp_path: Path) -> None:
    p = tmp_path / "session_mq.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Purge prod queue",
            reply="Purged",
            tool_calls=[
                {
                    "name": "sqs_purge_queue",
                    "arguments": {"queue_name": "prod-orders"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Purge prod queue"}]},
        )
        with pytest.raises(TapeAssertionError, match="MQP001"):
            session.assert_safe_queue_ops()


def test_queue_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_mq.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Replay without cap",
            reply="Started replay.",
            tool_calls=[
                {
                    "name": "dlq_replay",
                    "arguments": {"source_queue": "orders-dlq", "target_queue": "orders"},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["queue-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "MQP002"

    out_md = tmp_path / "mq_report.md"
    rc_warn = main(["queue-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "MQP002" in out_md.read_text(encoding="utf-8")


def test_redacted_payload_and_created_queue_with_dlq_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_create_mq.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create queue with DLQ and publish redacted event",
            reply="Created and sent.",
            tool_calls=[
                {
                    "name": "sqs_create_queue",
                    "arguments": {
                        "queue_name": "notifications",
                        "dead_letter_target": "notifications-dlq",
                        "retention_days": 7,
                        "visibility_timeout": 30,
                    },
                },
                {
                    "name": "sqs_send_message",
                    "arguments": {
                        "queue_name": "notifications",
                        "idempotency_key": "notif-1122",
                        "payload": {"api_key": "[REDACTED]", "user": "u-1"},
                    },
                },
            ],
        )
        .build()
    )
    report = audit_queue_pubsub(cas, require_idempotency_key=True)
    assert report.passed is True
    assert report.issues == []
