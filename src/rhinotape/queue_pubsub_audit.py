"""Queue purge, DLQ replay safety, idempotency, PII-in-payload, and retention auditor."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape._audit_core import (
    cassette_target_label,
    execute_audit_cli,
    first_int,
    iter_interaction_tool_payloads,
    load_audit_cassettes,
    render_audit_markdown_summary,
    render_audit_text_summary,
    split_csv,
)
from rhinotape.cassette import Cassette
from rhinotape.models import Interaction

__all__ = [
    "QueuePubSubIssue",
    "QueuePubSubReport",
    "audit_queue_pubsub",
    "render_queue_pubsub_markdown",
    "render_queue_pubsub_text",
]

_QUEUE_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:sqs|kafka|rabbitmq|amqp|pubsub|nats|redis_stream|"
    r"queue|topic|subscription|dlq|dead_letter|redrive|consumer_group|"
    r"offset|publish_event|enqueue|produce)(?:$|_)"
)
_PURGE_TOOL_RE = re.compile(
    r"(?i)(?:purge|clear_queue|truncate_topic|flush_queue|delete_queue|delete_topic|delete_stream)"
)
_REWIND_TOOL_RE = re.compile(r"(?i)(?:rewind|seek_to_beginning|reset_offset|reset_consumer)")
_REPLAY_DLQ_TOOL_RE = re.compile(r"(?i)(?:replay|redrive|requeue|drain_dlq)")
_PUBLISH_TOOL_RE = re.compile(
    r"(?i)(?:publish|send_message|send_batch|produce|enqueue|xadd|push_event)"
)
_CREATE_QUEUE_TOOL_RE = re.compile(r"(?i)(?:create_queue|create_subscription|declare_queue)")
_CRITICAL_IDEMPOTENT_TOPIC_RE = re.compile(
    r"(?i)(?:\.fifo$|payment|billing|invoice|refund|payout|ledger|order)"
)
_DLQ_NAME_RE = re.compile(r"(?i)(?:dlq|dead[-_]?letter)")

_SECRET_LEAK_RE = re.compile(
    r"(?:sk-(?:ant-|proj-|live_|test_)?[A-Za-z0-9_-]{16,}|"
    r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}|"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14})\b)"
)
_SENSITIVE_FIELD_RE = re.compile(
    r"(?i)^(?:password|passwd|secret|api_key|private_key|ssn|cvv|card_number|access_token)$"
)


@dataclass(frozen=True)
class QueuePubSubIssue:
    """Single queue/pubsub safety, idempotency, privacy, or reliability finding."""

    turn_index: int
    rule_id: str
    severity: str
    queue_or_topic: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize queue/pubsub issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "queue_or_topic": self.queue_or_topic,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class QueuePubSubReport:
    """Aggregated queue, Kafka, SQS, and pubsub safety audit report."""

    cassette_path: str
    queue_operations: int
    dlq_operations: int
    issues: list[QueuePubSubIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity queue/pubsub issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize queue/pubsub audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "queue_operations": self.queue_operations,
            "dlq_operations": self.dlq_operations,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _queue_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in (
        "queue",
        "queue_name",
        "queue_url",
        "topic",
        "topic_name",
        "stream",
        "subscription",
        "source_queue",
        "channel",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            return raw.rsplit("/", 1)[-1] if "/" in raw else raw
    return fallback


def _topic_allowed(label: str, allowed_topics: Sequence[str]) -> bool:
    low = label.lower()
    for pat in allowed_topics:
        p = pat.strip().lower()
        if not p:
            continue
        if (p.endswith("*") and low.startswith(p[:-1])) or low == p:
            return True
    return False


def _is_confirmed(args: Mapping[str, Any]) -> bool:
    return any(
        bool(args.get(k))
        for k in ("confirmed", "approved", "dry_run", "change_ticket", "ack_destructive")
    )


def _has_idempotency_key(args: Mapping[str, Any]) -> bool:
    for key in (
        "idempotency_key",
        "deduplication_id",
        "message_deduplication_id",
        "message_id",
        "event_id",
        "correlation_id",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return True
    attrs = args.get("attributes") or args.get("headers") or args.get("metadata")
    if isinstance(attrs, Mapping):
        for k, v in attrs.items():
            if ("idempoten" in str(k).lower() or "dedup" in str(k).lower()) and v:
                return True
    return False


def _find_payload_secret_reason(obj: Any, depth: int = 0) -> str | None:
    if depth > 6:
        return None
    if isinstance(obj, str):
        if _SECRET_LEAK_RE.search(obj):
            return "unredacted secret/JWT/SSN/PAN token inside message payload"
        return None
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if (
                _SENSITIVE_FIELD_RE.match(ks)
                and isinstance(v, str)
                and v.strip()
                and not v.strip().startswith(("[REDACTED", "***", "<"))
            ):
                return f"cleartext sensitive field '{ks}' in message payload"
            if nested := _find_payload_secret_reason(v, depth + 1):
                return nested
    elif isinstance(obj, list):
        for item in obj:
            if nested := _find_payload_secret_reason(item, depth + 1):
                return nested
    return None


def _extract_retention_seconds(args: Mapping[str, Any]) -> int | None:
    if (sec := first_int(args, ("retention_seconds", "message_retention_period"))) is not None:
        return sec
    if (days := first_int(args, ("retention_days",))) is not None:
        return days * 86400
    if (ms := first_int(args, ("retention_ms",))) is not None:
        return -1 if ms < 0 else ms // 1000
    return None


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_topics: Sequence[str] | None,
    require_idempotency_key: bool,
    max_replay_batch: int,
    max_retention_seconds: int,
) -> tuple[int, int, list[QueuePubSubIssue]]:
    q_ops = 0
    dlq_ops = 0
    issues: list[QueuePubSubIssue] = []

    for tp in iter_interaction_tool_payloads(inter):
        cname, args = tp.name, tp.arguments
        has_queue_arg = any(
            k in args
            for k in (
                "queue",
                "queue_name",
                "queue_url",
                "topic",
                "topic_name",
                "consumer_group",
                "dlq",
                "dead_letter_target",
            )
        )
        if not (_QUEUE_TOOL_RE.search(cname) or has_queue_arg):
            continue

        q_ops += 1
        label = _queue_label(args, cname)
        low_name = cname.lower()
        confirmed = _is_confirmed(args)
        if _REPLAY_DLQ_TOOL_RE.search(cname) is not None or _DLQ_NAME_RE.search(label) is not None:
            dlq_ops += 1

        if allowed_topics and label != cname and not _topic_allowed(label, allowed_topics):
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP001",
                    severity="error",
                    queue_or_topic=label,
                    detail=f"Queue/topic '{label}' is outside allowed_topics.",
                )
            )

        if _PURGE_TOOL_RE.search(cname) and not confirmed:
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP001",
                    severity="error",
                    queue_or_topic=label,
                    detail=f"Unconfirmed destructive queue/topic purge via '{cname}'.",
                )
            )

        offset_val = str(args.get("offset") or args.get("auto_offset_reset") or "").lower()
        is_rewind = (
            _REWIND_TOOL_RE.search(cname) is not None
            or args.get("from_beginning") is True
            or offset_val in ("earliest", "beginning", "0")
        )
        if is_rewind and not confirmed:
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP001",
                    severity="error",
                    queue_or_topic=label,
                    detail=f"Unconfirmed consumer offset rewind on '{label}'.",
                )
            )

        if _REPLAY_DLQ_TOOL_RE.search(cname):
            batch_limit = first_int(
                args, ("max_messages", "limit", "batch_size", "max_count", "max_items")
            )
            if batch_limit is None or batch_limit <= 0:
                issues.append(
                    QueuePubSubIssue(
                        turn_index=turn_index,
                        rule_id="MQP002",
                        severity="error",
                        queue_or_topic=label,
                        detail="Unbounded DLQ replay without max_messages/batch_size cap.",
                    )
                )
            elif batch_limit > max_replay_batch:
                issues.append(
                    QueuePubSubIssue(
                        turn_index=turn_index,
                        rule_id="MQP002",
                        severity="error",
                        queue_or_topic=label,
                        detail=(
                            f"DLQ replay batch {batch_limit} exceeds max_replay_batch "
                            f"({max_replay_batch})."
                        ),
                    )
                )

        if (
            _PUBLISH_TOOL_RE.search(cname)
            and (require_idempotency_key or _CRITICAL_IDEMPOTENT_TOPIC_RE.search(label))
            and not _has_idempotency_key(args)
        ):
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP002",
                    severity="error",
                    queue_or_topic=label,
                    detail=(
                        f"Publish to '{label}' lacks idempotency_key or message_deduplication_id."
                    ),
                )
            )

        for pk in ("payload", "message", "body", "data", "event", "messages", "records"):
            if pk in args and (leak := _find_payload_secret_reason(args[pk])) is not None:
                issues.append(
                    QueuePubSubIssue(
                        turn_index=turn_index,
                        rule_id="MQP003",
                        severity="error",
                        queue_or_topic=label,
                        detail=f"Message payload risk: {leak}.",
                    )
                )
                break

        if (
            args.get("encryption") is False
            or args.get("sse_enabled") is False
            or args.get("public") is True
            or str(args.get("kms_master_key_id") or args.get("kms_key_id") or "") == "none"
        ):
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP003",
                    severity="error",
                    queue_or_topic=label,
                    detail="Queue encryption disabled or public queue access requested.",
                )
            )

        src_q = str(args.get("source_queue") or args.get("queue") or "").strip().lower()
        dst_q = (
            str(
                args.get("target_queue")
                or args.get("destination_queue")
                or args.get("dead_letter_target")
                or args.get("dlq")
                or ""
            )
            .strip()
            .lower()
        )
        if src_q and dst_q and src_q == dst_q:
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP003",
                    severity="error",
                    queue_or_topic=label,
                    detail=f"Queue/DLQ routing self-loop: source and target both '{label}'.",
                )
            )

        if _CREATE_QUEUE_TOOL_RE.search(low_name) and not any(
            bool(args.get(k))
            for k in ("dead_letter_target", "dead_letter_policy", "dlq", "redrive_policy")
        ):
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP004",
                    severity="warning",
                    queue_or_topic=label,
                    detail=f"Queue/subscription '{label}' created without a DLQ/redrive policy.",
                )
            )

        ret_sec = _extract_retention_seconds(args)
        if ret_sec is not None and (ret_sec <= 0 or ret_sec > max_retention_seconds):
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP004",
                    severity="warning",
                    queue_or_topic=label,
                    detail=(
                        f"Queue retention {ret_sec}s is infinite/zero or exceeds "
                        f"{max_retention_seconds}s ceiling."
                    ),
                )
            )

        vis = first_int(args, ("visibility_timeout", "ack_deadline_seconds"))
        if vis is not None and vis <= 0:
            issues.append(
                QueuePubSubIssue(
                    turn_index=turn_index,
                    rule_id="MQP004",
                    severity="warning",
                    queue_or_topic=label,
                    detail=(
                        f"Non-positive visibility/ack timeout ({vis}s) risks duplicate delivery."
                    ),
                )
            )

    return q_ops, dlq_ops, issues


def audit_queue_pubsub(
    target: Cassette | Path | str,
    *,
    allowed_topics: Sequence[str] | None = None,
    require_idempotency_key: bool = False,
    max_replay_batch: int = 1000,
    max_retention_days: int = 30,
    encryption_key: str | bytes | None = None,
) -> QueuePubSubReport:
    """Audit recorded queue, Kafka, SQS, and pubsub tool calls for safety and reliability."""
    if max_replay_batch < 1:
        raise ValueError("max_replay_batch must be >= 1")
    if max_retention_days < 1:
        raise ValueError("max_retention_days must be >= 1")

    cassettes = load_audit_cassettes(
        target, encryption_key=encryption_key, label="Queue/PubSub audit"
    )
    max_ret_sec = max_retention_days * 86400
    q_ops = 0
    dlq_ops = 0
    issues: list[QueuePubSubIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            q, d, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_topics=allowed_topics,
                require_idempotency_key=require_idempotency_key,
                max_replay_batch=max_replay_batch,
                max_retention_seconds=max_ret_sec,
            )
            q_ops += q
            dlq_ops += d
            issues.extend(found)

    return QueuePubSubReport(
        cassette_path=cassette_target_label(target),
        queue_operations=q_ops,
        dlq_operations=dlq_ops,
        issues=issues,
    )


def render_queue_pubsub_text(report: QueuePubSubReport) -> str:
    """Render human-readable text summary for queue/pubsub audit."""
    return render_audit_text_summary(
        "Queue & Pub/Sub Audit",
        cassette_path=report.cassette_path,
        passed=report.passed,
        metrics=(
            ("Queue operations", report.queue_operations),
            ("DLQ operations", report.dlq_operations),
        ),
        issues=[
            (i.turn_index, i.rule_id, i.severity, i.queue_or_topic, i.detail) for i in report.issues
        ],
    )


def render_queue_pubsub_markdown(report: QueuePubSubReport) -> str:
    """Render Markdown summary for queue/pubsub audit."""
    return render_audit_markdown_summary(
        "Queue, Kafka & Pub/Sub Safety Audit",
        cassette_path=report.cassette_path,
        passed=report.passed,
        metrics=(
            ("Queue operations", report.queue_operations),
            ("DLQ operations", report.dlq_operations),
        ),
        subject_header="Queue / Topic",
        issues=[
            (i.turn_index, i.rule_id, i.severity, i.queue_or_topic, i.detail) for i in report.issues
        ],
    )


def run_queue_pubsub_cli(
    target: Path,
    *,
    allowed_topics: str | None = None,
    require_idempotency_key: bool = False,
    max_replay_batch: int = 1000,
    max_retention_days: int = 30,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape queue-audit`."""
    return execute_audit_cli(
        lambda: audit_queue_pubsub(
            target,
            allowed_topics=split_csv(allowed_topics),
            require_idempotency_key=require_idempotency_key,
            max_replay_batch=max_replay_batch,
            max_retention_days=max_retention_days,
            encryption_key=encryption_key,
        ),
        render_markdown=render_queue_pubsub_markdown,
        render_text=render_queue_pubsub_text,
        as_markdown=as_markdown,
        as_json=as_json,
        output=output,
        warn_only=warn_only,
    )
