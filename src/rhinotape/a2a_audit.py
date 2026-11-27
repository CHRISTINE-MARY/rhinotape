"""Agent2Agent (A2A) protocol Agent Card, task lifecycle, hop-depth, and artifact auditor."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "A2AAuditIssue",
    "A2AAuditReport",
    "audit_a2a_protocol",
    "render_a2a_markdown",
    "render_a2a_text",
]

_AGENT_CARD_PATHS = ("/.well-known/agent.json", "/.well-known/agent-card.json")
_A2A_METHODS = frozenset(
    {
        "tasks/send",
        "tasks/sendSubscribe",
        "tasks/get",
        "tasks/cancel",
        "tasks/resubscribe",
        "message/send",
        "message/stream",
    }
)
_SEND_METHODS = frozenset({"tasks/send", "tasks/sendSubscribe", "message/send", "message/stream"})
_VALID_A2A_STATES = frozenset(
    {
        "submitted",
        "working",
        "input-required",
        "completed",
        "failed",
        "canceled",
        "rejected",
        "auth-required",
        "unknown",
    }
)
_TERMINAL_A2A_STATES = frozenset({"completed", "failed", "canceled", "rejected"})
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class A2AAuditIssue:
    """Single A2A Agent Card, task lifecycle, delegation-loop, or artifact defect."""

    turn_index: int
    rule_id: str
    severity: str
    task_id: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize A2A audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "task_id": self.task_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class A2AAuditReport:
    """Aggregated Agent2Agent (A2A) protocol compliance and reliability report."""

    turns_checked: int
    cards_checked: int
    tasks_checked: int
    invalid_cards: int
    lifecycle_errors: int
    loop_hops: int
    empty_artifacts: int
    issues: list[A2AAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize A2A audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "cards_checked": self.cards_checked,
            "tasks_checked": self.tasks_checked,
            "invalid_cards": self.invalid_cards,
            "lifecycle_errors": self.lifecycle_errors,
            "loop_hops": self.loop_hops,
            "empty_artifacts": self.empty_artifacts,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"A2A audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _get_header(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _validate_agent_card(status_code: int, body: Any) -> str | None:
    if status_code < 200 or status_code >= 300:
        return f"Agent Card endpoint returned HTTP {status_code}."
    if not isinstance(body, Mapping):
        return "Agent Card response body must be a JSON object."

    for req_str in ("name", "url", "version"):
        val = body.get(req_str)
        if not isinstance(val, str) or not val.strip():
            return f"Agent Card missing required non-empty string field {req_str!r}."

    card_url = str(body["url"]).strip()
    parsed = urlsplit(card_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" and host not in _LOCAL_HOSTS:
        return f"Agent Card endpoint URL must use HTTPS for non-local host: {card_url!r}."

    if not isinstance(body.get("capabilities"), Mapping):
        return "Agent Card missing required `capabilities` dict."

    skills = body.get("skills")
    if not isinstance(skills, list) or not skills:
        return "Agent Card must declare at least one skill in `skills`."
    for idx, skill in enumerate(skills):
        if (
            not isinstance(skill, Mapping)
            or not isinstance(skill.get("id"), str)
            or not skill["id"].strip()
            or not isinstance(skill.get("name"), str)
            or not skill["name"].strip()
        ):
            return f"Agent Card `skills[{idx}]` must be an object with non-empty `id` and `name`."
    return None


def _has_nonempty_parts(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    parts = obj.get("parts")
    return isinstance(parts, list) and len(parts) > 0


def _response_has_output_content(result: Mapping[str, Any]) -> bool:
    artifacts = result.get("artifacts")
    if isinstance(artifacts, list):
        for art in artifacts:
            if _has_nonempty_parts(art):
                return True
    status = result.get("status")
    if isinstance(status, Mapping) and _has_nonempty_parts(status.get("message")):
        return True
    return False


def audit_a2a_protocol(
    cassette: Cassette | Path | str,
    *,
    max_hops: int = 5,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> A2AAuditReport:
    """Audit A2A Agent Card discovery, task state transitions, hop depth, and artifacts."""
    if isinstance(max_hops, bool) or max_hops < 1:
        raise ValueError(f"max_hops must be >= 1, got {max_hops!r}")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[A2AAuditIssue] = []
    turns_checked = 0
    cards_checked = 0
    tasks_checked = 0
    invalid_cards = 0
    lifecycle_errors = 0
    loop_hops = 0
    empty_artifacts = 0

    for item in cassettes:
        task_states: dict[str, str] = {}
        send_counts: Counter[tuple[str, str]] = Counter()

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            url_parts = urlsplit(inter.request.url)
            req_path = url_parts.path.lower()
            method_http = inter.request.method.upper()

            # A2A001: Agent Card discovery endpoint
            if method_http == "GET" and req_path.endswith(_AGENT_CARD_PATHS):
                cards_checked += 1
                err = _validate_agent_card(inter.response.status_code, inter.response.body)
                if err is not None:
                    invalid_cards += 1
                    issues.append(
                        A2AAuditIssue(
                            turn_index=turn_idx,
                            rule_id="A2A001",
                            severity="error",
                            task_id=None,
                            detail=err,
                        )
                    )
                continue

            req_body = inter.request.body
            if not isinstance(req_body, Mapping) or req_body.get("jsonrpc") != "2.0":
                continue
            rpc_method = req_body.get("method")
            if not isinstance(rpc_method, str) or rpc_method not in _A2A_METHODS:
                continue

            tasks_checked += 1
            raw_params = req_body.get("params")
            params = raw_params if isinstance(raw_params, Mapping) else {}
            msg_obj = params.get("message")

            task_id_raw = params.get("id") or params.get("taskId")
            if task_id_raw is None and isinstance(msg_obj, Mapping):
                task_id_raw = msg_obj.get("taskId") or msg_obj.get("messageId")
            task_id = str(task_id_raw).strip() if isinstance(task_id_raw, str) else None
            if task_id == "":
                task_id = None

            # A2A002: Malformed request structure on send methods
            if rpc_method in _SEND_METHODS:
                missing_id = (rpc_method.startswith("tasks/") and not task_id) or (
                    rpc_method.startswith("message/")
                    and (
                        not isinstance(msg_obj, Mapping)
                        or not (
                            isinstance(msg_obj.get("messageId"), str)
                            and msg_obj["messageId"].strip()
                        )
                    )
                )
                if missing_id or not _has_nonempty_parts(msg_obj):
                    lifecycle_errors += 1
                    issues.append(
                        A2AAuditIssue(
                            turn_index=turn_idx,
                            rule_id="A2A002",
                            severity="error",
                            task_id=task_id,
                            detail=(
                                f"Malformed A2A `{rpc_method}` payload: requires valid task/"
                                f"message id and non-empty `message.parts`."
                            ),
                        )
                    )

            # A2A003: Hop count ceiling and repeated circular task sends
            hop_val: int | None = None
            hop_hdr = _get_header(inter.request.headers, "x-a2a-hop")
            if hop_hdr is not None:
                try:
                    hop_val = int(hop_hdr.strip())
                except ValueError:
                    hop_val = None
            elif isinstance(params.get("metadata"), Mapping):
                meta_hop = params["metadata"].get("hop_count")
                if isinstance(meta_hop, int) and not isinstance(meta_hop, bool):
                    hop_val = meta_hop

            if hop_val is not None and hop_val >= max_hops:
                loop_hops += 1
                issues.append(
                    A2AAuditIssue(
                        turn_index=turn_idx,
                        rule_id="A2A003",
                        severity="error",
                        task_id=task_id,
                        detail=(
                            f"A2A delegation hop count ({hop_val}) reached max limit ({max_hops})."
                        ),
                    )
                )

            if rpc_method in _SEND_METHODS and isinstance(msg_obj, Mapping):
                base_url = f"{url_parts.scheme}://{url_parts.netloc}{url_parts.path}"
                sig = json.dumps(
                    {"parts": msg_obj.get("parts"), "role": msg_obj.get("role")},
                    sort_keys=True,
                    ensure_ascii=False,
                )
                send_counts[(base_url, sig)] += 1
                if send_counts[(base_url, sig)] >= 2:
                    loop_hops += 1
                    issues.append(
                        A2AAuditIssue(
                            turn_index=turn_idx,
                            rule_id="A2A003",
                            severity="error",
                            task_id=task_id,
                            detail=(
                                f"Circular A2A delegation loop: identical payload sent "
                                f"{send_counts[(base_url, sig)]} times to {base_url}."
                            ),
                        )
                    )

            # Inspect JSON-RPC response task status & artifacts (A2A002 & A2A004)
            resp_body = inter.response.body
            if not isinstance(resp_body, Mapping):
                continue
            result = resp_body.get("result")
            if not isinstance(result, Mapping):
                continue

            resp_tid_raw = result.get("id") or result.get("taskId")
            effective_tid = (
                str(resp_tid_raw).strip()
                if isinstance(resp_tid_raw, str) and resp_tid_raw.strip()
                else task_id
            )
            status_obj = result.get("status")
            raw_state = (
                status_obj.get("state") if isinstance(status_obj, Mapping) else result.get("state")
            )
            if isinstance(raw_state, str) and raw_state.strip():
                norm_state = raw_state.strip().lower()
                if norm_state not in _VALID_A2A_STATES:
                    lifecycle_errors += 1
                    issues.append(
                        A2AAuditIssue(
                            turn_index=turn_idx,
                            rule_id="A2A002",
                            severity="error",
                            task_id=effective_tid,
                            detail=f"Unknown A2A task status state {raw_state!r}.",
                        )
                    )
                else:
                    if effective_tid is not None:
                        prev_state = task_states.get(effective_tid)
                        if prev_state in _TERMINAL_A2A_STATES and norm_state != prev_state:
                            lifecycle_errors += 1
                            issues.append(
                                A2AAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="A2A002",
                                    severity="error",
                                    task_id=effective_tid,
                                    detail=(
                                        f"Illegal A2A state transition for task "
                                        f"{effective_tid!r}: {prev_state!r} -> {norm_state!r}."
                                    ),
                                )
                            )
                        task_states[effective_tid] = norm_state

                    if norm_state == "completed" and not _response_has_output_content(result):
                        empty_artifacts += 1
                        issues.append(
                            A2AAuditIssue(
                                turn_index=turn_idx,
                                rule_id="A2A004",
                                severity="error",
                                task_id=effective_tid,
                                detail=(
                                    "A2A task transitioned to `completed` with empty `artifacts` "
                                    "and no output message parts."
                                ),
                            )
                        )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return A2AAuditReport(
        turns_checked=turns_checked,
        cards_checked=cards_checked,
        tasks_checked=tasks_checked,
        invalid_cards=invalid_cards,
        lifecycle_errors=lifecycle_errors,
        loop_hops=loop_hops,
        empty_artifacts=empty_artifacts,
        issues=issues,
        passed=passed,
    )


def render_a2a_text(report: A2AAuditReport) -> str:
    """Format A2AAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Agent2Agent (A2A) Protocol Audit: {status}",
        f"  Turns Checked    : {report.turns_checked}",
        f"  Cards Checked    : {report.cards_checked}",
        f"  Tasks Checked    : {report.tasks_checked}",
        f"  Invalid Cards    : {report.invalid_cards}",
        f"  Lifecycle Errors : {report.lifecycle_errors}",
        f"  Loop / Hop Breaches: {report.loop_hops}",
        f"  Empty Artifacts  : {report.empty_artifacts}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_a2a_markdown(report: A2AAuditReport) -> str:
    """Format A2AAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Agent2Agent (A2A) Protocol Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Agent Cards Checked**: {report.cards_checked}",
        f"- **A2A Tasks Checked**: {report.tasks_checked}",
        f"- **Invalid Agent Cards (A2A001)**: {report.invalid_cards}",
        f"- **Lifecycle Errors (A2A002)**: {report.lifecycle_errors}",
        f"- **Delegation Loop / Hop Breaches (A2A003)**: {report.loop_hops}",
        f"- **Empty Completion Artifacts (A2A004)**: {report.empty_artifacts}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Task ID | Severity | Detail |",
                "| --- | ---: | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            tid = f"`{i.task_id}`" if i.task_id else "-"
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | {tid} | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_a2a_audit_cli(
    target: Path,
    *,
    max_hops: int = 5,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run Agent2Agent (A2A) protocol audit via CLI."""
    try:
        report = audit_a2a_protocol(
            target,
            max_hops=max_hops,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_a2a_markdown(report)
    else:
        rendered = render_a2a_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
