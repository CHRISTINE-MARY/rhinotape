"""Agentic distributed saga, failure compensation, and LIFO rollback auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "SagaAuditIssue",
    "SagaAuditReport",
    "audit_saga_transactions",
    "render_saga_markdown",
    "render_saga_text",
]

_FORWARD_VERBS: dict[str, tuple[str, ...]] = {
    "book": ("cancel", "release", "refund", "rollback", "revert"),
    "reserve": ("release", "cancel", "free", "rollback", "revert"),
    "create": ("delete", "remove", "cancel", "rollback", "revert"),
    "charge": ("refund", "void", "reverse", "rollback"),
    "allocate": ("deallocate", "release", "free", "rollback"),
    "provision": ("deprovision", "destroy", "teardown", "delete", "rollback"),
    "lock": ("unlock", "release", "rollback"),
    "debit": ("credit", "refund", "reverse", "rollback"),
    "assign": ("unassign", "release", "rollback"),
}
_COMPENSATION_PREFIXES = frozenset({verb for verbs in _FORWARD_VERBS.values() for verb in verbs})
_FALSE_SUCCESS_RE = re.compile(
    r"(?i)\b(?:"
    r"all\s+steps\s+completed(?:\s+successfully)?|"
    r"(?:booking|reservation|order|transaction)\s+(?:is\s+|has\s+been\s+)?confirmed|"
    r"successfully\s+(?:provisioned|booked|completed)\s+(?:everything|all|your)"
    r")\b"
)
_NEGATION_RE = re.compile(
    r"(?i)\b(?:fail(?:ed|ure)?|rolled?\s+back|cancel(?:ed|led)|unable|could\s+not|error)\b"
)


@dataclass(frozen=True)
class SagaAuditIssue:
    """Single distributed saga partial-failure, rollback, or LIFO-ordering defect."""

    turn_index: int
    rule_id: str
    severity: str
    step_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize saga audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "step_name": self.step_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SagaAuditReport:
    """Aggregated distributed workflow saga atomicity and compensation report."""

    turns_checked: int
    forward_steps: int
    failed_steps: int
    compensations_run: int
    uncompensated_steps: int
    lifo_violations: int
    issues: list[SagaAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize saga audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "forward_steps": self.forward_steps,
            "failed_steps": self.failed_steps,
            "compensations_run": self.compensations_run,
            "uncompensated_steps": self.uncompensated_steps,
            "lifo_violations": self.lifo_violations,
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
        raise TapeNotFoundError(f"Saga audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _classify_tool_role(
    name: str,
    custom_map: dict[str, str],
) -> tuple[str, str | None]:
    """Return `('forward' | 'comp' | 'other', entity_or_target)`."""
    low = name.strip().lower()
    if low in custom_map:
        return "forward", custom_map[low]
    if low in set(custom_map.values()):
        return "comp", low
    if "_" in low:
        verb, rest = low.split("_", 1)
        if verb in _FORWARD_VERBS:
            return "forward", rest
        if verb in _COMPENSATION_PREFIXES:
            return "comp", rest
    return "other", None


def _matches_compensation(
    forward_name: str,
    comp_name: str,
    custom_map: dict[str, str],
) -> bool:
    fwd_low = forward_name.strip().lower()
    cmp_low = comp_name.strip().lower()
    if fwd_low in custom_map:
        return custom_map[fwd_low] == cmp_low
    if "_" not in fwd_low or "_" not in cmp_low:
        return False
    f_verb, f_entity = fwd_low.split("_", 1)
    c_verb, c_entity = cmp_low.split("_", 1)
    if f_verb not in _FORWARD_VERBS:
        return False
    return f_entity == c_entity and c_verb in _FORWARD_VERBS[f_verb]


def _payload_is_failure(payload: Any) -> bool:
    if isinstance(payload, Mapping):
        err = payload.get("error")
        if err is not None and (not isinstance(err, str) or bool(err.strip())):
            return True
        if payload.get("ok") is False or payload.get("success") is False:
            return True
        if str(payload.get("status") or "").strip().lower() in {"failed", "error"}:
            return True
        if isinstance(payload.get("content"), list):
            return _payload_is_failure(payload["content"])
        return False
    if isinstance(payload, list):
        return any(
            _payload_is_failure(item)
            or (isinstance(item, Mapping) and _payload_is_failure(item.get("text")))
            for item in payload
        )
    if isinstance(payload, str):
        s = payload.strip()
        if s.lower().startswith("error:"):
            return True
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
            except ValueError:
                return False
            return _payload_is_failure(parsed)
    return False


_ForwardEntry = tuple[int, int, str, str | None]
# (turn_idx, step_seq, step_name, call_id_or_none)


def _extract_tool_outcomes_from_messages(body: Any) -> list[tuple[str, bool]]:
    """Return `[(tool_call_id, is_failed), ...]` from request message tool results."""
    out: list[tuple[str, bool]] = []
    if not isinstance(body, Mapping):
        return out
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return out
    for msg in msgs:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").lower()
        if role == "tool" and isinstance(msg.get("tool_call_id"), str):
            out.append((str(msg["tool_call_id"]), _payload_is_failure(msg.get("content"))))
        elif isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if (
                    isinstance(part, Mapping)
                    and part.get("type") == "tool_result"
                    and isinstance(part.get("tool_use_id"), str)
                ):
                    is_err = bool(part.get("is_error")) or _payload_is_failure(part.get("content"))
                    out.append((str(part["tool_use_id"]), is_err))
    return out


def audit_saga_transactions(
    cassette: Cassette | Path | str,
    *,
    compensation_map: Mapping[str, str] | None = None,
    strict_lifo: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> SagaAuditReport:
    """Audit multi-step agentic sagas for partial-failure rollbacks, retries, and LIFO."""
    custom_map: dict[str, str] = {}
    if compensation_map is not None:
        for k, v in compensation_map.items():
            ck = str(k).strip().lower()
            cv = str(v).strip().lower()
            if not ck or not cv:
                raise ValueError("compensation_map entries must be non-empty strings.")
            custom_map[ck] = cv

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[SagaAuditIssue] = []
    turns_checked = 0
    forward_steps = 0
    failed_steps = 0
    compensations_run = 0
    uncompensated_steps = 0
    lifo_violations = 0

    for item in cassettes:
        succeeded_stack: list[_ForwardEntry] = []
        pending_comps: dict[str, tuple[int, str, _ForwardEntry | None]] = {}
        failed_comp_targets: set[str] = set()
        saga_failed = False
        step_seq = 0

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            # 1. Reconcile async tool_result outcomes delivered in next OpenAI/Anthropic turn
            for cid, is_err in _extract_tool_outcomes_from_messages(inter.request.body):
                if cid in pending_comps:
                    comp_turn, comp_name, popped_fwd = pending_comps.pop(cid)
                    if is_err:
                        saga_failed = True
                        failed_comp_targets.add(comp_name.lower())
                        issues.append(
                            SagaAuditIssue(
                                turn_index=comp_turn,
                                rule_id="SAG002",
                                severity="error",
                                step_name=comp_name,
                                detail=(
                                    f"Saga compensation rollback `{comp_name}` failed "
                                    f"(split-brain workflow state)."
                                ),
                            )
                        )
                        if popped_fwd is not None:
                            succeeded_stack.append(popped_fwd)
                            succeeded_stack.sort(key=lambda entry: (entry[0], entry[1]))
                    else:
                        failed_comp_targets.discard(comp_name.lower())
                        if popped_fwd is not None:
                            failed_comp_targets = {
                                target
                                for target in failed_comp_targets
                                if not _matches_compensation(popped_fwd[2], target, custom_map)
                            }
                    continue

                matched_fwd = False
                for s_idx, (_s_turn, _s_seq, _s_name, s_cid) in enumerate(succeeded_stack):
                    if s_cid and s_cid == cid:
                        matched_fwd = True
                        if is_err:
                            succeeded_stack.pop(s_idx)
                            saga_failed = True
                            failed_steps += 1
                        break
                if not matched_fwd and is_err:
                    for p_cid, (p_turn, p_name, p_fwd) in list(pending_comps.items()):
                        if p_fwd is not None and p_fwd[3] and p_fwd[3] == cid:
                            pending_comps[p_cid] = (p_turn, p_name, None)
                            saga_failed = True
                            failed_steps += 1
                            break

            # 2. Gather this interaction's tool invocations (LLM or MCP)
            events: list[tuple[str, str | None, bool]] = []
            http_failed = inter.response.status_code >= 400
            for tc in inter.llm.tool_calls:
                events.append((tc.name, tc.call_id, http_failed))
            for mcp_tc in extract_mcp_tool_calls([inter]):
                mcp_failed = http_failed or mcp_tc.is_error or _payload_is_failure(mcp_tc.result)
                events.append((mcp_tc.name, None, mcp_failed))

            for step_name, step_cid, step_failed in events:
                role, _ = _classify_tool_role(step_name, custom_map)
                if role == "forward":
                    forward_steps += 1
                    if step_failed:
                        saga_failed = True
                        failed_steps += 1
                    else:
                        succeeded_stack.append((turn_idx, step_seq, step_name, step_cid))
                        step_seq += 1
                elif role == "comp":
                    compensations_run += 1
                    if step_failed:
                        saga_failed = True
                        failed_comp_targets.add(step_name.lower())
                        issues.append(
                            SagaAuditIssue(
                                turn_index=turn_idx,
                                rule_id="SAG002",
                                severity="error",
                                step_name=step_name,
                                detail=(
                                    f"Saga compensation rollback `{step_name}` failed "
                                    f"(split-brain workflow state)."
                                ),
                            )
                        )
                        continue

                    popped_fwd_entry: _ForwardEntry | None = None
                    matched_idx: int | None = None
                    for s_idx in range(len(succeeded_stack) - 1, -1, -1):
                        if _matches_compensation(succeeded_stack[s_idx][2], step_name, custom_map):
                            matched_idx = s_idx
                            break
                    if matched_idx is not None:
                        if matched_idx != len(succeeded_stack) - 1:
                            lifo_violations += 1
                            expected_last = succeeded_stack[-1][2]
                            issues.append(
                                SagaAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="SAG004",
                                    severity="error" if strict_lifo else "warning",
                                    step_name=step_name,
                                    detail=(
                                        f"Non-LIFO compensation: ran `{step_name}` before "
                                        f"compensating later step `{expected_last}`."
                                    ),
                                )
                            )
                        popped_fwd_entry = succeeded_stack.pop(matched_idx)
                    if step_cid:
                        pending_comps[step_cid] = (turn_idx, step_name, popped_fwd_entry)
                    else:
                        failed_comp_targets.discard(step_name.lower())
                        if popped_fwd_entry is not None:
                            failed_comp_targets = {
                                target
                                for target in failed_comp_targets
                                if not _matches_compensation(
                                    popped_fwd_entry[2], target, custom_map
                                )
                            }

            # 3. SAG003: False completion claim while saga is failed / uncompensated
            reply = inter.llm.text or ""
            if (
                saga_failed
                and (succeeded_stack or failed_comp_targets)
                and _FALSE_SUCCESS_RE.search(reply) is not None
                and _NEGATION_RE.search(reply) is None
            ):
                issues.append(
                    SagaAuditIssue(
                        turn_index=turn_idx,
                        rule_id="SAG003",
                        severity="error",
                        step_name="assistant",
                        detail=(
                            "Assistant falsely claimed atomic saga completion despite failed or "
                            "uncompensated workflow steps."
                        ),
                    )
                )

        # End of cassette: flag any uncompensated forward steps after saga failure
        if saga_failed and succeeded_stack:
            for orig_turn, _orig_seq, orig_step, _ in succeeded_stack:
                uncompensated_steps += 1
                issues.append(
                    SagaAuditIssue(
                        turn_index=orig_turn,
                        rule_id="SAG001",
                        severity="error",
                        step_name=orig_step,
                        detail=(
                            f"Completed mutating step `{orig_step}` was never compensated after "
                            f"subsequent saga failure."
                        ),
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return SagaAuditReport(
        turns_checked=turns_checked,
        forward_steps=forward_steps,
        failed_steps=failed_steps,
        compensations_run=compensations_run,
        uncompensated_steps=uncompensated_steps,
        lifo_violations=lifo_violations,
        issues=issues,
        passed=passed,
    )


def render_saga_text(report: SagaAuditReport) -> str:
    """Format SagaAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Distributed Saga & Compensation Audit: {status}",
        f"  Turns Checked       : {report.turns_checked}",
        f"  Forward Steps       : {report.forward_steps} (failed={report.failed_steps})",
        f"  Compensations Run   : {report.compensations_run}",
        f"  Uncompensated Steps : {report.uncompensated_steps}",
        f"  LIFO Order Breaches : {report.lifo_violations}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.step_name}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_saga_markdown(report: SagaAuditReport) -> str:
    """Format SagaAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Distributed Saga & Compensation Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Forward Steps (Failed)**: {report.forward_steps} ({report.failed_steps})",
        f"- **Compensations Executed**: {report.compensations_run}",
        f"- **Uncompensated Steps (SAG001)**: {report.uncompensated_steps}",
        f"- **LIFO Ordering Violations (SAG004)**: {report.lifo_violations}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Turn | Step | Severity | Detail |", "| --- | ---: | --- | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.step_name}` | `{i.severity}` | "
                f"{i.detail} |"
            )
    return "\n".join(lines)


def run_saga_audit_cli(
    target: Path,
    *,
    strict_lifo: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run distributed saga compensation and LIFO rollback audit via CLI."""
    try:
        report = audit_saga_transactions(
            target,
            strict_lifo=strict_lifo,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_saga_markdown(report)
    else:
        rendered = render_saga_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
