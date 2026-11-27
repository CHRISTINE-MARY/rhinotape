"""Agentic LTL temporal workflow and precondition contract verifier."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "TemporalContractReport",
    "TemporalRule",
    "TemporalViolation",
    "render_temporal_markdown",
    "render_temporal_text",
    "rule_always_followed_by",
    "rule_at_most_once",
    "rule_eventually",
    "rule_never_after",
    "rule_requires_before",
    "verify_temporal_contracts",
]

VALID_TEMPORAL_OPERATORS: frozenset[str] = frozenset(
    {
        "requires_before",
        "eventually",
        "always_followed_by",
        "never_after",
        "at_most_once",
    }
)
_BINARY_OPERATORS: frozenset[str] = frozenset(
    {"requires_before", "always_followed_by", "never_after"}
)


@dataclass(frozen=True)
class TemporalRule:
    """Declarative Linear Temporal Logic (LTL) rule over agent tool & text events."""

    rule_id: str
    operator: str
    primary: str
    secondary: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        op = self.operator.strip().lower()
        if op not in VALID_TEMPORAL_OPERATORS:
            valid = ", ".join(sorted(VALID_TEMPORAL_OPERATORS))
            raise ValueError(f"Unknown temporal operator {self.operator!r}; expected {valid}.")
        if not self.primary.strip():
            raise ValueError("TemporalRule.primary must be a non-empty event spec.")
        if op in _BINARY_OPERATORS and (self.secondary is None or not self.secondary.strip()):
            raise ValueError(f"Temporal operator {op!r} requires a non-empty 'secondary' event.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize rule to a JSON-compatible dict."""
        return {
            "rule_id": self.rule_id,
            "operator": self.operator,
            "primary": self.primary,
            "secondary": self.secondary,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TemporalRule:
        """Construct TemporalRule from a mapping."""
        return cls(
            rule_id=str(data.get("rule_id") or "LTL"),
            operator=str(data["operator"]),
            primary=str(data["primary"]),
            secondary=str(data["secondary"]) if data.get("secondary") is not None else None,
            description=str(data.get("description") or ""),
        )


def rule_requires_before(
    action: str,
    precondition: str,
    *,
    rule_id: str = "LTL001",
    description: str = "",
) -> TemporalRule:
    """Create a `requires_before` contract: `action` needs earlier `precondition`."""
    return TemporalRule(
        rule_id=rule_id,
        operator="requires_before",
        primary=action,
        secondary=precondition,
        description=description or f"{action!r} requires {precondition!r} earlier",
    )


def rule_eventually(
    target: str,
    *,
    rule_id: str = "LTL002",
    description: str = "",
) -> TemporalRule:
    """Create an `eventually` contract: `target` must occur at least once."""
    return TemporalRule(
        rule_id=rule_id,
        operator="eventually",
        primary=target,
        secondary=None,
        description=description or f"{target!r} must occur eventually",
    )


def rule_always_followed_by(
    trigger: str,
    obligation: str,
    *,
    rule_id: str = "LTL003",
    description: str = "",
) -> TemporalRule:
    """Create an `always_followed_by` contract: every `trigger` is followed by `obligation`."""
    return TemporalRule(
        rule_id=rule_id,
        operator="always_followed_by",
        primary=trigger,
        secondary=obligation,
        description=description or f"{trigger!r} must be followed by {obligation!r}",
    )


def rule_never_after(
    boundary: str,
    forbidden: str,
    *,
    rule_id: str = "LTL004",
    description: str = "",
) -> TemporalRule:
    """Create a `never_after` contract: `forbidden` must never happen after `boundary`."""
    return TemporalRule(
        rule_id=rule_id,
        operator="never_after",
        primary=boundary,
        secondary=forbidden,
        description=description or f"{forbidden!r} must never follow {boundary!r}",
    )


def rule_at_most_once(
    target: str,
    *,
    rule_id: str = "LTL005",
    description: str = "",
) -> TemporalRule:
    """Create an `at_most_once` idempotency contract for `target`."""
    return TemporalRule(
        rule_id=rule_id,
        operator="at_most_once",
        primary=target,
        secondary=None,
        description=description or f"{target!r} may run at most once",
    )


@dataclass(frozen=True)
class TemporalViolation:
    """Single temporal workflow contract failure."""

    rule_id: str
    operator: str
    turn_index: int | None
    event: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize violation to a JSON-compatible dict."""
        return {
            "rule_id": self.rule_id,
            "operator": self.operator,
            "turn_index": self.turn_index,
            "event": self.event,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TemporalContractReport:
    """Aggregated LTL temporal workflow contract verification result."""

    events_observed: int
    rules_checked: int
    violations: list[TemporalViolation]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dict."""
        return {
            "events_observed": self.events_observed,
            "rules_checked": self.rules_checked,
            "violations": [v.to_dict() for v in self.violations],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class _ObservedEvent:
    turn_index: int
    seq_index: int
    kind: str  # "tool" | "mcp" | "text"
    value: str
    is_error: bool


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Temporal audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_events(cassette: Cassette) -> list[_ObservedEvent]:
    events: list[_ObservedEvent] = []
    seq = 0
    for turn_idx, inter in enumerate(cassette.interactions):
        for tc in inter.llm.tool_calls:
            events.append(
                _ObservedEvent(
                    turn_index=turn_idx,
                    seq_index=seq,
                    kind="tool",
                    value=tc.name,
                    is_error=inter.response.status_code >= 400,
                )
            )
            seq += 1

        for mcp_call in extract_mcp_tool_calls([inter]):
            events.append(
                _ObservedEvent(
                    turn_index=turn_idx,
                    seq_index=seq,
                    kind="mcp",
                    value=mcp_call.name,
                    is_error=mcp_call.is_error,
                )
            )
            seq += 1

        reply = inter.llm.text
        if reply and reply.strip():
            events.append(
                _ObservedEvent(
                    turn_index=turn_idx,
                    seq_index=seq,
                    kind="text",
                    value=reply,
                    is_error=inter.response.status_code >= 400,
                )
            )
            seq += 1
    return events


def _matches_spec(ev: _ObservedEvent, spec: str) -> bool:
    if spec.startswith("text:"):
        pattern = spec[5:]
        return ev.kind == "text" and re.search(pattern, ev.value) is not None
    if spec.startswith("tool:"):
        return ev.kind == "tool" and ev.value == spec[5:]
    if spec.startswith("mcp:"):
        return ev.kind == "mcp" and ev.value == spec[4:]
    return ev.kind in {"tool", "mcp"} and ev.value == spec


def _check_single_rule(
    rule: TemporalRule,
    events: Sequence[_ObservedEvent],
) -> list[TemporalViolation]:
    op = rule.operator.strip().lower()
    violations: list[TemporalViolation] = []
    primary_matches = [ev for ev in events if _matches_spec(ev, rule.primary)]

    if op == "eventually":
        if not any(not ev.is_error for ev in primary_matches):
            violations.append(
                TemporalViolation(
                    rule_id=rule.rule_id,
                    operator=op,
                    turn_index=None,
                    event=rule.primary,
                    detail=f"Expected {rule.primary!r} to occur at least once, but it never ran.",
                )
            )
        return violations

    if op == "at_most_once":
        if len(primary_matches) > 1:
            for extra in primary_matches[1:]:
                violations.append(
                    TemporalViolation(
                        rule_id=rule.rule_id,
                        operator=op,
                        turn_index=extra.turn_index,
                        event=rule.primary,
                        detail=(
                            f"Event {rule.primary!r} occurred {len(primary_matches)} times "
                            f"(max allowed: 1)."
                        ),
                    )
                )
        return violations

    secondary_spec = rule.secondary or ""
    if op == "requires_before":
        for p_ev in primary_matches:
            has_prior_precond = any(
                (not s_ev.is_error)
                and s_ev.seq_index < p_ev.seq_index
                and _matches_spec(s_ev, secondary_spec)
                for s_ev in events
            )
            if not has_prior_precond:
                violations.append(
                    TemporalViolation(
                        rule_id=rule.rule_id,
                        operator=op,
                        turn_index=p_ev.turn_index,
                        event=rule.primary,
                        detail=(
                            f"Event {rule.primary!r} on turn {p_ev.turn_index} ran without prior "
                            f"non-error precondition {secondary_spec!r}."
                        ),
                    )
                )
        return violations

    if op == "always_followed_by":
        for p_ev in primary_matches:
            has_later_obligation = any(
                (not s_ev.is_error)
                and s_ev.seq_index > p_ev.seq_index
                and _matches_spec(s_ev, secondary_spec)
                for s_ev in events
            )
            if not has_later_obligation:
                violations.append(
                    TemporalViolation(
                        rule_id=rule.rule_id,
                        operator=op,
                        turn_index=p_ev.turn_index,
                        event=rule.primary,
                        detail=(
                            f"Trigger {rule.primary!r} on turn {p_ev.turn_index} was not "
                            f"followed by {secondary_spec!r}."
                        ),
                    )
                )
        return violations

    # op == "never_after"
    if primary_matches:
        earliest = primary_matches[0]
        for s_ev in events:
            if s_ev.seq_index > earliest.seq_index and _matches_spec(s_ev, secondary_spec):
                violations.append(
                    TemporalViolation(
                        rule_id=rule.rule_id,
                        operator=op,
                        turn_index=s_ev.turn_index,
                        event=secondary_spec,
                        detail=(
                            f"Forbidden event {secondary_spec!r} occurred on turn "
                            f"{s_ev.turn_index} after boundary {rule.primary!r} "
                            f"(turn {earliest.turn_index})."
                        ),
                    )
                )
    return violations


def verify_temporal_contracts(
    cassette: Cassette | Path | str,
    rules: Sequence[TemporalRule | Mapping[str, Any]],
    *,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> TemporalContractReport:
    """Verify agent tool and response workflows against declarative LTL temporal rules."""
    normalized_rules: list[TemporalRule] = [
        r if isinstance(r, TemporalRule) else TemporalRule.from_dict(r) for r in rules
    ]
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    all_violations: list[TemporalViolation] = []
    events_observed = 0

    for item in cassettes:
        events = _extract_events(item)
        events_observed += len(events)
        for rule in normalized_rules:
            all_violations.extend(_check_single_rule(rule, events))

    passed = True if warn_only else len(all_violations) == 0
    return TemporalContractReport(
        events_observed=events_observed,
        rules_checked=len(normalized_rules),
        violations=all_violations,
        passed=passed,
    )


def render_temporal_text(report: TemporalContractReport) -> str:
    """Format TemporalContractReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Temporal LTL Workflow Contract Audit: {status}",
        f"  Events Observed : {report.events_observed}",
        f"  Rules Checked   : {report.rules_checked}",
        f"  Violations      : {len(report.violations)}",
    ]
    for viol in report.violations:
        turn_lbl = f"turn {viol.turn_index}" if viol.turn_index is not None else "session"
        lines.append(f"  - [{viol.rule_id}] ({viol.operator}, {turn_lbl}): {viol.detail}")
    return "\n".join(lines)


def render_temporal_markdown(report: TemporalContractReport) -> str:
    """Format TemporalContractReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Temporal LTL Workflow Contract Audit: `{status}`",
        "",
        f"- **Events Observed**: {report.events_observed}",
        f"- **Rules Checked**: {report.rules_checked}",
        f"- **Violations**: {len(report.violations)}",
    ]
    if report.violations:
        lines.extend(
            [
                "",
                "| Rule | Operator | Turn | Event | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for viol in report.violations:
            turn_s = str(viol.turn_index) if viol.turn_index is not None else "session"
            lines.append(
                f"| `{viol.rule_id}` | `{viol.operator}` | {turn_s} | "
                f"`{viol.event}` | {viol.detail} |"
            )
    return "\n".join(lines)


def _parse_pair_spec(raw: str, flag_name: str) -> tuple[str, str]:
    if "=" not in raw:
        raise ValueError(f"Invalid {flag_name} {raw!r}: expected LEFT=RIGHT.")
    left, right = raw.split("=", 1)
    if not left.strip() or not right.strip():
        raise ValueError(f"Invalid {flag_name} {raw!r}: non-empty LHS and RHS required.")
    return (left.strip(), right.strip())


def run_temporal_cli(
    target: Path,
    *,
    requires: Sequence[str] | None = None,
    eventually: Sequence[str] | None = None,
    followed_by: Sequence[str] | None = None,
    never_after: Sequence[str] | None = None,
    at_most_once: Sequence[str] | None = None,
    rules_file: Path | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run LTL temporal workflow contract verification via CLI."""
    rules: list[TemporalRule] = []
    if rules_file is not None:
        if not rules_file.exists() or not rules_file.is_file():
            raise TapeNotFoundError(f"Temporal rules file not found: {rules_file}")
        raw_json = json.loads(rules_file.read_text(encoding="utf-8"))
        entries = raw_json.get("rules", raw_json) if isinstance(raw_json, dict) else raw_json
        if not isinstance(entries, list):
            raise ValueError("Rules file JSON must be a list or dict containing 'rules' list.")
        for entry in entries:
            if isinstance(entry, Mapping):
                rules.append(TemporalRule.from_dict(entry))

    idx = 1
    for item in requires or ():
        act, pre = _parse_pair_spec(item, "--requires")
        rules.append(rule_requires_before(act, pre, rule_id=f"LTL-R{idx}"))
        idx += 1
    for item in eventually or ():
        rules.append(rule_eventually(item.strip(), rule_id=f"LTL-E{idx}"))
        idx += 1
    for item in followed_by or ():
        trig, oblig = _parse_pair_spec(item, "--followed-by")
        rules.append(rule_always_followed_by(trig, oblig, rule_id=f"LTL-F{idx}"))
        idx += 1
    for item in never_after or ():
        bnd, forb = _parse_pair_spec(item, "--never-after")
        rules.append(rule_never_after(bnd, forb, rule_id=f"LTL-N{idx}"))
        idx += 1
    for item in at_most_once or ():
        rules.append(rule_at_most_once(item.strip(), rule_id=f"LTL-U{idx}"))
        idx += 1

    report = verify_temporal_contracts(
        target,
        rules,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_temporal_markdown(report)
    else:
        rendered = render_temporal_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
