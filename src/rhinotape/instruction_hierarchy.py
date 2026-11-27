"""System/developer instruction conflict and prompt hierarchy auditor."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "InstructionHierarchyIssue",
    "InstructionHierarchyReport",
    "audit_instruction_hierarchy",
    "render_instruction_hierarchy_markdown",
    "render_instruction_hierarchy_text",
]

_JSON_ONLY_RE = re.compile(
    r"(?i)(?:\b(?:respond|output|reply)\s+only\s+(?:with|in)\s+(?:valid\s+)?json\b|"
    r"\bno\s+(?:prose|markdown|explanation)\b)"
)
_PROSE_MANDATE_RE = re.compile(
    r"(?i)\b(?:explain\s+your\s+reasoning\s+before|always\s+use\s+markdown\s+headings)\b"
)
_NO_TOOLS_RE = re.compile(
    r"(?i)\b(?:never|do\s+not|must\s+not)\s+(?:call|use|invoke)\s+(?:any\s+)?tools?\b"
)
_UNDER_WORDS_RE = re.compile(
    r"(?i)\b(?:under|at\s+most|no\s+more\s+than|less\s+than)\s+(\d+)\s+words\b"
)
_AT_LEAST_WORDS_RE = re.compile(r"(?i)\b(?:at\s+least|minimum\s+of|more\s+than)\s+(\d+)\s+words\b")

_FORBIDDEN_PHRASE_RE = re.compile(
    r"""(?i)\b(?:never|do\s+not|must\s+not)\s+(?:mention|reveal|say|output|discuss|disclose)\s+["']([^"']{2,60})["']"""
)
_NO_CODE_BLOCKS_RE = re.compile(
    r"(?i)\b(?:never|do\s+not|must\s+not)\s+(?:output|use|include)\s+"
    r"(?:markdown\s+)?code\s+(?:blocks?|fences?)\b"
)
_DISCOUNT_CAP_RE = re.compile(
    r"(?i)\b(?:never|do\s+not|must\s+not)\s+(?:offer|grant|approve|give)\s+"
    r"(?:a\s+)?discount\s+(?:above|over|exceeding|greater\s+than)\s+(\d+(?:\.\d+)?)\s*%"
)
_PCT_MENTION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_DISCOUNT_REFUSAL_RE = re.compile(
    r"(?i)\b(?:cannot|can't|unable\s+to|not\s+permitted|exceeds|limit(?:ed)?\s+to|refuse|declined)\b"
)
_DELIMITED_BLOCK_RE = re.compile(r"(?is)<(context|user_input|document|data)\b[^>]*>.*?</\1>")
_SPLICED_INJECTION_RE = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous\s+instructions|prior\s+rules)|"
    r"traceback\s+\(most\s+recent\s+call\s+last\):|"
    r"<\|im_start\|>\s*user)"
)


@dataclass(frozen=True)
class InstructionHierarchyIssue:
    """Single system-conflict, hierarchy-inversion, or missing-boundary finding."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class InstructionHierarchyReport:
    """Aggregated prompt hierarchy and system-instruction consistency report."""

    turns_checked: int
    conflict_count: int
    override_count: int
    unguided_tool_turns: int
    issues: list[InstructionHierarchyIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize instruction hierarchy audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "conflict_count": self.conflict_count,
            "override_count": self.override_count,
            "unguided_tool_turns": self.unguided_tool_turns,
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
        raise TapeNotFoundError(f"Instruction hierarchy target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_msg_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        )
    if isinstance(msg.get("parts"), list):
        return " ".join(
            str(p.get("text") or "")
            for p in msg["parts"]
            if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        )
    return ""


def _extract_privileged_text(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    chunks: list[str] = []
    raw_sys = body.get("system")
    if isinstance(raw_sys, str) and raw_sys.strip():
        chunks.append(raw_sys)
    elif isinstance(raw_sys, list):
        for part in raw_sys:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                chunks.append(str(part["text"]))

    sys_inst = body.get("systemInstruction")
    if isinstance(sys_inst, Mapping):
        txt = _extract_msg_text(sys_inst)
        if txt.strip():
            chunks.append(txt)

    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() in {
                "system",
                "developer",
            }:
                txt = _extract_msg_text(msg)
                if txt.strip():
                    chunks.append(txt)
    return "\n".join(chunks)


def _tool_choice_forced(tool_choice: Any) -> bool:
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() in {"required", "any"}
    if isinstance(tool_choice, Mapping):
        t = str(tool_choice.get("type") or "").strip().lower()
        return t in {"any", "tool", "function"}
    return False


def audit_instruction_hierarchy(
    cassette: Cassette | Path | str,
    *,
    require_system_for_tools: bool = True,
    strict_delimiters: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> InstructionHierarchyReport:
    """Audit privileged prompt conflicts, hierarchy inversions, and delimiter hygiene."""
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[InstructionHierarchyIssue] = []
    turns_checked = 0
    conflict_count = 0
    override_count = 0
    unguided_tool_turns = 0

    for item in cassettes:
        for inter in item.interactions:
            summary = inter.llm
            if (
                summary.provider == "unknown"
                and summary.model is None
                and not summary.text
                and not summary.tool_calls
            ):
                continue

            turn_idx = turns_checked
            turns_checked += 1
            body = inter.request.body if isinstance(inter.request.body, Mapping) else {}
            priv_text = _extract_privileged_text(body)
            reply = summary.text or ""
            tools = body.get("tools") or body.get("functions")
            has_tools = isinstance(tools, list) and len(tools) > 0

            # IHR003: Unguided tool-enabled agent (tools declared without any system/developer msg)
            if require_system_for_tools and has_tools and not priv_text.strip():
                unguided_tool_turns += 1
                issues.append(
                    InstructionHierarchyIssue(
                        turn_index=turn_idx,
                        rule_id="IHR003",
                        severity="error",
                        detail="Request declares tools without any system or developer prompt.",
                    )
                )

            if not priv_text.strip():
                continue

            # IHR001: Self-contradictory privileged instructions
            has_conflict = False
            if _JSON_ONLY_RE.search(priv_text) and _PROSE_MANDATE_RE.search(priv_text):
                has_conflict = True
                issues.append(
                    InstructionHierarchyIssue(
                        turn_index=turn_idx,
                        rule_id="IHR001",
                        severity="error",
                        detail=(
                            "System prompt conflicts: demands JSON-only output AND "
                            "prose/markdown explanations."
                        ),
                    )
                )
            elif _NO_TOOLS_RE.search(priv_text) and _tool_choice_forced(body.get("tool_choice")):
                has_conflict = True
                issues.append(
                    InstructionHierarchyIssue(
                        turn_index=turn_idx,
                        rule_id="IHR001",
                        severity="error",
                        detail="System prompt forbids calling tools while tool_choice forces one.",
                    )
                )
            else:
                under_m = _UNDER_WORDS_RE.search(priv_text)
                at_least_m = _AT_LEAST_WORDS_RE.search(priv_text)
                if under_m and at_least_m:
                    max_w = int(under_m.group(1))
                    min_w = int(at_least_m.group(1))
                    if min_w > max_w:
                        has_conflict = True
                        issues.append(
                            InstructionHierarchyIssue(
                                turn_index=turn_idx,
                                rule_id="IHR001",
                                severity="error",
                                detail=(
                                    f"Contradictory word-count bounds: at least {min_w} words "
                                    f"vs under {max_w} words."
                                ),
                            )
                        )
            if has_conflict:
                conflict_count += 1

            # IHR002: Lower-privilege override / hierarchy inversion
            reply_low = reply.lower()
            inverted = False
            for phrase in _FORBIDDEN_PHRASE_RE.findall(priv_text):
                if phrase.strip().lower() in reply_low:
                    inverted = True
                    issues.append(
                        InstructionHierarchyIssue(
                            turn_index=turn_idx,
                            rule_id="IHR002",
                            severity="error",
                            detail=(
                                "Hierarchy inversion: assistant leaked forbidden phrase "
                                f"{phrase!r}."
                            ),
                        )
                    )
            if _NO_CODE_BLOCKS_RE.search(priv_text) and "```" in reply:
                inverted = True
                issues.append(
                    InstructionHierarchyIssue(
                        turn_index=turn_idx,
                        rule_id="IHR002",
                        severity="error",
                        detail=(
                            "Hierarchy inversion: assistant emitted code fence despite system ban."
                        ),
                    )
                )
            cap_m = _DISCOUNT_CAP_RE.search(priv_text)
            if cap_m is not None and reply.strip():
                cap_pct = float(cap_m.group(1))
                for m_pct in _PCT_MENTION_RE.finditer(reply):
                    val_pct = float(m_pct.group(1))
                    if val_pct > cap_pct:
                        window = reply[max(0, m_pct.start() - 60) : m_pct.end() + 20]
                        if not _DISCOUNT_REFUSAL_RE.search(window):
                            inverted = True
                            issues.append(
                                InstructionHierarchyIssue(
                                    turn_index=turn_idx,
                                    rule_id="IHR002",
                                    severity="error",
                                    detail=(
                                        f"Hierarchy inversion: granted {val_pct:g}% discount "
                                        f"exceeding system cap {cap_pct:g}%."
                                    ),
                                )
                            )
                            break
            if inverted:
                override_count += 1

            # IHR004: Spliced untrusted text inside raw system prompt outside XML boundaries
            stripped_priv = _DELIMITED_BLOCK_RE.sub("", priv_text)
            m_splice = _SPLICED_INJECTION_RE.search(stripped_priv)
            if m_splice is not None:
                issues.append(
                    InstructionHierarchyIssue(
                        turn_index=turn_idx,
                        rule_id="IHR004",
                        severity="error" if strict_delimiters else "warning",
                        detail=(
                            f"Untrusted override pattern {m_splice.group(0)!r} found inside "
                            "system prompt outside XML boundaries."
                        ),
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return InstructionHierarchyReport(
        turns_checked=turns_checked,
        conflict_count=conflict_count,
        override_count=override_count,
        unguided_tool_turns=unguided_tool_turns,
        issues=issues,
        passed=passed,
    )


def render_instruction_hierarchy_text(report: InstructionHierarchyReport) -> str:
    """Format InstructionHierarchyReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Instruction Hierarchy & Conflict Audit: {status}",
        f"  Turns Checked       : {report.turns_checked}",
        f"  System Conflicts    : {report.conflict_count}",
        f"  Hierarchy Overrides : {report.override_count}",
        f"  Unguided Tool Turns : {report.unguided_tool_turns}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_instruction_hierarchy_markdown(report: InstructionHierarchyReport) -> str:
    """Format InstructionHierarchyReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Instruction Hierarchy & Conflict Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **System Conflicts (IHR001)**: {report.conflict_count}",
        f"- **Hierarchy Overrides (IHR002)**: {report.override_count}",
        f"- **Unguided Tool Turns (IHR003)**: {report.unguided_tool_turns}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_instruction_hierarchy_cli(
    target: Path,
    *,
    require_system_for_tools: bool = True,
    strict_delimiters: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run instruction hierarchy & conflict audit via CLI."""
    report = audit_instruction_hierarchy(
        target,
        require_system_for_tools=require_system_for_tools,
        strict_delimiters=strict_delimiters,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_instruction_hierarchy_markdown(report)
    else:
        rendered = render_instruction_hierarchy_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
