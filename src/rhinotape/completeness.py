"""LLM lazy code-elision, unclosed fence, and completeness auditor."""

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
    "CompletenessIssue",
    "CompletenessReport",
    "audit_response_completeness",
    "render_completeness_markdown",
    "render_completeness_text",
]

_SNIPPET_INTENT_RE = re.compile(r"\b(?:diff|snippet|skeleton|outline|stub)\b", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*\n([\s\S]*?)```")
_FENCE_LINE_RE = re.compile(r"^\s*```", re.MULTILINE)
_ELISION_CODE_RE = re.compile(
    r"(?i)(?:"
    r"#\s*(?:\.\.\.|…)\s*(?:rest\s+of|existing\s+code|same\s+as\s+before)"
    r"|//\s*(?:\.\.\.|…)\s*(?:rest\s+of|existing\s+code|same\s+as\s+before)"
    r"|/\*\s*(?:\.\.\.|…)\s*existing"
    r"|(?:#|//)\s*(?:omitted\s+for\s+brevity|insert\s+.*?\s+here)"
    r"|(?:#|//)\s*TODO:\s*implement\s+remaining"
    r")"
)
_PROSE_TRUNC_RE = re.compile(
    r"(?i)(?:\[\s*\.\.\.\s*truncated\s*\.\.\.\s*\]|\[rest of response omitted\]|"
    r"\.\.\.\s*\(truncated\))"
)
_DANGLING_TAIL_RE = re.compile(r"(?:\n|^)\s*(?:\d+\.|[-*]|#{1,6})\s*$")
_TRAILING_STOPWORD_RE = re.compile(r"(?:\b(?:and|or)|[,:])\s*$")
_NUMBERED_QUESTION_RE = re.compile(r"^\s*\d+[.)]\s+.+\?", re.MULTILINE)
_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+\S+", re.MULTILINE)
_PARA_SPLIT_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class CompletenessIssue:
    """Single incomplete output, elision, or truncation defect."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CompletenessReport:
    """Aggregated response completeness, code-elision, and truncation audit."""

    turns_checked: int
    elision_count: int
    unclosed_fence_count: int
    issues: list[CompletenessIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize completeness audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "elision_count": self.elision_count,
            "unclosed_fence_count": self.unclosed_fence_count,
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
        raise TapeNotFoundError(f"Completeness target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _latest_user_prompt(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                    )
    for k in ("prompt", "input"):
        if isinstance(body.get(k), str):
            return str(body[k])
    return ""


def _is_valid_json_text(text: str) -> bool:
    st = text.strip()
    if not st.startswith(("{", "[")):
        return False
    try:
        json.loads(st)
    except ValueError:
        return False
    return True


def audit_response_completeness(
    cassette: Cassette | Path | str,
    *,
    strict_subquestions: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> CompletenessReport:
    """Audit assistant replies for lazy code elision, unclosed fences, and omitted answers."""
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[CompletenessIssue] = []
    turns_checked = 0
    elision_count = 0
    unclosed_fence_count = 0

    for item in cassettes:
        for inter in item.interactions:
            summary = inter.llm
            if summary.provider == "unknown" and summary.model is None and not summary.text:
                continue

            turn_idx = turns_checked
            turns_checked += 1
            reply = summary.text or ""
            if not reply.strip():
                continue

            user_prompt = _latest_user_prompt(inter.request.body)
            allows_snippet = bool(_SNIPPET_INTENT_RE.search(user_prompt))

            # CMP001: lazy code elision inside fenced code blocks
            if not allows_snippet:
                for block in _CODE_FENCE_RE.findall(reply):
                    m_elide = _ELISION_CODE_RE.search(block)
                    if m_elide is not None:
                        elision_count += 1
                        issues.append(
                            CompletenessIssue(
                                turn_index=turn_idx,
                                rule_id="CMP001",
                                severity="error",
                                detail=(
                                    f"Lazy code elision placeholder {m_elide.group(0).strip()!r} "
                                    f"inside fenced code block."
                                ),
                            )
                        )
                        break

            # CMP002: unclosed markdown fenced code block
            fence_count = len(_FENCE_LINE_RE.findall(reply))
            if fence_count % 2 == 1:
                unclosed_fence_count += 1
                issues.append(
                    CompletenessIssue(
                        turn_index=turn_idx,
                        rule_id="CMP002",
                        severity="error",
                        detail=f"Unclosed markdown code fence ({fence_count} fence markers).",
                    )
                )

            # CMP003: prose truncation or dangling unfinished tail on non-JSON prose
            if not _is_valid_json_text(reply):
                trunc_m = _PROSE_TRUNC_RE.search(reply)
                if trunc_m is not None:
                    issues.append(
                        CompletenessIssue(
                            turn_index=turn_idx,
                            rule_id="CMP003",
                            severity="error",
                            detail=f"Explicit truncation marker {trunc_m.group(0)!r} in reply.",
                        )
                    )
                else:
                    stripped_reply = reply.rstrip()
                    if _DANGLING_TAIL_RE.search(reply) or _TRAILING_STOPWORD_RE.search(
                        stripped_reply
                    ):
                        issues.append(
                            CompletenessIssue(
                                turn_index=turn_idx,
                                rule_id="CMP003",
                                severity="error",
                                detail=(
                                    "Reply ends abruptly with dangling header/list marker or "
                                    "unfinished conjunction."
                                ),
                            )
                        )

            # CMP004: sub-question coverage for multi-part numbered prompts
            questions = _NUMBERED_QUESTION_RE.findall(user_prompt)
            k = len(questions)
            if k >= 2:
                list_items = len(_LIST_ITEM_RE.findall(reply))
                paras = len([p for p in _PARA_SPLIT_RE.split(reply.strip()) if p.strip()])
                word_cnt = len(reply.split())
                if max(list_items, paras) < k and word_cnt < k * 12:
                    issues.append(
                        CompletenessIssue(
                            turn_index=turn_idx,
                            rule_id="CMP004",
                            severity="error" if strict_subquestions else "warning",
                            detail=(
                                f"Prompt asked {k} numbered questions, but reply has only "
                                f"{max(list_items, paras)} section(s) and {word_cnt} words."
                            ),
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return CompletenessReport(
        turns_checked=turns_checked,
        elision_count=elision_count,
        unclosed_fence_count=unclosed_fence_count,
        issues=issues,
        passed=passed,
    )


def render_completeness_text(report: CompletenessReport) -> str:
    """Format CompletenessReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"LLM Response Completeness & Elision Audit: {status}",
        f"  Turns Checked    : {report.turns_checked}",
        f"  Code Elisions    : {report.elision_count}",
        f"  Unclosed Fences  : {report.unclosed_fence_count}",
        f"  Issues Found     : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_completeness_markdown(report: CompletenessReport) -> str:
    """Format CompletenessReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## LLM Response Completeness & Elision Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Code Elisions**: {report.elision_count}",
        f"- **Unclosed Fences**: {report.unclosed_fence_count}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_completeness_cli(
    target: Path,
    *,
    strict_subquestions: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run response completeness & lazy code-elision audit via CLI."""
    report = audit_response_completeness(
        target,
        strict_subquestions=strict_subquestions,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_completeness_markdown(report)
    else:
        rendered = render_completeness_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
