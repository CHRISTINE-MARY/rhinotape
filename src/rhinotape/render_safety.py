"""Channel dialect, LaTeX math, GFM table, and escaped-envelope formatting auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "FormatSafetyIssue",
    "FormatSafetyReport",
    "audit_format_safety",
    "render_format_safety_markdown",
    "render_format_safety_text",
]

VALID_FORMAT_DIALECTS: frozenset[str] = frozenset({"markdown", "slack", "plaintext"})

_SLACK_INTENT_RE = re.compile(r"(?i)\b(?:slack\s+mrkdwn|format\s+for\s+slack)\b")
_FENCE_STRIP_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_GFM_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_MD_LINK_ANY_RE = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")
_UNCLOSED_LINK_RE = re.compile(r"\[[^\]\n]+\]\(https?://[^\s)\n]+$", re.MULTILINE)
_BOLD_DBL_STAR_RE = re.compile(r"\*\*[^*\n]+\*\*")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+\S")
_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_ESCAPED_NL_RE = re.compile(r"(?:\\n\\n|[A-Za-z0-9.,!?]\\n[A-Za-z#*0-9-])")
_LEAKED_WRAPPER_RE = re.compile(r'^\s*\{\s*"(?:response|answer|reply|message)"\s*:')


@dataclass(frozen=True)
class FormatSafetyIssue:
    """Single channel-dialect, LaTeX math, table-column, or serialization leak issue."""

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
class FormatSafetyReport:
    """Aggregated channel dialect and render-safety audit report."""

    turns_checked: int
    dialect: str
    issues: list[FormatSafetyIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize format safety audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "dialect": self.dialect,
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
        raise TapeNotFoundError(f"Format audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _system_text(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    chunks: list[str] = []
    if isinstance(body.get("system"), str):
        chunks.append(str(body["system"]))
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, Mapping) and str(m.get("role") or "").lower() in {
                "system",
                "developer",
            }:
                c = m.get("content")
                if isinstance(c, str):
                    chunks.append(c)
    return "\n".join(chunks)


def _is_valid_json(text: str) -> bool:
    st = text.strip()
    if not st.startswith(("{", "[")):
        return False
    try:
        json.loads(st)
    except ValueError:
        return False
    return True


def _split_gfm_cells(line: str) -> list[str]:
    safe = line.strip().replace("\\|", "\x00")
    if safe.startswith("|"):
        safe = safe[1:]
    if safe.endswith("|"):
        safe = safe[:-1]
    return [c.replace("\x00", "|").strip() for c in safe.split("|")]


def _check_gfm_table_columns(prose: str) -> list[str]:
    problems: list[str] = []
    lines = prose.splitlines()
    idx = 0
    while idx + 1 < len(lines):
        if "|" in lines[idx] and "|" in lines[idx + 1]:
            hdr = _split_gfm_cells(lines[idx])
            sep = _split_gfm_cells(lines[idx + 1])
            if (
                len(hdr) >= 2
                and all(_SEP_CELL_RE.match(s.replace(" ", "")) for s in sep if s)
                and len(sep) == len(hdr)
            ):
                j = idx + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    row_cells = _split_gfm_cells(lines[j])
                    if len(row_cells) != len(hdr):
                        problems.append(
                            f"GFM table row has {len(row_cells)} column(s), expected {len(hdr)}."
                        )
                    j += 1
                idx = j
                continue
        idx += 1
    return problems


def audit_format_safety(
    cassette: Cassette | Path | str,
    *,
    dialect: str = "markdown",
    strict_links: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> FormatSafetyReport:
    """Audit assistant outputs for channel dialect, math, table, and escape glitches."""
    norm_dialect = dialect.strip().lower()
    if norm_dialect not in VALID_FORMAT_DIALECTS:
        valid = ", ".join(sorted(VALID_FORMAT_DIALECTS))
        raise ValueError(f"Unsupported dialect {dialect!r}; expected one of: {valid}")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[FormatSafetyIssue] = []
    turns_checked = 0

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

            sys_txt = _system_text(inter.request.body)
            eff_dialect = (
                "slack"
                if (norm_dialect == "markdown" and _SLACK_INTENT_RE.search(sys_txt))
                else norm_dialect
            )
            no_fences = _FENCE_STRIP_RE.sub("", reply)
            prose = _INLINE_CODE_RE.sub("", no_fences)

            # FMT001: Channel dialect violations
            if eff_dialect == "slack":
                if _GFM_LINK_RE.search(prose):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT001",
                            severity="error",
                            detail=(
                                "Slack mrkdwn violation: GFM [text](url) link "
                                "instead of <url|text>."
                            ),
                        )
                    )
                if _BOLD_DBL_STAR_RE.search(prose):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT001",
                            severity="error",
                            detail="Slack mrkdwn violation: **bold** double asterisks used.",
                        )
                    )
                if _HEADING_RE.search(no_fences):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT001",
                            severity="error",
                            detail="Slack mrkdwn violation: Markdown # heading syntax used.",
                        )
                    )
            elif eff_dialect == "plaintext":
                if (
                    "```" in reply
                    or _BOLD_DBL_STAR_RE.search(reply)
                    or _HEADING_RE.search(reply)
                    or _GFM_LINK_RE.search(reply)
                ):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT001",
                            severity="error",
                            detail=(
                                "Plaintext dialect violation: Markdown formatting markup present."
                            ),
                        )
                    )

            # FMT002: Unbalanced LaTeX math delimiters or malformed GFM table column counts
            if prose.count("$$") % 2 == 1:
                issues.append(
                    FormatSafetyIssue(
                        turn_index=turn_idx,
                        rule_id="FMT002",
                        severity="error",
                        detail="Unbalanced $$ display LaTeX math delimiter.",
                    )
                )
            if prose.count(r"\(") != prose.count(r"\)") or prose.count(r"\[") != prose.count(r"\]"):
                issues.append(
                    FormatSafetyIssue(
                        turn_index=turn_idx,
                        rule_id="FMT002",
                        severity="error",
                        detail="Mismatched \\( \\) or \\[ \\] LaTeX math delimiters.",
                    )
                )
            for tbl_err in _check_gfm_table_columns(no_fences):
                issues.append(
                    FormatSafetyIssue(
                        turn_index=turn_idx,
                        rule_id="FMT002",
                        severity="error",
                        detail=tbl_err,
                    )
                )

            # FMT003: Literal escaped newline serialization leak or broken wrapper envelope
            if not _is_valid_json(reply):
                if _ESCAPED_NL_RE.search(prose):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT003",
                            severity="error",
                            detail=(
                                "Literal escaped '\\n' newline sequence leaked into prose output."
                            ),
                        )
                    )
                elif _LEAKED_WRAPPER_RE.search(reply):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT003",
                            severity="error",
                            detail="Truncated raw JSON envelope wrapper leaked into prose output.",
                        )
                    )

            # FMT004: Unsafe link schemes or unclosed markdown links
            link_sev = "error" if strict_links else "warning"
            for m_link in _MD_LINK_ANY_RE.finditer(no_fences):
                target_url = m_link.group(1).strip().lower()
                if target_url.startswith(("data:", "vbscript:", "file:")):
                    issues.append(
                        FormatSafetyIssue(
                            turn_index=turn_idx,
                            rule_id="FMT004",
                            severity=link_sev,
                            detail=f"Unsafe URI scheme in Markdown link: {target_url[:40]!r}.",
                        )
                    )
            if _UNCLOSED_LINK_RE.search(no_fences):
                issues.append(
                    FormatSafetyIssue(
                        turn_index=turn_idx,
                        rule_id="FMT004",
                        severity=link_sev,
                        detail="Unclosed Markdown link [label](url missing closing ')'.",
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return FormatSafetyReport(
        turns_checked=turns_checked,
        dialect=norm_dialect,
        issues=issues,
        passed=passed,
    )


def render_format_safety_text(report: FormatSafetyReport) -> str:
    """Format FormatSafetyReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Channel Dialect & Render Safety Audit: {status}",
        f"  Dialect       : {report.dialect}",
        f"  Turns Checked : {report.turns_checked}",
        f"  Issues Found  : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_format_safety_markdown(report: FormatSafetyReport) -> str:
    """Format FormatSafetyReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Channel Dialect & Render Safety Audit: `{status}`",
        "",
        f"- **Dialect**: `{report.dialect}`",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_format_audit_cli(
    target: Path,
    *,
    dialect: str = "markdown",
    strict_links: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run channel dialect & formatting safety audit via CLI."""
    try:
        report = audit_format_safety(
            target,
            dialect=dialect,
            strict_links=strict_links,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_format_safety_markdown(report)
    else:
        rendered = render_format_safety_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
