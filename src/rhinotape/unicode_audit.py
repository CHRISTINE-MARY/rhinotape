"""Unicode integrity auditor: Trojan-Source BiDi, homoglyphs, U+FFFD, and mojibake."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "UnicodeAuditIssue",
    "UnicodeAuditReport",
    "audit_unicode_integrity",
    "render_unicode_markdown",
    "render_unicode_text",
]

_BIDI_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-\u0370-\u03ff\u0400-\u04ff]{3,}")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_CONFUSABLE_SCRIPT_RE = re.compile(r"[\u0370-\u03ff\u0400-\u04ff]")
_REPLACE_SURR_RE = re.compile(r"[\ufffd\ud800-\udfff]")
_MOJIBAKE_RE = re.compile(r"(?:Ã©|Ã¨|Ã¢|Ã¼|Ã±|Ã¶|Ã§|Ã¡|â€™|â€œ|â€\x9d|â€”|â€“)")


@dataclass(frozen=True)
class UnicodeAuditIssue:
    """Single Unicode security spoof or encoding corruption defect."""

    rule_id: str
    turn_index: int
    location: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class UnicodeAuditReport:
    """Suite-wide Unicode Trojan-Source, homoglyph, and encoding corruption report."""

    target: str
    turns_checked: int
    issues: tuple[UnicodeAuditIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_checked": self.turns_checked,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _iter_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node:
            yield node
        return
    if isinstance(node, Mapping):
        for v in node.values():
            yield from _iter_strings(v)
        return
    if isinstance(node, Sequence) and not isinstance(node, (bytes, bytearray)):
        for item in node:
            yield from _iter_strings(item)


def _scan_text_fragment(
    turn_idx: int,
    location: str,
    text: str,
    *,
    check_mojibake: bool,
    seen: set[tuple[str, int, str]],
    issues: list[UnicodeAuditIssue],
) -> None:
    if not text or text.isascii():
        return

    bidi_m = _BIDI_RE.search(text)
    if bidi_m is not None:
        key = ("UNI001", turn_idx, location)
        if key not in seen:
            seen.add(key)
            cp = ord(bidi_m.group(0))
            issues.append(
                UnicodeAuditIssue(
                    rule_id="UNI001",
                    turn_index=turn_idx,
                    location=location,
                    detail=f"Trojan-Source BiDi override/isolate control char U+{cp:04X} detected.",
                )
            )

    for tok_m in _TOKEN_RE.finditer(text):
        tok = tok_m.group(0)
        if _ASCII_LETTER_RE.search(tok) and _CONFUSABLE_SCRIPT_RE.search(tok):
            key = ("UNI002", turn_idx, location)
            if key not in seen:
                seen.add(key)
                issues.append(
                    UnicodeAuditIssue(
                        rule_id="UNI002",
                        turn_index=turn_idx,
                        location=location,
                        detail=f"Mixed-script homoglyph identifier/domain token {tok!r} detected.",
                    )
                )
            break

    rep_m = _REPLACE_SURR_RE.search(text)
    if rep_m is not None:
        key = ("UNI003", turn_idx, location)
        if key not in seen:
            seen.add(key)
            rcp = ord(rep_m.group(0))
            issues.append(
                UnicodeAuditIssue(
                    rule_id="UNI003",
                    turn_index=turn_idx,
                    location=location,
                    detail=(f"Corrupted UTF-8 replacement or surrogate char U+{rcp:04X} detected."),
                )
            )

    if check_mojibake:
        moj_m = _MOJIBAKE_RE.search(text)
        if moj_m is not None:
            key = ("UNI004", turn_idx, location)
            if key not in seen:
                seen.add(key)
                issues.append(
                    UnicodeAuditIssue(
                        rule_id="UNI004",
                        turn_index=turn_idx,
                        location=location,
                        detail=f"UTF-8-as-Latin-1 mojibake sequence {moj_m.group(0)!r} detected.",
                    )
                )


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Unicode audit target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def audit_unicode_integrity(
    target: Cassette | Path | str,
    *,
    check_mojibake: bool = True,
    encryption_key: str | bytes | None = None,
) -> UnicodeAuditReport:
    """Scan requests, tool calls, SSE chunks, and replies for Unicode attacks or corruption."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    turns_checked = 0
    issues: list[UnicodeAuditIssue] = []

    for cas in cassettes:
        seen: set[tuple[str, int, str]] = set()
        for turn_idx, inter in enumerate(cas.interactions):
            turns_checked += 1
            for req_str in _iter_strings(inter.request.body):
                _scan_text_fragment(
                    turn_idx,
                    "request.body",
                    req_str,
                    check_mojibake=check_mojibake,
                    seen=seen,
                    issues=issues,
                )
            for tc in inter.llm.tool_calls:
                loc = f"tool:{tc.name}"
                _scan_text_fragment(
                    turn_idx,
                    loc,
                    tc.name,
                    check_mojibake=check_mojibake,
                    seen=seen,
                    issues=issues,
                )
                for arg_s in _iter_strings(tc.arguments):
                    _scan_text_fragment(
                        turn_idx,
                        loc,
                        arg_s,
                        check_mojibake=check_mojibake,
                        seen=seen,
                        issues=issues,
                    )
            if inter.llm.text:
                _scan_text_fragment(
                    turn_idx,
                    "llm.text",
                    inter.llm.text,
                    check_mojibake=check_mojibake,
                    seen=seen,
                    issues=issues,
                )
            if inter.llm.thinking:
                _scan_text_fragment(
                    turn_idx,
                    "llm.thinking",
                    inter.llm.thinking,
                    check_mojibake=check_mojibake,
                    seen=seen,
                    issues=issues,
                )
            if inter.response.stream_chunks:
                _scan_text_fragment(
                    turn_idx,
                    "response.stream_chunks",
                    "".join(inter.response.stream_chunks),
                    check_mojibake=check_mojibake,
                    seen=seen,
                    issues=issues,
                )

    return UnicodeAuditReport(
        target=target_label,
        turns_checked=turns_checked,
        issues=tuple(issues),
        passed=not issues,
    )


def render_unicode_text(report: UnicodeAuditReport) -> str:
    """Format UnicodeAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Unicode Integrity Audit: {status}",
        f"  Target       : {report.target}",
        f"  Turns Checked: {report.turns_checked}",
        f"  Issues       : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.location}): {issue.detail}"
        )
    return "\n".join(lines)


def render_unicode_markdown(report: UnicodeAuditReport) -> str:
    """Format UnicodeAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Unicode Integrity Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Location | Detail |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.location}` | {i.detail} |")
    return "\n".join(lines)


def run_unicode_audit_cli(
    target: Path,
    *,
    check_mojibake: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute Unicode integrity & spoof audit via CLI."""
    report = audit_unicode_integrity(
        target,
        check_mojibake=check_mojibake,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_unicode_markdown(report)
    else:
        rendered = render_unicode_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
