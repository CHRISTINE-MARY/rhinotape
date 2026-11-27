"""Inline source citation bounds, format, presence, and verbatim quote verifier."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "CitationAuditReport",
    "CitationIssue",
    "render_citations_markdown",
    "render_citations_text",
    "verify_citations",
]

_EMPTY_BRACKET_RE = re.compile(r"(?:^|[^\\])\[\](?![(\[])")
_NUMERIC_CITE_RE = re.compile(r"(?<!\\)\[(\s*\d+(?:\s*,\s*\d+)*\s*)\](?![(\[])")
_KEYED_CITE_RE = re.compile(r"(?i)(?<!\\)\[((?:doc|source)_(\d+))\](?![(\[])")
_QUOTE_CITE_RE = re.compile(r'"([^"\n]{15,120})"\s*\[(\d+)\](?![(\[])')
_CITE_DIRECTIVE_RE = re.compile(r"(?i)\bcite\s+(?:your\s+)?sources\b|\binclude\s+citations\b")

_NUMBERED_BLOCK_RE = re.compile(
    r"(?m)^\s*\[(\d+)\]\s+(.+?)(?=(?:\n\s*\[\d+\]\s)|\Z)",
    re.S,
)
_XML_DOC_RE = re.compile(r'(?is)<doc\s+(?:id|index)=["\']?(\d+)["\']?\s*>(.*?)</doc>')
_SOURCE_LINE_RE = re.compile(r"(?mi)^\s*Source\s+(\d+)\s*:\s*(.+)$")
_KEYED_LINE_RE = re.compile(r"(?mi)^\s*\[(?:doc|source)_(\d+)\]\s*[:\-]?\s*(.+)$")


@dataclass(frozen=True)
class CitationIssue:
    """Single inline citation formatting, bounds, missing, or quote-grounding defect."""

    rule_id: str
    turn_index: int
    citation: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "citation": self.citation,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CitationAuditReport:
    """Suite-wide inline source citation and quote attribution verification report."""

    target: str
    turns_checked: int
    citations_found: int
    sources_detected: int
    issues: tuple[CitationIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_checked": self.turns_checked,
            "citations_found": self.citations_found,
            "sources_detected": self.sources_detected,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _norm_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _flatten_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node:
            yield node
        return
    if isinstance(node, Mapping):
        for key in ("text", "content", "parts", "data", "body", "snippet", "passage"):
            if key in node:
                yield from _flatten_strings(node[key])
        return
    if isinstance(node, Sequence) and not isinstance(node, (bytes, bytearray)):
        for item in node:
            yield from _flatten_strings(item)


def _extract_tool_payload_sources(raw_content: Any) -> list[str]:
    if isinstance(raw_content, str):
        stripped = raw_content.strip()
        if not stripped:
            return []
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [stripped]
            return _extract_tool_payload_sources(parsed)
        return [stripped]
    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (bytes, bytearray)):
        if raw_content:
            return [
                json.dumps(item, ensure_ascii=False) if not isinstance(item, str) else item
                for item in raw_content
            ]
        return []
    if isinstance(raw_content, Mapping):
        for list_key in ("documents", "results", "chunks", "sources", "items"):
            val = raw_content.get(list_key)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)) and val:
                return [
                    json.dumps(item, ensure_ascii=False) if not isinstance(item, str) else item
                    for item in val
                ]
        return [json.dumps(dict(raw_content), ensure_ascii=False)]
    return []


def _harvest_explicit_markers(text: str, indexed: dict[int, str]) -> None:
    for pat in (_NUMBERED_BLOCK_RE, _XML_DOC_RE, _SOURCE_LINE_RE, _KEYED_LINE_RE):
        for m in pat.finditer(text):
            idx = int(m.group(1))
            body = m.group(2).strip()
            if idx >= 1 and body and idx not in indexed:
                indexed[idx] = body


def _extract_turn_sources(inter: Interaction) -> tuple[int, dict[int, str], str]:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return (0, {}, "")

    prompt_parts: list[str] = []
    indexed: dict[int, str] = {}
    implicit_sources: list[str] = []

    for key in ("system", "systemInstruction", "system_instruction", "instructions"):
        val = body.get(key)
        if val is not None:
            for s in _flatten_strings(val):
                prompt_parts.append(s)
                _harvest_explicit_markers(s, indexed)

    msgs = body.get("messages")
    if isinstance(msgs, Sequence) and not isinstance(msgs, (bytes, bytearray)):
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            content = msg.get("content")
            if role == "tool":
                implicit_sources.extend(_extract_tool_payload_sources(content))
                continue
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
                for block in content:
                    if not isinstance(block, Mapping):
                        continue
                    btype = str(block.get("type") or "").lower()
                    if btype == "tool_result":
                        implicit_sources.extend(_extract_tool_payload_sources(block.get("content")))
                    elif btype == "document":
                        doc_txt = " ".join(_flatten_strings(block))
                        if doc_txt.strip():
                            implicit_sources.append(doc_txt.strip())
            if role in {"system", "developer", "user"}:
                for s in _flatten_strings(content):
                    prompt_parts.append(s)
                    _harvest_explicit_markers(s, indexed)

    for key in ("prompt", "input"):
        val = body.get(key)
        if val is not None:
            for s in _flatten_strings(val):
                prompt_parts.append(s)
                _harvest_explicit_markers(s, indexed)

    next_idx = max(indexed.keys(), default=0) + 1
    for src_txt in implicit_sources:
        indexed[next_idx] = src_txt
        next_idx += 1

    source_count = max(indexed.keys(), default=0)
    return (source_count, indexed, "\n".join(prompt_parts))


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Citation verification target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def verify_citations(
    target: Cassette | Path | str,
    *,
    require_citations: bool = False,
    encryption_key: str | bytes | None = None,
) -> CitationAuditReport:
    """Verify inline citation indices, presence when required, and verbatim quote grounding."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    turns_checked = 0
    total_citations = 0
    total_sources = 0
    issues: list[CitationIssue] = []

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            turns_checked += 1
            source_count, indexed_sources, prompt_text = _extract_turn_sources(inter)
            total_sources += source_count
            out_text = inter.llm.text or ""
            turn_citations = 0

            for _m in _EMPTY_BRACKET_RE.finditer(out_text):
                issues.append(
                    CitationIssue(
                        rule_id="CIT001",
                        turn_index=turn_idx,
                        citation="[]",
                        detail="Empty citation bracket [] found in assistant output.",
                    )
                )

            for m in _NUMERIC_CITE_RE.finditer(out_text):
                raw_nums = m.group(1)
                for tok in raw_nums.split(","):
                    num = int(tok.strip())
                    turn_citations += 1
                    total_citations += 1
                    cite_lbl = f"[{num}]"
                    if num == 0:
                        issues.append(
                            CitationIssue(
                                rule_id="CIT001",
                                turn_index=turn_idx,
                                citation=cite_lbl,
                                detail="Citation index [0] is invalid for 1-based sources.",
                            )
                        )
                    elif source_count == 0 or num > source_count:
                        issues.append(
                            CitationIssue(
                                rule_id="CIT002",
                                turn_index=turn_idx,
                                citation=cite_lbl,
                                detail=(
                                    f"Citation {cite_lbl} out of bounds for "
                                    f"{source_count} available source(s)."
                                ),
                            )
                        )

            for km in _KEYED_CITE_RE.finditer(out_text):
                cite_lbl = f"[{km.group(1)}]"
                num = int(km.group(2))
                turn_citations += 1
                total_citations += 1
                if num == 0:
                    issues.append(
                        CitationIssue(
                            rule_id="CIT001",
                            turn_index=turn_idx,
                            citation=cite_lbl,
                            detail=f"Malformed 0-indexed keyed citation {cite_lbl}.",
                        )
                    )
                elif source_count == 0 or num > source_count:
                    issues.append(
                        CitationIssue(
                            rule_id="CIT002",
                            turn_index=turn_idx,
                            citation=cite_lbl,
                            detail=(
                                f"Keyed citation {cite_lbl} out of bounds for "
                                f"{source_count} available source(s)."
                            ),
                        )
                    )

            for qm in _QUOTE_CITE_RE.finditer(out_text):
                quote_str = qm.group(1)
                idx = int(qm.group(2))
                if idx in indexed_sources:
                    if _norm_ws(quote_str) not in _norm_ws(indexed_sources[idx]):
                        issues.append(
                            CitationIssue(
                                rule_id="CIT004",
                                turn_index=turn_idx,
                                citation=f"[{idx}]",
                                detail=(
                                    f"Verbatim quote {quote_str[:40]!r} does not match "
                                    f"source [{idx}]."
                                ),
                            )
                        )

            asked_for_citations = _CITE_DIRECTIVE_RE.search(prompt_text) is not None
            if (
                (require_citations or asked_for_citations)
                and source_count > 0
                and len(out_text.strip()) > 30
                and turn_citations == 0
            ):
                issues.append(
                    CitationIssue(
                        rule_id="CIT003",
                        turn_index=turn_idx,
                        citation="",
                        detail=(
                            f"Response omitted required inline citations despite "
                            f"{source_count} grounded source(s)."
                        ),
                    )
                )

    return CitationAuditReport(
        target=target_label,
        turns_checked=turns_checked,
        citations_found=total_citations,
        sources_detected=total_sources,
        issues=tuple(issues),
        passed=not issues,
    )


def render_citations_text(report: CitationAuditReport) -> str:
    """Format CitationAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Citation & Source Attribution Audit: {status}",
        f"  Target           : {report.target}",
        f"  Turns Checked    : {report.turns_checked}",
        f"  Sources Detected : {report.sources_detected}",
        f"  Citations Found  : {report.citations_found}",
        f"  Issues           : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [turn {issue.turn_index}] {issue.rule_id} {issue.citation}: {issue.detail}"
        )
    return "\n".join(lines)


def render_citations_markdown(report: CitationAuditReport) -> str:
    """Format CitationAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Citation & Source Attribution Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Sources Detected**: {report.sources_detected}",
        f"- **Citations Found**: {report.citations_found}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Citation | Detail |",
                "| ---: | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| {i.turn_index} | `{i.rule_id}` | `{i.citation}` | {i.detail} |")
    return "\n".join(lines)


def run_citations_cli(
    target: Path,
    *,
    require_citations: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run inline citation verification from CLI."""
    report = verify_citations(
        target,
        require_citations=require_citations,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_citations_markdown(report)
    else:
        rendered = render_citations_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
