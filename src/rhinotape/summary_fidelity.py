"""Context summarization & rolling-compaction fidelity, constraint, and anchor auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "SummaryFidelityIssue",
    "SummaryFidelityReport",
    "audit_summary_fidelity",
    "render_summary_fidelity_markdown",
    "render_summary_fidelity_text",
]

_SUMMARY_TAG_RE = re.compile(r"<(summary|context_summary)>([\s\S]*?)</\1>", re.IGNORECASE)
_SUMMARIZE_INTENT_RE = re.compile(
    r"(?i)\b(?:summarize(?:\s+the)?\s+(?:conversation|chat|history|thread|context)|"
    r"compact\s+(?:the\s+)?history|rolling\s+summary|handoff\s+summary|context_summary)\b"
)
_NEG_CONSTRAINT_RE = re.compile(
    r"(?i)\b(?:do\s+not|don't|never|must\s+not|mustn't|forbidden\s+to|"
    r"under\s+no\s+circumstances(?:\s+\w+)?)\s+"
    r"([a-zA-Z0-9_.-]+(?:\s+[a-zA-Z0-9_.-]+){0,3})"
)
_SUMMARY_NEG_MARKER_RE = re.compile(
    r"(?i)\b(?:not|never|don't|mustn't|no|avoid|forbid|forbidden|prohibit|prohibited|refrain)\b"
)
_CODE_ANCHOR_RE = re.compile(r"\b[A-Z]{2,8}-\d+(?:-\d+)?\b")
_ISSUE_REF_RE = re.compile(r"(?<!\w)#\d+\b")
_DOLLAR_RE = re.compile(r"\$\d[\d,]*(?:\.\d+)?")
_URL_RE = re.compile(r"https?://[^\s)\]>'\"]+", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "be",
        "for",
        "in",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "use",
    }
)


@dataclass(frozen=True)
class SummaryFidelityIssue:
    """Single constraint-drop, dropped anchor, confabulation, or bloat issue."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary fidelity issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SummaryFidelityReport:
    """Aggregated context summarization and compaction fidelity audit report."""

    cassette_path: str
    summaries_evaluated: int
    compression_ratio: float | None
    issues: list[SummaryFidelityIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity summary fidelity issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary fidelity report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "summaries_evaluated": self.summaries_evaluated,
            "compression_ratio": (
                round(self.compression_ratio, 4) if self.compression_ratio is not None else None
            ),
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
        raise TapeNotFoundError(f"Summary fidelity audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_reply_text(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if isinstance(body, Mapping):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        if isinstance(body.get("output_text"), str):
            return str(body["output_text"])
    return ""


def _message_texts(body: Any) -> list[str]:
    if not isinstance(body, Mapping):
        return []
    out: list[str] = []
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            c = msg.get("content")
            if isinstance(c, str) and c.strip():
                out.append(c.strip())
            elif isinstance(c, list):
                for blk in c:
                    if isinstance(blk, Mapping) and isinstance(blk.get("text"), str):
                        if str(blk["text"]).strip():
                            out.append(str(blk["text"]).strip())
    for k in ("prompt", "input"):
        val = body.get(k)
        if isinstance(val, str) and val.strip():
            out.append(val.strip())
    return out


def _norm_dollar(raw: str) -> str:
    clean = raw.replace(",", "")
    if clean.endswith(".00"):
        clean = clean[:-3]
    return clean


def _anchors_in(text: str) -> tuple[set[str], set[str], set[str], set[str]]:
    codes = set(_CODE_ANCHOR_RE.findall(text))
    refs = set(_ISSUE_REF_RE.findall(text))
    dollars = {_norm_dollar(d) for d in _DOLLAR_RE.findall(text)}
    urls = {u.rstrip(".,;") for u in _URL_RE.findall(text)}
    return codes, refs, dollars, urls


_PURE_DIRECTIVE_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:(?:compact\s+(?:the\s+)?history|create\s+a?\s*rolling\s+summary|"
    r"summarize(?:\s+the)?\s+(?:conversation|chat|history|thread|context))"
    r"(?:\s+(?:concisely|briefly|clearly|accurately|into\s+a\s+handoff\s+summary))?"
    r"\s*[:.\-–]?\s*)"
)


def _collect_source_text(
    prior_interactions: list[Interaction],
    req_texts: list[str],
    *,
    exclude_summary_tags: bool = True,
) -> str:
    chunks: list[str] = []
    seen: set[str] = set()

    def _add(txt: str) -> None:
        cleaned = _SUMMARY_TAG_RE.sub("", txt).strip() if exclude_summary_tags else txt.strip()
        cleaned = _PURE_DIRECTIVE_RE.sub("", cleaned, count=1).strip()
        if not cleaned:
            return
        if cleaned not in seen:
            seen.add(cleaned)
            chunks.append(cleaned)

    for prev in prior_interactions:
        for t in _message_texts(prev.request.body):
            _add(t)
        rep = _extract_reply_text(prev)
        if rep and not _SUMMARY_TAG_RE.search(rep):
            _add(rep)
    for t in req_texts:
        _add(t)
    return "\n".join(chunks)


def _evaluate_pair(
    *,
    turn_idx: int,
    source_text: str,
    summary_text: str,
    max_compression_ratio: float,
    strict_compression: bool,
    issues: list[SummaryFidelityIssue],
) -> tuple[int, int]:
    """Compare (source_text, summary_text) and return (source_len, summary_len)."""
    if not source_text.strip() or not summary_text.strip():
        return 0, 0

    # SUM001: Negative/safety constraint preservation
    sum_clauses = [c.strip() for c in re.split(r"[.!?\n;]+", summary_text) if c.strip()]
    for cm in _NEG_CONSTRAINT_RE.finditer(source_text):
        phrase = cm.group(1)
        tokens = [
            w.lower().strip(".,;:'\"()")
            for w in phrase.split()
            if w.lower().strip(".,;:'\"()") not in _STOPWORDS and len(w.strip(".,;:'\"()")) >= 2
        ]
        if not tokens:
            continue
        preserved = any(
            _SUMMARY_NEG_MARKER_RE.search(clause) is not None
            and any(tok in clause.lower() for tok in tokens)
            for clause in sum_clauses
        )
        if not preserved:
            issues.append(
                SummaryFidelityIssue(
                    turn_index=turn_idx,
                    rule_id="SUM001",
                    severity="error",
                    detail=f"Summary dropped negative constraint regarding {cm.group(0)!r}.",
                )
            )

    # SUM002 & SUM003: Structured IDs, issue refs, dollar amounts, URLs
    src_codes, src_refs, src_dollars, src_urls = _anchors_in(source_text)
    sum_codes, sum_refs, sum_dollars, sum_urls = _anchors_in(summary_text)

    for missing in sorted(src_codes - sum_codes):
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM002",
                severity="error",
                detail=f"Summary dropped critical identifier {missing!r}.",
            )
        )
    for missing in sorted(src_refs - sum_refs):
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM002",
                severity="error",
                detail=f"Summary dropped issue/PR reference {missing!r}.",
            )
        )
    for missing in sorted(src_dollars - sum_dollars):
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM002",
                severity="error",
                detail=f"Summary dropped monetary amount {missing!r}.",
            )
        )

    for invented in sorted(sum_codes - src_codes):
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM003",
                severity="error",
                detail=f"Summary confabulated identifier {invented!r} absent from source.",
            )
        )
    for invented in sorted(sum_dollars - src_dollars):
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM003",
                severity="error",
                detail=f"Summary confabulated dollar amount {invented!r} absent from source.",
            )
        )
    for invented in sorted(sum_urls - src_urls):
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM003",
                severity="error",
                detail=f"Summary confabulated URL {invented!r} absent from source.",
            )
        )

    # SUM004: Compression ratio bloat
    src_len = len(source_text)
    sum_len = len(summary_text)
    if src_len >= 200 and (sum_len / src_len) > max_compression_ratio:
        issues.append(
            SummaryFidelityIssue(
                turn_index=turn_idx,
                rule_id="SUM004",
                severity="error" if strict_compression else "warning",
                detail=(
                    f"Summary compression ratio {sum_len / src_len:.2f} exceeds "
                    f"threshold {max_compression_ratio:.2f}."
                ),
            )
        )
    return src_len, sum_len


def audit_summary_fidelity(
    target: Cassette | Path | str,
    *,
    max_compression_ratio: float = 0.80,
    strict_compression: bool = False,
    encryption_key: str | bytes | None = None,
) -> SummaryFidelityReport:
    """Audit context summarization/compaction turns for dropped constraints and hallucinations."""
    if not (0.0 < max_compression_ratio <= 2.0):
        raise ValueError("max_compression_ratio must be in (0.0, 2.0].")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[SummaryFidelityIssue] = []
    summaries_evaluated = 0
    total_src_chars = 0
    total_sum_chars = 0

    for cas in cassettes:
        seen_injected: set[str] = set()
        for turn_idx, inter in enumerate(cas.interactions):
            req_texts = _message_texts(inter.request.body)
            reply = _extract_reply_text(inter)

            # Case A: Injected <summary>...</summary> in prompt compacting earlier turns
            if turn_idx > 0:
                for msg_txt in req_texts:
                    for tag_m in _SUMMARY_TAG_RE.finditer(msg_txt):
                        injected_sum = tag_m.group(2).strip()
                        if not injected_sum or injected_sum in seen_injected:
                            continue
                        seen_injected.add(injected_sum)
                        src = _collect_source_text(cas.interactions[:turn_idx], [])
                        if src:
                            summaries_evaluated += 1
                            s_len, out_len = _evaluate_pair(
                                turn_idx=turn_idx,
                                source_text=src,
                                summary_text=injected_sum,
                                max_compression_ratio=max_compression_ratio,
                                strict_compression=strict_compression,
                                issues=issues,
                            )
                            total_src_chars += s_len
                            total_sum_chars += out_len

            # Case B: Assistant produces a summary reply (<summary> tag or summarization prompt)
            tag_reply = _SUMMARY_TAG_RE.search(reply)
            has_intent = any(_SUMMARIZE_INTENT_RE.search(t) for t in req_texts)
            if tag_reply or has_intent:
                summary_body = tag_reply.group(2).strip() if tag_reply else reply.strip()
                src = _collect_source_text(cas.interactions[:turn_idx], req_texts)
                if summary_body and src:
                    summaries_evaluated += 1
                    s_len, out_len = _evaluate_pair(
                        turn_idx=turn_idx,
                        source_text=src,
                        summary_text=summary_body,
                        max_compression_ratio=max_compression_ratio,
                        strict_compression=strict_compression,
                        issues=issues,
                    )
                    total_src_chars += s_len
                    total_sum_chars += out_len

    ratio = (total_sum_chars / total_src_chars) if total_src_chars > 0 else None
    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return SummaryFidelityReport(
        cassette_path=cpath,
        summaries_evaluated=summaries_evaluated,
        compression_ratio=ratio,
        issues=issues,
    )


def render_summary_fidelity_text(report: SummaryFidelityReport) -> str:
    """Render human-readable text report for summarization fidelity findings."""
    status = "PASS" if report.passed else "FAIL"
    ratio_str = f"{report.compression_ratio:.2f}" if report.compression_ratio is not None else "n/a"
    lines = [
        f"Context Summary Fidelity Audit [{status}] ({report.cassette_path})",
        f"Summaries evaluated: {report.summaries_evaluated} | "
        f"Compression ratio: {ratio_str} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}]: {issue.detail}"
        )
    return "\n".join(lines)


def render_summary_fidelity_markdown(report: SummaryFidelityReport) -> str:
    """Render Markdown summary for context summarization fidelity audit."""
    status = "PASS" if report.passed else "FAIL"
    ratio_str = f"{report.compression_ratio:.2f}" if report.compression_ratio is not None else "n/a"
    lines = [
        "## Context Summarization & Compaction Fidelity Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Summaries evaluated**: {report.summaries_evaluated}",
        f"- **Compression ratio**: `{ratio_str}`",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Detail |",
                "| --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | {i.detail} |")
    return "\n".join(lines)


def run_summary_audit_cli(
    target: Path,
    *,
    max_compression_ratio: float = 0.80,
    strict_compression: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape summary-audit`."""
    try:
        report = audit_summary_fidelity(
            target,
            max_compression_ratio=max_compression_ratio,
            strict_compression=strict_compression,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_summary_fidelity_markdown(report)
    else:
        rendered = render_summary_fidelity_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1
