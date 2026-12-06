"""Grounding, RAG citation integrity, and tool-output numeric fidelity verifier."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction

__all__ = [
    "GroundingIssue",
    "GroundingReport",
    "render_grounding_markdown",
    "render_grounding_text",
    "verify_grounding",
]

_FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_BRACKET_CITE_RE = re.compile(r"(?<![A-Za-z0-9_])\[(\d{1,3})\](?!\s*[\(:])")
_URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:,\d{3})*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[A-Za-z0-9_]{4,}")
_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "been",
        "before",
        "between",
        "could",
        "first",
        "from",
        "have",
        "into",
        "just",
        "more",
        "most",
        "only",
        "other",
        "over",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "under",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
        "your",
    }
)


@dataclass(frozen=True)
class GroundingIssue:
    """Single groundedness, citation, or numeric fidelity defect detected in output."""

    kind: str
    turn_index: int
    detail: str
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "turn_index": self.turn_index,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class GroundingReport:
    """Verification report measuring citation validity and lexical/numeric grounding."""

    path: str
    turns_checked: int
    lexical_grounding_score: float
    citations_found: int
    valid_citations: int
    issues: tuple[GroundingIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "turns_checked": self.turns_checked,
            "lexical_grounding_score": round(self.lexical_grounding_score, 4),
            "citations_found": self.citations_found,
            "valid_citations": self.valid_citations,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _collect_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
        return
    if isinstance(obj, Mapping):
        for val in obj.values():
            _collect_strings(val, out)
        return
    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        for item in obj:
            _collect_strings(item, out)


def _extract_turn_context_parts(inter: Interaction, extra_context: Sequence[str]) -> list[str]:
    parts: list[str] = []
    body = inter.request.body
    if isinstance(body, str):
        if body.strip():
            parts.append(body)
    elif isinstance(body, Mapping):
        for key in (
            "system",
            "systemInstruction",
            "system_instruction",
            "instructions",
            "prompt",
            "documents",
            "context",
            "chunks",
            "messages",
            "input",
            "contents",
        ):
            if key in body:
                _collect_strings(body[key], parts)
    parts.extend(extra_context)
    return parts


@lru_cache(maxsize=256)
def _compile_cite_marker_re(cite_num: int) -> re.Pattern[str]:
    return re.compile(
        rf"(?:\b(?:source|doc|document|ref|reference|citation)\s*#?{cite_num}\b|^\s*{cite_num}[.)]\s)",
        re.IGNORECASE | re.MULTILINE,
    )


def _has_citation_marker(context_text: str, cite_num: int) -> bool:
    if f"[{cite_num}]" in context_text or f"({cite_num})" in context_text:
        return True
    return _compile_cite_marker_re(cite_num).search(context_text) is not None


def _normalize_url(url: str) -> str:
    return url.rstrip(".,;:!?").rstrip("/").casefold()


def _parse_numbers(text: str) -> list[tuple[str, float]]:
    results: list[tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(0)
        clean = raw.rstrip("%").replace(",", "")
        try:
            val = float(clean)
        except ValueError:
            continue
        if math.isfinite(val):
            results.append((raw, val))
    return results


def _number_grounded(raw_out: str, out_val: float, ctx_numbers: set[float] | list[float]) -> bool:
    if out_val in ctx_numbers:
        return True
    dec_places = 0
    clean = raw_out.rstrip("%")
    if "." in clean:
        dec_places = len(clean.split(".", 1)[1])
    for ctx_val in ctx_numbers:
        if abs(ctx_val - out_val) <= 1e-9:
            return True
        if abs(ctx_val * 100.0 - out_val) <= 1e-6 or abs(ctx_val / 100.0 - out_val) <= 1e-6:
            return True
        if dec_places > 0 and abs(round(ctx_val, dec_places) - out_val) <= 1e-9:
            return True
    return False


def verify_grounding(
    cassette_or_path: Cassette | str | Path,
    *,
    extra_context: Sequence[str] = (),
    min_lexical_score: float = 0.0,
    strict_numbers: bool = False,
    check_urls: bool = True,
    required_facts: Sequence[str] = (),
    encryption_key: str | bytes | None = None,
) -> GroundingReport:
    """Verify RAG citations, URLs, and numeric/lexical fidelity against request context."""
    score_obj: object = min_lexical_score
    if (
        isinstance(score_obj, bool)
        or not isinstance(score_obj, (int, float))
        or not math.isfinite(float(score_obj))
        or not (0.0 <= float(score_obj) <= 1.0)
    ):
        raise ValueError(
            f"min_lexical_score must be a finite float in [0.0, 1.0], got {min_lexical_score!r}"
        )

    cassette = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )

    clean_extra = tuple(item for item in extra_context if item.strip())
    issues: list[GroundingIssue] = []
    citations_found = 0
    valid_citations = 0
    turns_checked = 0
    total_out_words = 0
    matched_out_words = 0
    all_output_texts: list[str] = []

    word_memo: dict[str, frozenset[str]] = {}
    num_memo: dict[str, tuple[float, ...]] = {}
    prev_parts: list[str] = []
    prev_words: set[str] = set()
    prev_nums: set[float] = set()

    def _part_words(part: str) -> frozenset[str]:
        cached = word_memo.get(part)
        if cached is None:
            cached = frozenset(_WORD_RE.findall(part.casefold())) - _STOPWORDS
            word_memo[part] = cached
        return cached

    def _part_nums(part: str) -> tuple[float, ...]:
        cached = num_memo.get(part)
        if cached is None:
            cached = tuple(val for _, val in _parse_numbers(part))
            num_memo[part] = cached
        return cached

    for idx, inter in enumerate(cassette.interactions):
        if inter.response.status_code >= 400:
            continue
        out_text = inter.llm.text or ""
        if not out_text.strip():
            continue

        turns_checked += 1
        if required_facts:
            all_output_texts.append(out_text)
        ctx_parts = _extract_turn_context_parts(inter, clean_extra)
        is_prefix = len(ctx_parts) >= len(prev_parts) and ctx_parts[: len(prev_parts)] == prev_parts
        prose_text = _FENCE_RE.sub(" ", out_text) if "```" in out_text else out_text
        joined_ctx: str | None = None

        if "[" in prose_text:
            seen_cites: set[int] = set()
            for m in _BRACKET_CITE_RE.finditer(prose_text):
                cnum = int(m.group(1))
                if cnum == 0 or cnum in seen_cites:
                    continue
                seen_cites.add(cnum)
                citations_found += 1
                if any(_has_citation_marker(p, cnum) for p in reversed(ctx_parts)):
                    valid_citations += 1
                else:
                    if joined_ctx is None:
                        joined_ctx = "\n".join(ctx_parts)
                    if _has_citation_marker(joined_ctx, cnum):
                        valid_citations += 1
                    else:
                        issues.append(
                            GroundingIssue(
                                kind="phantom_citation",
                                turn_index=idx,
                                detail=(
                                    f"Citation [{cnum}] does not appear in turn {idx} "
                                    f"request context."
                                ),
                                evidence=f"[{cnum}]",
                            )
                        )

        if check_urls and ("http://" in prose_text or "https://" in prose_text):
            prose_urls = _URL_RE.findall(prose_text)
            if prose_urls:
                ctx_urls: set[str] = set()
                for p in ctx_parts:
                    if "http://" in p or "https://" in p:
                        for u in _URL_RE.findall(p):
                            ctx_urls.add(_normalize_url(u))
                joined_norm: str | None = None
                seen_urls: set[str] = set()
                for raw_url in prose_urls:
                    norm_u = _normalize_url(raw_url)
                    if not norm_u or norm_u in seen_urls:
                        continue
                    seen_urls.add(norm_u)
                    citations_found += 1
                    if norm_u in ctx_urls:
                        valid_citations += 1
                    else:
                        if joined_norm is None:
                            if joined_ctx is None:
                                joined_ctx = "\n".join(ctx_parts)
                            joined_norm = joined_ctx.casefold()
                        if norm_u in joined_norm:
                            valid_citations += 1
                        else:
                            issues.append(
                                GroundingIssue(
                                    kind="phantom_citation",
                                    turn_index=idx,
                                    detail=(
                                        f"URL {raw_url!r} not found in turn {idx} request context."
                                    ),
                                    evidence=raw_url.rstrip(".,;:!?"),
                                )
                            )

        if strict_numbers:
            if is_prefix and prev_parts:
                for p in ctx_parts[len(prev_parts) :]:
                    prev_nums.update(_part_nums(p))
            else:
                prev_nums = set()
                for p in ctx_parts:
                    prev_nums.update(_part_nums(p))
            claim_nums = [
                (raw_num, out_val)
                for raw_num, out_val in _parse_numbers(prose_text)
                if ("." in raw_num) or (abs(out_val) >= 100.0)
            ]
            if claim_nums:
                seen_nums: set[str] = set()
                for raw_num, out_val in claim_nums:
                    if raw_num in seen_nums:
                        continue
                    seen_nums.add(raw_num)
                    if not _number_grounded(raw_num, out_val, prev_nums):
                        issues.append(
                            GroundingIssue(
                                kind="ungrounded_number",
                                turn_index=idx,
                                detail=(
                                    f"Numeric claim {raw_num!r} at turn {idx} "
                                    f"not supported by context."
                                ),
                                evidence=raw_num,
                            )
                        )

        if is_prefix and prev_parts:
            for p in ctx_parts[len(prev_parts) :]:
                prev_words.update(_part_words(p))
        else:
            prev_words = set()
            for p in ctx_parts:
                prev_words.update(_part_words(p))
        prev_parts = ctx_parts

        out_words = [w for w in _WORD_RE.findall(prose_text.casefold()) if w not in _STOPWORDS]
        if out_words:
            total_out_words += len(out_words)
            matched_out_words += sum(1 for w in out_words if w in prev_words)

    lexical_score = round(matched_out_words / total_out_words, 4) if total_out_words > 0 else 1.0
    if turns_checked > 0 and lexical_score < float(min_lexical_score):
        issues.append(
            GroundingIssue(
                kind="low_lexical_grounding",
                turn_index=0,
                detail=(
                    f"Lexical grounding score {lexical_score:.3f} is below threshold "
                    f"{float(min_lexical_score):.3f}."
                ),
                evidence=f"{lexical_score:.4f}",
            )
        )

    if required_facts:
        combined_output_lower = "\n".join(all_output_texts).casefold()
        for fact in required_facts:
            if fact and fact.casefold() not in combined_output_lower:
                issues.append(
                    GroundingIssue(
                        kind="missing_required_fact",
                        turn_index=max(0, turns_checked - 1),
                        detail=f"Required fact {fact!r} missing from assistant responses.",
                        evidence=fact,
                    )
                )

    return GroundingReport(
        path=str(cassette.path),
        turns_checked=turns_checked,
        lexical_grounding_score=lexical_score,
        citations_found=citations_found,
        valid_citations=valid_citations,
        issues=tuple(issues),
        passed=(len(issues) == 0),
    )


def render_grounding_text(report: GroundingReport) -> str:
    """Render a plain-text summary of a GroundingReport."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Grounding Report [{status}]: {report.path}",
        (
            f"  Turns checked: {report.turns_checked} | "
            f"Lexical score: {report.lexical_grounding_score:.2f} | "
            f"Citations: {report.valid_citations}/{report.citations_found}"
        ),
    ]
    if report.issues:
        lines.append("  Issues:")
        for iss in report.issues:
            lines.append(f"    - turn {iss.turn_index} [{iss.kind}] {iss.detail}")
    else:
        lines.append("  Issues: none")
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_grounding_markdown(report: GroundingReport) -> str:
    """Render a GitHub-Flavored Markdown summary of a GroundingReport."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"### Grounding Verification ({status}): `{_md_escape(report.path)}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Turns checked | {report.turns_checked} |",
        f"| Lexical grounding score | {report.lexical_grounding_score:.2f} |",
        f"| Valid citations | {report.valid_citations} / {report.citations_found} |",
        f"| Issues | {len(report.issues)} |",
    ]
    if report.issues:
        lines.extend(["", "#### Issues"])
        for iss in report.issues:
            lines.append(f"- `{iss.kind}` (turn {iss.turn_index}): {iss.detail}")
    return "\n".join(lines)


def run_grounding_cli(
    target: Path,
    *,
    context_files: Sequence[Path] = (),
    min_lexical_score: float = 0.0,
    strict_numbers: bool = False,
    no_check_urls: bool = False,
    required_facts: Sequence[str] = (),
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape grounding` CLI subcommand."""
    extra_ctx = [p.read_text(encoding="utf-8") for p in context_files]
    report = verify_grounding(
        target,
        extra_context=extra_ctx,
        min_lexical_score=min_lexical_score,
        strict_numbers=strict_numbers,
        check_urls=not no_check_urls,
        required_facts=required_facts,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_grounding_markdown(report)
    else:
        rendered = render_grounding_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report.passed else 1
