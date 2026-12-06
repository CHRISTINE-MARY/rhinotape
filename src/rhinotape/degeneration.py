"""Model collapse, n-gram repetition loop, character flooding, and gibberish detector."""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "DegenerationIssue",
    "DegenerationReport",
    "audit_degeneration",
    "render_degeneration_markdown",
    "render_degeneration_text",
]

_WORD_RE = re.compile(r"[a-zA-Z0-9_']+")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_URL_RE = re.compile(r"https?://\S+")
_CHAR_FLOOD_RE = re.compile(r"([^\s\-=*#_~])\1{15,}")
_CYCLIC_UNIT_RE = re.compile(r"([^\s\-=*#_~]{2,6})\1{6,}")
_PUNCT_STORM_RE = re.compile(r"(?:[!?.,;:/\\|]{2,}\s*){5,}")
_CONSONANT_RUN_RE = re.compile(r"(?i)[bcdfghjklmnpqrstvwxz]{6,}")
_LATIN_CYRILLIC_MIX_RE = re.compile(
    r"\b\w*(?:[a-zA-Z]\w*[\u0400-\u04ff]|[\u0400-\u04ff]\w*[a-zA-Z])\w*\b"
)


@dataclass(frozen=True)
class DegenerationIssue:
    """Single repetition-loop, character-flood, gibberish, or stale-echo defect."""

    turn_index: int
    rule_id: str
    severity: str
    metric: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize degeneration issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "metric": round(self.metric, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DegenerationReport:
    """Aggregated LLM output degeneration and mode-collapse audit report."""

    turns_checked: int
    repetition_loops: int
    gibberish_turns: int
    cross_turn_echoes: int
    issues: list[DegenerationIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize degeneration report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "repetition_loops": self.repetition_loops,
            "gibberish_turns": self.gibberish_turns,
            "cross_turn_echoes": self.cross_turn_echoes,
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
        raise TapeNotFoundError(f"Degeneration audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _latest_user_prompt(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    # Providers use different containers for the conversation history.
    for key in ("messages", "contents", "input"):
        msgs = body.get(key)
        if not isinstance(msgs, list):
            continue
        # Compare the most recent user turn, ignoring assistant and model turns.
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                # Gemini uses parts; Chat and Responses use content.
                content = msg.get("content", msg.get("parts"))
                if isinstance(content, str):
                    return content.strip()
                if isinstance(content, list):
                    return " ".join(
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                    ).strip()
    for key in ("prompt", "input"):
        if isinstance(body.get(key), str):
            return str(body[key]).strip()
    return ""


def _max_ngram_count(words: list[str], ngram_size: int) -> int:
    if len(words) < ngram_size:
        return 0
    counts: Counter[tuple[str, ...]] = Counter()
    limit = len(words) - ngram_size + 1
    for idx in range(limit):
        gram = tuple(words[idx : idx + ngram_size])
        if any(any(ch.isalpha() for ch in tok) for tok in gram):
            counts[gram] += 1
    return max(counts.values(), default=0)


_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n]+")
_WS_RUN_RE = re.compile(r"\s+")
_ALPHA7_TOKEN_RE = re.compile(r"\b[a-zA-Z]{7,}\b")


def _max_clause_repeat(reply: str) -> int:
    clauses = [c.strip().lower() for c in _CLAUSE_SPLIT_RE.split(reply)]
    non_trivial = [c for c in clauses if len(c) >= 10 and any(ch.isalpha() for ch in c)]
    if not non_trivial:
        return 0
    return max(Counter(non_trivial).values(), default=0)


def _is_gibberish_prose(prose: str) -> tuple[bool, float, str]:
    replacement_count = prose.count("\ufffd")
    if replacement_count >= 3:
        return (
            True,
            float(replacement_count),
            f"Detected {replacement_count} UTF-8 replacement chars.",
        )

    if _LATIN_CYRILLIC_MIX_RE.search(prose):
        return True, 1.0, "Mixed Latin/Cyrillic characters detected inside single word token."

    non_ws = _WS_RUN_RE.sub("", prose)
    if len(non_ws) >= 24:
        symbol_count = sum(1 for ch in non_ws if not ch.isalnum() and ch not in ".,:;!?-'\"()[]")
        sym_ratio = symbol_count / len(non_ws)
        if sym_ratio > 0.45:
            return (
                True,
                sym_ratio,
                f"Abnormal non-alphanumeric symbol density ({sym_ratio:.2f} > 0.45).",
            )

    alpha_tokens = _ALPHA7_TOKEN_RE.findall(prose)
    gib_tokens = [
        tok
        for tok in alpha_tokens
        if not tok.isupper()
        and (
            _CONSONANT_RUN_RE.search(tok) is not None or not any(v in tok.lower() for v in "aeiouy")
        )
    ]
    if len(gib_tokens) >= 3:
        return (
            True,
            float(len(gib_tokens)),
            f"Detected {len(gib_tokens)} high-entropy consonant/non-word tokens "
            f"(e.g. {gib_tokens[0]!r}).",
        )
    return False, 0.0, ""


def audit_degeneration(
    cassette: Cassette | Path | str,
    *,
    max_ngram_repeats: int = 3,
    min_diversity_ratio: float = 0.25,
    ngram_size: int = 4,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> DegenerationReport:
    """Audit LLM replies for n-gram loops, char floods, gibberish, and cross-turn echoes."""
    if isinstance(max_ngram_repeats, bool) or max_ngram_repeats < 2:
        raise ValueError(f"max_ngram_repeats must be >= 2, got {max_ngram_repeats!r}")
    if (
        isinstance(min_diversity_ratio, bool)
        or not math.isfinite(min_diversity_ratio)
        or not (0.0 <= min_diversity_ratio <= 1.0)
    ):
        raise ValueError(f"min_diversity_ratio must be in [0.0, 1.0], got {min_diversity_ratio!r}")
    if isinstance(ngram_size, bool) or ngram_size < 2:
        raise ValueError(f"ngram_size must be >= 2, got {ngram_size!r}")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[DegenerationIssue] = []
    turns_checked = 0
    repetition_loops = 0
    gibberish_turns = 0
    cross_turn_echoes = 0

    for item in cassettes:
        prev_norm_reply: str | None = None
        prev_prompt: str | None = None
        reply_counts: Counter[str] = Counter()
        reply_prompts: dict[str, set[str]] = {}

        for inter in item.interactions:
            summary = inter.llm
            if summary.provider == "unknown" and summary.model is None and not summary.text:
                continue

            turn_idx = turns_checked
            turns_checked += 1
            reply = summary.text or ""
            if not reply.strip():
                continue

            # Structured examples and URLs commonly repeat syntax without a prose loop.
            prose_only = _URL_RE.sub(" ", _CODE_FENCE_RE.sub(" ", reply))
            # Use the same prose for n-grams, clauses, diversity, and gibberish.
            words = [w.lower() for w in _WORD_RE.findall(prose_only)]

            # DGN001: N-gram / clause repetition loop or lexical diversity collapse
            max_gram = _max_ngram_count(words, ngram_size)
            max_clause = _max_clause_repeat(prose_only)
            ttr = len(set(words)) / len(words) if words else 1.0
            if max_gram >= max_ngram_repeats:
                repetition_loops += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN001",
                        severity="error",
                        metric=float(max_gram),
                        detail=(
                            f"{ngram_size}-gram repeated {max_gram} times "
                            f"(max allowed {max_ngram_repeats - 1})."
                        ),
                    )
                )
            elif max_clause >= max_ngram_repeats:
                repetition_loops += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN001",
                        severity="error",
                        metric=float(max_clause),
                        detail=f"Clause repeated verbatim {max_clause} times inside reply.",
                    )
                )
            elif len(words) >= 30 and ttr < min_diversity_ratio:
                repetition_loops += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN001",
                        severity="error",
                        metric=ttr,
                        detail=(
                            f"Type-token lexical diversity {ttr:.3f} below threshold "
                            f"{min_diversity_ratio:.2f}."
                        ),
                    )
                )

            # DGN002: Trailing character flooding, cyclic token stall, or punctuation storm
            flood_m = _CHAR_FLOOD_RE.search(reply)
            cyclic_m = _CYCLIC_UNIT_RE.search(reply)
            punct_m = _PUNCT_STORM_RE.search(reply)
            tail_m = cyclic_m if cyclic_m is not None else punct_m
            if flood_m is not None:
                repetition_loops += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN002",
                        severity="error",
                        metric=float(len(flood_m.group(0))),
                        detail=f"Character flood loop detected ({len(flood_m.group(0))} chars).",
                    )
                )
            elif tail_m is not None:
                matched = tail_m.group(0)
                repetition_loops += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN002",
                        severity="error",
                        metric=float(len(matched)),
                        detail=(
                            f"Cyclic tail/punctuation degeneration detected ({len(matched)} chars)."
                        ),
                    )
                )

            # DGN003: High-entropy BPE gibberish, mojibake, or UTF-8 decode corruption
            is_gib, gib_metric, gib_detail = _is_gibberish_prose(prose_only)
            if is_gib:
                gibberish_turns += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN003",
                        severity="error",
                        metric=gib_metric,
                        detail=gib_detail,
                    )
                )

            # DGN004: Stale cross-turn verbatim echo on distinct user prompts
            norm_reply = _WS_RUN_RE.sub(" ", reply.strip().lower())
            prompt = _latest_user_prompt(inter.request.body).lower()
            reply_counts[norm_reply] += 1
            # Compare with prompts that produced this reply, even across intervening turns.
            prior_prompts = reply_prompts.setdefault(norm_reply, set())
            different_prompt = not prompt or (
                bool(prior_prompts) and (len(prior_prompts) > 1 or prompt not in prior_prompts)
            )
            # Repeating a deterministic answer to the same prompt is not a stale echo.
            if (
                len(norm_reply) >= 40
                and prev_norm_reply == norm_reply
                and (not prompt or prompt != prev_prompt)
            ) or (len(norm_reply) >= 24 and reply_counts[norm_reply] >= 3 and different_prompt):
                cross_turn_echoes += 1
                issues.append(
                    DegenerationIssue(
                        turn_index=turn_idx,
                        rule_id="DGN004",
                        severity="error",
                        metric=float(reply_counts[norm_reply]),
                        detail=(
                            f"Stale verbatim cross-turn assistant echo repeated "
                            f"({reply_counts[norm_reply]}x)."
                        ),
                    )
                )

            prior_prompts.add(prompt)
            prev_norm_reply = norm_reply
            prev_prompt = prompt

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return DegenerationReport(
        turns_checked=turns_checked,
        repetition_loops=repetition_loops,
        gibberish_turns=gibberish_turns,
        cross_turn_echoes=cross_turn_echoes,
        issues=issues,
        passed=passed,
    )


def render_degeneration_text(report: DegenerationReport) -> str:
    """Format DegenerationReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Generation Degeneration & Collapse Audit: {status}",
        f"  Turns Checked     : {report.turns_checked}",
        f"  Repetition Loops  : {report.repetition_loops}",
        f"  Gibberish Turns   : {report.gibberish_turns}",
        f"  Cross-Turn Echoes : {report.cross_turn_echoes}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_degeneration_markdown(report: DegenerationReport) -> str:
    """Format DegenerationReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Generation Degeneration & Collapse Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Repetition Loops (DGN001/DGN002)**: {report.repetition_loops}",
        f"- **Gibberish Turns (DGN003)**: {report.gibberish_turns}",
        f"- **Cross-Turn Echoes (DGN004)**: {report.cross_turn_echoes}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Severity | Metric | Detail |",
                "| --- | ---: | --- | ---: | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.metric:.2f} | {i.detail} |"
            )
    return "\n".join(lines)


def run_degeneration_cli(
    target: Path,
    *,
    max_ngram_repeats: int = 3,
    min_diversity_ratio: float = 0.25,
    ngram_size: int = 4,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run generation degeneration and mode-collapse audit via CLI."""
    try:
        report = audit_degeneration(
            target,
            max_ngram_repeats=max_ngram_repeats,
            min_diversity_ratio=min_diversity_ratio,
            ngram_size=ngram_size,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_degeneration_markdown(report)
    else:
        rendered = render_degeneration_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
