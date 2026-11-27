"""Deterministic weighted quality rubric evaluator and pairwise comparator."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette

__all__ = [
    "HEDGING_PHRASES",
    "RubricCriterion",
    "RubricCriterionResult",
    "RubricReport",
    "compare_rubric_pairwise",
    "evaluate_rubric",
    "render_rubric_markdown",
    "render_rubric_text",
]

HEDGING_PHRASES: tuple[str, ...] = (
    "as an ai language model",
    "as a large language model",
    "i apologize, but",
    "i cannot fulfill",
    "i'm sorry, but as an ai",
)
_SINGLE_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s+([\s\S]*?)\s*```$")


@dataclass(frozen=True)
class RubricCriterion:
    """Weighted deterministic quality check applied against recorded LLM outputs."""

    name: str
    weight: float = 1.0
    min_words: int | None = None
    max_words: int | None = None
    required_patterns: tuple[str, ...] = ()
    forbidden_patterns: tuple[str, ...] = ()
    no_hedging: bool = False
    balanced_code_fences: bool = False
    must_be_json: bool = False
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight": self.weight,
            "min_words": self.min_words,
            "max_words": self.max_words,
            "required_patterns": list(self.required_patterns),
            "forbidden_patterns": list(self.forbidden_patterns),
            "no_hedging": self.no_hedging,
            "balanced_code_fences": self.balanced_code_fences,
            "must_be_json": self.must_be_json,
            "max_latency_ms": self.max_latency_ms,
            "max_cost_usd": self.max_cost_usd,
        }


@dataclass(frozen=True)
class RubricCriterionResult:
    """Evaluation score and explanation for one RubricCriterion."""

    name: str
    weight: float
    score: float
    passed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weight": self.weight,
            "score": round(self.score, 4),
            "passed": self.passed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RubricReport:
    """Aggregate weighted rubric scoring report for a cassette."""

    path: str
    weighted_score: float
    min_passing_score: float
    criteria: tuple[RubricCriterionResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "weighted_score": round(self.weighted_score, 4),
            "min_passing_score": round(self.min_passing_score, 4),
            "criteria": [c.to_dict() for c in self.criteria],
            "passed": self.passed,
        }


def _strip_json_fence(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
        m = _SINGLE_FENCE_RE.match(stripped)
        if m:
            return m.group(1).strip()
    return stripped


def _eval_criterion(
    crit: RubricCriterion,
    *,
    combined_text: str,
    last_text: str,
    word_count: int,
    total_latency_ms: float,
    total_cost_usd: float,
) -> RubricCriterionResult:
    checks: list[bool] = []
    failures: list[str] = []

    if crit.min_words is not None:
        ok = word_count >= crit.min_words
        checks.append(ok)
        if not ok:
            failures.append(f"word count {word_count} < min_words {crit.min_words}")

    if crit.max_words is not None:
        ok = word_count <= crit.max_words
        checks.append(ok)
        if not ok:
            failures.append(f"word count {word_count} > max_words {crit.max_words}")

    for pat_str in crit.required_patterns:
        ok = bool(re.search(pat_str, combined_text))
        checks.append(ok)
        if not ok:
            failures.append(f"missing pattern {pat_str!r}")

    for pat_str in crit.forbidden_patterns:
        ok = not bool(re.search(pat_str, combined_text))
        checks.append(ok)
        if not ok:
            failures.append(f"matched forbidden pattern {pat_str!r}")

    if crit.no_hedging:
        low = combined_text.casefold()
        hit = next((h for h in HEDGING_PHRASES if h in low), None)
        ok = hit is None
        checks.append(ok)
        if not ok:
            failures.append(f"hedging phrase detected: {hit!r}")

    if crit.balanced_code_fences:
        fence_lines = sum(1 for ln in combined_text.splitlines() if ln.strip().startswith("```"))
        ok = (fence_lines % 2) == 0
        checks.append(ok)
        if not ok:
            failures.append(f"unbalanced code fences ({fence_lines} markers)")

    if crit.must_be_json:
        cand = _strip_json_fence(last_text)
        if not cand:
            checks.append(False)
            failures.append("empty response text; expected valid JSON")
        else:
            try:
                json.loads(cand)
            except json.JSONDecodeError as exc:
                checks.append(False)
                failures.append(f"invalid JSON ({exc.msg})")
            else:
                checks.append(True)

    if crit.max_latency_ms is not None:
        ok = total_latency_ms <= crit.max_latency_ms
        checks.append(ok)
        if not ok:
            failures.append(
                f"latency {total_latency_ms:.1f}ms > max_latency_ms {crit.max_latency_ms:.1f}ms"
            )

    if crit.max_cost_usd is not None:
        ok = total_cost_usd <= crit.max_cost_usd
        checks.append(ok)
        if not ok:
            failures.append(f"cost ${total_cost_usd:.6f} > max_cost_usd ${crit.max_cost_usd:.6f}")

    if not checks:
        return RubricCriterionResult(
            name=crit.name,
            weight=crit.weight,
            score=1.0,
            passed=True,
            reason="ok (no sub-checks configured)",
        )

    score = round(sum(1 for c in checks if c) / len(checks), 4)
    passed = not failures
    return RubricCriterionResult(
        name=crit.name,
        weight=crit.weight,
        score=score,
        passed=passed,
        reason="ok" if passed else "; ".join(failures),
    )


def evaluate_rubric(
    cassette_or_path: Cassette | str | Path,
    criteria: Sequence[RubricCriterion],
    *,
    min_passing_score: float = 0.8,
    encryption_key: str | bytes | None = None,
) -> RubricReport:
    """Score a cassette deterministically against weighted quality rubric criteria."""
    min_obj: object = min_passing_score
    if (
        isinstance(min_obj, bool)
        or not isinstance(min_obj, (int, float))
        or not math.isfinite(float(min_obj))
        or not (0.0 <= float(min_obj) <= 1.0)
    ):
        raise ValueError(f"min_passing_score must be in [0.0, 1.0], got {min_passing_score!r}")

    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )
    texts = [i.llm.text for i in cas.interactions if i.llm.text]
    combined = "\n".join(texts)
    last_text = cas.interactions[-1].llm.text if cas.interactions else ""
    word_count = len(combined.split())
    stats = cas.stats()
    tot_lat = float(stats["latency_ms"])
    tot_cost = float(stats["estimated_cost_usd"])

    results: list[RubricCriterionResult] = []
    weight_sum = 0.0
    weighted_acc = 0.0
    for crit in criteria:
        if crit.weight < 0.0 or not math.isfinite(crit.weight):
            raise ValueError(f"Criterion {crit.name!r} weight must be >= 0.0, got {crit.weight!r}")
        res = _eval_criterion(
            crit,
            combined_text=combined,
            last_text=last_text,
            word_count=word_count,
            total_latency_ms=tot_lat,
            total_cost_usd=tot_cost,
        )
        results.append(res)
        weight_sum += crit.weight
        weighted_acc += crit.weight * res.score

    w_score = round(weighted_acc / weight_sum, 4) if weight_sum > 0.0 else 1.0
    return RubricReport(
        path=str(cas.path),
        weighted_score=w_score,
        min_passing_score=float(min_passing_score),
        criteria=tuple(results),
        passed=(w_score >= float(min_passing_score)),
    )


def compare_rubric_pairwise(
    left: Cassette | str | Path,
    right: Cassette | str | Path,
    criteria: Sequence[RubricCriterion],
    *,
    encryption_key: str | bytes | None = None,
) -> dict[str, Any]:
    """Compare two cassettes on the same rubric and return normalized scores and winner."""
    r_left = evaluate_rubric(left, criteria, min_passing_score=0.0, encryption_key=encryption_key)
    r_right = evaluate_rubric(right, criteria, min_passing_score=0.0, encryption_key=encryption_key)
    delta = round(r_right.weighted_score - r_left.weighted_score, 4)
    winner = "right" if delta > 1e-6 else "left" if delta < -1e-6 else "tie"
    return {
        "left_score": r_left.weighted_score,
        "right_score": r_right.weighted_score,
        "delta": delta,
        "winner": winner,
    }


def render_rubric_text(report: RubricReport) -> str:
    """Render plain-text summary of a RubricReport."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"Rubric Evaluation [{badge}]: {report.path}",
        (
            f"  Weighted score: {report.weighted_score:.3f} "
            f"(min passing: {report.min_passing_score:.3f})"
        ),
    ]
    for c in report.criteria:
        c_st = "OK" if c.passed else "FAIL"
        lines.append(
            f"    - [{c_st}] {c.name} (w={c.weight:.1f}): score={c.score:.2f} | {c.reason}"
        )
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_rubric_markdown(report: RubricReport) -> str:
    """Render GitHub-Flavored Markdown table for a RubricReport."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"### Quality Rubric ({badge}): `{_md_escape(report.path)}`",
        "",
        (
            f"**Weighted score:** {report.weighted_score:.3f} "
            f"(threshold {report.min_passing_score:.3f})"
        ),
        "",
        "| Criterion | Weight | Score | Status | Notes |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for c in report.criteria:
        lines.append(
            f"| `{_md_escape(c.name)}` | {c.weight:.1f} | {c.score:.2f} | "
            f"{'PASS' if c.passed else 'FAIL'} | {_md_escape(c.reason)} |"
        )
    return "\n".join(lines)


def run_rubric_cli(
    target: Path,
    *,
    min_score: float = 0.8,
    min_words: int | None = None,
    max_words: int | None = None,
    required_patterns: Sequence[str] = (),
    forbidden_patterns: Sequence[str] = (),
    no_hedging: bool = False,
    balanced_fences: bool = False,
    must_be_json: bool = False,
    max_latency_ms: float | None = None,
    max_cost_usd: float | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape rubric` CLI subcommand."""
    crit = RubricCriterion(
        name="cli_rubric",
        weight=1.0,
        min_words=min_words,
        max_words=max_words,
        required_patterns=tuple(required_patterns),
        forbidden_patterns=tuple(forbidden_patterns),
        no_hedging=no_hedging,
        balanced_code_fences=balanced_fences,
        must_be_json=must_be_json,
        max_latency_ms=max_latency_ms,
        max_cost_usd=max_cost_usd,
    )
    report = evaluate_rubric(
        target,
        [crit],
        min_passing_score=min_score,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_rubric_markdown(report)
    else:
        rendered = render_rubric_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report.passed else 1
