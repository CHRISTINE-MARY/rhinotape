"""Reasoning / thinking token efficiency, starved-output, and thinking-loop analyzer."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ReasoningReport",
    "ReasoningTurnStats",
    "analyze_reasoning",
    "render_reasoning_markdown",
    "render_reasoning_text",
]

_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class ReasoningTurnStats:
    """Reasoning vs visible-output token budget statistics for a single LLM turn."""

    index: int
    provider: str
    model: str | None
    reasoning_tokens: int
    visible_output_tokens: int
    reasoning_share: float
    thinking_chars: int
    loop_score: float
    starved_output: bool
    overthinking: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "provider": self.provider,
            "model": self.model,
            "reasoning_tokens": self.reasoning_tokens,
            "visible_output_tokens": self.visible_output_tokens,
            "reasoning_share": round(self.reasoning_share, 4),
            "thinking_chars": self.thinking_chars,
            "loop_score": round(self.loop_score, 4),
            "starved_output": self.starved_output,
            "overthinking": self.overthinking,
        }


@dataclass(frozen=True)
class ReasoningReport:
    """Aggregate reasoning efficiency, starvation, and thinking-loop audit report."""

    target: str
    total_turns: int
    reasoning_turns: int
    total_reasoning_tokens: int
    total_visible_output_tokens: int
    overall_reasoning_share: float
    starved_turns: tuple[int, ...]
    overthinking_turns: tuple[int, ...]
    loop_turns: tuple[int, ...]
    warnings: tuple[str, ...]
    turns: tuple[ReasoningTurnStats, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_turns": self.total_turns,
            "reasoning_turns": self.reasoning_turns,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "total_visible_output_tokens": self.total_visible_output_tokens,
            "overall_reasoning_share": round(self.overall_reasoning_share, 4),
            "starved_turns": list(self.starved_turns),
            "overthinking_turns": list(self.overthinking_turns),
            "loop_turns": list(self.loop_turns),
            "warnings": list(self.warnings),
            "turns": [t.to_dict() for t in self.turns],
            "passed": self.passed,
        }


def _compute_thinking_loop_score(thinking: str) -> float:
    words = _WORD_RE.findall(thinking.lower())
    if len(words) < 6:
        return 0.0
    ngrams = [tuple(words[i : i + 6]) for i in range(len(words) - 5)]
    if not ngrams:
        return 0.0
    unique_count = len(set(ngrams))
    return round(max(0.0, 1.0 - (unique_count / len(ngrams))), 4)


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            cas = Cassette.load(path, encryption_key=encryption_key)
            return (str(path), list(cas.interactions))
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return (str(path), merged)
    return ("<interactions>", list(target))


def analyze_reasoning(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    max_reasoning_share: float = 0.85,
    min_tokens_for_ratio: int = 64,
    forbid_starved_output: bool = True,
    max_loop_score: float = 0.35,
    encryption_key: str | None = None,
) -> ReasoningReport:
    """Analyze reasoning vs visible output tokens, starved outputs, and thinking loops."""
    share_obj: object = max_reasoning_share
    if isinstance(share_obj, bool) or not (0.0 < max_reasoning_share <= 1.0):
        raise ValueError("max_reasoning_share must be in (0.0, 1.0].")
    min_obj: object = min_tokens_for_ratio
    if isinstance(min_obj, bool) or min_tokens_for_ratio < 0:
        raise ValueError("min_tokens_for_ratio must be >= 0.")

    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    turns: list[ReasoningTurnStats] = []
    starved_turns: list[int] = []
    overthinking_turns: list[int] = []
    loop_turns: list[int] = []
    warnings: list[str] = []
    passed = True
    reasoning_turns = 0

    for idx, inter in enumerate(interactions):
        usage = inter.llm.usage
        thinking = inter.llm.thinking or ""
        thinking_stripped = thinking.strip()
        r_tokens = (
            usage.reasoning_tokens
            if usage.reasoning_tokens > 0
            else ((len(thinking_stripped) + 3) // 4 if thinking_stripped else 0)
        )

        visible_text = inter.llm.text.strip()
        has_visible = bool(visible_text or inter.llm.tool_calls)
        if not has_visible:
            vis_tokens = 0
        elif usage.reasoning_tokens > 0 and usage.output_tokens > usage.reasoning_tokens:
            vis_tokens = usage.output_tokens - usage.reasoning_tokens
        elif usage.reasoning_tokens == 0 and usage.output_tokens > 0:
            vis_tokens = usage.output_tokens
        elif visible_text:
            vis_tokens = max(1, (len(visible_text) + 3) // 4)
        else:
            vis_tokens = max(1, len(inter.llm.tool_calls) * 8)

        denom = r_tokens + vis_tokens
        r_share = round(r_tokens / denom, 4) if denom > 0 else 0.0
        loop_score = _compute_thinking_loop_score(thinking)
        starved = r_tokens > 0 and not has_visible
        overthinking = r_tokens >= min_tokens_for_ratio and r_share > max_reasoning_share

        if r_tokens > 0 or thinking_stripped:
            reasoning_turns += 1
        if starved:
            starved_turns.append(idx)
            warnings.append(
                f"Turn {idx}: output starved ({r_tokens} reasoning tokens with 0 visible output)."
            )
            if forbid_starved_output:
                passed = False
        if overthinking:
            overthinking_turns.append(idx)
            warnings.append(
                f"Turn {idx}: overthinking ({r_share:.1%} reasoning share > "
                f"{max_reasoning_share:.1%})."
            )
            passed = False
        if loop_score >= max_loop_score:
            loop_turns.append(idx)
            warnings.append(
                f"Turn {idx}: repetitive circular thinking detected (loop_score={loop_score:.2f})."
            )
            passed = False

        turns.append(
            ReasoningTurnStats(
                index=idx,
                provider=inter.llm.provider,
                model=inter.llm.model,
                reasoning_tokens=r_tokens,
                visible_output_tokens=vis_tokens,
                reasoning_share=r_share,
                thinking_chars=len(thinking),
                loop_score=loop_score,
                starved_output=starved,
                overthinking=overthinking,
            )
        )

    tot_r = sum(t.reasoning_tokens for t in turns)
    tot_v = sum(t.visible_output_tokens for t in turns)
    tot_denom = tot_r + tot_v
    overall_share = round(tot_r / tot_denom, 4) if tot_denom > 0 else 0.0

    return ReasoningReport(
        target=label,
        total_turns=len(turns),
        reasoning_turns=reasoning_turns,
        total_reasoning_tokens=tot_r,
        total_visible_output_tokens=tot_v,
        overall_reasoning_share=overall_share,
        starved_turns=tuple(starved_turns),
        overthinking_turns=tuple(overthinking_turns),
        loop_turns=tuple(loop_turns),
        warnings=tuple(warnings),
        turns=tuple(turns),
        passed=passed,
    )


def render_reasoning_text(report: ReasoningReport) -> str:
    """Render concise plain-text reasoning token efficiency report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Reasoning Efficiency [{status}]: {report.target}",
        f"Turns: {report.total_turns} ({report.reasoning_turns} with reasoning) | "
        f"Reasoning Tokens: {report.total_reasoning_tokens} | "
        f"Visible Tokens: {report.total_visible_output_tokens} | "
        f"Share: {report.overall_reasoning_share:.1%}",
    ]
    for t in report.turns:
        flags: list[str] = []
        if t.starved_output:
            flags.append("STARVED")
        if t.overthinking:
            flags.append("OVERTHINK")
        if t.loop_score >= 0.35:
            flags.append(f"LOOP={t.loop_score:.2f}")
        flag_str = f" [{','.join(flags)}]" if flags else ""
        lines.append(
            f"  #{t.index} ({t.model or t.provider}): reason={t.reasoning_tokens}, "
            f"visible={t.visible_output_tokens}, share={t.reasoning_share:.1%}{flag_str}"
        )
    if report.warnings:
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines) + "\n"


def render_reasoning_markdown(report: ReasoningReport) -> str:
    """Render GFM Markdown reasoning efficiency report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Reasoning Efficiency (`{report.target}`) — {status}",
        "",
        f"- **Turns / Reasoning Turns:** {report.total_turns} / {report.reasoning_turns}",
        f"- **Reasoning / Visible Tokens:** "
        f"{report.total_reasoning_tokens} / {report.total_visible_output_tokens}",
        f"- **Overall Reasoning Share:** {report.overall_reasoning_share:.1%}",
        "",
        "| Turn | Model | Reasoning | Visible | Share | Loop Score | Starved | Overthinking |",
        "| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for t in report.turns:
        lines.append(
            f"| {t.index} | {t.model or t.provider} | {t.reasoning_tokens} | "
            f"{t.visible_output_tokens} | {t.reasoning_share:.1%} | {t.loop_score:.2f} | "
            f"{t.starved_output} | {t.overthinking} |"
        )
    if report.warnings:
        lines.extend(["", "### Warnings", ""])
        for w in report.warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def run_reasoning_cli(
    target: Path,
    *,
    max_reasoning_share: float = 0.85,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape reasoning` CLI subcommand."""
    report = analyze_reasoning(
        target,
        max_reasoning_share=max_reasoning_share,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_reasoning_markdown(report)
    else:
        rendered = render_reasoning_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0
