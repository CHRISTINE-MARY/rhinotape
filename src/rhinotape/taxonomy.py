"""Workload intent taxonomy classification and model-tier rightsizing advisor."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd

__all__ = [
    "WORKLOAD_CATEGORIES",
    "TurnClassification",
    "WorkloadTaxonomyReport",
    "classify_workload",
    "render_taxonomy_markdown",
    "render_taxonomy_text",
]

WORKLOAD_CATEGORIES: tuple[str, ...] = (
    "classification",
    "extraction",
    "summarization",
    "translation",
    "code_generation",
    "tool_orchestration",
    "reasoning",
    "general_qa",
)

_REASONING_RE = re.compile(r"(?i)\b(?:prove|derive|theorem|step[- ]by[- ]step|trade[- ]?offs?)\b")
_CODE_PROMPT_RE = re.compile(
    r"(?i)\b(?:write a python|refactor|debug|implement (?:a )?function|sql query)\b"
)
_CODE_TOKENS: tuple[str, ...] = ("def ", "class ", "function ", "SELECT ")
_CLASSIFY_RE = re.compile(r"(?i)\b(?:classify|sentiment|categorize|label|spam or ham|intent)\b")
_EXTRACT_RE = re.compile(r"(?i)\b(?:extract|parse into json|entities)\b")
_TRANSLATE_RE = re.compile(r"(?i)\b(?:translate|localize into)\b")
_SUMMARIZE_RE = re.compile(r"(?i)\b(?:summarize|tl;dr|condense|executive summary)\b")


@dataclass(frozen=True)
class TurnClassification:
    """Intent classification, complexity tier, and rightsizing recommendation for one turn."""

    cassette: str
    turn_index: int
    model: str
    category: str
    complexity_tier: str
    recommended_model: str
    current_cost_usd: float
    recommended_cost_usd: float
    savings_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cassette": self.cassette,
            "turn_index": self.turn_index,
            "model": self.model,
            "category": self.category,
            "complexity_tier": self.complexity_tier,
            "recommended_model": self.recommended_model,
            "current_cost_usd": round(self.current_cost_usd, 8),
            "recommended_cost_usd": round(self.recommended_cost_usd, 8),
            "savings_usd": round(self.savings_usd, 8),
        }


@dataclass(frozen=True)
class WorkloadTaxonomyReport:
    """Suite-wide workload taxonomy breakdown and model-tier cost savings summary."""

    target: str
    total_turns: int
    category_counts: dict[str, int]
    rightsizing_candidates: int
    current_total_cost_usd: float
    projected_total_cost_usd: float
    estimated_savings_usd: float
    turns: tuple[TurnClassification, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_turns": self.total_turns,
            "category_counts": dict(self.category_counts),
            "rightsizing_candidates": self.rightsizing_candidates,
            "current_total_cost_usd": round(self.current_total_cost_usd, 8),
            "projected_total_cost_usd": round(self.projected_total_cost_usd, 8),
            "estimated_savings_usd": round(self.estimated_savings_usd, 8),
            "turns": [t.to_dict() for t in self.turns],
        }


def _iter_text_fragments(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node.strip():
            yield node
        return
    if isinstance(node, Mapping):
        for key in ("text", "content", "parts", "message"):
            if key in node:
                yield from _iter_text_fragments(node[key])
        return
    if isinstance(node, Sequence) and not isinstance(node, (bytes, bytearray)):
        for item in node:
            yield from _iter_text_fragments(item)


def _extract_prompt_text(inter: Interaction) -> str:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ""
    parts: list[str] = []
    for key in (
        "system",
        "systemInstruction",
        "system_instruction",
        "instructions",
        "prompt",
        "input",
        "contents",
        "messages",
    ):
        val = body.get(key)
        if val is not None:
            parts.extend(_iter_text_fragments(val))
    return "\n".join(parts)


def _is_json_payload(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, (dict, list))


def _classify_turn(inter: Interaction) -> tuple[str, str]:
    prompt_text = _extract_prompt_text(inter)
    out_text = inter.llm.text or ""

    if inter.llm.tool_calls:
        tier = (
            "standard" if len(inter.llm.tool_calls) <= 2 and len(prompt_text) < 1500 else "frontier"
        )
        return ("tool_orchestration", tier)

    if (
        inter.llm.usage.reasoning_tokens > 0
        or bool(inter.llm.thinking.strip())
        or (_REASONING_RE.search(prompt_text) is not None and len(out_text) > 600)
    ):
        return ("reasoning", "frontier")

    if "```" in out_text or (
        _CODE_PROMPT_RE.search(prompt_text) is not None
        and any(tok in out_text for tok in _CODE_TOKENS)
    ):
        return ("code_generation", "frontier" if len(out_text) > 800 else "standard")

    if _CLASSIFY_RE.search(prompt_text) is not None:
        return ("classification", "light")

    if _EXTRACT_RE.search(prompt_text) is not None or _is_json_payload(out_text):
        return ("extraction", "light" if len(prompt_text) < 4000 else "standard")

    if _TRANSLATE_RE.search(prompt_text) is not None:
        return ("translation", "light")

    if _SUMMARIZE_RE.search(prompt_text) is not None:
        return ("summarization", "light" if len(prompt_text) < 8000 else "standard")

    stripped_out = out_text.strip()
    if 0 < len(stripped_out) <= 40 and len(stripped_out.split()) <= 4:
        return ("classification", "light")

    fallback_tier = "light" if (len(prompt_text) < 600 and len(out_text) < 400) else "standard"
    return ("general_qa", fallback_tier)


def _default_light_model(model: str) -> str:
    lower = model.lower()
    if "claude" in lower:
        return "claude-3-5-haiku"
    if "gemini" in lower:
        return "gemini-2.5-flash"
    return "gpt-4o-mini"


def _interaction_cost(model: str, inter: Interaction) -> float:
    if model and model != "unknown":
        est = estimate_cost_usd(
            model,
            inter.llm.usage.input_tokens,
            inter.llm.usage.output_tokens,
            cached_input_tokens=inter.llm.usage.cached_input_tokens,
        )
        if math.isfinite(est) and est > 0.0:
            return est
    fallback = inter.llm.estimated_cost_usd
    if math.isfinite(fallback) and fallback > 0.0:
        return float(fallback)
    return 0.0


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Taxonomy target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def classify_workload(
    target: Cassette | Path | str,
    *,
    light_model: str | None = None,
    encryption_key: str | bytes | None = None,
) -> WorkloadTaxonomyReport:
    """Classify each LLM turn by workload category and recommend light-tier rightsizing."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    turns: list[TurnClassification] = []
    counts: Counter[str] = Counter()
    rightsizing_candidates = 0
    current_total = 0.0
    projected_total = 0.0

    for cas in cassettes:
        cas_name = cas.path.name
        for idx, inter in enumerate(cas.interactions):
            model = inter.llm.model or "unknown"
            category, tier = _classify_turn(inter)
            counts[category] += 1

            curr_cost = _interaction_cost(model, inter)
            rec_model = model
            rec_cost = curr_cost
            savings = 0.0

            if tier == "light" and model != "unknown":
                cand = (
                    light_model.strip()
                    if light_model and light_model.strip()
                    else _default_light_model(model)
                )
                if cand.lower() != model.lower():
                    cand_cost = estimate_cost_usd(
                        cand,
                        inter.llm.usage.input_tokens,
                        inter.llm.usage.output_tokens,
                        cached_input_tokens=inter.llm.usage.cached_input_tokens,
                    )
                    if curr_cost > 0.0 and cand_cost > 0.0 and cand_cost < curr_cost * 0.85:
                        rec_model = cand
                        rec_cost = cand_cost
                        savings = curr_cost - cand_cost
                        rightsizing_candidates += 1

            current_total += curr_cost
            projected_total += rec_cost
            turns.append(
                TurnClassification(
                    cassette=cas_name,
                    turn_index=idx,
                    model=model,
                    category=category,
                    complexity_tier=tier,
                    recommended_model=rec_model,
                    current_cost_usd=curr_cost,
                    recommended_cost_usd=rec_cost,
                    savings_usd=savings,
                )
            )

    return WorkloadTaxonomyReport(
        target=target_label,
        total_turns=len(turns),
        category_counts={cat: counts[cat] for cat in WORKLOAD_CATEGORIES if counts[cat] > 0},
        rightsizing_candidates=rightsizing_candidates,
        current_total_cost_usd=current_total,
        projected_total_cost_usd=projected_total,
        estimated_savings_usd=max(0.0, current_total - projected_total),
        turns=tuple(turns),
    )


def render_taxonomy_text(report: WorkloadTaxonomyReport) -> str:
    """Format a WorkloadTaxonomyReport as a plain-text summary."""
    lines = [
        f"Workload Taxonomy & Rightsizing: {report.target}",
        f"  Turns Analyzed        : {report.total_turns}",
        f"  Rightsizing Candidates: {report.rightsizing_candidates}",
        f"  Current Total Cost    : ${report.current_total_cost_usd:.6f}",
        f"  Projected Total Cost  : ${report.projected_total_cost_usd:.6f}",
        f"  Estimated Savings     : ${report.estimated_savings_usd:.6f}",
        "Categories:",
    ]
    for cat, count in report.category_counts.items():
        lines.append(f"  - {cat}: {count}")
    for turn in report.turns:
        if turn.savings_usd > 0.0:
            lines.append(
                f"  * {turn.cassette}[{turn.turn_index}] ({turn.category}/{turn.complexity_tier}): "
                f"{turn.model} -> {turn.recommended_model} (save ${turn.savings_usd:.6f})"
            )
    return "\n".join(lines)


def render_taxonomy_markdown(report: WorkloadTaxonomyReport) -> str:
    """Format a WorkloadTaxonomyReport as Markdown."""
    lines = [
        "## Workload Taxonomy & Model Rightsizing",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Total Turns**: {report.total_turns}",
        f"- **Rightsizing Candidates**: {report.rightsizing_candidates}",
        f"- **Current Total Cost**: `${report.current_total_cost_usd:.6f}`",
        f"- **Projected Total Cost**: `${report.projected_total_cost_usd:.6f}`",
        f"- **Estimated Savings**: `${report.estimated_savings_usd:.6f}`",
        "",
        "| Category | Turns |",
        "| --- | ---: |",
    ]
    for cat, count in report.category_counts.items():
        lines.append(f"| `{cat}` | {count} |")
    candidates = [t for t in report.turns if t.savings_usd > 0.0]
    if candidates:
        lines.extend(
            [
                "",
                "### Rightsizing Recommendations",
                "",
                "| Cassette | Turn | Category | Current Model | Recommended | Savings |",
                "| --- | ---: | --- | --- | --- | ---: |",
            ]
        )
        for t in candidates:
            lines.append(
                f"| `{t.cassette}` | {t.turn_index} | `{t.category}` | `{t.model}` | "
                f"`{t.recommended_model}` | `${t.savings_usd:.6f}` |"
            )
    return "\n".join(lines)


def run_taxonomy_cli(
    target: Path,
    *,
    light_model: str | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run workload taxonomy classification from CLI and write formatted report."""
    report = classify_workload(target, light_model=light_model, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_taxonomy_markdown(report)
    else:
        rendered = render_taxonomy_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)
    return 0
