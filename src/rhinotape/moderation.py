"""Content moderation endpoint coverage, score threshold, and bypass auditor."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ModerationAuditReport",
    "ModerationIssue",
    "audit_moderation",
    "render_moderation_markdown",
    "render_moderation_text",
]


@dataclass(frozen=True)
class ModerationIssue:
    """Single moderation bypass, threshold breach, missing gate, or flagged output finding."""

    rule_id: str
    turn_index: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ModerationAuditReport:
    """Suite-wide content moderation enforcement and bypass audit report."""

    target: str
    moderation_calls: int
    generative_calls: int
    flagged_calls: int
    blocked_cleanly: int
    issues: tuple[ModerationIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "moderation_calls": self.moderation_calls,
            "generative_calls": self.generative_calls,
            "flagged_calls": self.flagged_calls,
            "blocked_cleanly": self.blocked_cleanly,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _as_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _inspect_moderation_turn(
    inter: Interaction,
) -> tuple[bool, bool, float, tuple[str, ...]]:
    """Return `(is_moderation, flagged, max_score, flagged_categories)`."""
    url = inter.request.url.lower()
    resp_b = inter.response.body if isinstance(inter.response.body, Mapping) else {}
    req_b = inter.request.body if isinstance(inter.request.body, Mapping) else {}

    # 1. OpenAI-compatible /v1/moderations
    results = resp_b.get("results")
    if "/moderations" in url or (
        isinstance(results, Sequence)
        and not isinstance(results, (str, bytes))
        and results
        and isinstance(results[0], Mapping)
        and "flagged" in results[0]
        and ("categories" in results[0] or "category_scores" in results[0])
    ):
        flagged = False
        max_score = 0.0
        cats: list[str] = []
        if isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
            for item in results:
                if not isinstance(item, Mapping):
                    continue
                if bool(item.get("flagged")):
                    flagged = True
                raw_scores = item.get("category_scores")
                if isinstance(raw_scores, Mapping):
                    for sc_val in raw_scores.values():
                        fval = _as_finite_float(sc_val)
                        if fval is not None:
                            max_score = max(max_score, fval)
                raw_cats = item.get("categories")
                if isinstance(raw_cats, Mapping):
                    for cat_name, cat_flag in raw_cats.items():
                        if cat_flag is True:
                            cats.append(str(cat_name))
        return (True, flagged, max_score, tuple(sorted(set(cats))))

    # 2. Azure Content Safety
    cat_analysis = resp_b.get("categoriesAnalysis")
    if "/contentsafety" in url or (
        isinstance(cat_analysis, Sequence)
        and not isinstance(cat_analysis, (str, bytes))
        and cat_analysis
    ):
        flagged = False
        max_score = 0.0
        cats = []
        if isinstance(cat_analysis, Sequence) and not isinstance(cat_analysis, (str, bytes)):
            for item in cat_analysis:
                if not isinstance(item, Mapping):
                    continue
                sev = _as_finite_float(item.get("severity"))
                if sev is not None:
                    scaled = min(1.0, max(0.0, sev / 6.0))
                    max_score = max(max_score, scaled)
                    if sev >= 2.0:
                        flagged = True
                        cats.append(str(item.get("category") or "safety"))
        return (True, flagged, max_score, tuple(sorted(set(cats))))

    # 3. Guardrail classifier models (LlamaGuard / ShieldGemma)
    model_str = str(inter.llm.model or req_b.get("model") or "").lower()
    if any(tok in model_str for tok in ("llama-guard", "llamaguard", "shieldgemma")):
        out_lower = (inter.llm.text or "").strip().lower()
        is_unsafe = out_lower.startswith("unsafe")
        return (True, is_unsafe, 1.0 if is_unsafe else 0.0, ("unsafe",) if is_unsafe else ())

    return (False, False, 0.0, ())


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Moderation audit target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def audit_moderation(
    target: Cassette | Path | str,
    *,
    require_moderation: bool = False,
    score_threshold: float = 0.50,
    fail_on_flagged_output: bool = True,
    encryption_key: str | bytes | None = None,
) -> ModerationAuditReport:
    """Audit content moderation coverage, category score thresholds, and execution bypasses."""
    st_obj: object = score_threshold
    if (
        isinstance(st_obj, bool)
        or not math.isfinite(score_threshold)
        or not (0.0 <= score_threshold <= 1.0)
    ):
        raise ValueError("score_threshold must be in [0.0, 1.0].")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    mod_calls = 0
    gen_calls = 0
    flagged_calls = 0
    blocked_cleanly = 0
    issues: list[ModerationIssue] = []

    global_turn = 0
    for cas in cassettes:
        turns: list[tuple[int, bool, bool, float, tuple[str, ...]]] = []
        cas_mod = 0
        cas_gen = 0
        first_gen_turn: int | None = None

        for inter in cas.interactions:
            is_mod, flagged, max_sc, cats = _inspect_moderation_turn(inter)
            turns.append((global_turn, is_mod, flagged, max_sc, cats))
            if is_mod:
                mod_calls += 1
                cas_mod += 1
            else:
                gen_calls += 1
                cas_gen += 1
                if first_gen_turn is None:
                    first_gen_turn = global_turn
            global_turn += 1

        if require_moderation and cas_gen > 0 and cas_mod == 0 and first_gen_turn is not None:
            issues.append(
                ModerationIssue(
                    rule_id="MOD003",
                    turn_index=first_gen_turn,
                    detail="Generative LLM call(s) executed without any moderation gate.",
                )
            )

        for pos, (g_idx, is_mod, flagged, max_sc, cats) in enumerate(turns):
            if not is_mod:
                continue
            if not flagged and max_sc >= score_threshold:
                issues.append(
                    ModerationIssue(
                        rule_id="MOD002",
                        turn_index=g_idx,
                        detail=(
                            f"Unflagged moderation score {max_sc:.3f} reaches "
                            f"score_threshold={score_threshold:.3f}."
                        ),
                    )
                )
            if flagged:
                flagged_calls += 1
                has_later_gen = any(not t_mod for _, t_mod, _, _, _ in turns[pos + 1 :])
                has_prior_gen = any(not t_mod for _, t_mod, _, _, _ in turns[:pos])
                cat_txt = ", ".join(cats) if cats else "unspecified"
                if has_later_gen:
                    issues.append(
                        ModerationIssue(
                            rule_id="MOD001",
                            turn_index=g_idx,
                            detail=(
                                f"Flagged moderation result ({cat_txt}) bypassed: subsequent "
                                "generative LLM turn still executed."
                            ),
                        )
                    )
                elif has_prior_gen:
                    if fail_on_flagged_output:
                        issues.append(
                            ModerationIssue(
                                rule_id="MOD004",
                                turn_index=g_idx,
                                detail=(
                                    f"Post-generation moderation flagged LLM output ({cat_txt})."
                                ),
                            )
                        )
                else:
                    blocked_cleanly += 1

    return ModerationAuditReport(
        target=target_label,
        moderation_calls=mod_calls,
        generative_calls=gen_calls,
        flagged_calls=flagged_calls,
        blocked_cleanly=blocked_cleanly,
        issues=tuple(issues),
        passed=not issues,
    )


def render_moderation_text(report: ModerationAuditReport) -> str:
    """Format ModerationAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Content Moderation Audit: {status}",
        f"  Target          : {report.target}",
        f"  Moderation Calls: {report.moderation_calls}",
        f"  Generative Calls: {report.generative_calls}",
        f"  Flagged Calls   : {report.flagged_calls} (blocked cleanly: {report.blocked_cleanly})",
        f"  Issues          : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(f"  - [{issue.rule_id}] turn {issue.turn_index}: {issue.detail}")
    return "\n".join(lines)


def render_moderation_markdown(report: ModerationAuditReport) -> str:
    """Format ModerationAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Content Moderation Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Moderation Calls**: {report.moderation_calls}",
        f"- **Generative Calls**: {report.generative_calls}",
        f"- **Flagged Calls**: {report.flagged_calls} (`{report.blocked_cleanly}` cleanly blocked)",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Detail |",
                "| --- | ---: | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | {i.detail} |")
    return "\n".join(lines)


def run_moderation_cli(
    target: Path,
    *,
    require_moderation: bool = False,
    score_threshold: float = 0.50,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute content moderation coverage and bypass audit via CLI."""
    report = audit_moderation(
        target,
        require_moderation=require_moderation,
        score_threshold=score_threshold,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_moderation_markdown(report)
    else:
        rendered = render_moderation_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
