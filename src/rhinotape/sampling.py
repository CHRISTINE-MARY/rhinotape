"""LLM sampling hyperparameter, output bound, and determinism hygiene auditor."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "SamplingHygieneReport",
    "SamplingIssue",
    "audit_sampling_hygiene",
    "render_sampling_markdown",
    "render_sampling_text",
]

_REASONING_MODEL_RE = re.compile(r"^o[134](?:[-_]|$)")


@dataclass(frozen=True)
class SamplingIssue:
    """Single sampling parameter or determinism hygiene issue detected in a turn."""

    rule_id: str
    severity: str
    cassette: str
    turn_index: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "cassette": self.cassette,
            "turn_index": self.turn_index,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SamplingHygieneReport:
    """Suite-wide sampling hyperparameter, token-bound, and determinism hygiene report."""

    target: str
    turns_checked: int
    issues: tuple[SamplingIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_checked": self.turns_checked,
            "issue_count": len(self.issues),
            "error_count": sum(1 for i in self.issues if i.severity == "error"),
            "warning_count": sum(1 for i in self.issues if i.severity == "warning"),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _has_structured_constraints(body: Mapping[str, Any], gen_cfg: Mapping[str, Any]) -> bool:
    for tool_key in ("tools", "functions"):
        tools_val = body.get(tool_key)
        if (
            isinstance(tools_val, Sequence)
            and not isinstance(tools_val, (str, bytes))
            and tools_val
        ):
            return True
    resp_fmt = body.get("response_format")
    if isinstance(resp_fmt, Mapping):
        fmt_type = str(resp_fmt.get("type") or "").lower()
        if fmt_type in {"json_object", "json_schema"}:
            return True
    mime = str(gen_cfg.get("responseMimeType") or gen_cfg.get("response_mime_type") or "").lower()
    if mime == "application/json" or "responseSchema" in gen_cfg or "response_schema" in gen_cfg:
        return True
    return False


def _extract_truncation_reason(resp_body: Any) -> str | None:
    if not isinstance(resp_body, Mapping):
        return None
    choices = resp_body.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            fr = str(first.get("finish_reason") or "").lower()
            if fr == "length":
                return "length"
    stop_reason = str(resp_body.get("stop_reason") or "").lower()
    if stop_reason in {"max_tokens", "length"}:
        return stop_reason
    cands = resp_body.get("candidates")
    if isinstance(cands, Sequence) and not isinstance(cands, (str, bytes)) and cands:
        first_c = cands[0]
        if isinstance(first_c, Mapping):
            gfr = str(first_c.get("finishReason") or "").upper()
            if gfr == "MAX_TOKENS":
                return "MAX_TOKENS"
    return None


def _has_output_token_bound(body: Mapping[str, Any], gen_cfg: Mapping[str, Any]) -> bool:
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        if _as_float(body.get(key)) is not None:
            return True
    for gkey in ("maxOutputTokens", "max_output_tokens"):
        if _as_float(gen_cfg.get(gkey)) is not None:
            return True
    return False


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Sampling target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def _inspect_interaction(
    cas_name: str,
    turn_idx: int,
    inter: Interaction,
    *,
    require_seed: bool,
    max_structured_temperature: float,
) -> list[SamplingIssue]:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return []

    raw_gen = body.get("generationConfig")
    gen_cfg: Mapping[str, Any] = raw_gen if isinstance(raw_gen, Mapping) else {}
    temp = _as_float(body.get("temperature"))
    if temp is None:
        temp = _as_float(gen_cfg.get("temperature"))
    top_p = _as_float(body.get("top_p"))
    if top_p is None:
        top_p = _as_float(gen_cfg.get("topP"))
    if top_p is None:
        top_p = _as_float(gen_cfg.get("top_p"))

    issues: list[SamplingIssue] = []

    if temp is not None and temp != 1.0 and top_p is not None and top_p != 1.0:
        issues.append(
            SamplingIssue(
                rule_id="SMP001",
                severity="warning",
                cassette=cas_name,
                turn_index=turn_idx,
                detail=(
                    f"Both temperature ({temp}) and top_p ({top_p}) are altered simultaneously; "
                    "tune only one nucleus/temperature parameter."
                ),
            )
        )

    if (
        temp is not None
        and temp > max_structured_temperature
        and (_has_structured_constraints(body, gen_cfg) or bool(inter.llm.tool_calls))
    ):
        issues.append(
            SamplingIssue(
                rule_id="SMP002",
                severity="error",
                cassette=cas_name,
                turn_index=turn_idx,
                detail=(
                    f"Structured/tool request uses high temperature {temp} > "
                    f"{max_structured_temperature}."
                ),
            )
        )

    model_raw = str(inter.llm.model or body.get("model") or "").strip().lower()
    model_short = model_raw.split("/")[-1]
    if model_short and _REASONING_MODEL_RE.match(model_short):
        bad_params: list[str] = []
        if temp is not None and temp != 1.0:
            bad_params.append(f"temperature={temp}")
        if top_p is not None:
            bad_params.append(f"top_p={top_p}")
        for pen in ("presence_penalty", "frequency_penalty"):
            if _as_float(body.get(pen)) is not None:
                bad_params.append(pen)
        if bad_params:
            issues.append(
                SamplingIssue(
                    rule_id="SMP003",
                    severity="error",
                    cassette=cas_name,
                    turn_index=turn_idx,
                    detail=(
                        f"Reasoning model {model_short!r} rejects or ignores unsupported "
                        f"sampling parameters: {', '.join(bad_params)}."
                    ),
                )
            )

    trunc_reason = _extract_truncation_reason(inter.response.body)
    if trunc_reason is not None:
        issues.append(
            SamplingIssue(
                rule_id="SMP004",
                severity="error",
                cassette=cas_name,
                turn_index=turn_idx,
                detail=(
                    f"Response output was truncated due to token cap "
                    f"(finish_reason={trunc_reason!r})."
                ),
            )
        )
    elif inter.response.status_code < 400 and not _has_output_token_bound(body, gen_cfg):
        issues.append(
            SamplingIssue(
                rule_id="SMP004",
                severity="warning",
                cassette=cas_name,
                turn_index=turn_idx,
                detail=(
                    "Request omits max_tokens / max_completion_tokens / max_output_tokens bound."
                ),
            )
        )

    if require_seed:
        prov = inter.llm.provider.lower()
        url = inter.request.url.lower()
        is_anthropic = "anthropic" in prov or "api.anthropic.com" in url
        raw_seed = body.get("seed")
        has_int_seed = isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        if is_anthropic:
            if temp is None or temp > 0.0:
                issues.append(
                    SamplingIssue(
                        rule_id="SMP005",
                        severity="error",
                        cassette=cas_name,
                        turn_index=turn_idx,
                        detail=(
                            "Deterministic replay requires temperature=0 when seed is unsupported."
                        ),
                    )
                )
        elif (temp is None or temp > 0.0) and not has_int_seed:
            issues.append(
                SamplingIssue(
                    rule_id="SMP005",
                    severity="error",
                    cassette=cas_name,
                    turn_index=turn_idx,
                    detail=(
                        "Deterministic replay requires temperature=0 or an explicit integer seed."
                    ),
                )
            )

    return issues


def audit_sampling_hygiene(
    target: Cassette | Path | str,
    *,
    require_seed: bool = False,
    max_structured_temperature: float = 0.2,
    encryption_key: str | bytes | None = None,
) -> SamplingHygieneReport:
    """Audit sampling parameters, output bounds, and determinism across cassette interactions."""
    temp_obj: object = max_structured_temperature
    if (
        isinstance(temp_obj, bool)
        or not math.isfinite(max_structured_temperature)
        or max_structured_temperature < 0.0
    ):
        raise ValueError("max_structured_temperature must be finite and >= 0.")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    turns_checked = 0
    issues: list[SamplingIssue] = []

    for cas in cassettes:
        cas_name = cas.path.name
        for idx, inter in enumerate(cas.interactions):
            turns_checked += 1
            issues.extend(
                _inspect_interaction(
                    cas_name,
                    idx,
                    inter,
                    require_seed=require_seed,
                    max_structured_temperature=max_structured_temperature,
                )
            )

    passed = not any(i.severity == "error" for i in issues)
    return SamplingHygieneReport(
        target=target_label,
        turns_checked=turns_checked,
        issues=tuple(issues),
        passed=passed,
    )


def render_sampling_text(report: SamplingHygieneReport) -> str:
    """Format SamplingHygieneReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Sampling Hygiene Audit: {status}",
        f"  Target        : {report.target}",
        f"  Turns Checked : {report.turns_checked}",
        f"  Issues        : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.severity.upper()}] {issue.rule_id} "
            f"{issue.cassette}[{issue.turn_index}]: {issue.detail}"
        )
    return "\n".join(lines)


def render_sampling_markdown(report: SamplingHygieneReport) -> str:
    """Format SamplingHygieneReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Sampling Hygiene Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Severity | Rule | Location | Detail |",
                "| --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.severity}` | `{i.rule_id}` | `{i.cassette}[{i.turn_index}]` | {i.detail} |"
            )
    return "\n".join(lines)


def run_sampling_cli(
    target: Path,
    *,
    require_seed: bool = False,
    max_structured_temperature: float = 0.2,
    strict: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run sampling hyperparameter hygiene audit via CLI."""
    report = audit_sampling_hygiene(
        target,
        require_seed=require_seed,
        max_structured_temperature=max_structured_temperature,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_sampling_markdown(report)
    else:
        rendered = render_sampling_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    failed = (not report.passed) or (strict and len(report.issues) > 0)
    return 0 if (not failed or warn_only) else 1
