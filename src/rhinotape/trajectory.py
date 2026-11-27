"""Agentic multi-turn trajectory analyzer and tool-loop detector for LLM cassettes."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import ToolCall

__all__ = [
    "TrajectoryAnomaly",
    "TrajectoryReport",
    "TrajectoryStep",
    "analyze_trajectory",
    "render_trajectory_markdown",
    "render_trajectory_text",
]


@dataclass(frozen=True)
class TrajectoryStep:
    """Per-turn telemetry summary extracted from a recorded agentic interaction."""

    turn_index: int
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    declared_tools: tuple[str, ...]
    invoked_tools: tuple[ToolCall, ...]
    undeclared_tools: tuple[str, ...]
    latency_ms: float
    cost_usd: float
    status_code: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "declared_tools": list(self.declared_tools),
            "invoked_tools": [tc.to_dict() for tc in self.invoked_tools],
            "undeclared_tools": list(self.undeclared_tools),
            "latency_ms": round(self.latency_ms, 2) if math.isfinite(self.latency_ms) else 0.0,
            "cost_usd": round(self.cost_usd, 8) if math.isfinite(self.cost_usd) else 0.0,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class TrajectoryAnomaly:
    """Anomaly identified while inspecting an agentic multi-turn cassette trajectory."""

    kind: str
    severity: str
    turn_index: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "turn_index": self.turn_index,
            "message": self.message,
        }


@dataclass(frozen=True)
class TrajectoryReport:
    """Full trajectory evaluation report across all turns of a cassette."""

    path: str
    total_turns: int
    tool_turns: int
    total_tool_calls: int
    unique_tools_declared: tuple[str, ...]
    unique_tools_used: tuple[str, ...]
    max_identical_tool_streak: int
    context_growth_ratio: float
    cache_efficiency_pct: float
    steps: tuple[TrajectoryStep, ...]
    anomalies: tuple[TrajectoryAnomaly, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_turns": self.total_turns,
            "tool_turns": self.tool_turns,
            "total_tool_calls": self.total_tool_calls,
            "unique_tools_declared": list(self.unique_tools_declared),
            "unique_tools_used": list(self.unique_tools_used),
            "max_identical_tool_streak": self.max_identical_tool_streak,
            "context_growth_ratio": round(self.context_growth_ratio, 2),
            "cache_efficiency_pct": round(self.cache_efficiency_pct, 2),
            "steps": [s.to_dict() for s in self.steps],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "passed": self.passed,
        }


def _extract_declared_tools(body: Any) -> tuple[str, ...]:
    if not isinstance(body, Mapping):
        return ()
    names: dict[str, None] = {}

    raw_tools = body.get("tools")
    if isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes)):
        for item in raw_tools:
            if not isinstance(item, Mapping):
                continue
            fn = item.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                cleaned = fn["name"].strip()
                if cleaned:
                    names[cleaned] = None
            elif isinstance(item.get("name"), str):
                cleaned = item["name"].strip()
                if cleaned:
                    names[cleaned] = None
            fdecls = item.get("functionDeclarations") or item.get("function_declarations")
            if isinstance(fdecls, Sequence) and not isinstance(fdecls, (str, bytes)):
                for decl in fdecls:
                    if isinstance(decl, Mapping) and isinstance(decl.get("name"), str):
                        cleaned = decl["name"].strip()
                        if cleaned:
                            names[cleaned] = None

    raw_functions = body.get("functions")
    if isinstance(raw_functions, Sequence) and not isinstance(raw_functions, (str, bytes)):
        for fn_item in raw_functions:
            if isinstance(fn_item, Mapping) and isinstance(fn_item.get("name"), str):
                cleaned = fn_item["name"].strip()
                if cleaned:
                    names[cleaned] = None

    tool_config = body.get("toolConfig")
    if isinstance(tool_config, Mapping):
        bedrock_tools = tool_config.get("tools")
        if isinstance(bedrock_tools, Sequence) and not isinstance(bedrock_tools, (str, bytes)):
            for btool in bedrock_tools:
                if isinstance(btool, Mapping):
                    spec = btool.get("toolSpec")
                    if isinstance(spec, Mapping) and isinstance(spec.get("name"), str):
                        cleaned = spec["name"].strip()
                        if cleaned:
                            names[cleaned] = None

    return tuple(names.keys())


def _extract_answered_tool_call_ids(body: Any) -> tuple[bool, set[str]]:
    """Return (has_tool_result_entries, answered_call_ids) from the next request body."""
    if not isinstance(body, Mapping):
        return False, set()
    has_results = False
    ids: set[str] = set()

    def _scan_messages(items: Any) -> None:
        nonlocal has_results
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            return
        for item in items:
            if not isinstance(item, Mapping):
                continue
            role = item.get("role")
            itype = item.get("type")
            if role == "tool":
                has_results = True
                cid = item.get("tool_call_id")
                if isinstance(cid, str) and cid:
                    ids.add(cid)
            elif itype == "function_call_output":
                has_results = True
                cid = item.get("call_id")
                if isinstance(cid, str) and cid:
                    ids.add(cid)
            content = item.get("content")
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                for blk in content:
                    if not isinstance(blk, Mapping):
                        continue
                    if blk.get("type") == "tool_result":
                        has_results = True
                        tid = blk.get("tool_use_id")
                        if isinstance(tid, str) and tid:
                            ids.add(tid)
                    tool_res = blk.get("toolResult")
                    if isinstance(tool_res, Mapping):
                        has_results = True
                        tid = tool_res.get("toolUseId")
                        if isinstance(tid, str) and tid:
                            ids.add(tid)

    _scan_messages(body.get("messages"))
    _scan_messages(body.get("input"))
    return has_results, ids


def _canonical_tool_key(tc: ToolCall) -> tuple[str, str]:
    return (tc.name, json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False, default=str))


def analyze_trajectory(
    cassette_or_path: Cassette | str | Path,
    *,
    max_repeat_streak: int = 3,
    bloat_ratio_threshold: float = 5.0,
    encryption_key: str | bytes | None = None,
) -> TrajectoryReport:
    """Inspect a multi-turn cassette for tool retry loops, schema drift, and context bloat."""
    streak_obj: object = max_repeat_streak
    if isinstance(streak_obj, bool) or not isinstance(streak_obj, int) or streak_obj < 2:
        raise ValueError(f"max_repeat_streak must be an integer >= 2, got {max_repeat_streak!r}")
    bloat_obj: object = bloat_ratio_threshold
    if (
        isinstance(bloat_obj, bool)
        or not isinstance(bloat_obj, (int, float))
        or not math.isfinite(float(bloat_obj))
        or float(bloat_obj) <= 1.0
    ):
        raise ValueError(
            f"bloat_ratio_threshold must be a finite number > 1.0, got {bloat_ratio_threshold!r}"
        )

    cassette = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )

    steps: list[TrajectoryStep] = []
    anomalies: list[TrajectoryAnomaly] = []
    all_declared: dict[str, None] = {}
    all_used: dict[str, None] = {}
    tool_turns = 0
    total_tool_calls = 0

    cur_key: tuple[str, str] | None = None
    cur_streak = 0
    cur_streak_start_turn = 0
    cur_streak_tool = ""
    emitted_error_for_streak = False
    max_streak = 0

    def _flush_streak_warning() -> None:
        if cur_streak == max_repeat_streak - 1 and cur_streak >= 2 and not emitted_error_for_streak:
            anomalies.append(
                TrajectoryAnomaly(
                    kind="tool_retry_loop",
                    severity="warning",
                    turn_index=cur_streak_start_turn,
                    message=(
                        f"Tool {cur_streak_tool!r} called {cur_streak} consecutive times "
                        f"with identical arguments (below error threshold {max_repeat_streak})."
                    ),
                )
            )

    interactions = cassette.interactions
    for idx, inter in enumerate(interactions):
        declared = _extract_declared_tools(inter.request.body)
        declared_set = set(declared)
        for name in declared:
            all_declared[name] = None

        invoked = tuple(inter.llm.tool_calls)
        if invoked:
            tool_turns += 1
        total_tool_calls += len(invoked)
        undeclared: list[str] = []
        for tc in invoked:
            all_used[tc.name] = None
            if declared_set and tc.name not in declared_set:
                undeclared.append(tc.name)
                anomalies.append(
                    TrajectoryAnomaly(
                        kind="undeclared_tool_call",
                        severity="error",
                        turn_index=idx,
                        message=(
                            f"Model called undeclared tool {tc.name!r} at turn {idx}; "
                            f"declared tools: {list(declared)}."
                        ),
                    )
                )

            tkey = _canonical_tool_key(tc)
            if cur_streak > 0 and tkey == cur_key:
                cur_streak += 1
            else:
                _flush_streak_warning()
                cur_key = tkey
                cur_streak = 1
                cur_streak_start_turn = idx
                cur_streak_tool = tc.name
                emitted_error_for_streak = False
            if cur_streak > max_streak:
                max_streak = cur_streak
            if cur_streak == max_repeat_streak and not emitted_error_for_streak:
                emitted_error_for_streak = True
                anomalies.append(
                    TrajectoryAnomaly(
                        kind="tool_retry_loop",
                        severity="error",
                        turn_index=idx,
                        message=(
                            f"Detected infinite retry loop: tool {tc.name!r} repeated "
                            f"{cur_streak}x with identical arguments."
                        ),
                    )
                )

        if inter.response.status_code >= 400:
            anomalies.append(
                TrajectoryAnomaly(
                    kind="error_turn",
                    severity="error",
                    turn_index=idx,
                    message=f"Turn {idx} failed with HTTP status {inter.response.status_code}.",
                )
            )

        if idx + 1 < len(interactions):
            emitted_ids = [tc.call_id for tc in invoked if tc.call_id]
            if emitted_ids:
                has_results, answered_ids = _extract_answered_tool_call_ids(
                    interactions[idx + 1].request.body
                )
                if has_results:
                    missing = [cid for cid in emitted_ids if cid not in answered_ids]
                    if missing:
                        anomalies.append(
                            TrajectoryAnomaly(
                                kind="unanswered_tool_call",
                                severity="error",
                                turn_index=idx,
                                message=(
                                    f"Turn {idx} emitted tool call ID(s) {missing} omitted "
                                    f"from turn {idx + 1} tool_result messages."
                                ),
                            )
                        )

        steps.append(
            TrajectoryStep(
                turn_index=idx,
                provider=inter.llm.provider,
                model=inter.llm.model or "",
                input_tokens=inter.llm.usage.input_tokens,
                output_tokens=inter.llm.usage.output_tokens,
                cached_input_tokens=inter.llm.usage.cached_input_tokens,
                declared_tools=declared,
                invoked_tools=invoked,
                undeclared_tools=tuple(undeclared),
                latency_ms=inter.latency_ms,
                cost_usd=inter.llm.estimated_cost_usd,
                status_code=inter.response.status_code,
            )
        )

    _flush_streak_warning()

    total_turns = len(interactions)
    first_in = steps[0].input_tokens if steps else 0
    last_in = steps[-1].input_tokens if steps else 0
    growth_ratio = round(last_in / first_in, 2) if first_in > 0 else 1.0

    if (
        total_turns >= 3
        and first_in >= 200
        and (last_in / first_in) >= float(bloat_ratio_threshold)
    ):
        anomalies.append(
            TrajectoryAnomaly(
                kind="context_bloat",
                severity="warning",
                turn_index=total_turns - 1,
                message=(
                    f"Prompt tokens grew {growth_ratio:.2f}x from turn 0 ({first_in}) "
                    f"to turn {total_turns - 1} ({last_in})."
                ),
            )
        )

    if total_turns > 0:
        last_inter = interactions[-1]
        if (
            last_inter.response.status_code < 400
            and not last_inter.llm.tool_calls
            and not last_inter.llm.text.strip()
        ):
            anomalies.append(
                TrajectoryAnomaly(
                    kind="empty_final_response",
                    severity="warning",
                    turn_index=total_turns - 1,
                    message=f"Final turn {total_turns - 1} returned HTTP 2xx with empty text.",
                )
            )

    total_in = sum(s.input_tokens for s in steps)
    total_cached = sum(s.cached_input_tokens for s in steps)
    cache_eff = round((total_cached / total_in) * 100.0, 2) if total_in > 0 else 0.0
    passed = not any(a.severity == "error" for a in anomalies)

    return TrajectoryReport(
        path=str(cassette.path),
        total_turns=total_turns,
        tool_turns=tool_turns,
        total_tool_calls=total_tool_calls,
        unique_tools_declared=tuple(all_declared.keys()),
        unique_tools_used=tuple(all_used.keys()),
        max_identical_tool_streak=max_streak,
        context_growth_ratio=growth_ratio,
        cache_efficiency_pct=cache_eff,
        steps=tuple(steps),
        anomalies=tuple(anomalies),
        passed=passed,
    )


def render_trajectory_text(report: TrajectoryReport) -> str:
    """Render a human-readable summary of a TrajectoryReport."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Trajectory Report [{status}]: {report.path}",
        (
            f"  Turns: {report.total_turns} | Tool turns: {report.tool_turns} | "
            f"Calls: {report.total_tool_calls} | Max streak: {report.max_identical_tool_streak}"
        ),
        (
            f"  Context growth: {report.context_growth_ratio:.2f}x | "
            f"Cache efficiency: {report.cache_efficiency_pct:.1f}%"
        ),
    ]
    if report.steps:
        lines.append("  Steps:")
        for s in report.steps:
            tools_s = ", ".join(tc.name for tc in s.invoked_tools) or "-"
            lines.append(
                f"    [{s.turn_index}] {s.provider}/{s.model or '-'} HTTP {s.status_code} | "
                f"in={s.input_tokens} (cached={s.cached_input_tokens}) out={s.output_tokens} | "
                f"tools=[{tools_s}]"
            )
    if report.anomalies:
        lines.append("  Anomalies:")
        for a in report.anomalies:
            lines.append(f"    - [{a.severity.upper()}] turn {a.turn_index} {a.kind}: {a.message}")
    else:
        lines.append("  Anomalies: none")
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_trajectory_markdown(report: TrajectoryReport) -> str:
    """Render a GitHub-Flavored Markdown table for a TrajectoryReport."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"### Agentic Trajectory Report ({status}): `{_md_escape(report.path)}`",
        "",
        (
            f"- **Turns:** {report.total_turns} ({report.tool_turns} tool turn(s), "
            f"{report.total_tool_calls} call(s))"
        ),
        f"- **Max identical tool streak:** {report.max_identical_tool_streak}",
        (
            f"- **Context growth ratio:** {report.context_growth_ratio:.2f}x | "
            f"**Cache efficiency:** {report.cache_efficiency_pct:.1f}%"
        ),
        "",
        "| Turn | Model | HTTP | Input Tokens | Cached | Output Tokens | Tools |",
        "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in report.steps:
        tools_s = ", ".join(f"`{_md_escape(tc.name)}`" for tc in s.invoked_tools) or "-"
        lines.append(
            f"| {s.turn_index} | `{_md_escape(s.model or s.provider)}` | {s.status_code} | "
            f"{s.input_tokens} | {s.cached_input_tokens} | {s.output_tokens} | {tools_s} |"
        )
    if report.anomalies:
        lines.append("")
        lines.append("#### Anomalies")
        for a in report.anomalies:
            lines.append(
                f"- **{a.severity.upper()}** (`{a.kind}`, turn {a.turn_index}): {a.message}"
            )
    return "\n".join(lines)


def run_trajectory_cli(
    target: Path,
    *,
    max_repeat_streak: int = 3,
    bloat_ratio: float = 5.0,
    fail_on_warn: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute the `rhinotape trajectory` CLI subcommand."""
    report = analyze_trajectory(
        target,
        max_repeat_streak=max_repeat_streak,
        bloat_ratio_threshold=bloat_ratio,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_trajectory_markdown(report)
    else:
        rendered = render_trajectory_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    has_warn = any(a.severity == "warning" for a in report.anomalies)
    if not report.passed or (fail_on_warn and has_warn):
        return 1
    return 0
