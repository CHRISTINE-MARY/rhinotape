"""Per-tool execution, error-rate, payload-size, and duplicate-call profiler."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ToolProfileReport",
    "ToolStatsEntry",
    "profile_tool_usage",
    "render_tool_profile_markdown",
    "render_tool_profile_text",
]


@dataclass(frozen=True)
class ToolStatsEntry:
    """Per-tool invocation count, duplicate calls, error rate, and result payload size."""

    tool_name: str
    invocations: int
    duplicate_invocations: int
    error_results: int
    error_rate: float
    avg_result_chars: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "invocations": self.invocations,
            "duplicate_invocations": self.duplicate_invocations,
            "error_results": self.error_results,
            "error_rate": round(self.error_rate, 4),
            "avg_result_chars": round(self.avg_result_chars, 2),
        }


@dataclass(frozen=True)
class ToolProfileReport:
    """Aggregated tool execution, error, and duplicate-invocation profiler report."""

    target: str
    total_tool_calls: int
    unique_tools: int
    duplicate_calls: int
    error_results: int
    tools: tuple[ToolStatsEntry, ...]
    warnings: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_tool_calls": self.total_tool_calls,
            "unique_tools": self.unique_tools,
            "duplicate_calls": self.duplicate_calls,
            "error_results": self.error_results,
            "tools": [t.to_dict() for t in self.tools],
            "warnings": list(self.warnings),
            "passed": self.passed,
        }


def _canonical_args(raw: Any) -> str:
    parsed: Any = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = stripped
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _is_error_result_payload(payload: Any, *, explicit_error: bool = False) -> tuple[bool, int]:
    if explicit_error:
        txt = json.dumps(payload, ensure_ascii=False) if not isinstance(payload, str) else payload
        return (True, len(txt))

    if isinstance(payload, dict):
        err = payload.get("error")
        is_err = bool(err) or payload.get("isError") is True or payload.get("is_error") is True
        return (is_err, len(json.dumps(payload, ensure_ascii=False)))

    if isinstance(payload, list):
        raw = json.dumps(payload, ensure_ascii=False)
        return (False, len(raw))

    text = "" if payload is None else str(payload)
    stripped = text.strip()
    is_err = False
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and (obj.get("error") or obj.get("isError") is True):
                is_err = True
        except json.JSONDecodeError:
            pass
    elif stripped.lower().startswith(("error:", "traceback (most recent call last)")):
        is_err = True
    return (is_err, len(text))


def _collect_tool_results(interactions: Sequence[Interaction]) -> dict[str, tuple[bool, int]]:
    results_by_id: dict[str, tuple[bool, int]] = {}
    for inter in interactions:
        body = inter.request.body
        if not isinstance(body, dict):
            continue
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "")).lower().strip()
                if role == "tool" and msg.get("tool_call_id"):
                    cid = str(msg["tool_call_id"])
                    if cid not in results_by_id:
                        results_by_id[cid] = _is_error_result_payload(msg.get("content"))
                elif role == "user" and isinstance(msg.get("content"), list):
                    for blk in msg["content"]:
                        if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                            continue
                        cid = str(blk.get("tool_use_id") or "")
                        if cid and cid not in results_by_id:
                            results_by_id[cid] = _is_error_result_payload(
                                blk.get("content"),
                                explicit_error=blk.get("is_error") is True,
                            )
    return results_by_id


def _load_cassettes(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[list[Interaction]]]:
    if isinstance(target, Cassette):
        return (str(target.path), [list(target.interactions)])
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            cas = Cassette.load(path, encryption_key=encryption_key)
            return (str(path), [list(cas.interactions)])
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        return (
            str(path),
            [list(Cassette.load(fp, encryption_key=encryption_key).interactions) for fp in files],
        )
    return ("<interactions>", [list(target)])


def profile_tool_usage(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    max_duplicate_calls: int = 0,
    max_tool_error_rate: float = 0.10,
    encryption_key: str | None = None,
) -> ToolProfileReport:
    """Profile per-tool call frequency, duplicate args, error rate, and payload sizes."""
    dup_obj: object = max_duplicate_calls
    if isinstance(dup_obj, bool) or max_duplicate_calls < 0:
        raise ValueError("max_duplicate_calls must be >= 0.")
    er_obj: object = max_tool_error_rate
    if (
        isinstance(er_obj, bool)
        or not math.isfinite(max_tool_error_rate)
        or not (0.0 <= max_tool_error_rate <= 1.0)
    ):
        raise ValueError("max_tool_error_rate must be in [0.0, 1.0].")

    label, cas_groups = _load_cassettes(target, encryption_key=encryption_key)

    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"inv": 0, "dup": 0, "err": 0, "sizes": []}
    )

    for interactions in cas_groups:
        seen_sigs: set[tuple[str, str]] = set()
        results_by_id = _collect_tool_results(interactions)

        for inter in interactions:
            for tc in inter.llm.tool_calls:
                sig = (tc.name, _canonical_args(tc.arguments))
                row = stats[tc.name]
                row["inv"] += 1
                if sig in seen_sigs:
                    row["dup"] += 1
                else:
                    seen_sigs.add(sig)
                if tc.call_id and tc.call_id in results_by_id:
                    is_err, res_len = results_by_id[tc.call_id]
                    if is_err:
                        row["err"] += 1
                    row["sizes"].append(res_len)

        for mc in extract_mcp_tool_calls(interactions):
            sig = (mc.name, _canonical_args(mc.arguments))
            row = stats[mc.name]
            row["inv"] += 1
            if sig in seen_sigs:
                row["dup"] += 1
            else:
                seen_sigs.add(sig)
            if mc.is_error:
                row["err"] += 1
            if mc.result is not None:
                res_s = mc.result if isinstance(mc.result, str) else json.dumps(mc.result)
                row["sizes"].append(len(res_s))

    entries: list[ToolStatsEntry] = []
    warnings: list[str] = []
    passed = True

    for t_name in sorted(stats):
        row = stats[t_name]
        inv = int(row["inv"])
        dup = int(row["dup"])
        err = int(row["err"])
        sizes = [int(s) for s in row["sizes"]]
        err_rate = round(err / inv, 4) if inv > 0 else 0.0
        avg_chars = round(sum(sizes) / len(sizes), 2) if sizes else 0.0
        entries.append(
            ToolStatsEntry(
                tool_name=t_name,
                invocations=inv,
                duplicate_invocations=dup,
                error_results=err,
                error_rate=err_rate,
                avg_result_chars=avg_chars,
            )
        )
        if err_rate > max_tool_error_rate:
            passed = False
            warnings.append(
                f"Tool {t_name!r} error rate {err_rate:.1%} exceeds max {max_tool_error_rate:.1%}."
            )

    total_calls = sum(e.invocations for e in entries)
    total_dups = sum(e.duplicate_invocations for e in entries)
    total_errs = sum(e.error_results for e in entries)

    if total_dups > max_duplicate_calls:
        passed = False
        warnings.append(
            f"Detected {total_dups} duplicate identical tool invocation(s) > "
            f"max_duplicate_calls ({max_duplicate_calls})."
        )

    return ToolProfileReport(
        target=label,
        total_tool_calls=total_calls,
        unique_tools=len(entries),
        duplicate_calls=total_dups,
        error_results=total_errs,
        tools=tuple(entries),
        warnings=tuple(warnings),
        passed=passed,
    )


def render_tool_profile_text(report: ToolProfileReport) -> str:
    """Render concise plain-text per-tool execution & duplicate profiler report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Tool Execution Profile [{status}]: {report.target}",
        f"Calls: {report.total_tool_calls} | Unique Tools: {report.unique_tools} | "
        f"Duplicates: {report.duplicate_calls} | Error Results: {report.error_results}",
    ]
    for t in report.tools:
        lines.append(
            f"  - {t.tool_name}: calls={t.invocations}, dup={t.duplicate_invocations}, "
            f"err={t.error_results} ({t.error_rate:.1%}), avg_res={t.avg_result_chars:.0f} chars"
        )
    if report.warnings:
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines) + "\n"


def render_tool_profile_markdown(report: ToolProfileReport) -> str:
    """Render GFM Markdown per-tool execution profiler report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Tool Execution Profile (`{report.target}`) — {status}",
        "",
        f"- **Tool Calls / Unique Tools:** {report.total_tool_calls} / {report.unique_tools}",
        f"- **Duplicate Invocations / Error Results:** "
        f"{report.duplicate_calls} / {report.error_results}",
        "",
        "| Tool | Calls | Duplicates | Errors | Error Rate | Avg Result (chars) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in report.tools:
        lines.append(
            f"| `{t.tool_name}` | {t.invocations} | {t.duplicate_invocations} | "
            f"{t.error_results} | {t.error_rate:.1%} | {t.avg_result_chars:.0f} |"
        )
    if report.warnings:
        lines.extend(["", "### Warnings", ""])
        for w in report.warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def run_tool_profile_cli(
    target: Path,
    *,
    max_duplicate_calls: int = 0,
    max_tool_error_rate: float = 0.10,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape tool-profile` CLI subcommand."""
    report = profile_tool_usage(
        target,
        max_duplicate_calls=max_duplicate_calls,
        max_tool_error_rate=max_tool_error_rate,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_tool_profile_markdown(report)
    else:
        rendered = render_tool_profile_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0
