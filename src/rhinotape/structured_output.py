"""Structured JSON output pathology auditor and deterministic JSON repair utility."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "StructuredOutputIssue",
    "StructuredOutputReport",
    "audit_structured_outputs",
    "render_structured_markdown",
    "render_structured_text",
    "repair_json_text",
]

_FENCE_CLOSED_RE = re.compile(
    r"^\s*```(?:[A-Za-z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$",
    re.S,
)
_FENCE_OPEN_RE = re.compile(r"^\s*```(?:json|[A-Za-z0-9_-]+)?\s*\n(.*)$", re.S)
_EMBEDDED_FENCE_CLOSED_RE = re.compile(
    r"```(?:[A-Za-z0-9_+.-]+)?[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```",
    re.S,
)
_EMBEDDED_FENCE_OPEN_RE = re.compile(
    r"```(?:json|[A-Za-z0-9_+.-]+)?[ \t]*\r?\n(.*)$",
    re.S,
)


@dataclass(frozen=True)
class StructuredOutputIssue:
    """Single structured JSON output defect with deterministic repair steps."""

    rule_id: str
    turn_index: int
    repairs_needed: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "repairs_needed": list(self.repairs_needed),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class StructuredOutputReport:
    """Suite-wide structured JSON output compliance, repairability, and pathology summary."""

    target: str
    structured_turns: int
    clean_turns: int
    repairable_turns: int
    unrecoverable_turns: int
    issues: tuple[StructuredOutputIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "structured_turns": self.structured_turns,
            "clean_turns": self.clean_turns,
            "repairable_turns": self.repairable_turns,
            "unrecoverable_turns": self.unrecoverable_turns,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _strip_outer_prose(text: str) -> tuple[str, bool]:
    first_obj = text.find("{")
    first_arr = text.find("[")
    candidates = [i for i in (first_obj, first_arr) if i >= 0]
    if not candidates:
        raise ValueError("No JSON object or array delimiter found.")

    start = min(candidates)
    changed = start > 0
    sliced = text[start:]

    in_str = False
    escape = False
    depth = 0
    end_pos: int | None = None

    for idx, ch in enumerate(sliced):
        if escape:
            escape = False
            continue
        if in_str:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                end_pos = idx
                break

    if end_pos is not None and end_pos < len(sliced) - 1:
        trailing = sliced[end_pos + 1 :].strip()
        if trailing:
            sliced = sliced[: end_pos + 1]
            changed = True

    return (sliced.strip(), changed)


def _replace_python_literals_outside_strings(text: str) -> tuple[str, bool]:
    out: list[str] = []
    in_str = False
    escape = False
    changed = False
    i = 0
    n = len(text)
    repl_map = {"True": "true", "False": "false", "None": "null"}

    while i < n:
        ch = text[i]
        if escape:
            out.append(ch)
            escape = False
            i += 1
            continue
        if in_str:
            out.append(ch)
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue

        matched_kw = False
        prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        if prev_ok:
            for kw, repl in repl_map.items():
                klen = len(kw)
                if text.startswith(kw, i):
                    after_idx = i + klen
                    after_ok = after_idx >= n or not (
                        text[after_idx].isalnum() or text[after_idx] == "_"
                    )
                    if after_ok:
                        out.append(repl)
                        i += klen
                        changed = True
                        matched_kw = True
                        break
        if matched_kw:
            continue
        out.append(ch)
        i += 1

    return ("".join(out), changed)


def _remove_trailing_commas_outside_strings(text: str) -> tuple[str, bool]:
    out: list[str] = []
    in_str = False
    escape = False
    changed = False
    n = len(text)

    for i, ch in enumerate(text):
        if escape:
            out.append(ch)
            escape = False
            continue
        if in_str:
            out.append(ch)
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] in "}]":
                changed = True
                continue
        out.append(ch)

    return ("".join(out), changed)


def _close_truncated_json(text: str) -> tuple[str, bool]:
    stack: list[str] = []
    in_str = False
    escape = False

    for ch in text:
        if escape:
            escape = False
            continue
        if in_str:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]" and stack and stack[-1] == ch:
            stack.pop()

    if not in_str and not stack:
        return (text, False)

    cur = text
    if escape and cur.endswith("\\"):
        cur = cur[:-1]
    if in_str:
        cur = cur + '"'

    cur = cur.rstrip()
    if cur.endswith(","):
        cur = cur[:-1].rstrip()
    elif cur.endswith(":"):
        cur = cur + " null"

    if stack:
        cur = cur + "".join(reversed(stack))
    return (cur, True)


def repair_json_text(
    raw: str,
    *,
    close_truncated: bool = True,
) -> tuple[Any, tuple[str, ...]]:
    """Deterministically repair malformed LLM JSON and return `(parsed_obj, repair_steps)`."""
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Empty string cannot be parsed or repaired as JSON.")

    if stripped.startswith(("{", "[")):
        try:
            return (json.loads(stripped), ())
        except json.JSONDecodeError:
            pass

    steps: list[str] = []
    cur = stripped

    m_closed = _FENCE_CLOSED_RE.match(cur)
    if m_closed is not None:
        cur = m_closed.group(1).strip()
        steps.append("strip_markdown_fence")
    else:
        m_open = _FENCE_OPEN_RE.match(cur)
        if m_open is not None:
            cur = m_open.group(1).strip()
            steps.append("strip_markdown_fence")
        elif "```" in cur:
            m_emb_closed = _EMBEDDED_FENCE_CLOSED_RE.search(cur)
            if m_emb_closed is not None:
                had_outer_prose = bool(
                    cur[: m_emb_closed.start()].strip() or cur[m_emb_closed.end() :].strip()
                )
                cur = m_emb_closed.group(1).strip()
                if had_outer_prose:
                    steps.append("strip_prose_wrapper")
                steps.append("strip_markdown_fence")
            else:
                m_emb_open = _EMBEDDED_FENCE_OPEN_RE.search(cur)
                if m_emb_open is not None:
                    had_outer_prose = bool(cur[: m_emb_open.start()].strip())
                    cur = m_emb_open.group(1).strip()
                    if had_outer_prose:
                        steps.append("strip_prose_wrapper")
                    steps.append("strip_markdown_fence")

    cur, prose_changed = _strip_outer_prose(cur)
    if prose_changed and "strip_prose_wrapper" not in steps:
        steps.append("strip_prose_wrapper")

    cur, py_changed = _replace_python_literals_outside_strings(cur)
    if py_changed:
        steps.append("replace_python_literals")

    cur, comma_changed = _remove_trailing_commas_outside_strings(cur)
    if comma_changed:
        steps.append("remove_trailing_commas")

    try:
        return (json.loads(cur), tuple(steps))
    except json.JSONDecodeError as first_exc:
        if close_truncated:
            cur_closed, closed_changed = _close_truncated_json(cur)
            if closed_changed:
                steps.append("close_truncated_delimiters")
                try:
                    return (json.loads(cur_closed), tuple(steps))
                except json.JSONDecodeError as second_exc:
                    raise ValueError(
                        f"Unrecoverable JSON syntax error: {second_exc}"
                    ) from second_exc
        raise ValueError(f"Unrecoverable JSON syntax error: {first_exc}") from first_exc


def _expects_structured_json(inter: Interaction) -> bool:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return False
    rf = body.get("response_format")
    if isinstance(rf, Mapping):
        fmt_type = str(rf.get("type") or "").lower()
        if fmt_type in {"json_object", "json_schema"}:
            return True
    gen_cfg = body.get("generationConfig")
    if isinstance(gen_cfg, Mapping):
        mime = str(
            gen_cfg.get("responseMimeType") or gen_cfg.get("response_mime_type") or ""
        ).lower()
        if (
            mime == "application/json"
            or "responseSchema" in gen_cfg
            or "response_schema" in gen_cfg
        ):
            return True
    return False


def _rule_for_repairs(steps: tuple[str, ...]) -> str:
    if "close_truncated_delimiters" in steps:
        return "STR003"
    if "strip_markdown_fence" in steps:
        return "STR001"
    if "strip_prose_wrapper" in steps:
        return "STR002"
    return "STR004"


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Structured output audit target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def audit_structured_outputs(
    target: Cassette | Path | str,
    *,
    check_all_turns: bool = False,
    encryption_key: str | bytes | None = None,
) -> StructuredOutputReport:
    """Audit structured JSON outputs and string tool arguments for pathologies and repairability."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    structured_turns = 0
    clean_turns = 0
    repairable_turns = 0
    unrecoverable_turns = 0
    issues: list[StructuredOutputIssue] = []

    turn_idx = 0
    for cas in cassettes:
        for inter in cas.interactions:
            expects_json = check_all_turns or _expects_structured_json(inter)
            out_text = inter.llm.text or ""
            turn_checked = False
            turn_had_repair = False
            turn_unrecoverable = False

            if expects_json and not inter.llm.tool_calls:
                turn_checked = True
                try:
                    _, steps = repair_json_text(out_text)
                except ValueError as exc:
                    turn_unrecoverable = True
                    rule = "STR003" if "EOF" in str(exc) or not out_text.strip() else "STR004"
                    issues.append(
                        StructuredOutputIssue(
                            rule_id=rule,
                            turn_index=turn_idx,
                            repairs_needed=(),
                            detail=str(exc),
                        )
                    )
                else:
                    if steps:
                        turn_had_repair = True
                        rule = _rule_for_repairs(steps)
                        issues.append(
                            StructuredOutputIssue(
                                rule_id=rule,
                                turn_index=turn_idx,
                                repairs_needed=steps,
                                detail=(
                                    f"Structured JSON output required repair steps: "
                                    f"{', '.join(steps)}."
                                ),
                            )
                        )

            for tc in inter.llm.tool_calls:
                if isinstance(tc.arguments, str):
                    turn_checked = True
                    try:
                        _, steps = repair_json_text(tc.arguments)
                    except ValueError as exc:
                        turn_unrecoverable = True
                        issues.append(
                            StructuredOutputIssue(
                                rule_id="STR004",
                                turn_index=turn_idx,
                                repairs_needed=(),
                                detail=f"Unrecoverable tool {tc.name!r} arguments JSON: {exc}",
                            )
                        )
                    else:
                        if steps:
                            turn_had_repair = True
                            rule = _rule_for_repairs(steps)
                            issues.append(
                                StructuredOutputIssue(
                                    rule_id=rule,
                                    turn_index=turn_idx,
                                    repairs_needed=steps,
                                    detail=(
                                        f"Tool {tc.name!r} arguments required repair: "
                                        f"{', '.join(steps)}."
                                    ),
                                )
                            )

            if turn_checked:
                structured_turns += 1
                if turn_unrecoverable:
                    unrecoverable_turns += 1
                elif turn_had_repair:
                    repairable_turns += 1
                else:
                    clean_turns += 1

            turn_idx += 1

    return StructuredOutputReport(
        target=target_label,
        structured_turns=structured_turns,
        clean_turns=clean_turns,
        repairable_turns=repairable_turns,
        unrecoverable_turns=unrecoverable_turns,
        issues=tuple(issues),
        passed=not issues,
    )


def render_structured_text(report: StructuredOutputReport) -> str:
    """Format StructuredOutputReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Structured Output JSON Audit: {status}",
        f"  Target          : {report.target}",
        f"  Structured Turns: {report.structured_turns}",
        f"  Clean / Repair / Bad: {report.clean_turns} / {report.repairable_turns} / "
        f"{report.unrecoverable_turns}",
        f"  Issues          : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(f"  - [{issue.rule_id}] turn {issue.turn_index}: {issue.detail}")
    return "\n".join(lines)


def render_structured_markdown(report: StructuredOutputReport) -> str:
    """Format StructuredOutputReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Structured Output JSON Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Structured Turns**: {report.structured_turns}",
        f"- **Clean**: {report.clean_turns}",
        f"- **Repairable**: {report.repairable_turns}",
        f"- **Unrecoverable**: {report.unrecoverable_turns}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Repairs | Detail |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for i in report.issues:
            rep_txt = ", ".join(i.repairs_needed) if i.repairs_needed else "none"
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{rep_txt}` | {i.detail} |")
    return "\n".join(lines)


def run_structured_audit_cli(
    target: Path,
    *,
    check_all_turns: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute structured JSON pathology audit via CLI."""
    report = audit_structured_outputs(
        target,
        check_all_turns=check_all_turns,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_structured_markdown(report)
    else:
        rendered = render_structured_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
