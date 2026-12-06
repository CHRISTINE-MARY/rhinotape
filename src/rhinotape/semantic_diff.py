"""Structural LLM cassette semantic diff engine and Git textconv renderer."""

from __future__ import annotations

import difflib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, ToolCall

__all__ = [
    "CassetteSemanticDiff",
    "TurnDiff",
    "diff_cassettes",
    "render_cassette_textconv",
    "render_semantic_diff_markdown",
    "render_semantic_diff_text",
]


@dataclass(frozen=True)
class TurnDiff:
    """Semantic diff between aligned turns at index `index` of two cassettes."""

    index: int
    status: str
    provider_change: tuple[str, str] | None
    model_change: tuple[str, str] | None
    request_diff_lines: tuple[str, ...]
    response_text_diff_lines: tuple[str, ...]
    tool_calls_before: tuple[str, ...]
    tool_calls_after: tuple[str, ...]
    tokens_delta: int
    cost_delta_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "status": self.status,
            "provider_change": list(self.provider_change) if self.provider_change else None,
            "model_change": list(self.model_change) if self.model_change else None,
            "request_diff_lines": list(self.request_diff_lines),
            "response_text_diff_lines": list(self.response_text_diff_lines),
            "tool_calls_before": list(self.tool_calls_before),
            "tool_calls_after": list(self.tool_calls_after),
            "tokens_delta": self.tokens_delta,
            "cost_delta_usd": round(self.cost_delta_usd, 8),
        }


@dataclass(frozen=True)
class CassetteSemanticDiff:
    """Structural diff report comparing two cassettes turn by turn."""

    left_path: str
    right_path: str
    identical: bool
    unchanged_turns: int
    modified_turns: int
    added_turns: int
    removed_turns: int
    total_tokens_delta: int
    total_cost_delta_usd: float
    turns: tuple[TurnDiff, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_path": self.left_path,
            "right_path": self.right_path,
            "identical": self.identical,
            "unchanged_turns": self.unchanged_turns,
            "modified_turns": self.modified_turns,
            "added_turns": self.added_turns,
            "removed_turns": self.removed_turns,
            "total_tokens_delta": self.total_tokens_delta,
            "total_cost_delta_usd": round(self.total_cost_delta_usd, 8),
            "turns": [t.to_dict() for t in self.turns],
        }


def _format_tool_signature(tc: ToolCall) -> str:
    args_s = json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False, default=str)
    return f"{tc.name}({args_s})"


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, Mapping):
                btype = str(blk.get("type") or "")
                if "text" in blk and isinstance(blk["text"], str):
                    parts.append(blk["text"])
                elif btype == "tool_use":
                    args = json.dumps(blk.get("input", {}), sort_keys=True, ensure_ascii=False)
                    parts.append(f"[tool_use {blk.get('name')}({args})]")
                elif btype == "tool_result":
                    tuid = blk.get("tool_use_id")
                    tval = _flatten_content(blk.get("content"))
                    parts.append(f"[tool_result {tuid}: {tval}]")
                elif "functionCall" in blk:
                    fc = blk["functionCall"]
                    parts.append(f"[functionCall {fc}]")
                else:
                    parts.append(json.dumps(blk, sort_keys=True, ensure_ascii=False, default=str))
            else:
                parts.append(str(blk))
        return "\n".join(parts)
    if isinstance(content, Mapping):
        return json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)
    return str(content or "")


def _extract_prompt_lines(inter: Interaction) -> list[str]:
    body = inter.request.body
    lines: list[str] = []
    if not isinstance(body, Mapping):
        if body is not None:
            lines.append(str(body))
        return lines

    for sys_key in ("system", "systemInstruction", "system_instruction", "instructions"):
        if sys_key in body and body[sys_key] is not None:
            sys_txt = _flatten_content(body[sys_key]).strip()
            if sys_txt:
                lines.append(f"[system] {sys_txt}")

    for msg_key in ("messages", "input", "contents"):
        seq = body.get(msg_key)
        if isinstance(seq, str):
            lines.append(f"[input] {seq}")
            continue
        if not isinstance(seq, Sequence) or isinstance(seq, (bytes, bytearray)):
            continue
        for item in seq:
            if isinstance(item, Mapping):
                role = str(item.get("role") or item.get("type") or "item")
                text_val = (
                    item.get("content")
                    if "content" in item
                    else item.get("parts")
                    if "parts" in item
                    else item.get("output")
                )
                flat = _flatten_content(text_val).strip()
                lines.append(f"[{role}] {flat}")
            else:
                lines.append(str(item))

    if not lines:
        lines.extend(json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False).splitlines())
    return lines


def _extract_response_lines(inter: Interaction) -> list[str]:
    lines: list[str] = []
    if inter.llm.thinking.strip():
        lines.append("[thinking]")
        lines.extend(inter.llm.thinking.strip().splitlines())
    if inter.llm.text.strip():
        lines.extend(inter.llm.text.strip().splitlines())
    elif not inter.llm.tool_calls and inter.response.body is not None:
        if isinstance(inter.response.body, str):
            lines.extend(inter.response.body.splitlines())
        else:
            lines.extend(
                json.dumps(
                    inter.response.body, indent=2, sort_keys=True, ensure_ascii=False
                ).splitlines()
            )
    return lines


def render_cassette_textconv(
    cassette_or_path: Cassette | str | Path,
    *,
    include_timestamps: bool = False,
    encryption_key: str | bytes | None = None,
) -> str:
    """Render a cassette into a deterministic, human-readable transcript (Git textconv)."""
    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )
    stats = cas.stats()
    lines: list[str] = [
        "# rhinotape textconv v1",
        (
            f"# calls={stats['calls']} total_tokens={stats['total_tokens']} "
            f"cost_usd={stats['estimated_cost_usd']:.6f}"
        ),
    ]
    if include_timestamps and cas.recorded_at:
        lines.append(f"# recorded_at={cas.recorded_at}")

    for idx, inter in enumerate(cas.interactions):
        lines.append("")
        lines.append(f"=== Turn {idx}: {inter.request.method} {inter.request.url} ===")
        lines.append(
            f"Provider/Model: {inter.llm.provider}/{inter.llm.model or '-'} | "
            f"Status: {inter.response.status_code} | Stream: {inter.llm.is_stream}"
        )
        prompt_lines = _extract_prompt_lines(inter)
        if prompt_lines:
            lines.append("-- Request --")
            lines.extend(prompt_lines)
        lines.append("-- Response --")
        resp_lines = _extract_response_lines(inter)
        if resp_lines:
            lines.extend(resp_lines)
        if inter.llm.tool_calls:
            lines.append("-- Tool Calls --")
            for tc in inter.llm.tool_calls:
                lines.append(f"  - {_format_tool_signature(tc)}")
        u = inter.llm.usage
        lines.append(
            f"-- Usage: in={u.input_tokens} cached={u.cached_input_tokens} "
            f"out={u.output_tokens} total={u.total_tokens} "
            f"cost=${inter.llm.estimated_cost_usd:.6f} --"
        )
    return "\n".join(lines) + "\n"


def _load_cassette(
    source: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> Cassette:
    if isinstance(source, Cassette):
        return source
    return Cassette.load(source, encryption_key=encryption_key)


def _finite_cost(val: float) -> float:
    return val if math.isfinite(val) else 0.0


def diff_cassettes(
    left: Cassette | str | Path,
    right: Cassette | str | Path,
    *,
    context_lines: int = 3,
    encryption_key: str | bytes | None = None,
) -> CassetteSemanticDiff:
    """Compute a structural turn-by-turn semantic diff between two cassettes."""
    ctx_obj: object = context_lines
    if isinstance(ctx_obj, bool) or not isinstance(ctx_obj, int) or ctx_obj < 0:
        raise ValueError(f"context_lines must be an integer >= 0, got {context_lines!r}")

    left_cas = _load_cassette(left, encryption_key=encryption_key)
    right_cas = _load_cassette(right, encryption_key=encryption_key)

    max_len = max(len(left_cas.interactions), len(right_cas.interactions))
    turns: list[TurnDiff] = []
    unchanged = 0
    modified = 0
    added = 0
    removed = 0
    total_tokens_delta = 0
    total_cost_delta = 0.0

    for idx in range(max_len):
        l_inter = left_cas.interactions[idx] if idx < len(left_cas.interactions) else None
        r_inter = right_cas.interactions[idx] if idx < len(right_cas.interactions) else None

        if l_inter is None and r_inter is not None:
            added += 1
            r_cost = _finite_cost(r_inter.llm.estimated_cost_usd)
            r_tok = r_inter.llm.usage.total_tokens
            total_tokens_delta += r_tok
            total_cost_delta += r_cost
            r_tools = tuple(_format_tool_signature(tc) for tc in r_inter.llm.tool_calls)
            turns.append(
                TurnDiff(
                    index=idx,
                    status="added",
                    provider_change=None,
                    model_change=None,
                    request_diff_lines=tuple(
                        difflib.unified_diff(
                            [],
                            _extract_prompt_lines(r_inter),
                            fromfile="/dev/null",
                            tofile=f"right[{idx}]/request",
                            n=context_lines,
                            lineterm="",
                        )
                    ),
                    response_text_diff_lines=tuple(
                        difflib.unified_diff(
                            [],
                            _extract_response_lines(r_inter),
                            fromfile="/dev/null",
                            tofile=f"right[{idx}]/response",
                            n=context_lines,
                            lineterm="",
                        )
                    ),
                    tool_calls_before=(),
                    tool_calls_after=r_tools,
                    tokens_delta=r_tok,
                    cost_delta_usd=round(r_cost, 8),
                )
            )
            continue

        if r_inter is None and l_inter is not None:
            removed += 1
            l_cost = _finite_cost(l_inter.llm.estimated_cost_usd)
            l_tok = l_inter.llm.usage.total_tokens
            total_tokens_delta -= l_tok
            total_cost_delta -= l_cost
            l_tools = tuple(_format_tool_signature(tc) for tc in l_inter.llm.tool_calls)
            turns.append(
                TurnDiff(
                    index=idx,
                    status="removed",
                    provider_change=None,
                    model_change=None,
                    request_diff_lines=tuple(
                        difflib.unified_diff(
                            _extract_prompt_lines(l_inter),
                            [],
                            fromfile=f"left[{idx}]/request",
                            tofile="/dev/null",
                            n=context_lines,
                            lineterm="",
                        )
                    ),
                    response_text_diff_lines=tuple(
                        difflib.unified_diff(
                            _extract_response_lines(l_inter),
                            [],
                            fromfile=f"left[{idx}]/response",
                            tofile="/dev/null",
                            n=context_lines,
                            lineterm="",
                        )
                    ),
                    tool_calls_before=l_tools,
                    tool_calls_after=(),
                    tokens_delta=-l_tok,
                    cost_delta_usd=round(-l_cost, 8),
                )
            )
            continue

        assert l_inter is not None and r_inter is not None
        if l_inter.request.body == r_inter.request.body:
            req_diff: tuple[str, ...] = ()
        else:
            l_prompt = _extract_prompt_lines(l_inter)
            r_prompt = _extract_prompt_lines(r_inter)
            req_diff = (
                ()
                if l_prompt == r_prompt
                else tuple(
                    difflib.unified_diff(
                        l_prompt,
                        r_prompt,
                        fromfile=f"left[{idx}]/request",
                        tofile=f"right[{idx}]/request",
                        n=context_lines,
                        lineterm="",
                    )
                )
            )

        if (
            l_inter.llm.text == r_inter.llm.text
            and l_inter.llm.thinking == r_inter.llm.thinking
            and (
                bool(l_inter.llm.text.strip())
                or bool(l_inter.llm.tool_calls)
                or l_inter.response.body == r_inter.response.body
            )
        ):
            resp_diff: tuple[str, ...] = ()
        else:
            l_resp = _extract_response_lines(l_inter)
            r_resp = _extract_response_lines(r_inter)
            resp_diff = (
                ()
                if l_resp == r_resp
                else tuple(
                    difflib.unified_diff(
                        l_resp,
                        r_resp,
                        fromfile=f"left[{idx}]/response",
                        tofile=f"right[{idx}]/response",
                        n=context_lines,
                        lineterm="",
                    )
                )
            )

        l_prov = l_inter.llm.provider
        r_prov = r_inter.llm.provider
        prov_chg = (l_prov, r_prov) if l_prov != r_prov else None

        l_model = l_inter.llm.model or ""
        r_model = r_inter.llm.model or ""
        model_chg = (l_model, r_model) if l_model != r_model else None

        tc_before = tuple(_format_tool_signature(tc) for tc in l_inter.llm.tool_calls)
        tc_after = tuple(_format_tool_signature(tc) for tc in r_inter.llm.tool_calls)

        tok_delta = r_inter.llm.usage.total_tokens - l_inter.llm.usage.total_tokens
        l_c = _finite_cost(l_inter.llm.estimated_cost_usd)
        r_c = _finite_cost(r_inter.llm.estimated_cost_usd)
        cost_delta = round(r_c - l_c, 8)
        total_tokens_delta += tok_delta
        total_cost_delta += r_c - l_c

        status_changed = l_inter.response.status_code != r_inter.response.status_code
        is_modified = bool(
            req_diff
            or resp_diff
            or prov_chg
            or model_chg
            or tc_before != tc_after
            or status_changed
        )
        if is_modified:
            modified += 1
            t_status = "modified"
        else:
            unchanged += 1
            t_status = "unchanged"

        turns.append(
            TurnDiff(
                index=idx,
                status=t_status,
                provider_change=prov_chg,
                model_change=model_chg,
                request_diff_lines=req_diff,
                response_text_diff_lines=resp_diff,
                tool_calls_before=tc_before,
                tool_calls_after=tc_after,
                tokens_delta=tok_delta,
                cost_delta_usd=cost_delta,
            )
        )

    identical = modified == 0 and added == 0 and removed == 0
    return CassetteSemanticDiff(
        left_path=str(left_cas.path),
        right_path=str(right_cas.path),
        identical=identical,
        unchanged_turns=unchanged,
        modified_turns=modified,
        added_turns=added,
        removed_turns=removed,
        total_tokens_delta=total_tokens_delta,
        total_cost_delta_usd=round(total_cost_delta, 8),
        turns=tuple(turns),
    )


def render_semantic_diff_text(diff: CassetteSemanticDiff) -> str:
    """Render a plain-text structural diff report."""
    badge = "IDENTICAL" if diff.identical else "CHANGED"
    lines = [
        f"Semantic Diff [{badge}]: {diff.left_path} -> {diff.right_path}",
        (
            f"  Turns: unchanged={diff.unchanged_turns} modified={diff.modified_turns} "
            f"added={diff.added_turns} removed={diff.removed_turns}"
        ),
        f"  Deltas: tokens={diff.total_tokens_delta:+d} cost=${diff.total_cost_delta_usd:+.6f}",
    ]
    for td in diff.turns:
        if td.status == "unchanged":
            continue
        lines.append(f"  [Turn {td.index}: {td.status.upper()}] tokens={td.tokens_delta:+d}")
        if td.provider_change:
            lines.append(f"    provider: {td.provider_change[0]} -> {td.provider_change[1]}")
        if td.model_change:
            lines.append(f"    model: {td.model_change[0]} -> {td.model_change[1]}")
        if td.tool_calls_before != td.tool_calls_after:
            lines.append(f"    tools_before: {list(td.tool_calls_before)}")
            lines.append(f"    tools_after:  {list(td.tool_calls_after)}")
        for dl in td.request_diff_lines:
            lines.append(f"    {dl}")
        for dl in td.response_text_diff_lines:
            lines.append(f"    {dl}")
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_semantic_diff_markdown(diff: CassetteSemanticDiff) -> str:
    """Render a GitHub-Flavored Markdown report for a CassetteSemanticDiff."""
    badge = "IDENTICAL" if diff.identical else "CHANGED"
    header = (
        f"### Semantic Diff ({badge}): "
        f"`{_md_escape(diff.left_path)}` vs `{_md_escape(diff.right_path)}`"
    )
    lines = [
        header,
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Unchanged turns | {diff.unchanged_turns} |",
        f"| Modified turns | {diff.modified_turns} |",
        f"| Added turns | {diff.added_turns} |",
        f"| Removed turns | {diff.removed_turns} |",
        f"| Token delta | {diff.total_tokens_delta:+d} |",
        f"| Cost delta (USD) | ${diff.total_cost_delta_usd:+.6f} |",
    ]
    for td in diff.turns:
        if td.status == "unchanged":
            continue
        lines.append("")
        lines.append(f"#### Turn {td.index} (`{td.status}`)")
        if td.response_text_diff_lines:
            lines.append("```diff")
            lines.extend(td.response_text_diff_lines)
            lines.append("```")
    return "\n".join(lines)


def run_semantic_diff_cli(
    left: Path,
    right: Path,
    *,
    context_lines: int = 3,
    as_markdown: bool = False,
    as_json: bool = False,
    exit_code: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape semantic-diff` CLI subcommand."""
    diff = diff_cassettes(
        left,
        right,
        context_lines=context_lines,
        encryption_key=encryption_key,
    )
    if as_json:
        print(json.dumps(diff.to_dict(), indent=2))
    elif as_markdown:
        print(render_semantic_diff_markdown(diff))
    else:
        print(render_semantic_diff_text(diff))
    if exit_code and not diff.identical:
        return 1
    return 0


def run_textconv_cli(
    cassette: Path,
    *,
    include_timestamps: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape textconv` CLI subcommand."""
    rendered = render_cassette_textconv(
        cassette,
        include_timestamps=include_timestamps,
        encryption_key=encryption_key,
    )
    print(rendered, end="")
    return 0
