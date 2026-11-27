"""Prompt prefix-cache busting debugger and Anthropic cache_control breakpoint optimizer."""

from __future__ import annotations

import copy
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, RecordedRequest, TapeNotFoundError
from rhinotape.parsers import parse_llm_interaction
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "PrefixBustEvent",
    "PrefixCacheAuditReport",
    "analyze_prefix_cache",
    "optimize_cassette_prefix_cache",
    "render_prefix_cache_markdown",
    "render_prefix_cache_text",
]

_ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_NONCE_RE = re.compile(
    r"(?:nonce|req_id|request_id|trace_id|seed)\s*[=:]\s*[A-Za-z0-9_-]{6,}|\b[0-9a-fA-F]{16,}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PrefixBustEvent:
    """Single detected prefix divergence between consecutive turns on a model."""

    turn_index: int
    compared_to_turn: int
    divergence_section: str
    message_index: int | None
    char_offset: int
    approx_shared_prefix_tokens: int
    volatile_kind: str
    snippet_before: str
    snippet_after: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize prefix bust event to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "compared_to_turn": self.compared_to_turn,
            "divergence_section": self.divergence_section,
            "message_index": self.message_index,
            "char_offset": self.char_offset,
            "approx_shared_prefix_tokens": self.approx_shared_prefix_tokens,
            "volatile_kind": self.volatile_kind,
            "snippet_before": self.snippet_before,
            "snippet_after": self.snippet_after,
        }


@dataclass(frozen=True)
class PrefixCacheAuditReport:
    """Summary of multi-turn prompt prefix stability and recoverable cached tokens."""

    total_llm_turns: int
    comparable_turn_pairs: int
    prefix_bust_count: int
    mean_shared_prefix_ratio: float
    observed_cache_hit_ratio: float
    estimated_recoverable_tokens: int
    events: list[PrefixBustEvent]
    recommendations: list[str]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize prefix cache audit report to a JSON-compatible dict."""
        return {
            "total_llm_turns": self.total_llm_turns,
            "comparable_turn_pairs": self.comparable_turn_pairs,
            "prefix_bust_count": self.prefix_bust_count,
            "mean_shared_prefix_ratio": round(self.mean_shared_prefix_ratio, 6),
            "observed_cache_hit_ratio": round(self.observed_cache_hit_ratio, 6),
            "estimated_recoverable_tokens": self.estimated_recoverable_tokens,
            "events": [ev.to_dict() for ev in self.events],
            "recommendations": list(self.recommendations),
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
        raise TapeNotFoundError(f"Prefix cache target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _tool_name(tool: Any) -> str:
    if isinstance(tool, Mapping):
        if isinstance(tool.get("name"), str):
            return str(tool["name"])
        fn = tool.get("function")
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
            return str(fn["name"])
    return ""


def _canonical_tool_key(tool: Any) -> tuple[str, str]:
    return (
        _tool_name(tool),
        json.dumps(tool, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
    )


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if isinstance(item.get("text"), str):
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, sort_keys=True, ensure_ascii=False)


def _extract_prefix_sections(body: Mapping[str, Any]) -> tuple[list[Any], str, list[str]]:
    tools_raw = body.get("tools")
    tools = list(tools_raw) if isinstance(tools_raw, list) else []

    sys_parts: list[str] = []
    top_sys = body.get("system")
    if top_sys is not None:
        sys_parts.append(_content_to_text(top_sys))

    history: list[str] = []
    raw_msgs = body.get("messages")
    if isinstance(raw_msgs, list):
        still_system = top_sys is None
        for msg in raw_msgs:
            if not isinstance(msg, Mapping):
                still_system = False
                history.append(str(msg))
                continue
            role = str(msg.get("role") or "").lower()
            if still_system and role in {"system", "developer"}:
                sys_parts.append(_content_to_text(msg.get("content")))
            else:
                still_system = False
                history.append(
                    json.dumps(
                        {"role": role, "content": msg.get("content")},
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                )

    return (tools, "\n".join(p for p in sys_parts if p), history)


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _classify_volatile_window(a: str, b: str, offset: int) -> str:
    win_a = a[max(0, offset - 20) : offset + 60]
    win_b = b[max(0, offset - 20) : offset + 60]
    combined = win_a + "\n" + win_b
    if _ISO_TS_RE.search(combined):
        return "timestamp"
    if _UUID_RE.search(combined):
        return "uuid"
    if _NONCE_RE.search(combined):
        return "nonce"
    return "prompt_mutation"


def _snippet(text: str, offset: int) -> str:
    start = max(0, offset - 12)
    end = min(len(text), offset + 48)
    return text[start:end].replace("\n", "\\n")


def _full_prefix_text(tools: list[Any], system_text: str, history: list[str]) -> str:
    tools_str = (
        json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if tools
        else ""
    )
    hist_str = "\n".join(history)
    return f"{tools_str}\n{system_text}\n{hist_str}"


def analyze_prefix_cache(
    cassette: Cassette | Path | str,
    *,
    min_shared_prefix_ratio: float = 0.50,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> PrefixCacheAuditReport:
    """Analyze consecutive LLM turns for dynamic prefix-cache busting root causes."""
    r_obj: object = min_shared_prefix_ratio
    if isinstance(r_obj, bool) or not isinstance(r_obj, (int, float)):
        raise ValueError("min_shared_prefix_ratio must be a finite float in [0.0, 1.0].")
    threshold = float(r_obj)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("min_shared_prefix_ratio must be between 0.0 and 1.0.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    events: list[PrefixBustEvent] = []
    pair_ratios: list[float] = []
    recoverable_tokens = 0
    total_llm_turns = 0
    comparable_pairs = 0
    total_input_tokens = 0
    total_cached_tokens = 0

    turn_global_idx = 0
    for item in cassettes:
        grouped: dict[tuple[str, str], list[tuple[int, list[Any], str, list[str]]]] = defaultdict(
            list
        )

        for inter in item.interactions:
            summary = inter.llm
            if summary.provider == "unknown" and summary.model is None:
                turn_global_idx += 1
                continue
            total_llm_turns += 1
            total_input_tokens += summary.usage.input_tokens
            total_cached_tokens += summary.usage.cached_input_tokens

            body = inter.request.body
            if isinstance(body, Mapping):
                tools, sys_text, hist = _extract_prefix_sections(body)
                key = (summary.provider, summary.model or "")
                grouped[key].append((turn_global_idx, tools, sys_text, hist))
            turn_global_idx += 1

        for turns in grouped.values():
            for pair_i in range(1, len(turns)):
                prev_idx, prev_tools, prev_sys, prev_hist = turns[pair_i - 1]
                curr_idx, curr_tools, curr_sys, curr_hist = turns[pair_i]
                comparable_pairs += 1

                prev_full = _full_prefix_text(prev_tools, prev_sys, prev_hist)
                curr_full = _full_prefix_text(curr_tools, curr_sys, curr_hist)
                shared_chars = _common_prefix_len(prev_full, curr_full)
                pair_ratios.append(shared_chars / max(len(prev_full), 1))

                # 1. Check tools ordering / mutation
                if prev_tools != curr_tools and (prev_tools or curr_tools):
                    prev_tools_s = json.dumps(
                        prev_tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    )
                    curr_tools_s = json.dumps(
                        curr_tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    )
                    prev_sorted = sorted(_canonical_tool_key(t) for t in prev_tools)
                    curr_sorted = sorted(_canonical_tool_key(t) for t in curr_tools)
                    off = _common_prefix_len(prev_tools_s, curr_tools_s)
                    if prev_sorted == curr_sorted and len(prev_tools) == len(curr_tools):
                        kind = "tool_order"
                    else:
                        kind = _classify_volatile_window(prev_tools_s, curr_tools_s, off)
                    rec_tok = max(1, (len(prev_tools_s) - off) // 4)
                    recoverable_tokens += rec_tok
                    events.append(
                        PrefixBustEvent(
                            turn_index=curr_idx,
                            compared_to_turn=prev_idx,
                            divergence_section="tools",
                            message_index=None,
                            char_offset=off,
                            approx_shared_prefix_tokens=off // 4,
                            volatile_kind=kind,
                            snippet_before=_snippet(prev_tools_s, off),
                            snippet_after=_snippet(curr_tools_s, off),
                        )
                    )

                # 2. Check system prompt stability
                if prev_sys != curr_sys:
                    off = _common_prefix_len(prev_sys, curr_sys)
                    kind = _classify_volatile_window(prev_sys, curr_sys, off)
                    rec_tok = max(1, (len(prev_full) - len(prev_sys[:off])) // 4)
                    recoverable_tokens += rec_tok
                    events.append(
                        PrefixBustEvent(
                            turn_index=curr_idx,
                            compared_to_turn=prev_idx,
                            divergence_section="system",
                            message_index=None,
                            char_offset=off,
                            approx_shared_prefix_tokens=off // 4,
                            volatile_kind=kind,
                            snippet_before=_snippet(prev_sys, off),
                            snippet_after=_snippet(curr_sys, off),
                        )
                    )

                # 3. Check historical non-system messages append-only prefix
                overlap_len = min(len(prev_hist), len(curr_hist))
                for m_idx in range(overlap_len):
                    if prev_hist[m_idx] != curr_hist[m_idx]:
                        off = _common_prefix_len(prev_hist[m_idx], curr_hist[m_idx])
                        kind = _classify_volatile_window(prev_hist[m_idx], curr_hist[m_idx], off)
                        rec_tok = max(1, (len(prev_hist[m_idx]) - off) // 4)
                        recoverable_tokens += rec_tok
                        events.append(
                            PrefixBustEvent(
                                turn_index=curr_idx,
                                compared_to_turn=prev_idx,
                                divergence_section="messages",
                                message_index=m_idx,
                                char_offset=off,
                                approx_shared_prefix_tokens=shared_chars // 4,
                                volatile_kind=kind,
                                snippet_before=_snippet(prev_hist[m_idx], off),
                                snippet_after=_snippet(curr_hist[m_idx], off),
                            )
                        )
                        break

    mean_ratio = sum(pair_ratios) / len(pair_ratios) if pair_ratios else 1.0
    cache_hit_ratio = total_cached_tokens / total_input_tokens if total_input_tokens > 0 else 0.0

    recs: list[str] = []
    kinds_seen = {ev.volatile_kind for ev in events}
    if "tool_order" in kinds_seen:
        recs.append(
            "Sort tool definitions deterministically before serialization "
            "(run `rhinotape optimize-prefix` with tool sorting)."
        )
    if "timestamp" in kinds_seen or "uuid" in kinds_seen or "nonce" in kinds_seen:
        recs.append(
            "Move dynamic timestamps, UUIDs, or nonces out of system prompts into the user turn."
        )
    if "prompt_mutation" in kinds_seen:
        recs.append("Keep system instructions and prior conversation history strictly append-only.")

    passed = (
        True
        if warn_only
        else (len(events) == 0 and (comparable_pairs == 0 or mean_ratio >= threshold))
    )
    return PrefixCacheAuditReport(
        total_llm_turns=total_llm_turns,
        comparable_turn_pairs=comparable_pairs,
        prefix_bust_count=len(events),
        mean_shared_prefix_ratio=mean_ratio,
        observed_cache_hit_ratio=cache_hit_ratio,
        estimated_recoverable_tokens=recoverable_tokens,
        events=events,
        recommendations=recs,
        passed=passed,
    )


def _count_anthropic_cache_controls(body: Mapping[str, Any]) -> int:
    count = 0
    for key in ("tools", "system", "messages"):
        sec = body.get(key)
        if isinstance(sec, list):
            for entry in sec:
                if isinstance(entry, Mapping):
                    if "cache_control" in entry:
                        count += 1
                    content = entry.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if isinstance(part, Mapping) and "cache_control" in part:
                                count += 1
    return count


def optimize_cassette_prefix_cache(
    cassette: Cassette,
    *,
    sort_tools: bool = True,
    inject_anthropic_breakpoints: bool = True,
    min_breakpoint_chars: int = 256,
) -> tuple[Cassette, int]:
    """Deterministically sort tools and inject Anthropic cache_control breakpoints."""
    mc_obj: object = min_breakpoint_chars
    if isinstance(mc_obj, bool) or not isinstance(mc_obj, int) or mc_obj < 0:
        raise ValueError("min_breakpoint_chars must be a non-negative int.")

    updated_interactions: list[Interaction] = []
    mutations = 0

    for inter in cassette.interactions:
        req = inter.request
        body = req.body
        if not isinstance(body, dict):
            updated_interactions.append(inter)
            continue

        new_body = copy.deepcopy(body)
        inter_mutated = False

        tools = new_body.get("tools")
        if sort_tools and isinstance(tools, list) and len(tools) > 1:
            sorted_tools = sorted(tools, key=_canonical_tool_key)
            if sorted_tools != tools:
                new_body["tools"] = sorted_tools
                mutations += 1
                inter_mutated = True

        path_lower = (urlsplit(req.url).path or "").lower()
        is_anthropic = "/messages" in path_lower or "anthropic_version" in new_body
        if inject_anthropic_breakpoints and is_anthropic:
            existing_cc = _count_anthropic_cache_controls(new_body)

            cur_tools = new_body.get("tools")
            if (
                existing_cc < 4
                and isinstance(cur_tools, list)
                and cur_tools
                and isinstance(cur_tools[-1], dict)
                and "cache_control" not in cur_tools[-1]
            ):
                tools_chars = len(json.dumps(cur_tools, separators=(",", ":"), ensure_ascii=False))
                if tools_chars >= mc_obj:
                    cur_tools[-1]["cache_control"] = {"type": "ephemeral"}
                    existing_cc += 1
                    mutations += 1
                    inter_mutated = True

            cur_sys = new_body.get("system")
            if existing_cc < 4 and isinstance(cur_sys, str) and len(cur_sys) >= mc_obj:
                new_body["system"] = [
                    {
                        "type": "text",
                        "text": cur_sys,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
                existing_cc += 1
                mutations += 1
                inter_mutated = True
            elif (
                existing_cc < 4
                and isinstance(cur_sys, list)
                and cur_sys
                and isinstance(cur_sys[-1], dict)
                and "cache_control" not in cur_sys[-1]
                and len(_content_to_text(cur_sys)) >= mc_obj
            ):
                cur_sys[-1]["cache_control"] = {"type": "ephemeral"}
                mutations += 1
                inter_mutated = True

        if not inter_mutated:
            updated_interactions.append(inter)
            continue

        new_fp = fingerprint_request(req.method, req.url, new_body, headers=req.headers)
        ct = next(
            (v for k, v in inter.response.headers.items() if k.lower() == "content-type"),
            "",
        )
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=new_body,
            fingerprint=new_fp,
            body_encoding=req.body_encoding,
        )
        new_llm = parse_llm_interaction(
            url=req.url,
            request_body=new_body,
            response_body=inter.response.body,
            stream_chunks=inter.response.stream_chunks,
            content_type=ct,
        )
        updated_interactions.append(
            Interaction(
                request=new_req,
                response=inter.response,
                latency_ms=inter.latency_ms,
                llm=new_llm,
            )
        )

    optimized = Cassette(
        path=cassette.path,
        interactions=updated_interactions,
        recorded_at=cassette.recorded_at,
        metadata=copy.deepcopy(cassette.metadata),
    )
    return (optimized, mutations)


def render_prefix_cache_text(report: PrefixCacheAuditReport) -> str:
    """Format PrefixCacheAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Prompt Prefix-Cache Stability Audit: {status}",
        f"  LLM Turns / Pairs         : {report.total_llm_turns} / {report.comparable_turn_pairs}",
        f"  Prefix Bust Events        : {report.prefix_bust_count}",
        f"  Mean Shared Prefix Ratio  : {report.mean_shared_prefix_ratio * 100.0:.1f}%",
        f"  Observed Cache Hit Ratio  : {report.observed_cache_hit_ratio * 100.0:.1f}%",
        f"  Est. Recoverable Tokens   : {report.estimated_recoverable_tokens}",
    ]
    for ev in report.events:
        msg_part = f" msg[{ev.message_index}]" if ev.message_index is not None else ""
        lines.append(
            f"  - turn {ev.turn_index} vs {ev.compared_to_turn} "
            f"[{ev.divergence_section}{msg_part}] ({ev.volatile_kind}) @char {ev.char_offset}: "
            f"{ev.snippet_before!r} -> {ev.snippet_after!r}"
        )
    for rec in report.recommendations:
        lines.append(f"  * Tip: {rec}")
    return "\n".join(lines)


def render_prefix_cache_markdown(report: PrefixCacheAuditReport) -> str:
    """Format PrefixCacheAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Prompt Prefix-Cache Stability Audit: `{status}`",
        "",
        f"- **LLM Turns / Pairs**: {report.total_llm_turns} / {report.comparable_turn_pairs}",
        f"- **Prefix Bust Events**: {report.prefix_bust_count}",
        f"- **Mean Shared Prefix Ratio**: {report.mean_shared_prefix_ratio * 100.0:.1f}%",
        f"- **Observed Cache Hit Ratio**: {report.observed_cache_hit_ratio * 100.0:.1f}%",
        f"- **Est. Recoverable Tokens**: {report.estimated_recoverable_tokens}",
    ]
    if report.events:
        lines.extend(
            [
                "",
                "| Turn | Baseline | Section | Kind | Offset | Differs Before -> After |",
                "| ---: | ---: | --- | --- | ---: | --- |",
            ]
        )
        for ev in report.events:
            lines.append(
                f"| {ev.turn_index} | {ev.compared_to_turn} | `{ev.divergence_section}` | "
                f"`{ev.volatile_kind}` | {ev.char_offset} | "
                f"`{ev.snippet_before}` -> `{ev.snippet_after}` |"
            )
    return "\n".join(lines)


def run_optimize_prefix_cli(
    target: Path,
    *,
    min_shared_ratio: float = 0.50,
    write_optimized: Path | None = None,
    min_breakpoint_chars: int = 256,
    sort_tools: bool = True,
    inject_anthropic_breakpoints: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run prompt prefix-cache bust analysis and optional optimization via CLI."""
    mutations = 0
    if write_optimized is not None:
        if not target.exists() or not target.is_file():
            raise TapeNotFoundError(
                f"--write-optimized requires a single cassette file, got: {target}"
            )
        src = Cassette.load(target, encryption_key=encryption_key)
        opt_cas, mutations = optimize_cassette_prefix_cache(
            src,
            sort_tools=sort_tools,
            inject_anthropic_breakpoints=inject_anthropic_breakpoints,
            min_breakpoint_chars=min_breakpoint_chars,
        )
        opt_cas.path = write_optimized
        opt_cas.save()
        report = analyze_prefix_cache(
            opt_cas,
            min_shared_prefix_ratio=min_shared_ratio,
            warn_only=warn_only,
        )
    else:
        report = analyze_prefix_cache(
            target,
            min_shared_prefix_ratio=min_shared_ratio,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )

    if as_json:
        payload = report.to_dict()
        if write_optimized is not None:
            payload["mutations_applied"] = mutations
            payload["optimized_path"] = str(write_optimized)
        rendered = json.dumps(payload, indent=2)
    elif as_markdown:
        rendered = render_prefix_cache_markdown(report)
    else:
        rendered = render_prefix_cache_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
