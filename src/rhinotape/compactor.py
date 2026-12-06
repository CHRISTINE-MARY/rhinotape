"""Sliding-window conversation history and oversized tool-output compactor."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, RecordedRequest, TapeNotFoundError
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "HistoryCompactionReport",
    "compact_cassette_history",
    "render_compaction_markdown",
    "render_compaction_text",
]

_TRUNC_SUFFIX = "... [truncated]"


@dataclass(frozen=True)
class HistoryCompactionReport:
    """Summary of evicted messages, truncated tool outputs, and estimated tokens saved."""

    source: str
    output: str
    interactions_processed: int
    messages_evicted: int
    tool_outputs_truncated: int
    chars_before: int
    chars_after: int
    estimated_tokens_saved: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output": self.output,
            "interactions_processed": self.interactions_processed,
            "messages_evicted": self.messages_evicted,
            "tool_outputs_truncated": self.tool_outputs_truncated,
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
            "estimated_tokens_saved": self.estimated_tokens_saved,
        }


def _truncate_str(value: str, max_chars: int) -> tuple[str, bool]:
    if len(value) <= max_chars:
        return (value, False)
    keep = max(0, max_chars - len(_TRUNC_SUFFIX))
    return (value[:keep] + _TRUNC_SUFFIX, True)


def _compact_tool_payloads(body: dict[str, Any], max_tool_chars: int) -> int:
    truncated_count = 0
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower().strip()
            content = msg.get("content")
            if role == "tool" and isinstance(content, str):
                shortened, did_trunc = _truncate_str(content, max_tool_chars)
                if did_trunc:
                    msg["content"] = shortened
                    truncated_count += 1
            elif role == "user" and isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                        continue
                    b_cont = blk.get("content")
                    if isinstance(b_cont, str):
                        shortened, did_trunc = _truncate_str(b_cont, max_tool_chars)
                        if did_trunc:
                            blk["content"] = shortened
                            truncated_count += 1
                    elif isinstance(b_cont, list):
                        for sub in b_cont:
                            if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                                shortened, did_trunc = _truncate_str(sub["text"], max_tool_chars)
                                if did_trunc:
                                    sub["text"] = shortened
                                    truncated_count += 1

    contents = body.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if not isinstance(item, dict):
                continue
            parts = item.get("parts")
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict):
                    continue
                fr = part.get("functionResponse")
                if isinstance(fr, dict) and isinstance(fr.get("response"), dict):
                    resp_map = fr["response"]
                    for rk, rv in list(resp_map.items()):
                        if isinstance(rv, str):
                            shortened, did_trunc = _truncate_str(rv, max_tool_chars)
                            if did_trunc:
                                resp_map[rk] = shortened
                                truncated_count += 1
    return truncated_count


_ANTHROPIC_BLOCK_TYPES = frozenset({"tool_use", "tool_result", "thinking"})


def _needs_tool_truncation(body: dict[str, Any], max_tool_chars: int) -> bool:
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower().strip()
            content = msg.get("content")
            if role == "tool" and isinstance(content, str):
                if len(content) > max_tool_chars:
                    return True
            elif role == "user" and isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                        continue
                    b_cont = blk.get("content")
                    if isinstance(b_cont, str) and len(b_cont) > max_tool_chars:
                        return True
                    if isinstance(b_cont, list):
                        for sub in b_cont:
                            if (
                                isinstance(sub, dict)
                                and isinstance(sub.get("text"), str)
                                and len(sub["text"]) > max_tool_chars
                            ):
                                return True
    contents = body.get("contents")
    if isinstance(contents, list):
        for item in contents:
            if not isinstance(item, dict):
                continue
            parts = item.get("parts")
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict):
                    continue
                fr = part.get("functionResponse")
                if isinstance(fr, dict) and isinstance(fr.get("response"), dict):
                    for rv in fr["response"].values():
                        if isinstance(rv, str) and len(rv) > max_tool_chars:
                            return True
    return False


def _looks_like_anthropic_payload(body: dict[str, Any], url: str = "") -> bool:
    lower_url = url.lower()
    if "anthropic" in lower_url or lower_url.rstrip("/").endswith("/v1/messages"):
        return True
    if "system" in body:
        return True
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for blk in msg["content"]:
                    if isinstance(blk, dict) and blk.get("type") in _ANTHROPIC_BLOCK_TYPES:
                        return True
    return False


def _compact_request_body(
    body: Any,
    *,
    keep_recent_messages: int,
    max_tool_chars: int,
    insert_summary_marker: bool,
    url: str = "",
) -> tuple[Any, int, int]:
    if not isinstance(body, dict):
        return (body, 0, 0)

    raw_msgs = body.get("messages")
    will_evict_msgs = False
    if isinstance(raw_msgs, list):
        seen_conv = False
        conv_count = 0
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower().strip()
            if not seen_conv and role in {"system", "developer"}:
                continue
            seen_conv = True
            conv_count += 1
        will_evict_msgs = conv_count > keep_recent_messages

    raw_contents_in = body.get("contents")
    will_evict_contents = (
        isinstance(raw_contents_in, list) and len(raw_contents_in) > keep_recent_messages
    )
    if (
        not will_evict_msgs
        and not will_evict_contents
        and not _needs_tool_truncation(body, max_tool_chars)
    ):
        return (body, 0, 0)

    out = copy.deepcopy(body)
    evicted = 0
    is_anthropic = _looks_like_anthropic_payload(out, url)

    raw_msgs = out.get("messages")
    if isinstance(raw_msgs, list):
        sys_prefix: list[dict[str, Any]] = []
        conv_msgs: list[dict[str, Any]] = []
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower().strip()
            if not conv_msgs and role in {"system", "developer"}:
                sys_prefix.append(msg)
            else:
                conv_msgs.append(msg)
        if len(conv_msgs) > keep_recent_messages:
            evicted = len(conv_msgs) - keep_recent_messages
            kept_conv = conv_msgs[-keep_recent_messages:]
            new_msgs: list[dict[str, Any]] = list(sys_prefix)
            if insert_summary_marker:
                marker = f"[rhinotape compacted {evicted} earlier messages]"
                if "system" in out and isinstance(out["system"], str):
                    out["system"] = f"{out['system']}\n{marker}".strip()
                elif "system" in out and isinstance(out["system"], list):
                    out["system"] = [*out["system"], {"type": "text", "text": marker}]
                elif is_anthropic:
                    out["system"] = marker
                elif sys_prefix or any(k in out for k in ("tools", "model")):
                    new_msgs.append({"role": "system", "content": marker})
            new_msgs.extend(kept_conv)
            out["messages"] = new_msgs

    raw_contents = out.get("contents")
    if isinstance(raw_contents, list) and len(raw_contents) > keep_recent_messages:
        g_evicted = len(raw_contents) - keep_recent_messages
        evicted += g_evicted
        kept_g = raw_contents[-keep_recent_messages:]
        if insert_summary_marker:
            marker = f"[rhinotape compacted {g_evicted} earlier turns]"
            si = out.get("systemInstruction")
            if isinstance(si, dict) and isinstance(si.get("parts"), list):
                si["parts"].append({"text": marker})
            else:
                kept_g = [{"role": "user", "parts": [{"text": marker}]}, *kept_g]
        out["contents"] = kept_g

    trunc_tools = _compact_tool_payloads(out, max_tool_chars)
    return (out, evicted, trunc_tools)


def compact_cassette_history(
    source: Cassette | Path | str,
    *,
    output_path: Path | str | None = None,
    keep_recent_messages: int = 6,
    max_tool_chars: int = 1000,
    insert_summary_marker: bool = True,
    encryption_key: str | None = None,
) -> tuple[Cassette, HistoryCompactionReport]:
    """Trim old turns with a sliding window and truncate oversized tool responses."""
    kr_obj: object = keep_recent_messages
    if isinstance(kr_obj, bool) or keep_recent_messages < 1:
        raise ValueError("keep_recent_messages must be >= 1.")
    mt_obj: object = max_tool_chars
    if isinstance(mt_obj, bool) or max_tool_chars < 20:
        raise ValueError("max_tool_chars must be >= 20.")

    if isinstance(source, Cassette):
        cas = source
    else:
        src_path = Path(source)
        if not src_path.exists():
            raise TapeNotFoundError(f"Source cassette not found: {src_path}")
        cas = Cassette.load(src_path, encryption_key=encryption_key)

    chars_before = 0
    chars_after = 0
    total_evicted = 0
    total_truncated = 0
    new_interactions: list[Interaction] = []

    for inter in cas.interactions:
        req = inter.request
        raw_b = req.body
        before_len = (
            len(json.dumps(raw_b, ensure_ascii=False))
            if isinstance(raw_b, (dict, list))
            else len(str(raw_b or ""))
        )
        chars_before += before_len

        compacted_body, evicted, trunc_tools = _compact_request_body(
            raw_b,
            keep_recent_messages=keep_recent_messages,
            max_tool_chars=max_tool_chars,
            insert_summary_marker=insert_summary_marker,
            url=req.url,
        )
        total_evicted += evicted
        total_truncated += trunc_tools

        if compacted_body is raw_b and evicted == 0 and trunc_tools == 0:
            chars_after += before_len
            new_interactions.append(inter)
            continue

        after_len = (
            len(json.dumps(compacted_body, ensure_ascii=False))
            if isinstance(compacted_body, (dict, list))
            else len(str(compacted_body or ""))
        )
        chars_after += after_len

        fp = fingerprint_request(req.method, req.url, compacted_body, headers=req.headers)
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=compacted_body,
            fingerprint=fp,
            body_encoding=req.body_encoding,
        )
        new_interactions.append(
            Interaction(
                request=new_req,
                response=inter.response,
                latency_ms=inter.latency_ms,
                llm=inter.llm,
            )
        )

    dest = Path(output_path) if output_path is not None else cas.path
    meta = copy.deepcopy(cas.metadata)
    compacted_cas = Cassette(
        path=dest,
        interactions=new_interactions,
        recorded_at=cas.recorded_at,
        metadata=meta,
    )
    if output_path is not None:
        compacted_cas.save(encryption_key=encryption_key)

    saved_chars = max(0, chars_before - chars_after)
    report = HistoryCompactionReport(
        source=str(cas.path),
        output=str(dest),
        interactions_processed=len(cas.interactions),
        messages_evicted=total_evicted,
        tool_outputs_truncated=total_truncated,
        chars_before=chars_before,
        chars_after=chars_after,
        estimated_tokens_saved=saved_chars // 4,
    )
    return (compacted_cas, report)


def render_compaction_text(report: HistoryCompactionReport) -> str:
    """Render concise plain-text conversation history compaction report."""
    return (
        f"Conversation History Compaction: {report.source} -> {report.output}\n"
        f"Interactions: {report.interactions_processed} | "
        f"Messages Evicted: {report.messages_evicted} | "
        f"Tool Outputs Truncated: {report.tool_outputs_truncated}\n"
        f"Chars: {report.chars_before} -> {report.chars_after} "
        f"(~{report.estimated_tokens_saved} tokens saved)\n"
    )


def render_compaction_markdown(report: HistoryCompactionReport) -> str:
    """Render GFM Markdown conversation history compaction report."""
    return (
        f"## History Compaction (`{report.source}` -> `{report.output}`)\n\n"
        "| Metric | Value |\n"
        "| --- | ---: |\n"
        f"| Interactions Processed | {report.interactions_processed} |\n"
        f"| Messages Evicted | {report.messages_evicted} |\n"
        f"| Tool Outputs Truncated | {report.tool_outputs_truncated} |\n"
        f"| Characters (Before -> After) | {report.chars_before} -> {report.chars_after} |\n"
        f"| Estimated Tokens Saved | {report.estimated_tokens_saved} |\n"
    )


def run_compact_history_cli(
    source: Path,
    *,
    output: Path,
    keep_recent_messages: int = 6,
    max_tool_chars: int = 1000,
    insert_summary_marker: bool = True,
    as_markdown: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape compact-history` CLI subcommand."""
    _, report = compact_cassette_history(
        source,
        output_path=output,
        keep_recent_messages=keep_recent_messages,
        max_tool_chars=max_tool_chars,
        insert_summary_marker=insert_summary_marker,
        encryption_key=encryption_key,
    )
    if as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    elif as_markdown:
        print(render_compaction_markdown(report), end="")
    else:
        print(render_compaction_text(report), end="")
    return 0
