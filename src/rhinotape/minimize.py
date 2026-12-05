"""Zeller's ddmin failure-minimizer and SSE/NDJSON stream chunk compactor for cassettes."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.eventstream import EVENTSTREAM_CONTENT_TYPE
from rhinotape.models import Interaction, LLMCallSummary, RecordedResponse, TapeError
from rhinotape.parsers import _parse_json_args, parse_llm_interaction, parse_sse_events

__all__ = [
    "MinimizeResult",
    "compact_stream_chunks",
    "minimize_cassette",
]


@dataclass(frozen=True)
class MinimizeResult:
    """Outcome of cassette delta-debugging minimization and/or stream chunk compaction."""

    cassette: Cassette
    original_interactions: int
    minimized_interactions: int
    steps_run: int
    chunks_compacted: int
    reduction_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.cassette.path),
            "original_interactions": self.original_interactions,
            "minimized_interactions": self.minimized_interactions,
            "steps_run": self.steps_run,
            "chunks_compacted": self.chunks_compacted,
            "reduction_pct": round(self.reduction_pct, 2),
        }


def _serialize_tool_args(arguments: dict[str, Any] | str) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)


def _summary_semantically_equivalent(a: LLMCallSummary, b: LLMCallSummary) -> bool:
    return (
        a.provider == b.provider
        and a.text == b.text
        and a.thinking == b.thinking
        and [(t.name, _parse_json_args(t.arguments)) for t in a.tool_calls]
        == [(t.name, _parse_json_args(t.arguments)) for t in b.tool_calls]
        and a.usage.input_tokens == b.usage.input_tokens
        and a.usage.output_tokens == b.usage.output_tokens
        and a.usage.cached_input_tokens == b.usage.cached_input_tokens
        and a.usage.reasoning_tokens == b.usage.reasoning_tokens
    )


def _compact_sse_chunks_for_interaction(inter: Interaction) -> tuple[str, ...] | None:
    chunks = inter.response.stream_chunks
    if chunks is None or len(chunks) <= 3:
        return None
    ct = next(
        (v for k, v in inter.response.headers.items() if k.lower() == "content-type"),
        "",
    )
    if EVENTSTREAM_CONTENT_TYPE in ct.lower():
        return None

    llm = inter.llm
    prov = llm.provider
    model = llm.model or "unknown"
    u = llm.usage
    out: list[str] = []

    if prov == "ollama" or "ndjson" in ct.lower():
        msg_obj: dict[str, Any] = {"role": "assistant", "content": llm.text}
        if llm.thinking:
            msg_obj["thinking"] = llm.thinking
        if llm.tool_calls:
            msg_obj["tool_calls"] = [
                {"function": {"name": tc.name, "arguments": _parse_json_args(tc.arguments)}}
                for tc in llm.tool_calls
            ]
        out.append(json.dumps({"model": model, "message": msg_obj, "done": False}) + "\n")
        done_obj: dict[str, Any] = {"model": model, "done": True}
        if u.input_tokens:
            done_obj["prompt_eval_count"] = u.input_tokens
        if u.output_tokens:
            done_obj["eval_count"] = u.output_tokens
        out.append(json.dumps(done_obj) + "\n")
        return tuple(out)

    raw_joined = "".join(chunks)
    events = parse_sse_events(raw_joined)
    is_responses_api = any(
        isinstance(ev_p, dict) and str(ev_p.get("type") or "").startswith("response.")
        for _, ev_p in events
    )

    def _sse_data(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def _sse_event(name: str, payload: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    if prov == "openai" and is_responses_api:
        out.append(_sse_data({"type": "response.created", "response": {"model": model}}))
        output_items: list[dict[str, Any]] = []
        if llm.thinking:
            output_items.append(
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": llm.thinking}]}
            )
            out.append(
                _sse_data({"type": "response.reasoning_summary_text.delta", "delta": llm.thinking})
            )
        if llm.text:
            out.append(_sse_data({"type": "response.output_text.delta", "delta": llm.text}))
            output_items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": llm.text}],
                }
            )
        for idx, tc in enumerate(llm.tool_calls):
            args_str = _serialize_tool_args(tc.arguments)
            cid = tc.call_id or f"fc_{idx}"
            out.append(
                _sse_data(
                    {
                        "type": "response.function_call_arguments.done",
                        "call_id": cid,
                        "name": tc.name,
                        "arguments": args_str,
                    }
                )
            )
            output_items.append(
                {"type": "function_call", "call_id": cid, "name": tc.name, "arguments": args_str}
            )
        resp_usage: dict[str, Any] = {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "total_tokens": u.total_tokens,
        }
        if u.cached_input_tokens:
            resp_usage["input_tokens_details"] = {"cached_tokens": u.cached_input_tokens}
        if u.reasoning_tokens:
            resp_usage["output_tokens_details"] = {"reasoning_tokens": u.reasoning_tokens}
        comp = {
            "type": "response.completed",
            "response": {"model": model, "output": output_items, "usage": resp_usage},
        }
        out.append(_sse_data(comp))
        return tuple(out)

    if prov == "openai":
        delta: dict[str, Any] = {"role": "assistant"}
        if llm.thinking:
            delta["reasoning_content"] = llm.thinking
        if llm.text:
            delta["content"] = llm.text
        if llm.tool_calls:
            delta["tool_calls"] = [
                {
                    "index": idx,
                    "id": tc.call_id or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": _serialize_tool_args(tc.arguments),
                    },
                }
                for idx, tc in enumerate(llm.tool_calls)
            ]
        finish = "tool_calls" if llm.tool_calls else "stop"
        out.append(
            _sse_data(
                {"model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            )
        )
        u_obj: dict[str, Any] = {
            "prompt_tokens": u.input_tokens,
            "completion_tokens": u.output_tokens,
            "total_tokens": u.total_tokens,
        }
        if u.cached_input_tokens:
            u_obj["prompt_tokens_details"] = {"cached_tokens": u.cached_input_tokens}
        if u.reasoning_tokens:
            u_obj["completion_tokens_details"] = {"reasoning_tokens": u.reasoning_tokens}
        out.append(_sse_data({"model": model, "choices": [], "usage": u_obj}))
        out.append("data: [DONE]\n\n")
        return tuple(out)

    if prov == "anthropic":
        base_in = max(0, u.input_tokens - u.cached_input_tokens - u.cache_creation_tokens)
        start_usage: dict[str, Any] = {"input_tokens": base_in, "output_tokens": 0}
        if u.cached_input_tokens:
            start_usage["cache_read_input_tokens"] = u.cached_input_tokens
        if u.cache_creation_tokens:
            start_usage["cache_creation_input_tokens"] = u.cache_creation_tokens
        out.append(
            _sse_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {"model": model, "role": "assistant", "usage": start_usage},
                },
            )
        )
        b_idx = 0
        if llm.thinking:
            out.append(
                _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": b_idx,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
            )
            out.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": b_idx,
                        "delta": {"type": "thinking_delta", "thinking": llm.thinking},
                    },
                )
            )
            b_idx += 1
        if llm.text:
            out.append(
                _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": b_idx,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            out.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": b_idx,
                        "delta": {"type": "text_delta", "text": llm.text},
                    },
                )
            )
            b_idx += 1
        for tc in llm.tool_calls:
            out.append(
                _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": b_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.call_id or f"toolu_{b_idx}",
                            "name": tc.name,
                            "input": {},
                        },
                    },
                )
            )
            out.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": b_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": _serialize_tool_args(tc.arguments),
                        },
                    },
                )
            )
            b_idx += 1
        stop_reason = "tool_use" if llm.tool_calls else "end_turn"
        out.append(
            _sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason},
                    "usage": {"output_tokens": u.output_tokens},
                },
            )
        )
        out.append('event: message_stop\ndata: {"type": "message_stop"}\n\n')
        return tuple(out)

    if prov == "gemini":
        parts: list[dict[str, Any]] = []
        if llm.thinking:
            parts.append({"text": llm.thinking, "thought": True})
        if llm.text or (not llm.tool_calls and not llm.thinking):
            parts.append({"text": llm.text})
        for tc in llm.tool_calls:
            parts.append(
                {"functionCall": {"name": tc.name, "args": _parse_json_args(tc.arguments)}}
            )
        cand_tok = max(0, u.output_tokens - u.reasoning_tokens)
        umeta: dict[str, Any] = {
            "promptTokenCount": u.input_tokens,
            "candidatesTokenCount": cand_tok,
            "totalTokenCount": u.total_tokens,
        }
        if u.cached_input_tokens:
            umeta["cachedContentTokenCount"] = u.cached_input_tokens
        if u.reasoning_tokens:
            umeta["thoughtsTokenCount"] = u.reasoning_tokens
        payload = {
            "candidates": [
                {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
            ],
            "usageMetadata": umeta,
            "modelVersion": model,
        }
        return (f"data: {json.dumps(payload, ensure_ascii=False)}\n\n",)

    return None


def compact_stream_chunks(cassette: Cassette) -> tuple[Cassette, int]:
    """Coalesce multi-chunk SSE/NDJSON streams into minimal semantically identical frames."""
    new_interactions: list[Interaction] = []
    saved_total = 0

    for inter in cassette.interactions:
        orig_chunks = inter.response.stream_chunks
        compacted = _compact_sse_chunks_for_interaction(inter)
        if orig_chunks is None or compacted is None or len(compacted) >= len(orig_chunks):
            new_interactions.append(inter)
            continue

        ct = next(
            (v for k, v in inter.response.headers.items() if k.lower() == "content-type"),
            "",
        )
        reparsed = parse_llm_interaction(
            url=inter.request.url,
            request_body=inter.request.body,
            response_body=None,
            stream_chunks=compacted,
            content_type=ct,
        )
        if not _summary_semantically_equivalent(inter.llm, reparsed):
            new_interactions.append(inter)
            continue

        new_delays: tuple[float, ...] | None = None
        if inter.response.chunk_delays_ms is not None and compacted:
            total_delay = round(sum(inter.response.chunk_delays_ms), 2)
            new_delays = (0.0,) * (len(compacted) - 1) + (total_delay,)

        preserved_llm = replace(
            reparsed,
            estimated_cost_usd=inter.llm.estimated_cost_usd,
            ttft_ms=inter.llm.ttft_ms,
            tokens_per_second=inter.llm.tokens_per_second,
        )
        new_resp = RecordedResponse(
            status_code=inter.response.status_code,
            headers=dict(inter.response.headers),
            body=inter.response.body,
            body_encoding=inter.response.body_encoding,
            stream_chunks=compacted,
            chunk_delays_ms=new_delays,
        )
        new_interactions.append(
            Interaction(
                request=inter.request,
                response=new_resp,
                latency_ms=inter.latency_ms,
                llm=preserved_llm,
            )
        )
        saved_total += len(orig_chunks) - len(compacted)

    out_cas = Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=copy.deepcopy(cassette.metadata),
    )
    return out_cas, saved_total


def _subset_cassette(base: Cassette, indices: tuple[int, ...]) -> Cassette:
    return Cassette(
        path=base.path,
        interactions=[base.interactions[i] for i in indices],
        recorded_at=base.recorded_at,
        metadata=copy.deepcopy(base.metadata),
    )


def minimize_cassette(
    cassette: Cassette,
    predicate: Callable[[Cassette], bool],
    *,
    compact_streams: bool = False,
    max_steps: int = 200,
) -> MinimizeResult:
    """Minimize `cassette` to the smallest 1-minimal subset still satisfying `predicate`."""
    if isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps!r}")
    if not predicate(cassette):
        raise TapeError("Predicate returned False on initial cassette; nothing to minimize.")

    orig_count = len(cassette.interactions)
    steps_run = 1
    cache: dict[tuple[int, ...], bool] = {tuple(range(orig_count)): True}

    def _test(subset: tuple[int, ...]) -> bool:
        nonlocal steps_run
        if subset in cache:
            return cache[subset]
        if steps_run >= max_steps:
            return False
        steps_run += 1
        ok = bool(predicate(_subset_cassette(cassette, subset)))
        cache[subset] = ok
        return ok

    indices: tuple[int, ...] = tuple(range(orig_count))
    if orig_count > 0 and _test(()):
        indices = ()
    else:
        n = 2
        while len(indices) >= 2 and steps_run < max_steps:
            chunks: list[tuple[int, ...]] = []
            step_size = max(1, len(indices) // n)
            pos = 0
            for chunk_i in range(n):
                if chunk_i == n - 1:
                    chunk = indices[pos:]
                else:
                    chunk = indices[pos : pos + step_size]
                    pos += step_size
                if chunk:
                    chunks.append(chunk)

            reduced = False
            for chunk in chunks:
                if _test(chunk):
                    indices = chunk
                    n = 2
                    reduced = True
                    break
            if reduced:
                continue

            if len(chunks) > 1:
                for chunk in chunks:
                    drop = set(chunk)
                    complement = tuple(x for x in indices if x not in drop)
                    if complement and _test(complement):
                        indices = complement
                        n = max(2, n - 1)
                        reduced = True
                        break
            if reduced:
                continue

            if n >= len(indices):
                break
            n = min(len(indices), n * 2)

    best = _subset_cassette(cassette, indices)
    chunks_compacted = 0
    if compact_streams:
        compacted, saved = compact_stream_chunks(best)
        if saved > 0 and steps_run < max_steps:
            steps_run += 1
            if bool(predicate(compacted)):
                best = compacted
                chunks_compacted = saved

    min_count = len(best.interactions)
    red_pct = round(((orig_count - min_count) / orig_count) * 100.0, 2) if orig_count > 0 else 0.0
    return MinimizeResult(
        cassette=best,
        original_interactions=orig_count,
        minimized_interactions=min_count,
        steps_run=steps_run,
        chunks_compacted=chunks_compacted,
        reduction_pct=red_pct,
    )
