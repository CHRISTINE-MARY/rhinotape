"""Cross-provider cassette dialect transpiler across OpenAI, Anthropic, and Gemini."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.parsers import parse_llm_interaction
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "SUPPORTED_TRANSPILE_TARGETS",
    "TranspileSummary",
    "transpile_cassette",
    "transpile_interaction",
]

SUPPORTED_TRANSPILE_TARGETS: tuple[str, ...] = ("openai", "anthropic", "gemini")

_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4",
    "gemini": "gemini-2.5-flash",
}
_TARGET_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
}


@dataclass(frozen=True)
class TranspileSummary:
    """Summary metadata describing a cross-provider cassette transpilation."""

    source: str
    output: str
    target_provider: str
    target_model: str
    interactions_transpiled: int
    tool_calls_transpiled: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output": self.output,
            "target_provider": self.target_provider,
            "target_model": self.target_model,
            "interactions_transpiled": self.interactions_transpiled,
            "tool_calls_transpiled": self.tool_calls_transpiled,
        }


def _block_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        pieces: list[str] = []
        for item in val:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                pieces.append(item["text"])
        return "\n".join(pieces)
    if isinstance(val, dict):
        txt_val = val.get("text")
        if isinstance(txt_val, str):
            return txt_val
        if isinstance(val.get("parts"), list):
            return _block_text(val["parts"])
    return str(val)


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {"value": raw} if raw is not None else {}


def _extract_canonical_tools(body: dict[str, Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list):
        return tools
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
            tools.append(
                {
                    "name": str(fn.get("name", "tool")),
                    "description": str(fn.get("description", "")),
                    "parameters": dict(
                        fn.get("parameters") or {"type": "object", "properties": {}}
                    ),
                }
            )
        elif "input_schema" in item or ("name" in item and "functionDeclarations" not in item):
            tools.append(
                {
                    "name": str(item.get("name", "tool")),
                    "description": str(item.get("description", "")),
                    "parameters": dict(
                        item.get("input_schema")
                        or item.get("parameters")
                        or {"type": "object", "properties": {}}
                    ),
                }
            )
        elif isinstance(item.get("functionDeclarations"), list):
            for decl in item["functionDeclarations"]:
                if isinstance(decl, dict):
                    tools.append(
                        {
                            "name": str(decl.get("name", "tool")),
                            "description": str(decl.get("description", "")),
                            "parameters": dict(
                                decl.get("parameters") or {"type": "object", "properties": {}}
                            ),
                        }
                    )
    return tools


def _extract_canonical_request(
    body: Any,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(body, dict):
        return ([], [{"role": "user", "text": str(body or "Hello"), "tool_calls": []}], [])

    system_parts: list[str] = []
    for k in ("instructions", "system", "systemInstruction", "system_instruction"):
        if k in body:
            txt = _block_text(body[k]).strip()
            if txt:
                system_parts.append(txt)

    canon_msgs: list[dict[str, Any]] = []
    raw_msgs = body.get("messages")
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user")).lower().strip()
            if role in {"system", "developer"}:
                txt = _block_text(msg.get("content")).strip()
                if txt:
                    system_parts.append(txt)
                continue
            if role == "tool":
                canon_msgs.append(
                    {
                        "role": "tool",
                        "text": _block_text(msg.get("content")),
                        "tool_call_id": str(msg.get("tool_call_id") or "call_1"),
                        "tool_name": str(msg.get("name") or "tool"),
                        "tool_calls": [],
                    }
                )
                continue

            content = msg.get("content")
            if isinstance(content, list):
                text_pieces: list[str] = []
                tcalls: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if btype == "tool_use":
                        tcalls.append(
                            {
                                "id": str(blk.get("id") or "call_1"),
                                "name": str(blk.get("name") or "tool"),
                                "arguments": _parse_json_args(blk.get("input")),
                            }
                        )
                    elif btype == "tool_result":
                        tool_results.append(
                            {
                                "role": "tool",
                                "text": _block_text(blk.get("content")),
                                "tool_call_id": str(blk.get("tool_use_id") or "call_1"),
                                "tool_name": "tool",
                                "tool_calls": [],
                            }
                        )
                    elif isinstance(blk.get("text"), str):
                        text_pieces.append(blk["text"])
                if tool_results and role == "user":
                    canon_msgs.extend(tool_results)
                    if text_pieces:
                        canon_msgs.append(
                            {"role": "user", "text": "\n".join(text_pieces), "tool_calls": []}
                        )
                else:
                    msg_tcs = [
                        {
                            "id": str(tc.get("id") or f"call_{idx + 1}"),
                            "name": str((tc.get("function") or {}).get("name") or "tool"),
                            "arguments": _parse_json_args(
                                (tc.get("function") or {}).get("arguments")
                            ),
                        }
                        for idx, tc in enumerate(msg.get("tool_calls") or [])
                        if isinstance(tc, dict)
                    ]
                    canon_msgs.append(
                        {
                            "role": role,
                            "text": "\n".join(text_pieces),
                            "tool_calls": tcalls or msg_tcs,
                        }
                    )
                continue

            oai_tcs = [
                {
                    "id": str(tc.get("id") or f"call_{idx + 1}"),
                    "name": str((tc.get("function") or {}).get("name") or "tool"),
                    "arguments": _parse_json_args((tc.get("function") or {}).get("arguments")),
                }
                for idx, tc in enumerate(msg.get("tool_calls") or [])
                if isinstance(tc, dict)
            ]
            canon_msgs.append({"role": role, "text": _block_text(content), "tool_calls": oai_tcs})
    elif isinstance(body.get("contents"), list):
        for entry in body["contents"]:
            if not isinstance(entry, dict):
                continue
            g_role = str(entry.get("role", "user")).lower().strip()
            raw_parts = entry.get("parts")
            g_parts: list[Any] = raw_parts if isinstance(raw_parts, list) else []
            text_pieces = []
            tcalls = []
            for part in g_parts:
                if not isinstance(part, dict):
                    continue
                if isinstance(part.get("text"), str):
                    text_pieces.append(part["text"])
                elif isinstance(part.get("functionCall"), dict):
                    fc = part["functionCall"]
                    tcalls.append(
                        {
                            "id": f"call_{len(tcalls) + 1}",
                            "name": str(fc.get("name") or "tool"),
                            "arguments": _parse_json_args(fc.get("args")),
                        }
                    )
                elif isinstance(part.get("functionResponse"), dict):
                    fr = part["functionResponse"]
                    canon_msgs.append(
                        {
                            "role": "tool",
                            "text": json.dumps(fr.get("response", {}), ensure_ascii=False),
                            "tool_call_id": "call_1",
                            "tool_name": str(fr.get("name") or "tool"),
                            "tool_calls": [],
                        }
                    )
            if text_pieces or tcalls:
                mapped_role = "assistant" if g_role == "model" else "user"
                canon_msgs.append(
                    {"role": mapped_role, "text": "\n".join(text_pieces), "tool_calls": tcalls}
                )
    else:
        raw_prompt = body.get("prompt") or body.get("input") or "Hello"
        canon_msgs.append({"role": "user", "text": _block_text(raw_prompt), "tool_calls": []})

    return (system_parts, canon_msgs, _extract_canonical_tools(body))


def _resolve_target_model(
    source_model: str | None,
    target_provider: str,
    target_model: str | None,
) -> str:
    if target_model:
        return target_model.strip()
    if source_model:
        low = source_model.lower()
        if target_provider == "openai" and any(k in low for k in ("gpt-", "o1", "o3", "o4")):
            return source_model
        if target_provider == "anthropic" and "claude" in low:
            return source_model
        if target_provider == "gemini" and "gemini" in low:
            return source_model
    return _DEFAULT_MODELS[target_provider]


def _encode_target_request(
    target_provider: str,
    model_name: str,
    system_parts: list[str],
    canon_msgs: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    if target_provider == "openai":
        msgs: list[dict[str, Any]] = []
        if system_parts:
            msgs.append({"role": "system", "content": "\n\n".join(system_parts)})
        for m in canon_msgs:
            role = m["role"]
            if role == "tool":
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id") or "call_1",
                        "content": m.get("text", ""),
                    }
                )
            elif m.get("tool_calls"):
                msgs.append(
                    {
                        "role": "assistant",
                        "content": m.get("text") or None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                                },
                            }
                            for tc in m["tool_calls"]
                        ],
                    }
                )
            else:
                msgs.append({"role": role, "content": m.get("text", "")})
        body: dict[str, Any] = {"model": model_name, "messages": msgs}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        return (_TARGET_URLS["openai"], body)

    if target_provider == "anthropic":
        ant_msgs: list[dict[str, Any]] = []
        for m in canon_msgs:
            role = m["role"]
            if role == "tool":
                ant_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id") or "call_1",
                                "content": m.get("text", ""),
                            }
                        ],
                    }
                )
            elif m.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if m.get("text"):
                    blocks.append({"type": "text", "text": m["text"]})
                for tc in m["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc["arguments"],
                        }
                    )
                ant_msgs.append({"role": "assistant", "content": blocks})
            else:
                ant_msgs.append(
                    {
                        "role": "assistant" if role == "assistant" else "user",
                        "content": m.get("text", ""),
                    }
                )
        body = {"model": model_name, "max_tokens": 1024, "messages": ant_msgs}
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if tools:
            body["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]
        return (_TARGET_URLS["anthropic"], body)

    # Gemini generateContent
    contents: list[dict[str, Any]] = []
    for m in canon_msgs:
        role = m["role"]
        if role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": m.get("tool_name") or "tool",
                                "response": {"content": m.get("text", "")},
                            }
                        }
                    ],
                }
            )
        elif m.get("tool_calls"):
            parts: list[dict[str, Any]] = []
            if m.get("text"):
                parts.append({"text": m["text"]})
            for tc in m["tool_calls"]:
                parts.append({"functionCall": {"name": tc["name"], "args": tc["arguments"]}})
            contents.append({"role": "model", "parts": parts})
        else:
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": m.get("text", "")}],
                }
            )
    body = {"contents": contents}
    if system_parts:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    if tools:
        body["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    }
                    for t in tools
                ]
            }
        ]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    return (url, body)


def _encode_target_response(
    target_provider: str,
    model_name: str,
    interaction: Interaction,
) -> dict[str, Any]:
    code = interaction.response.status_code
    if code >= 400:
        msg = f"Transpiled HTTP {code} error"
        if target_provider == "anthropic":
            return {"type": "error", "error": {"type": "api_error", "message": msg}}
        if target_provider == "gemini":
            return {"error": {"code": code, "message": msg, "status": "INTERNAL"}}
        return {"error": {"message": msg, "type": "api_error", "code": code}}

    reply = interaction.llm.text
    thinking = interaction.llm.thinking
    tcs = interaction.llm.tool_calls
    usage = interaction.llm.usage

    if target_provider == "openai":
        message: dict[str, Any] = {
            "role": "assistant",
            "content": reply if (reply or not tcs) else None,
        }
        if thinking:
            message["reasoning_content"] = thinking
        if tcs:
            message["tool_calls"] = [
                {
                    "id": tc.call_id or f"call_tr_{idx + 1}",
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            json.dumps(tc.arguments, ensure_ascii=False)
                            if isinstance(tc.arguments, dict)
                            else str(tc.arguments)
                        ),
                    },
                }
                for idx, tc in enumerate(tcs)
            ]
        return {
            "id": "chatcmpl-transpiled",
            "object": "chat.completion",
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tcs else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": usage.input_tokens,
                "completion_tokens": usage.output_tokens,
                "total_tokens": usage.total_tokens,
            },
        }

    if target_provider == "anthropic":
        content: list[dict[str, Any]] = []
        if thinking:
            content.append({"type": "thinking", "thinking": thinking})
        if reply:
            content.append({"type": "text", "text": reply})
        for idx, tc in enumerate(tcs):
            content.append(
                {
                    "type": "tool_use",
                    "id": tc.call_id or f"toolu_tr_{idx + 1}",
                    "name": tc.name,
                    "input": _parse_json_args(tc.arguments),
                }
            )
        if not content:
            content.append({"type": "text", "text": ""})
        return {
            "id": "msg_transpiled",
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": content,
            "stop_reason": "tool_use" if tcs else "end_turn",
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
            },
        }

    # Gemini
    g_parts: list[dict[str, Any]] = []
    if thinking:
        g_parts.append({"text": thinking, "thought": True})
    if reply:
        g_parts.append({"text": reply})
    for tc in tcs:
        g_parts.append({"functionCall": {"name": tc.name, "args": _parse_json_args(tc.arguments)}})
    if not g_parts:
        g_parts.append({"text": ""})
    return {
        "candidates": [
            {"index": 0, "content": {"role": "model", "parts": g_parts}, "finishReason": "STOP"}
        ],
        "usageMetadata": {
            "promptTokenCount": usage.input_tokens,
            "candidatesTokenCount": usage.output_tokens,
            "totalTokenCount": usage.total_tokens,
        },
    }


def transpile_interaction(
    interaction: Interaction,
    *,
    target_provider: str,
    target_model: str | None = None,
) -> Interaction:
    """Convert a recorded Interaction into another LLM provider's wire format."""
    norm_target = target_provider.lower().strip()
    if norm_target not in SUPPORTED_TRANSPILE_TARGETS:
        raise ValueError(
            f"Unsupported target_provider {target_provider!r}; "
            f"expected one of {SUPPORTED_TRANSPILE_TARGETS}."
        )
    model_name = _resolve_target_model(interaction.llm.model, norm_target, target_model)
    system_parts, canon_msgs, tools = _extract_canonical_request(interaction.request.body)
    url, req_body = _encode_target_request(norm_target, model_name, system_parts, canon_msgs, tools)
    req_headers = {"content-type": "application/json"}
    fp = fingerprint_request("POST", url, req_body, headers=req_headers)
    resp_body = _encode_target_response(norm_target, model_name, interaction)
    resp_headers = {"content-type": "application/json"}
    llm_summary = parse_llm_interaction(url, req_body, resp_body)

    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers=req_headers,
            body=req_body,
            fingerprint=fp,
            body_encoding="json",
        ),
        response=RecordedResponse(
            status_code=interaction.response.status_code,
            headers=resp_headers,
            body=resp_body,
            body_encoding="json",
        ),
        latency_ms=interaction.latency_ms,
        llm=llm_summary,
    )


def transpile_cassette(
    source: Cassette | Path | str,
    *,
    target_provider: str,
    output_path: Path | str | None = None,
    target_model: str | None = None,
    encryption_key: str | None = None,
) -> Cassette:
    """Transpile all interactions in a cassette to `target_provider` dialect."""
    if isinstance(source, Cassette):
        cas = source
    else:
        src_path = Path(source)
        if not src_path.exists():
            raise TapeNotFoundError(f"Source cassette not found: {src_path}")
        cas = Cassette.load(src_path, encryption_key=encryption_key)

    transpiled = [
        transpile_interaction(inter, target_provider=target_provider, target_model=target_model)
        for inter in cas.interactions
    ]
    dest = Path(output_path) if output_path is not None else cas.path
    meta = copy.deepcopy(cas.metadata)
    meta["transpiled_from"] = {
        "source": str(cas.path),
        "target_provider": target_provider.lower().strip(),
    }
    out_cas = Cassette(
        path=dest,
        interactions=transpiled,
        recorded_at=cas.recorded_at,
        metadata=meta,
    )
    if output_path is not None:
        out_cas.save(encryption_key=encryption_key)
    return out_cas


def run_transpile_cli(
    source: Path,
    *,
    output: Path,
    to_provider: str,
    model: str | None = None,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape transpile` CLI subcommand."""
    out_cas = transpile_cassette(
        source,
        target_provider=to_provider,
        output_path=output,
        target_model=model,
        encryption_key=encryption_key,
    )
    resolved_model = (
        out_cas.interactions[0].llm.model
        if out_cas.interactions and out_cas.interactions[0].llm.model
        else _DEFAULT_MODELS[to_provider.lower().strip()]
    )
    summary = TranspileSummary(
        source=str(source),
        output=str(output),
        target_provider=to_provider.lower().strip(),
        target_model=resolved_model,
        interactions_transpiled=len(out_cas.interactions),
        tool_calls_transpiled=sum(len(i.llm.tool_calls) for i in out_cas.interactions),
    )
    if as_json:
        print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"Transpiled {summary.interactions_transpiled} interaction(s) -> "
            f"{summary.target_provider} ({summary.target_model}) at {summary.output}"
        )
    return 0
