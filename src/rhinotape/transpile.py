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


def _extract_openai_tool_calls(
    raw_tcs: Any,
    tool_id_to_name: dict[str, str],
) -> list[dict[str, Any]]:
    if not isinstance(raw_tcs, list):
        return []
    out: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tcs):
        if not isinstance(tc, dict):
            continue
        raw_fn = tc.get("function")
        fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else {}
        tc_id = str(tc.get("id") or f"call_{idx + 1}")
        tc_name = str(fn.get("name") or "tool")
        tool_id_to_name[tc_id] = tc_name
        out.append(
            {
                "id": tc_id,
                "name": tc_name,
                "arguments": _parse_json_args(fn.get("arguments")),
            }
        )
    return out


def _as_anthropic_user_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return list(content)
    text = str(content or "")
    return [{"type": "text", "text": text}] if text else []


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
    tool_id_to_name: dict[str, str] = {}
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
                tid = str(msg.get("tool_call_id") or "call_1")
                canon_msgs.append(
                    {
                        "role": "tool",
                        "text": _block_text(msg.get("content")),
                        "tool_call_id": tid,
                        "tool_name": str(msg.get("name") or tool_id_to_name.get(tid, "tool")),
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
                        tc_id = str(blk.get("id") or f"call_{len(tcalls) + 1}")
                        tc_name = str(blk.get("name") or "tool")
                        tool_id_to_name[tc_id] = tc_name
                        tcalls.append(
                            {
                                "id": tc_id,
                                "name": tc_name,
                                "arguments": _parse_json_args(blk.get("input")),
                            }
                        )
                    elif btype == "tool_result":
                        tid = str(blk.get("tool_use_id") or "call_1")
                        tool_results.append(
                            {
                                "role": "tool",
                                "text": _block_text(blk.get("content")),
                                "tool_call_id": tid,
                                "tool_name": str(
                                    blk.get("name") or tool_id_to_name.get(tid, "tool")
                                ),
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
                    msg_tcs = _extract_openai_tool_calls(msg.get("tool_calls"), tool_id_to_name)
                    canon_msgs.append(
                        {
                            "role": role,
                            "text": "\n".join(text_pieces),
                            "tool_calls": tcalls or msg_tcs,
                        }
                    )
                continue

            oai_tcs = _extract_openai_tool_calls(msg.get("tool_calls"), tool_id_to_name)
            canon_msgs.append({"role": role, "text": _block_text(content), "tool_calls": oai_tcs})
    elif isinstance(body.get("contents"), list):
        call_seq = 0
        pending_calls: list[tuple[str, str]] = []
        for entry in body["contents"]:
            if not isinstance(entry, dict):
                continue
            g_role = str(entry.get("role", "user")).lower().strip()
            if g_role == "model":
                pending_calls.clear()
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
                    call_seq += 1
                    fc_id = str(fc.get("id") or f"call_{call_seq}")
                    fc_name = str(fc.get("name") or "tool")
                    tcalls.append(
                        {
                            "id": fc_id,
                            "name": fc_name,
                            "arguments": _parse_json_args(fc.get("args")),
                        }
                    )
                    pending_calls.append((fc_id, fc_name))
                elif isinstance(part.get("functionResponse"), dict):
                    fr = part["functionResponse"]
                    fr_name = str(fr.get("name") or "tool")
                    raw_fr_id = fr.get("id")
                    if isinstance(raw_fr_id, str) and raw_fr_id:
                        matched_id = raw_fr_id
                        for idx_p, (cid, _) in enumerate(pending_calls):
                            if cid == matched_id:
                                pending_calls.pop(idx_p)
                                break
                    else:
                        for idx_p, (cid, cname) in enumerate(pending_calls):
                            if cname == fr_name:
                                matched_id = cid
                                pending_calls.pop(idx_p)
                                break
                        else:
                            if pending_calls:
                                matched_id = pending_calls.pop(0)[0]
                            else:
                                call_seq += 1
                                matched_id = f"call_{call_seq}"
                    canon_msgs.append(
                        {
                            "role": "tool",
                            "text": json.dumps(fr.get("response", {}), ensure_ascii=False),
                            "tool_call_id": matched_id,
                            "tool_name": fr_name,
                            "tool_calls": [],
                        }
                    )
            if text_pieces or tcalls:
                mapped_role = "assistant" if g_role == "model" else "user"
                canon_msgs.append(
                    {"role": mapped_role, "text": "\n".join(text_pieces), "tool_calls": tcalls}
                )
    elif isinstance(body.get("input"), list):
        call_seq = 0
        for item in body["input"]:
            if isinstance(item, str):
                if item:
                    canon_msgs.append({"role": "user", "text": item, "tool_calls": []})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                call_seq += 1
                cid = str(item.get("call_id") or item.get("id") or f"call_{call_seq}")
                cname = str(item.get("name") or "tool")
                tool_id_to_name[cid] = cname
                tc_entry = {
                    "id": cid,
                    "name": cname,
                    "arguments": _parse_json_args(item.get("arguments")),
                }
                if canon_msgs and canon_msgs[-1]["role"] == "assistant":
                    canon_msgs[-1]["tool_calls"].append(tc_entry)
                else:
                    canon_msgs.append({"role": "assistant", "text": "", "tool_calls": [tc_entry]})
                continue
            if itype == "function_call_output":
                cid = str(item.get("call_id") or item.get("id") or "call_1")
                raw_out = item.get("output")
                out_text = (
                    json.dumps(raw_out, ensure_ascii=False)
                    if isinstance(raw_out, dict)
                    and "text" not in raw_out
                    and "parts" not in raw_out
                    else _block_text(raw_out)
                )
                canon_msgs.append(
                    {
                        "role": "tool",
                        "text": out_text,
                        "tool_call_id": cid,
                        "tool_name": str(item.get("name") or tool_id_to_name.get(cid, "tool")),
                        "tool_calls": [],
                    }
                )
                continue
            if itype in {"input_text", "text"} and isinstance(item.get("text"), str):
                canon_msgs.append({"role": "user", "text": item["text"], "tool_calls": []})
                continue
            if itype is not None and itype != "message" and "role" not in item:
                continue
            role = str(item.get("role", "user")).lower().strip()
            if role in {"system", "developer"}:
                txt = _block_text(item.get("content")).strip()
                if txt:
                    system_parts.append(txt)
                continue
            if role == "tool":
                tid = str(item.get("tool_call_id") or item.get("call_id") or "call_1")
                canon_msgs.append(
                    {
                        "role": "tool",
                        "text": _block_text(item.get("content")),
                        "tool_call_id": tid,
                        "tool_name": str(item.get("name") or tool_id_to_name.get(tid, "tool")),
                        "tool_calls": [],
                    }
                )
                continue
            mapped_role = "assistant" if role == "assistant" else "user"
            msg_text = _block_text(item.get("content"))
            item_tcs = _extract_openai_tool_calls(item.get("tool_calls"), tool_id_to_name)
            if mapped_role == "assistant" and canon_msgs and canon_msgs[-1]["role"] == "assistant":
                if msg_text:
                    prev_text = canon_msgs[-1]["text"]
                    canon_msgs[-1]["text"] = f"{prev_text}\n{msg_text}" if prev_text else msg_text
                canon_msgs[-1]["tool_calls"].extend(item_tcs)
            else:
                canon_msgs.append({"role": mapped_role, "text": msg_text, "tool_calls": item_tcs})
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
                entry: dict[str, Any] = {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id") or "call_1",
                            "content": m.get("text", ""),
                        }
                    ],
                }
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
                entry = {"role": "assistant", "content": blocks}
            else:
                entry = {
                    "role": "assistant" if role == "assistant" else "user",
                    "content": m.get("text", ""),
                }
            if entry["role"] == "user" and ant_msgs and ant_msgs[-1]["role"] == "user":
                merged = _as_anthropic_user_blocks(
                    ant_msgs[-1]["content"]
                ) + _as_anthropic_user_blocks(entry["content"])
                ant_msgs[-1]["content"] = merged or [{"type": "text", "text": ""}]
            else:
                ant_msgs.append(entry)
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
            g_entry: dict[str, Any] = {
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
        elif m.get("tool_calls"):
            parts: list[dict[str, Any]] = []
            if m.get("text"):
                parts.append({"text": m["text"]})
            for tc in m["tool_calls"]:
                parts.append({"functionCall": {"name": tc["name"], "args": tc["arguments"]}})
            g_entry = {"role": "model", "parts": parts}
        else:
            g_entry = {
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": m.get("text", "")}],
            }
        if g_entry["role"] == "user" and contents and contents[-1]["role"] == "user":
            contents[-1]["parts"].extend(g_entry["parts"])
        else:
            contents.append(g_entry)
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
