"""Importers converting HAR 1.2, OpenTelemetry (OTLP JSON), and JSONL traces into Cassettes."""

from __future__ import annotations

import base64
import copy
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rhinotape.cassette import MAX_CASSETTE_BYTES, Cassette
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.parsers import (
    _as_dict,
    _as_list,
    parse_llm_interaction,
    redact_stream_chunks,
    split_sse_chunks,
)
from rhinotape.pricing import ModelPrice
from rhinotape.scrubbing import (
    compile_sensitive_headers,
    decode_body_with_encoding,
    fingerprint_request,
    redact_body,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
)

_DEFAULT_SENSITIVE_HEADERS = compile_sensitive_headers()

__all__ = [
    "import_from_har",
    "import_from_jsonl",
    "import_from_otel",
    "import_trace",
]


def _get_header_ci(headers: dict[str, str], target: str, default: str = "") -> str:
    low = target.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return v
    return default


def _read_bounded_text(source: str | Path | bytes, *, label: str) -> str:
    if isinstance(source, bytes):
        if len(source) > MAX_CASSETTE_BYTES:
            raise CorruptCassetteError(
                f"{label} input exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
            )
        try:
            return source.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CorruptCassetteError(f"{label} bytes are not valid UTF-8: {exc}") from exc

    if isinstance(source, str):
        stripped = source.lstrip()
        # An empty or whitespace-only string is (empty) content, never a path:
        # Path("") resolves to the current directory.
        if not stripped or stripped.startswith(("{", "[")) or "\n" in source:
            encoded_len = len(source.encode("utf-8"))
            if encoded_len > MAX_CASSETTE_BYTES:
                raise CorruptCassetteError(
                    f"{label} input exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
                )
            return source
        path = Path(source)
    else:
        path = source

    if not path.exists():
        raise TapeNotFoundError(f"{label} source file not found: {path}")
    if path.stat().st_size > MAX_CASSETTE_BYTES:
        raise CorruptCassetteError(
            f"{label} file {path} exceeds MAX_CASSETTE_BYTES ({MAX_CASSETTE_BYTES})."
        )
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CorruptCassetteError(f"Failed to read {label} file {path}: {exc}") from exc


def _load_json_payload(
    source: str | Path | bytes | dict[str, Any], *, label: str
) -> dict[str, Any]:
    if isinstance(source, dict):
        return source
    raw_text = _read_bounded_text(source, label=label)
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CorruptCassetteError(f"Invalid {label} JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CorruptCassetteError(f"{label} payload must be a JSON object.")
    return parsed


def _coerce_status_code(raw: Any, *, default: int = 200) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise CorruptCassetteError(f"Imported HTTP status_code out of range: {raw!r}")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        try:
            return int(stripped)
        except ValueError as exc:
            raise CorruptCassetteError(
                f"Imported HTTP status_code is not an integer: {raw!r}"
            ) from exc
    raise CorruptCassetteError(f"Imported HTTP status_code has invalid type: {raw!r}")


def _build_imported_interaction(
    *,
    method: str,
    url: str,
    req_headers: dict[str, str],
    req_body: Any,
    req_encoding: str,
    status_code: int,
    resp_headers: dict[str, str],
    resp_body: Any,
    resp_encoding: str,
    stream_chunks: tuple[str, ...] | None,
    latency_ms: float,
    redact_pii: bool | str | Iterable[str],
    custom_pricing: dict[str, ModelPrice] | None,
    compiled_pii: tuple[re.Pattern[str], ...] | None = None,
    copy_bodies: bool = True,
) -> Interaction:
    if isinstance(status_code, bool) or not (100 <= status_code <= 599):
        raise CorruptCassetteError(f"Imported HTTP status_code out of range: {status_code!r}")

    pii_patterns = resolve_pii_patterns(redact_pii) if compiled_pii is None else compiled_pii
    clean_url = scrub_url(url)
    clean_req_headers = scrub_headers(req_headers, compiled=_DEFAULT_SENSITIVE_HEADERS)
    clean_resp_headers = scrub_headers(resp_headers, compiled=_DEFAULT_SENSITIVE_HEADERS)

    if pii_patterns and req_encoding not in {"base64", "empty"}:
        clean_req_body = redact_body(req_body, redact_patterns=pii_patterns)
    elif copy_bodies and isinstance(req_body, (dict, list)):
        clean_req_body = copy.deepcopy(req_body)
    else:
        clean_req_body = req_body

    if stream_chunks is not None:
        clean_chunks: tuple[str, ...] | None = tuple(
            redact_stream_chunks(stream_chunks, pii_patterns) if pii_patterns else stream_chunks
        )
        clean_resp_body: Any = None
    else:
        clean_chunks = None
        if pii_patterns and resp_encoding not in {"base64", "empty"}:
            clean_resp_body = redact_body(resp_body, redact_patterns=pii_patterns)
        elif copy_bodies and isinstance(resp_body, (dict, list)):
            clean_resp_body = copy.deepcopy(resp_body)
        else:
            clean_resp_body = resp_body

    norm_method = (method or "POST").upper()
    fp = fingerprint_request(norm_method, clean_url, clean_req_body, headers=clean_req_headers)
    ct = _get_header_ci(clean_resp_headers, "content-type", "")
    llm = parse_llm_interaction(
        url=clean_url,
        request_body=clean_req_body,
        response_body=clean_resp_body,
        custom_pricing=custom_pricing,
        stream_chunks=clean_chunks,
        content_type=ct,
    )
    safe_latency = (
        round(float(latency_ms), 2) if math.isfinite(latency_ms) and latency_ms >= 0 else 0.0
    )

    return Interaction(
        request=RecordedRequest(
            method=norm_method,
            url=clean_url,
            headers=clean_req_headers,
            body=clean_req_body,
            fingerprint=fp,
            body_encoding=req_encoding,
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers=clean_resp_headers,
            body=clean_resp_body,
            body_encoding="stream" if clean_chunks is not None else resp_encoding,
            stream_chunks=clean_chunks,
        ),
        latency_ms=safe_latency,
        llm=llm,
    )


def _har_headers_to_dict(raw_headers: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(raw_headers, list):
        return out
    for item in raw_headers:
        if isinstance(item, dict) and "name" in item:
            name = str(item["name"])
            if name.startswith(":"):
                continue
            out[name] = str(item.get("value", ""))
    return out


def import_from_har(
    source: str | Path | bytes | dict[str, Any],
    *,
    output_path: str | Path = Path("imported.tape.json"),
    filter_llm_only: bool = False,
    redact_pii: bool | str | Iterable[str] = False,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> Cassette:
    """Import a HAR 1.2 capture archive (file, bytes, JSON str, or dict) into a Cassette."""
    payload = _load_json_payload(source, label="HAR")
    log = payload.get("log")
    if not isinstance(log, dict) or not isinstance(log.get("entries"), list):
        raise CorruptCassetteError("HAR archive must contain 'log.entries' list.")

    compiled_pii = resolve_pii_patterns(redact_pii)
    interactions: list[Interaction] = []
    for entry in log["entries"]:
        if not isinstance(entry, dict):
            continue
        req_obj = entry.get("request")
        resp_obj = entry.get("response")
        if not isinstance(req_obj, dict) or not isinstance(resp_obj, dict):
            continue

        method = str(req_obj.get("method", "GET") or "GET").upper()
        url = str(req_obj.get("url", "") or "")
        req_headers = _har_headers_to_dict(req_obj.get("headers"))

        post_data = req_obj.get("postData")
        req_body: Any = None
        req_encoding = "empty"
        if isinstance(post_data, dict):
            raw_post = post_data.get("text")
            if isinstance(raw_post, str) and raw_post != "":
                if str(post_data.get("encoding", "")).lower() == "base64":
                    try:
                        raw_bytes = base64.b64decode(raw_post)
                        req_body, req_encoding = decode_body_with_encoding(raw_bytes)
                    except (ValueError, TypeError):
                        req_body = raw_post
                        req_encoding = "base64"
                else:
                    req_body, req_encoding = decode_body_with_encoding(raw_post.encode("utf-8"))

        status_code = _coerce_status_code(resp_obj.get("status"), default=200)
        resp_headers = _har_headers_to_dict(resp_obj.get("headers"))
        content_obj = resp_obj.get("content") if isinstance(resp_obj.get("content"), dict) else {}
        resp_text = content_obj.get("text") if isinstance(content_obj, dict) else None
        resp_enc_flag = (
            str(content_obj.get("encoding", "")).lower() if isinstance(content_obj, dict) else ""
        )
        mime = (
            str(content_obj.get("mimeType", "") or "") if isinstance(content_obj, dict) else ""
        ) or _get_header_ci(resp_headers, "content-type", "")
        lower_mime = mime.lower()

        stream_chunks: tuple[str, ...] | None = None
        resp_body: Any = None
        resp_encoding = "empty"
        if resp_text is not None and str(resp_text) != "":
            text_str = str(resp_text)
            raw_resp_bytes: bytes | None = None
            stream_text: str | None = text_str
            if resp_enc_flag == "base64":
                try:
                    raw_resp_bytes = base64.b64decode(text_str)
                except (ValueError, TypeError):
                    resp_body = text_str
                    resp_encoding = "base64"
                    stream_text = None
                else:
                    try:
                        stream_text = raw_resp_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        stream_text = None
                        resp_body, resp_encoding = decode_body_with_encoding(raw_resp_bytes)

            if stream_text is not None:
                if "text/event-stream" in lower_mime:
                    chunks = split_sse_chunks(stream_text)
                    stream_chunks = tuple(chunks) if chunks else (stream_text,)
                    resp_encoding = "stream"
                elif "application/x-ndjson" in lower_mime or "application/ndjson" in lower_mime:
                    lines = [ln + "\n" for ln in stream_text.splitlines() if ln.strip()]
                    stream_chunks = tuple(lines) if lines else (stream_text,)
                    resp_encoding = "stream"
                else:
                    payload_bytes = (
                        raw_resp_bytes
                        if raw_resp_bytes is not None
                        else stream_text.encode("utf-8")
                    )
                    resp_body, resp_encoding = decode_body_with_encoding(payload_bytes)

        raw_time = entry.get("time", 0.0)
        latency_ms = float(raw_time) if isinstance(raw_time, (int, float)) else 0.0

        inter = _build_imported_interaction(
            method=method,
            url=url,
            req_headers=req_headers,
            req_body=req_body,
            req_encoding=req_encoding,
            status_code=status_code,
            resp_headers=resp_headers,
            resp_body=resp_body,
            resp_encoding=resp_encoding,
            stream_chunks=stream_chunks,
            latency_ms=latency_ms,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
            compiled_pii=compiled_pii,
            copy_bodies=False,
        )
        if filter_llm_only and inter.llm.provider == "unknown":
            continue
        interactions.append(inter)

    return Cassette(
        path=Path(output_path),
        interactions=interactions,
        metadata={"imported_from": "har"},
    )


def _canonical_provider_name(raw_provider: str | None) -> str:
    low = (raw_provider or "").strip().lower()
    if low in {"anthropic"}:
        return "anthropic"
    if low in {"gemini", "gcp.gemini", "google", "google_gemini", "vertex_ai", "google_vertex"}:
        return "gemini"
    if low in {"bedrock", "aws.bedrock", "amazon.bedrock"}:
        return "bedrock"
    if low in {"cohere"}:
        return "cohere"
    if low in {"ollama"}:
        return "ollama"
    if low in {"openai", "azure", "azure.openai"}:
        return "openai"
    return "openai"


def _synthesize_provider_payloads(
    *,
    provider: str | None,
    model: str | None,
    url: str | None,
    method: str | None,
    request_body: Any,
    status_code: int,
    text: str,
    thinking: str,
    tool_calls: list[dict[str, Any]],
    usage: dict[str, int],
) -> tuple[str, str, Any, str, Any, str]:
    prov = _canonical_provider_name(provider)
    eff_model = model if model and model != "unknown" else None

    if not url:
        if prov == "anthropic":
            eff_url = "https://api.anthropic.com/v1/messages"
        elif prov == "gemini":
            m_seg = eff_model or "gemini-2.5-flash"
            eff_url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{m_seg}:generateContent"
            )
        elif prov == "bedrock":
            m_seg = eff_model or "anthropic.claude-3-5-sonnet-20241022-v2:0"
            eff_url = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{m_seg}/converse"
        elif prov == "cohere":
            eff_url = "https://api.cohere.com/v2/chat"
        elif prov == "ollama":
            eff_url = "http://localhost:11434/api/chat"
        else:
            eff_url = "https://api.openai.com/v1/chat/completions"
    else:
        eff_url = url

    eff_method = (method or "POST").upper()
    if request_body is not None:
        eff_req_body = request_body
        eff_req_enc = "json" if isinstance(request_body, (dict, list)) else "text"
    else:
        if prov == "bedrock":
            eff_req_body = {"modelId": eff_model or "unknown", "messages": []}
        elif prov == "gemini":
            eff_req_body = {"contents": [{"role": "user", "parts": [{"text": ""}]}]}
        else:
            eff_req_body = {
                "model": eff_model or "unknown",
                "messages": [{"role": "user", "content": ""}],
            }
        eff_req_enc = "json"

    in_tok = max(0, int(usage.get("input_tokens", 0)))
    out_tok = max(0, int(usage.get("output_tokens", 0)))
    cached_tok = max(0, int(usage.get("cached_input_tokens", 0)))
    cache_create_tok = max(0, int(usage.get("cache_creation_tokens", 0)))
    reason_tok = max(0, int(usage.get("reasoning_tokens", 0)))

    if status_code >= 400 and not text and not tool_calls and in_tok == 0 and out_tok == 0:
        return (
            eff_method,
            eff_url,
            eff_req_body,
            eff_req_enc,
            {"error": {"message": f"HTTP {status_code}"}},
            "json",
        )

    if prov == "anthropic":
        base_in = max(0, in_tok - cached_tok - cache_create_tok)
        blocks: list[dict[str, Any]] = []
        if thinking:
            blocks.append({"type": "thinking", "thinking": thinking})
        if text or not tool_calls:
            blocks.append({"type": "text", "text": text})
        for idx, tc in enumerate(tool_calls):
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.get("call_id") or f"toolu_imp_{idx}",
                    "name": tc["name"],
                    "input": tc.get("arguments", {}),
                }
            )
        resp_body: dict[str, Any] = {
            "id": "msg_imported",
            "type": "message",
            "role": "assistant",
            "model": eff_model,
            "content": blocks,
            "usage": {
                "input_tokens": base_in,
                "output_tokens": out_tok,
                "cache_read_input_tokens": cached_tok,
                "cache_creation_input_tokens": cache_create_tok,
            },
        }
    elif prov == "gemini":
        cand_out = max(0, out_tok - reason_tok)
        parts: list[dict[str, Any]] = []
        if thinking:
            parts.append({"text": thinking, "thought": True})
        if text:
            parts.append({"text": text})
        for tc in tool_calls:
            parts.append({"functionCall": {"name": tc["name"], "args": tc.get("arguments", {})}})
        resp_body = {
            "modelVersion": eff_model,
            "candidates": [{"content": {"role": "model", "parts": parts}}],
            "usageMetadata": {
                "promptTokenCount": in_tok,
                "candidatesTokenCount": cand_out,
                "thoughtsTokenCount": reason_tok,
                "cachedContentTokenCount": cached_tok,
            },
        }
    elif prov == "bedrock":
        base_in = max(0, in_tok - cached_tok - cache_create_tok)
        br_content: list[dict[str, Any]] = []
        if text:
            br_content.append({"text": text})
        for idx, tc in enumerate(tool_calls):
            br_content.append(
                {
                    "toolUse": {
                        "toolUseId": tc.get("call_id") or f"tool_imp_{idx}",
                        "name": tc["name"],
                        "input": tc.get("arguments", {}),
                    }
                }
            )
        resp_body = {
            "output": {"message": {"role": "assistant", "content": br_content}},
            "usage": {
                "inputTokens": base_in,
                "outputTokens": out_tok,
                "cacheReadInputTokens": cached_tok,
                "cacheWriteInputTokens": cache_create_tok,
            },
        }
    elif prov == "cohere":
        cohere_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            args = tc.get("arguments", {})
            args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
            cohere_calls.append(
                {
                    "id": tc.get("call_id") or f"call_imp_{idx}",
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": args_str},
                }
            )
        msg_obj: dict[str, Any] = {"content": [{"type": "text", "text": text}] if text else []}
        if cohere_calls:
            msg_obj["tool_calls"] = cohere_calls
        resp_body = {
            "model": eff_model,
            "message": msg_obj,
            "meta": {"tokens": {"input_tokens": in_tok, "output_tokens": out_tok}},
        }
    elif prov == "ollama":
        ollama_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            ollama_calls.append(
                {
                    "id": tc.get("call_id") or f"call_imp_{idx}",
                    "function": {"name": tc["name"], "arguments": tc.get("arguments", {})},
                }
            )
        ol_msg: dict[str, Any] = {"role": "assistant", "content": text}
        if thinking:
            ol_msg["thinking"] = thinking
        if ollama_calls:
            ol_msg["tool_calls"] = ollama_calls
        resp_body = {
            "model": eff_model,
            "done": True,
            "message": ol_msg,
            "prompt_eval_count": in_tok,
            "eval_count": out_tok,
        }
    else:
        oa_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            args = tc.get("arguments", {})
            args_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
            oa_calls.append(
                {
                    "id": tc.get("call_id") or f"call_imp_{idx}",
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": args_str},
                }
            )
        choice_msg: dict[str, Any] = {"role": "assistant", "content": text}
        if thinking:
            choice_msg["reasoning_content"] = thinking
        if oa_calls:
            choice_msg["tool_calls"] = oa_calls
        resp_body = {
            "id": "chatcmpl-imported",
            "object": "chat.completion",
            "model": eff_model,
            "choices": [{"index": 0, "message": choice_msg, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "prompt_tokens_details": {"cached_tokens": cached_tok},
                "completion_tokens_details": {"reasoning_tokens": reason_tok},
            },
        }

    return eff_method, eff_url, eff_req_body, eff_req_enc, resp_body, "json"


def _otel_attr_value(raw_val: Any) -> Any:
    if not isinstance(raw_val, dict):
        return raw_val
    if "stringValue" in raw_val:
        return raw_val["stringValue"]
    if "intValue" in raw_val:
        try:
            return int(raw_val["intValue"])
        except (TypeError, ValueError):
            return 0
    if "doubleValue" in raw_val:
        try:
            return float(raw_val["doubleValue"])
        except (TypeError, ValueError):
            return 0.0
    if "boolValue" in raw_val:
        return bool(raw_val["boolValue"])
    return None


def _attrs_list_to_dict(raw_attrs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(raw_attrs, dict):
        return dict(raw_attrs)
    if not isinstance(raw_attrs, list):
        return out
    for item in raw_attrs:
        if isinstance(item, dict) and isinstance(item.get("key"), str):
            out[item["key"]] = _otel_attr_value(item.get("value"))
    return out


def _safe_parse_json_or_str(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return raw
        return raw
    return None


def _safe_nonneg_int(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return max(0, raw)
    if isinstance(raw, float):
        return max(0, int(raw)) if math.isfinite(raw) else 0
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return 0
        try:
            return max(0, int(stripped))
        except ValueError:
            return 0
    return 0


def _extract_otel_output_message(msg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    text_parts: list[str] = []
    extracted_tools: list[dict[str, Any]] = []
    content = msg.get("content")
    if isinstance(content, str) and content:
        text_parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, str) and block:
                text_parts.append(block)
            elif isinstance(block, dict):
                btext = (
                    block.get("text")
                    if isinstance(block.get("text"), str)
                    else block.get("content")
                )
                if isinstance(btext, str) and btext:
                    text_parts.append(btext)

    parts = msg.get("parts")
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "").lower()
            if ptype == "tool_call" or (ptype != "text" and isinstance(part.get("name"), str)):
                t_name = part.get("name")
                if isinstance(t_name, str) and t_name:
                    t_args = _safe_parse_json_or_str(part.get("arguments"))
                    extracted_tools.append(
                        {
                            "name": t_name,
                            "call_id": part.get("id") or part.get("call_id"),
                            "arguments": t_args if isinstance(t_args, dict) else (t_args or {}),
                        }
                    )
            elif ptype in {"", "text"}:
                ptext = (
                    part.get("content")
                    if isinstance(part.get("content"), str)
                    else part.get("text")
                )
                if isinstance(ptext, str) and ptext:
                    text_parts.append(ptext)

    raw_tcs = msg.get("tool_calls")
    if isinstance(raw_tcs, list):
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                continue
            raw_fn = tc.get("function")
            fn = raw_fn if isinstance(raw_fn, dict) else tc
            t_name = fn.get("name")
            if isinstance(t_name, str) and t_name:
                t_args = _safe_parse_json_or_str(fn.get("arguments"))
                extracted_tools.append(
                    {
                        "name": t_name,
                        "call_id": tc.get("id") or tc.get("call_id"),
                        "arguments": t_args if isinstance(t_args, dict) else (t_args or {}),
                    }
                )
    return "\n".join(text_parts), extracted_tools


def _extract_indexed_messages(
    attrs: dict[str, Any],
    *,
    prefixes: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Reconstruct ordered chat messages from flattened OTel/Langfuse/OpenInference attributes."""
    by_idx: dict[int, dict[str, Any]] = {}
    for key, val in attrs.items():
        for pfx in prefixes:
            if not key.startswith(pfx):
                continue
            rest = key[len(pfx) :]
            dot_pos = rest.find(".")
            if dot_pos <= 0:
                continue
            idx_str = rest[:dot_pos]
            if not idx_str.isdigit():
                continue
            idx = int(idx_str)
            field_tail = rest[dot_pos + 1 :]
            if field_tail.startswith("message."):
                field_tail = field_tail[len("message.") :]
            entry = by_idx.setdefault(idx, {})
            if field_tail == "role":
                entry["role"] = str(val)
            elif field_tail in {"content", "text"}:
                entry["content"] = val
            elif field_tail == "tool_call_id" and val is not None:
                entry["tool_call_id"] = str(val)
            elif field_tail.startswith("tool_calls."):
                tc_rest = field_tail[len("tool_calls.") :]
                tc_dot = tc_rest.find(".")
                if tc_dot > 0 and tc_rest[:tc_dot].isdigit():
                    tc_idx = int(tc_rest[:tc_dot])
                    tc_field = tc_rest[tc_dot + 1 :]
                    if tc_field.startswith("tool_call."):
                        tc_field = tc_field[len("tool_call.") :]
                    if tc_field.startswith("function."):
                        tc_field = tc_field[len("function.") :]
                    tcs = entry.setdefault("_tool_calls", {})
                    tc_obj = tcs.setdefault(tc_idx, {})
                    if tc_field == "name":
                        tc_obj["name"] = str(val)
                    elif tc_field in {"arguments", "input"}:
                        tc_obj["arguments"] = _safe_parse_json_or_str(val)
                    elif tc_field == "id":
                        tc_obj["call_id"] = str(val)
    out: list[dict[str, Any]] = []
    for idx in sorted(by_idx):
        item = by_idx[idx]
        msg: dict[str, Any] = {
            "role": str(item.get("role") or "user"),
            "content": item.get("content", ""),
        }
        if "tool_call_id" in item:
            msg["tool_call_id"] = item["tool_call_id"]
        if "_tool_calls" in item:
            msg["_tool_calls"] = [
                item["_tool_calls"][k]
                for k in sorted(item["_tool_calls"])
                if "name" in item["_tool_calls"][k]
            ]
        out.append(msg)
    return out


def _load_otel_payloads(
    source: str | Path | bytes | dict[str, Any],
) -> list[dict[str, Any]]:
    if isinstance(source, dict):
        return [source]
    raw_text = _read_bounded_text(source, label="OTLP")
    stripped = raw_text.strip()
    if not stripped:
        raise CorruptCassetteError("Invalid OTLP JSON: empty input.")
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
            return [{"spans": parsed}]
        raise CorruptCassetteError("OTLP payload must be a JSON object or NDJSON stream.")
    except json.JSONDecodeError as first_exc:
        docs: list[dict[str, Any]] = []
        for lineno, line in enumerate(stripped.splitlines(), start=1):
            ln = line.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError as exc:
                raise CorruptCassetteError(f"Invalid OTLP JSON on line {lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise CorruptCassetteError(
                    f"OTLP NDJSON line {lineno} must be a JSON object."
                ) from None
            docs.append(obj)
        if not docs:
            raise CorruptCassetteError(f"Invalid OTLP JSON: {first_exc}") from first_exc
        return docs


def _is_llm_otel_span(attrs: dict[str, Any], events: Any) -> bool:
    for k in attrs:
        if k.startswith(("gen_ai.", "llm.", "openinference.")):
            return True
    if isinstance(events, list):
        for ev in events:
            if isinstance(ev, dict) and str(ev.get("name") or "").startswith(("gen_ai.", "llm.")):
                return True
    return False


def import_from_otel(
    source: str | Path | bytes | dict[str, Any],
    *,
    output_path: str | Path = Path("imported.tape.json"),
    filter_llm_only: bool = False,
    redact_pii: bool | str | Iterable[str] = False,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> Cassette:
    """Import OTLP JSON/NDJSON, Langfuse, or Arize OpenInference spans into a Cassette."""
    payloads = _load_otel_payloads(source)

    spans: list[dict[str, Any]] = []
    saw_valid_container = False
    for payload in payloads:
        if isinstance(payload.get("resourceSpans"), list):
            saw_valid_container = True
            for rs in payload["resourceSpans"]:
                if not isinstance(rs, dict):
                    continue
                for ss in rs.get("scopeSpans") or []:
                    if not isinstance(ss, dict):
                        continue
                    for sp in ss.get("spans") or []:
                        if isinstance(sp, dict):
                            spans.append(sp)
        elif isinstance(payload.get("spans"), list):
            saw_valid_container = True
            spans.extend(sp for sp in payload["spans"] if isinstance(sp, dict))
        elif "attributes" in payload and ("name" in payload or "spanId" in payload):
            saw_valid_container = True
            spans.append(payload)

    if not saw_valid_container:
        raise CorruptCassetteError("OTLP payload must contain 'resourceSpans' or 'spans'.")

    compiled_pii = resolve_pii_patterns(redact_pii)
    copy_bodies = isinstance(source, dict)
    interactions: list[Interaction] = []
    for sp in spans:
        attrs = _attrs_list_to_dict(sp.get("attributes"))
        if filter_llm_only and not _is_llm_otel_span(attrs, sp.get("events")):
            continue

        provider = str(
            attrs.get("gen_ai.system")
            or attrs.get("gen_ai.provider.name")
            or attrs.get("llm.provider")
            or attrs.get("llm.system")
            or "openai"
        )
        raw_model = (
            attrs.get("gen_ai.request.model")
            or attrs.get("gen_ai.response.model")
            or attrs.get("llm.model_name")
        )
        model = str(raw_model) if isinstance(raw_model, str) and raw_model != "unknown" else None
        method = str(attrs.get("http.request.method") or attrs.get("http.method") or "POST")
        url = str(attrs.get("url.full") or attrs.get("http.url") or "")

        span_status = _as_dict(sp.get("status"))
        default_status = 500 if span_status.get("code") == 2 else 200
        raw_status = attrs.get("http.response.status_code", attrs.get("http.status_code"))
        status_code = _coerce_status_code(raw_status, default=default_status)

        in_tok = _safe_nonneg_int(
            attrs.get(
                "gen_ai.usage.input_tokens",
                attrs.get(
                    "gen_ai.usage.prompt_tokens",
                    attrs.get("llm.token_count.prompt", 0),
                ),
            )
        )
        out_tok = _safe_nonneg_int(
            attrs.get(
                "gen_ai.usage.output_tokens",
                attrs.get(
                    "gen_ai.usage.completion_tokens",
                    attrs.get("llm.token_count.completion", 0),
                ),
            )
        )
        cached_tok = _safe_nonneg_int(
            attrs.get(
                "gen_ai.usage.cached_input_tokens",
                attrs.get(
                    "gen_ai.usage.cache_read_input_tokens",
                    attrs.get("llm.token_count.prompt_details.cache_read", 0),
                ),
            )
        )
        cache_create_tok = _safe_nonneg_int(
            attrs.get(
                "gen_ai.usage.cache_creation_tokens",
                attrs.get("llm.token_count.prompt_details.cache_write", 0),
            )
        )
        reason_tok = _safe_nonneg_int(
            attrs.get(
                "gen_ai.usage.reasoning_tokens",
                attrs.get("llm.token_count.completion_details.reasoning", 0),
            )
        )

        tool_calls: list[dict[str, Any]] = []
        for ev in sp.get("events") or []:
            if not isinstance(ev, dict) or ev.get("name") != "gen_ai.tool.call":
                continue
            ev_attrs = _attrs_list_to_dict(ev.get("attributes"))
            t_name = ev_attrs.get("gen_ai.tool.name")
            if not isinstance(t_name, str) or not t_name:
                continue
            t_args = _safe_parse_json_or_str(ev_attrs.get("gen_ai.tool.arguments"))
            tool_calls.append(
                {
                    "name": t_name,
                    "call_id": ev_attrs.get("gen_ai.tool.call_id"),
                    "arguments": t_args if isinstance(t_args, dict) else (t_args or {}),
                }
            )

        raw_req_body = _safe_parse_json_or_str(
            attrs.get(
                "http.request.body",
                attrs.get("gen_ai.prompt", attrs.get("llm.input_value")),
            )
        )
        if raw_req_body is None and "gen_ai.input.messages" in attrs:
            parsed_in = _safe_parse_json_or_str(attrs["gen_ai.input.messages"])
            if isinstance(parsed_in, list):
                raw_req_body = {"model": model or "unknown", "messages": parsed_in}
        if raw_req_body is None:
            indexed_in = _extract_indexed_messages(
                attrs, prefixes=("gen_ai.prompt.", "llm.input_messages.")
            )
            if indexed_in:
                clean_msgs: list[dict[str, Any]] = []
                for m in indexed_in:
                    msg_entry: dict[str, Any] = {
                        "role": m["role"],
                        "content": m.get("content", ""),
                    }
                    if m.get("tool_call_id"):
                        msg_entry["tool_call_id"] = m["tool_call_id"]
                    if m.get("_tool_calls"):
                        msg_entry["tool_calls"] = [
                            {
                                "id": tc.get("call_id") or f"call_{i}",
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments") or {}),
                                },
                            }
                            for i, tc in enumerate(m["_tool_calls"])
                        ]
                    clean_msgs.append(msg_entry)
                raw_req_body = {"model": model or "unknown", "messages": clean_msgs}

        raw_resp_body = _safe_parse_json_or_str(
            attrs.get("http.response.body", attrs.get("gen_ai.completion"))
        )
        text = str(
            attrs.get(
                "gen_ai.output.text",
                attrs.get("gen_ai.completion.text", attrs.get("llm.output_value", "")),
            )
            or ""
        )
        seen_tc_keys = {(tc["name"], tc.get("call_id")) for tc in tool_calls}
        if "gen_ai.output.messages" in attrs:
            parsed_out = _safe_parse_json_or_str(attrs["gen_ai.output.messages"])
            if isinstance(parsed_out, list):
                for out_item in parsed_out:
                    if not isinstance(out_item, dict):
                        continue
                    out_txt, out_tcs = _extract_otel_output_message(out_item)
                    if not text and out_txt:
                        text = out_txt
                    for tc in out_tcs:
                        key = (tc["name"], tc.get("call_id"))
                        if key not in seen_tc_keys or tc.get("call_id") is None:
                            tool_calls.append(tc)
                            seen_tc_keys.add(key)
        indexed_out = _extract_indexed_messages(
            attrs, prefixes=("gen_ai.completion.", "llm.output_messages.")
        )
        if indexed_out:
            if not text:
                text = str(indexed_out[0].get("content") or "")
            for out_m in indexed_out:
                for tc in out_m.get("_tool_calls", ()):
                    t_args = tc.get("arguments")
                    tool_calls.append(
                        {
                            "name": tc["name"],
                            "call_id": tc.get("call_id"),
                            "arguments": t_args if isinstance(t_args, dict) else {},
                        }
                    )

        thinking = str(attrs.get("gen_ai.output.thinking", "") or "")

        start_ns = _safe_nonneg_int(sp.get("startTimeUnixNano", 0))
        end_ns = _safe_nonneg_int(sp.get("endTimeUnixNano", 0))
        latency_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0) if end_ns > start_ns else 0.0

        eff_method, eff_url, eff_req_body, eff_req_enc, synth_resp_body, synth_resp_enc = (
            _synthesize_provider_payloads(
                provider=provider,
                model=model,
                url=url or None,
                method=method,
                request_body=raw_req_body,
                status_code=status_code,
                text=text,
                thinking=thinking,
                tool_calls=tool_calls,
                usage={
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cached_input_tokens": cached_tok,
                    "cache_creation_tokens": cache_create_tok,
                    "reasoning_tokens": reason_tok,
                },
            )
        )
        final_resp_body = raw_resp_body if raw_resp_body is not None else synth_resp_body
        final_resp_enc = (
            ("json" if isinstance(raw_resp_body, (dict, list)) else "text")
            if raw_resp_body is not None
            else synth_resp_enc
        )

        interactions.append(
            _build_imported_interaction(
                method=eff_method,
                url=eff_url,
                req_headers={"content-type": "application/json"},
                req_body=eff_req_body,
                req_encoding=eff_req_enc,
                status_code=status_code,
                resp_headers={"content-type": "application/json"},
                resp_body=final_resp_body,
                resp_encoding=final_resp_enc,
                stream_chunks=None,
                latency_ms=latency_ms,
                redact_pii=redact_pii,
                custom_pricing=custom_pricing,
                compiled_pii=compiled_pii,
                copy_bodies=copy_bodies,
            )
        )

    return Cassette(
        path=Path(output_path),
        interactions=interactions,
        metadata={"imported_from": "otel"},
    )


def import_from_jsonl(
    source: str | Path | bytes,
    *,
    output_path: str | Path = Path("imported.tape.json"),
    redact_pii: bool | str | Iterable[str] = False,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> Cassette:
    """Import rhinotape JSONL exports, OpenAI Batch JSONL, or generic request/response rows."""
    raw_text = _read_bounded_text(source, label="JSONL")
    compiled_pii = resolve_pii_patterns(redact_pii)
    interactions: list[Interaction] = []

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CorruptCassetteError(f"Invalid JSON on JSONL line {line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise CorruptCassetteError(f"JSONL line {line_no} must be a JSON object.")

        # Case 1: OpenAI Batch API output line (`custom_id` + `response.body`)
        if (
            isinstance(row.get("response"), dict)
            and "body" in row["response"]
            and "provider" not in row
        ):
            resp_obj = _as_dict(row.get("response"))
            status_code = _coerce_status_code(
                resp_obj.get("status_code", resp_obj.get("status")),
                default=200,
            )
            resp_body = resp_obj.get("body")
            raw_resp_hdrs = _as_dict(resp_obj.get("headers"))
            resp_headers = (
                {str(k): str(v) for k, v in raw_resp_hdrs.items()}
                if raw_resp_hdrs
                else {"content-type": "application/json"}
            )
            batch_req_obj = _as_dict(row.get("request"))
            req_url = str(
                batch_req_obj.get("url")
                or row.get("url")
                or "https://api.openai.com/v1/chat/completions"
            )
            req_method = str(batch_req_obj.get("method") or "POST").upper()
            raw_req_hdrs = _as_dict(batch_req_obj.get("headers"))
            req_headers = {str(k): str(v) for k, v in raw_req_hdrs.items()}
            if "body" in batch_req_obj:
                req_body = batch_req_obj["body"]
            else:
                model_hint = resp_body.get("model") if isinstance(resp_body, dict) else "gpt-4o"
                req_body = {
                    "model": model_hint or "gpt-4o",
                    **({"custom_id": row["custom_id"]} if "custom_id" in row else {}),
                    "messages": [],
                }
            raw_chunks = resp_obj.get("stream_chunks")
            stream_chunks = (
                tuple(str(c) for c in raw_chunks) if isinstance(raw_chunks, list) else None
            )
            resp_enc = (
                "stream"
                if stream_chunks is not None
                else (
                    "empty"
                    if resp_body is None
                    else ("json" if isinstance(resp_body, (dict, list)) else "text")
                )
            )
            req_enc = (
                "empty"
                if req_body is None
                else ("json" if isinstance(req_body, (dict, list)) else "text")
            )
            interactions.append(
                _build_imported_interaction(
                    method=req_method,
                    url=req_url,
                    req_headers=req_headers,
                    req_body=req_body,
                    req_encoding=req_enc,
                    status_code=status_code,
                    resp_headers=resp_headers,
                    resp_body=None if stream_chunks is not None else resp_body,
                    resp_encoding=resp_enc,
                    stream_chunks=stream_chunks,
                    latency_ms=float(row.get("latency_ms", 0.0) or 0.0),
                    redact_pii=redact_pii,
                    custom_pricing=custom_pricing,
                    compiled_pii=compiled_pii,
                    copy_bodies=False,
                )
            )
            continue

        # Case 2: rhinotape export --format jsonl schema
        req_obj = _as_dict(row.get("request"))
        raw_usage = _as_dict(row.get("usage"))
        usage_map = {
            "input_tokens": int(raw_usage.get("input_tokens", 0) or 0),
            "output_tokens": int(raw_usage.get("output_tokens", 0) or 0),
            "cached_input_tokens": int(raw_usage.get("cached_input_tokens", 0) or 0),
            "cache_creation_tokens": int(raw_usage.get("cache_creation_tokens", 0) or 0),
            "reasoning_tokens": int(raw_usage.get("reasoning_tokens", 0) or 0),
        }
        raw_tools = _as_list(row.get("tool_calls"))
        tool_list = [tc for tc in raw_tools if isinstance(tc, dict) and tc.get("name")]
        status_code = _coerce_status_code(row.get("status_code"), default=200)
        eff_method, eff_url, eff_req_body, eff_req_enc, resp_body, resp_enc = (
            _synthesize_provider_payloads(
                provider=str(row.get("provider", "openai")),
                model=row.get("model") if isinstance(row.get("model"), str) else None,
                url=req_obj.get("url") if isinstance(req_obj.get("url"), str) else None,
                method=req_obj.get("method") if isinstance(req_obj.get("method"), str) else "POST",
                request_body=req_obj.get("body"),
                status_code=status_code,
                text=str(row.get("response_text", "") or ""),
                thinking=str(row.get("thinking", "") or ""),
                tool_calls=tool_list,
                usage=usage_map,
            )
        )
        raw_req_headers = _as_dict(req_obj.get("headers"))
        req_headers = (
            {str(k): str(v) for k, v in raw_req_headers.items()}
            if raw_req_headers
            else {"content-type": "application/json"}
        )
        interactions.append(
            _build_imported_interaction(
                method=eff_method,
                url=eff_url,
                req_headers=req_headers,
                req_body=eff_req_body,
                req_encoding=eff_req_enc,
                status_code=status_code,
                resp_headers={"content-type": "application/json"},
                resp_body=resp_body,
                resp_encoding=resp_enc,
                stream_chunks=None,
                latency_ms=float(row.get("latency_ms", 0.0) or 0.0),
                redact_pii=redact_pii,
                custom_pricing=custom_pricing,
                compiled_pii=compiled_pii,
                copy_bodies=False,
            )
        )

    return Cassette(
        path=Path(output_path),
        interactions=interactions,
        metadata={"imported_from": "jsonl"},
    )


def import_trace(
    source: str | Path,
    *,
    fmt: str = "auto",
    output_path: str | Path = Path("imported.tape.json"),
    filter_llm_only: bool = False,
    redact_pii: bool | str | Iterable[str] = False,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> Cassette:
    """Auto-detect and import a HAR 1.2, OpenTelemetry OTLP JSON, or JSONL trace into a Cassette."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in {"auto", "har", "otel", "otlp", "jsonl"}:
        raise ValueError(
            f"Unsupported import format {fmt!r}. Expected one of: auto, har, otel, otlp, jsonl."
        )

    if norm_fmt == "har":
        return import_from_har(
            source,
            output_path=output_path,
            filter_llm_only=filter_llm_only,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )
    if norm_fmt in {"otel", "otlp"}:
        return import_from_otel(
            source,
            output_path=output_path,
            filter_llm_only=filter_llm_only,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )
    if norm_fmt == "jsonl":
        return import_from_jsonl(
            source,
            output_path=output_path,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )

    path_obj = Path(source)
    name_low = path_obj.name.lower()
    if name_low.endswith(".har"):
        return import_from_har(
            path_obj,
            output_path=output_path,
            filter_llm_only=filter_llm_only,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )
    if name_low.endswith((".jsonl", ".ndjson")):
        raw_ndjson = _read_bounded_text(path_obj, label="JSONL")
        for line in raw_ndjson.splitlines():
            sline = line.strip()
            if not sline:
                continue
            try:
                first_obj = json.loads(sline)
            except json.JSONDecodeError:
                first_obj = None
            if isinstance(first_obj, dict) and (
                "resourceSpans" in first_obj or "spans" in first_obj
            ):
                return import_from_otel(
                    path_obj,
                    output_path=output_path,
                    filter_llm_only=filter_llm_only,
                    redact_pii=redact_pii,
                    custom_pricing=custom_pricing,
                )
            break
        return import_from_jsonl(
            path_obj,
            output_path=output_path,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )

    raw_text = _read_bounded_text(source, label="trace")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return import_from_jsonl(
            raw_text,
            output_path=output_path,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )

    if isinstance(parsed, dict):
        if "log" in parsed:
            return import_from_har(
                parsed,
                output_path=output_path,
                filter_llm_only=filter_llm_only,
                redact_pii=redact_pii,
                custom_pricing=custom_pricing,
            )
        if "resourceSpans" in parsed or "spans" in parsed:
            return import_from_otel(
                parsed,
                output_path=output_path,
                filter_llm_only=filter_llm_only,
                redact_pii=redact_pii,
                custom_pricing=custom_pricing,
            )
        return import_from_jsonl(
            raw_text,
            output_path=output_path,
            redact_pii=redact_pii,
            custom_pricing=custom_pricing,
        )

    raise CorruptCassetteError("Unable to auto-detect trace format; pass fmt='har'|'otel'|'jsonl'.")
