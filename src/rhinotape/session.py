"""TapeSession: contextvars-safe recording, replaying, SSE streaming, and LLM assertions."""

from __future__ import annotations

import asyncio
import codecs
import contextvars
import copy
import dataclasses
import fnmatch
import functools
import html
import inspect
import json
import math
import re
import threading
import time
import zlib
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar
from urllib.parse import urlsplit

import httpx

import rhinotape.cassette as _cassette_mod
from rhinotape._filelock import advisory_file_lock
from rhinotape._version import __version__
from rhinotape.aiohttp_adapter import acquire_aiohttp_patch, release_aiohttp_patch
from rhinotape.cassette import Cassette, _validate_fork_at, _validate_fork_output_path
from rhinotape.eventstream import (
    EVENTSTREAM_CONTENT_TYPE,
    EventStreamIncrementalDecoder,
    eventstream_bytes_to_sse_chunks,
    sse_chunks_to_eventstream_bytes,
    sse_chunks_to_eventstream_frames,
)
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeError,
    TapeMode,
    ToolCall,
    UnmatchedRequestError,
    Usage,
    compute_ttft_from_chunks,
    is_meaningful_stream_chunk,
)
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks, strip_json_fence
from rhinotape.pricing import ModelPrice
from rhinotape.requests_adapter import acquire_requests_patch, release_requests_patch
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    PII_PRESETS,
    compile_patterns,
    compile_sensitive_headers,
    decode_body_with_encoding,
    encode_body_with_encoding,
    find_closest_request,
    fingerprint_request,
    format_request_diff,
    redact_body,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
    validate_match_on,
)
from rhinotape.stores import CassetteStore

if TYPE_CHECKING:
    from rhinotape.mcp import MCPToolCall
    from rhinotape.sdk_adapters import InstrumentedClientHandle

P = ParamSpec("P")
R = TypeVar("R")

_STRIP_REPLAY_HEADERS = frozenset({"content-encoding", "transfer-encoding", "content-length"})
_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_HANDLED_EXT_KEY = "_rhinotape_handled"
_UNSET: Any = object()

_SECRET_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"(?<![A-Za-z0-9_-])sk-ant-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    (
        "openai_key",
        re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?!ant-)(?:proj-|svcacct-|admin-)?"
            r"[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
        ),
    ),
    ("google_api_key", re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])")),
    ("aws_access_key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])")),
    (
        "github_token",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}(?![A-Za-z0-9_])"
            r"|(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{22,}(?![A-Za-z0-9_])"
        ),
    ),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[0-9A-Za-z-]{10,}(?![A-Za-z0-9_-])")),
    (
        "huggingface_token",
        re.compile(r"(?<![A-Za-z0-9_-])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])"),
    ),
    ("groq_key", re.compile(r"(?<![A-Za-z0-9_-])gsk_[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])")),
    ("perplexity_key", re.compile(r"(?<![A-Za-z0-9_-])pplx-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    ("xai_key", re.compile(r"(?<![A-Za-z0-9_-])xai-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    (
        "pem_private_key",
        re.compile(r"-----BEGIN (?:[A-Z0-9]{1,32}(?: [A-Z0-9]{1,32}){0,5} )?PRIVATE KEY-----"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+(?!\[REDACTED\]|REDACTED|<REDACTED>)[A-Za-z0-9._~+/=-]{16,}"),
    ),
)
_MD_REF_DEF_RE = re.compile(
    r"(?m)^[ \t]{0,3}\[([^\]\r\n]{1,256})\]:[ \t]*\r?\n?[ \t]*<?([^\s>]+)>?"
)
_SPECIAL_NET_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp"})
_SCHEME_SLASH_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):(.*)$")
_GLOB_META_CHARS = frozenset("*?[")


def _require_non_empty_pattern(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("pattern must be a non-empty string.")
    return value


def _collect_tool_arg_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        if value:
            out.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and k:
                out.append(k)
            _collect_tool_arg_strings(v, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_tool_arg_strings(item, out)


def _norm_md_ref_label(label: str) -> str:
    return " ".join(label.strip().split()).casefold()


def _skip_md_title_and_close_paren(text: str, pos: int) -> bool:
    n = len(text)
    k = pos
    while k < n and text[k] in " \t\r\n":
        k += 1
    if k < n and text[k] == ")":
        return True
    if k == pos or k >= n:
        return False
    quote = text[k]
    if quote in ('"', "'", "("):
        close_ch = ")" if quote == "(" else quote
        k += 1
        while k < n:
            if text[k] == "\\" and k + 1 < n:
                k += 2
                continue
            if text[k] == close_ch:
                k += 1
                break
            k += 1
        else:
            return False
        while k < n and text[k] in " \t\r\n":
            k += 1
        return k < n and text[k] == ")"
    return False


def _unescape_md_destination(raw: str) -> str:
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] == "\\" and i + 1 < n and raw[i + 1] in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
            out.append(raw[i + 1])
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return "".join(out)


def _extract_markdown_image_urls(text: str) -> list[str]:
    ref_map: dict[str, str] = {}
    for m in _MD_REF_DEF_RE.finditer(text):
        key = _norm_md_ref_label(m.group(1))
        if key and key not in ref_map:
            ref_map[key] = m.group(2)

    urls: list[str] = []
    n = len(text)
    i = 0
    while i < n - 1:
        bang = text.find("![", i)
        if bang == -1:
            break
        bs = 0
        p = bang - 1
        while p >= 0 and text[p] == "\\":
            bs += 1
            p -= 1
        if bs % 2 == 1:
            i = bang + 2
            continue

        # Scan balanced [...] for alt text
        depth = 1
        j = bang + 2
        while j < n and depth > 0:
            if text[j] == "\\" and j + 1 < n:
                j += 2
                continue
            if text[j] == "[":
                depth += 1
            elif text[j] == "]":
                depth -= 1
            j += 1
        if depth != 0:
            i = bang + 2
            continue

        alt_text = text[bang + 2 : j - 1]
        if j < n and text[j] == "(":
            k = j + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] == "<":
                end_angle = k + 1
                valid_angle = False
                while end_angle < n:
                    if text[end_angle] == "\\" and end_angle + 1 < n:
                        end_angle += 2
                        continue
                    if text[end_angle] in "\r\n<":
                        break
                    if text[end_angle] == ">":
                        valid_angle = True
                        break
                    end_angle += 1
                if valid_angle and _skip_md_title_and_close_paren(text, end_angle + 1):
                    urls.append(_unescape_md_destination(text[k + 1 : end_angle]))
            else:
                dest_start = k
                paren_depth = 0
                while k < n:
                    ch = text[k]
                    if ch == "\\" and k + 1 < n:
                        k += 2
                        continue
                    if ch in " \t\r\n":
                        break
                    if ch == "(":
                        paren_depth += 1
                    elif ch == ")":
                        if paren_depth == 0:
                            break
                        paren_depth -= 1
                    k += 1
                if paren_depth == 0 and _skip_md_title_and_close_paren(text, k):
                    raw_dest = text[dest_start:k]
                    # Preserve scheme/protocol backslashes like https:\\evil.com or \\evil.com
                    if "\\" in raw_dest and (
                        raw_dest.startswith("\\") or ":\\" in raw_dest or "\\@" in raw_dest
                    ):
                        urls.append(raw_dest)
                    else:
                        urls.append(_unescape_md_destination(raw_dest))
        elif j < n and text[j] == "[":
            end_ref = j + 1
            while end_ref < n and text[end_ref] not in "]\r\n":
                if text[end_ref] == "\\" and end_ref + 1 < n:
                    end_ref += 2
                    continue
                end_ref += 1
            if end_ref < n and text[end_ref] == "]":
                ref_raw = text[j + 1 : end_ref]
                ref_key = _norm_md_ref_label(ref_raw if ref_raw else alt_text)
                if ref_key in ref_map:
                    urls.append(ref_map[ref_key])
        elif ref_map:
            ref_key = _norm_md_ref_label(alt_text)
            if ref_key in ref_map:
                urls.append(ref_map[ref_key])

        i = bang + 2
    return urls


def _extract_external_image_host(raw_url: str) -> str | None:
    unescaped = html.unescape(raw_url).strip()
    cleaned = "".join(ch for ch in unescaped if ord(ch) > 0x1F and ord(ch) != 0x7F).strip()
    if not cleaned or cleaned.startswith("#"):
        return None
    low = cleaned.lower()
    if low.startswith(("data:", "blob:", "cid:", "about:")):
        return None

    norm = cleaned.replace("\\", "/")
    scheme_m = _SCHEME_SLASH_RE.match(norm)
    if scheme_m:
        scheme = scheme_m.group(1).lower()
        rest = scheme_m.group(2)
        if scheme in _SPECIAL_NET_SCHEMES and rest.startswith("/"):
            norm = f"{scheme}://{rest.lstrip('/')}"
    elif norm.startswith("//"):
        norm = "//" + norm.lstrip("/")

    try:
        parsed = urlsplit(norm)
    except ValueError:
        return "<malformed-url>"
    host = (parsed.hostname or "").lower().rstrip(".")
    return host or None


def _normalize_allowed_domains(allowed_domains: Iterable[str]) -> list[str]:
    if isinstance(allowed_domains, (str, bytes)):
        raise ValueError(
            "allowed_domains must be an iterable of domain strings, not a bare string."
        )
    normalized: list[str] = []
    for raw in allowed_domains:
        if not isinstance(raw, str):
            raise ValueError("Each item in allowed_domains must be a string.")
        cleaned = raw.strip().lower().rstrip(".")
        if not cleaned:
            continue
        if "://" in cleaned or "/" in cleaned or "@" in cleaned:
            raise ValueError(
                f"Invalid allowed_domains entry {raw!r}: pass bare hostnames or '*.example.com'."
            )
        if not cleaned.startswith("*."):
            cleaned = cleaned.lstrip(".")
        if cleaned:
            normalized.append(cleaned)
    return normalized


def _is_host_allowed(host: str, allowed: list[str]) -> bool:
    host_labels = host.split(".")
    for dom in allowed:
        if dom == "*":
            return True
        if dom.startswith("*."):
            suffix = dom[1:]
            if len(suffix) > 1 and host.endswith(suffix) and len(host) > len(suffix):
                return True
            continue
        if any(ch in _GLOB_META_CHARS for ch in dom):
            dom_labels = dom.split(".")
            if len(host_labels) == len(dom_labels) and all(
                fnmatch.fnmatchcase(hl, dl) for hl, dl in zip(host_labels, dom_labels, strict=True)
            ):
                return True
            continue
        if host == dom:
            return True
    return False


def _validate_non_neg_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0.0")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0.0")
    return fval


def _with_perf_metrics(
    summary: LLMCallSummary,
    *,
    latency_ms: float,
    ttft_ms: float | None,
    stream_chunks: tuple[str, ...] | None = None,
) -> LLMCallSummary:
    clean_lat = round(latency_ms, 2) if (math.isfinite(latency_ms) and latency_ms >= 0.0) else None
    clean_ttft: float | None = None
    if ttft_ms is not None and math.isfinite(ttft_ms) and ttft_ms >= 0.0:
        capped = min(ttft_ms, clean_lat) if clean_lat is not None else ttft_ms
        clean_ttft = round(capped, 2)

    has_multi_chunk_decode = True if stream_chunks is None else len(stream_chunks) > 1

    tps: float | None = None
    out_tokens = summary.usage.output_tokens
    if out_tokens > 0 and clean_lat is not None:
        if has_multi_chunk_decode and clean_ttft is not None and (clean_lat - clean_ttft) >= 1.0:
            decode_s = (clean_lat - clean_ttft) / 1000.0
            tps = round(out_tokens / decode_s, 2)
        elif clean_lat > 0.0:
            tps = round(out_tokens / (clean_lat / 1000.0), 2)

    if clean_ttft == summary.ttft_ms and tps == summary.tokens_per_second:
        return summary
    return dataclasses.replace(summary, ttft_ms=clean_ttft, tokens_per_second=tps)


def replace_response(
    interaction: Interaction,
    *,
    status_code: int | None = None,
    body: Any = _UNSET,
    headers: dict[str, str] | None = None,
    stream_chunks: tuple[str, ...] | None = _UNSET,
    latency_ms: float | None = None,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> Interaction:
    """Return a copy of an Interaction with modified response fields for chaos/fault replay."""
    orig = interaction.response
    new_status = orig.status_code if status_code is None else int(status_code)
    new_headers = dict(orig.headers) if headers is None else dict(headers)
    new_latency = interaction.latency_ms if latency_ms is None else float(latency_ms)

    body_changed = body is not _UNSET
    chunks_changed = stream_chunks is not _UNSET

    if chunks_changed and stream_chunks is not None:
        chunks_tuple = tuple(stream_chunks)
        new_chunks: tuple[str, ...] | None = chunks_tuple
        new_body: Any = None
        new_encoding = "stream"
        new_delays = (
            orig.chunk_delays_ms[: len(chunks_tuple)]
            if (orig.chunk_delays_ms is not None and len(chunks_tuple) <= len(orig.chunk_delays_ms))
            else None
        )
    elif body_changed:
        new_chunks = None
        new_delays = None
        if isinstance(body, (bytes, bytearray, memoryview)):
            new_body, new_encoding = decode_body_with_encoding(bytes(body))
        elif body is None:
            new_body = None
            new_encoding = "empty"
        elif isinstance(body, (dict, list, int, float, bool)):
            new_body = body
            new_encoding = "json"
        else:
            new_body = body
            new_encoding = "text"
    else:
        new_chunks = orig.stream_chunks if stream_chunks is _UNSET else stream_chunks
        new_body = orig.body
        new_encoding = orig.body_encoding
        new_delays = orig.chunk_delays_ms if new_chunks is not None else None
        if new_chunks is None and new_encoding == "stream":
            new_encoding = "empty" if new_body is None else "text"

    new_resp = RecordedResponse(
        status_code=new_status,
        headers=new_headers,
        body=new_body,
        body_encoding=new_encoding,
        stream_chunks=new_chunks,
        chunk_delays_ms=new_delays,
    )
    if body_changed or chunks_changed:
        ct = ""
        for k, v in new_headers.items():
            if k.lower() == "content-type":
                ct = v
                break
        parsed_llm = parse_llm_interaction(
            url=interaction.request.url,
            request_body=interaction.request.body,
            response_body=new_body,
            custom_pricing=custom_pricing,
            stream_chunks=new_chunks,
            content_type=ct,
        )
        if new_chunks is not None and new_delays is not None:
            eff_ttft = compute_ttft_from_chunks(new_chunks, new_delays)
        elif new_chunks is not None and any(is_meaningful_stream_chunk(c) for c in new_chunks):
            eff_ttft = interaction.llm.ttft_ms
        else:
            eff_ttft = None
        new_llm = _with_perf_metrics(
            parsed_llm, latency_ms=new_latency, ttft_ms=eff_ttft, stream_chunks=new_chunks
        )
    elif latency_ms is not None:
        new_llm = _with_perf_metrics(
            interaction.llm,
            latency_ms=new_latency,
            ttft_ms=interaction.llm.ttft_ms,
            stream_chunks=new_chunks,
        )
    else:
        new_llm = interaction.llm

    return Interaction(
        request=interaction.request,
        response=new_resp,
        latency_ms=new_latency,
        llm=new_llm,
    )


# --- Global contextvars + ref-counted httpx dispatcher ---------------------

_active_session: contextvars.ContextVar[TapeSession | None] = contextvars.ContextVar(
    "rhinotape_active_session", default=None
)
_patch_lock = threading.Lock()
_patch_refcount = 0
_orig_sync_send: Any = httpx.Client.send
_orig_async_send: Any = httpx.AsyncClient.send


def _dispatched_sync_send(
    client: httpx.Client, request: httpx.Request, *args: Any, **kwargs: Any
) -> httpx.Response:
    with _patch_lock:
        orig = _orig_sync_send
    session = _active_session.get()
    if session is None:
        return orig(client, request, *args, **kwargs)  # type: ignore[no-any-return]
    stream = bool(kwargs.get("stream", False))
    return session.handle_sync(
        request,
        lambda req: orig(client, req, *args, **kwargs),
        stream=stream,
    )


async def _dispatched_async_send(
    client: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any
) -> httpx.Response:
    with _patch_lock:
        orig = _orig_async_send
    session = _active_session.get()
    if session is None:
        return await orig(client, request, *args, **kwargs)  # type: ignore[no-any-return]
    stream = bool(kwargs.get("stream", False))
    return await session.handle_async(
        request,
        lambda req: orig(client, req, *args, **kwargs),
        stream=stream,
    )


def _acquire_httpx_patch() -> None:
    global _patch_refcount, _orig_sync_send, _orig_async_send
    with _patch_lock:
        if _patch_refcount == 0:
            _orig_sync_send = httpx.Client.send
            _orig_async_send = httpx.AsyncClient.send
            httpx.Client.send = _dispatched_sync_send  # type: ignore[method-assign,assignment]
            httpx.AsyncClient.send = _dispatched_async_send  # type: ignore[method-assign,assignment]
        _patch_refcount += 1


def _release_httpx_patch() -> None:
    global _patch_refcount
    with _patch_lock:
        if _patch_refcount > 0:
            _patch_refcount -= 1
            if _patch_refcount == 0:
                httpx.Client.send = _orig_sync_send  # type: ignore[method-assign]
                httpx.AsyncClient.send = _orig_async_send  # type: ignore[method-assign]


# --- Streaming Content Decompression & ByteStream wrappers -----------------


class _SingleLayerDecoder:
    """Single-layer incremental decompressor with output cap and graceful error fallback."""

    def __init__(self, encoding: str, *, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._emitted_bytes = 0
        self._mode = "identity"
        self._zlib_obj: Any = None
        self._brotli_obj: Any = None
        self._zstd_obj: Any = None
        self._deflate_pending: bytearray | None = None

        if encoding in {"gzip", "x-gzip"}:
            self._mode = "zlib"
            self._zlib_obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            self._mode = "zlib"
            self._deflate_pending = bytearray()
        elif encoding == "br":
            import brotli  # type: ignore[import-not-found]

            self._mode = "brotli"
            self._brotli_obj = brotli.Decompressor()
        elif encoding == "zstd":
            import zstandard  # type: ignore[import-not-found]

            self._mode = "zstd"
            self._zstd_obj = zstandard.ZstdDecompressor().decompressobj()

    def _enforce_cap(self, count: int) -> None:
        self._emitted_bytes += count
        if self._emitted_bytes > self._max_bytes:
            raise TapeError(
                f"Decompressed stream exceeds maximum allowed size ({self._max_bytes} bytes)."
            )

    def _zlib_decompress_bounded(self, obj: Any, data: bytes) -> bytes:
        parts: list[bytes] = []
        buf = data
        while buf:
            allow = (self._max_bytes - self._emitted_bytes) + 1
            piece = bytes(obj.decompress(buf, allow))
            self._enforce_cap(len(piece))
            if piece:
                parts.append(piece)
            buf = obj.unconsumed_tail
        return b"".join(parts)

    def _init_deflate(self, data: bytes) -> bytes:
        self._deflate_pending = None
        saved_emitted = self._emitted_bytes
        try:
            obj = zlib.decompressobj(zlib.MAX_WBITS)
            out = self._zlib_decompress_bounded(obj, data)
            self._zlib_obj = obj
            return out
        except zlib.error:
            self._emitted_bytes = saved_emitted
        try:
            obj = zlib.decompressobj(-zlib.MAX_WBITS)
            out = self._zlib_decompress_bounded(obj, data)
            self._zlib_obj = obj
            return out
        except zlib.error:
            self._emitted_bytes = saved_emitted
            self._mode = "identity"
            self._zlib_obj = None
            self._enforce_cap(len(data))
            return data

    def decompress(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        if self._mode == "identity":
            self._enforce_cap(len(chunk))
            return chunk
        if self._mode == "zlib":
            if self._deflate_pending is not None:
                self._deflate_pending.extend(chunk)
                if len(self._deflate_pending) < 2:
                    return b""
                return self._init_deflate(bytes(self._deflate_pending))
            try:
                return self._zlib_decompress_bounded(self._zlib_obj, chunk)
            except (zlib.error, EOFError):
                self._mode = "identity"
                self._zlib_obj = None
                self._enforce_cap(len(chunk))
                return chunk
        if self._mode == "brotli":
            try:
                out = bytes(self._brotli_obj.process(chunk))
            except Exception as exc:
                if isinstance(exc, TapeError):
                    raise
                self._mode = "identity"
                self._brotli_obj = None
                self._enforce_cap(len(chunk))
                return chunk
            self._enforce_cap(len(out))
            return out
        if self._mode == "zstd":
            try:
                allow = (self._max_bytes - self._emitted_bytes) + 1
                out = bytes(self._zstd_obj.decompress(chunk, max_output_size=allow))
            except Exception as exc:
                if isinstance(exc, TapeError):
                    raise
                self._mode = "identity"
                self._zstd_obj = None
                self._enforce_cap(len(chunk))
                return chunk
            self._enforce_cap(len(out))
            return out
        self._enforce_cap(len(chunk))
        return chunk

    def flush(self) -> bytes:
        if self._mode == "zlib":
            if self._deflate_pending is not None:
                if not self._deflate_pending:
                    self._deflate_pending = None
                    return b""
                out = self._init_deflate(bytes(self._deflate_pending))
                if self._zlib_obj is not None:
                    try:
                        tail = bytes(self._zlib_obj.flush())
                    except (zlib.error, EOFError):
                        self._mode = "identity"
                        self._zlib_obj = None
                        return out
                    self._enforce_cap(len(tail))
                    return out + tail
                return out
            if self._zlib_obj is not None:
                try:
                    tail = bytes(self._zlib_obj.flush())
                except (zlib.error, EOFError):
                    self._mode = "identity"
                    self._zlib_obj = None
                    return b""
                self._enforce_cap(len(tail))
                return tail
            return b""
        if self._mode == "zstd" and self._zstd_obj is not None:
            try:
                tail = bytes(self._zstd_obj.flush())
            except Exception as exc:
                if isinstance(exc, TapeError):
                    raise
                self._mode = "identity"
                self._zstd_obj = None
                return b""
            self._enforce_cap(len(tail))
            return tail
        return b""


def _is_encoding_supported(enc: str) -> bool:
    if enc in {"gzip", "x-gzip", "deflate"}:
        return True
    if enc == "br":
        try:
            import brotli  # noqa: F401
        except ImportError:
            return False
        return True
    if enc == "zstd":
        try:
            import zstandard  # noqa: F401
        except ImportError:
            return False
        return True
    return False


class _StreamContentDecoder:
    """Incrementally decompresses gzip/deflate/br/zstd stream chunks for recording."""

    def __init__(self, content_encoding: str, *, max_bytes: int | None = None) -> None:
        limit = _cassette_mod.MAX_CASSETTE_BYTES if max_bytes is None else max_bytes
        self._max_bytes = limit
        self._identity_bytes = 0
        self._layers: list[_SingleLayerDecoder] = []
        raw_tokens = [t.strip().lower() for t in content_encoding.split(",") if t.strip()]
        for tok in reversed(raw_tokens):
            if tok == "identity":
                continue
            if not _is_encoding_supported(tok):
                break
            self._layers.append(_SingleLayerDecoder(tok, max_bytes=limit))

    def decompress(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        if not self._layers:
            self._identity_bytes += len(chunk)
            if self._identity_bytes > self._max_bytes:
                raise TapeError(
                    f"Decompressed stream exceeds maximum allowed size ({self._max_bytes} bytes)."
                )
            return chunk
        data = chunk
        for layer in self._layers:
            data = layer.decompress(data)
        return data

    def flush(self) -> bytes:
        if not self._layers:
            return b""
        carry = b""
        for layer in self._layers:
            piece = layer.decompress(carry) if carry else b""
            carry = piece + layer.flush()
        return carry


def _decode_stream_delta(
    decoded_bytes: bytes,
    *,
    eventstream_decoder: EventStreamIncrementalDecoder | None,
    utf8_decoder: codecs.IncrementalDecoder,
    final: bool = False,
) -> list[str]:
    if eventstream_decoder is not None:
        chunks = eventstream_decoder.feed(decoded_bytes) if decoded_bytes else []
        if final:
            eventstream_decoder.finish()
        return chunks
    text = utf8_decoder.decode(decoded_bytes, final=final)
    return [text] if text else []


def _classify_stream_content_type(content_type: str) -> tuple[bool, bool]:
    lower_ct = content_type.lower()
    is_eventstream = EVENTSTREAM_CONTENT_TYPE in lower_ct
    is_sse = (
        "text/event-stream" in lower_ct
        or "application/x-ndjson" in lower_ct
        or "application/ndjson" in lower_ct
        or is_eventstream
    )
    return is_sse, is_eventstream


def _streamed_json_object(content_type: str, chunks: list[str]) -> bytes | None:
    """Return a streamed (non-SSE) body as bytes if it is one JSON object, else None."""
    if "json" not in content_type.lower():
        return None
    text = "".join(chunks)
    try:
        if not isinstance(json.loads(text), dict):
            return None
    except (ValueError, RecursionError):
        return None
    return text.encode("utf-8")


class _ReplayByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Yields recorded SSE/stream chunks lazily for both sync and async httpx replay."""

    def __init__(
        self,
        chunks: Sequence[str | bytes],
        *,
        chunk_delay_s: float = 0.0,
        chunk_delays_s: tuple[float, ...] | None = None,
    ) -> None:
        self._chunks: tuple[str | bytes, ...] = tuple(chunks)
        self._chunk_delay_s = max(0.0, chunk_delay_s)
        self._chunk_delays_s = chunk_delays_s

    def __iter__(self) -> Iterator[bytes]:
        if self._chunk_delays_s is not None and len(self._chunk_delays_s) == len(self._chunks):
            for chunk, delay_s in zip(self._chunks, self._chunk_delays_s, strict=True):
                if delay_s > 0.0:
                    time.sleep(delay_s)
                yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")
            return
        for chunk in self._chunks:
            if self._chunk_delay_s > 0.0:
                time.sleep(self._chunk_delay_s)
            yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._chunk_delays_s is not None and len(self._chunk_delays_s) == len(self._chunks):
            for chunk, delay_s in zip(self._chunks, self._chunk_delays_s, strict=True):
                if delay_s > 0.0:
                    await asyncio.sleep(delay_s)
                yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")
            return
        for chunk in self._chunks:
            if self._chunk_delay_s > 0.0:
                await asyncio.sleep(self._chunk_delay_s)
            yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")


class _ReplayRawBytesStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Yields a single raw bytes buffer (used when a streamed response had a non-SSE error body)."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self) -> Iterator[bytes]:
        if self._data:
            yield self._data

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._data:
            yield self._data


class _RecordingSyncStream(httpx.SyncByteStream):
    """Wraps a live sync stream, decompressing & decoding incrementally and committing on EOF."""

    def __init__(
        self,
        upstream_stream: httpx.SyncByteStream,
        on_complete: Callable[[list[str], list[float], float | None], None],
        *,
        on_abort: Callable[[], None] | None = None,
        content_encoding: str = "",
        content_type: str = "",
        start_time: float | None = None,
    ) -> None:
        self._upstream = upstream_stream
        self._on_complete = on_complete
        self._on_abort = on_abort
        self._content_decoder = _StreamContentDecoder(content_encoding)
        self._eventstream_decoder = (
            EventStreamIncrementalDecoder()
            if EVENTSTREAM_CONTENT_TYPE in content_type.lower()
            else None
        )
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._start_time = time.perf_counter() if start_time is None else start_time
        self._last_ts = self._start_time
        self._chunks: list[str] = []
        self._chunk_delays_ms: list[float] = []
        self._ttft_ms: float | None = None
        self._reached_eof = False
        self._settled = False

    def _record_text_piece(self, text: str, now: float) -> None:
        delay_ms = max(0.0, (now - self._last_ts) * 1000.0)
        self._last_ts = now
        self._chunks.append(text)
        self._chunk_delays_ms.append(round(delay_ms, 2))
        if self._ttft_ms is None and is_meaningful_stream_chunk(text):
            self._ttft_ms = round(max(0.0, (now - self._start_time) * 1000.0), 2)

    def __iter__(self) -> Iterator[bytes]:
        try:
            for chunk in self._upstream:
                now = time.perf_counter()
                decoded_bytes = self._content_decoder.decompress(chunk)
                for text in _decode_stream_delta(
                    decoded_bytes,
                    eventstream_decoder=self._eventstream_decoder,
                    utf8_decoder=self._utf8_decoder,
                ):
                    self._record_text_piece(text, now)
                yield chunk
            flushed = self._content_decoder.flush()
            tail_now = time.perf_counter()
            for tail in _decode_stream_delta(
                flushed,
                eventstream_decoder=self._eventstream_decoder,
                utf8_decoder=self._utf8_decoder,
                final=True,
            ):
                self._record_text_piece(tail, tail_now)
            self._reached_eof = True
            self._commit()
        except BaseException:
            self._abort()
            raise

    def close(self) -> None:
        try:
            self._upstream.close()
        finally:
            if self._reached_eof:
                self._commit()
            else:
                self._abort()

    def _commit(self) -> None:
        if not self._settled:
            self._settled = True
            self._on_complete(self._chunks, self._chunk_delays_ms, self._ttft_ms)

    def _abort(self) -> None:
        if not self._settled:
            self._settled = True
            if self._on_abort is not None:
                self._on_abort()


class _RecordingAsyncStream(httpx.AsyncByteStream):
    """Wraps a live async stream, decompressing & decoding incrementally and committing on EOF."""

    def __init__(
        self,
        upstream_stream: httpx.AsyncByteStream,
        on_complete: Callable[[list[str], list[float], float | None], None],
        *,
        on_abort: Callable[[], None] | None = None,
        content_encoding: str = "",
        content_type: str = "",
        start_time: float | None = None,
    ) -> None:
        self._upstream = upstream_stream
        self._on_complete = on_complete
        self._on_abort = on_abort
        self._content_decoder = _StreamContentDecoder(content_encoding)
        self._eventstream_decoder = (
            EventStreamIncrementalDecoder()
            if EVENTSTREAM_CONTENT_TYPE in content_type.lower()
            else None
        )
        self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._start_time = time.perf_counter() if start_time is None else start_time
        self._last_ts = self._start_time
        self._chunks: list[str] = []
        self._chunk_delays_ms: list[float] = []
        self._ttft_ms: float | None = None
        self._reached_eof = False
        self._settled = False

    def _record_text_piece(self, text: str, now: float) -> None:
        delay_ms = max(0.0, (now - self._last_ts) * 1000.0)
        self._last_ts = now
        self._chunks.append(text)
        self._chunk_delays_ms.append(round(delay_ms, 2))
        if self._ttft_ms is None and is_meaningful_stream_chunk(text):
            self._ttft_ms = round(max(0.0, (now - self._start_time) * 1000.0), 2)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._upstream:
                now = time.perf_counter()
                decoded_bytes = self._content_decoder.decompress(chunk)
                for text in _decode_stream_delta(
                    decoded_bytes,
                    eventstream_decoder=self._eventstream_decoder,
                    utf8_decoder=self._utf8_decoder,
                ):
                    self._record_text_piece(text, now)
                yield chunk
            flushed = self._content_decoder.flush()
            tail_now = time.perf_counter()
            for tail in _decode_stream_delta(
                flushed,
                eventstream_decoder=self._eventstream_decoder,
                utf8_decoder=self._utf8_decoder,
                final=True,
            ):
                self._record_text_piece(tail, tail_now)
            self._reached_eof = True
            self._commit()
        except BaseException:
            self._abort()
            raise

    async def aclose(self) -> None:
        try:
            await self._upstream.aclose()
        finally:
            if self._reached_eof:
                self._commit()
            else:
                self._abort()

    def _commit(self) -> None:
        if not self._settled:
            self._settled = True
            self._on_complete(self._chunks, self._chunk_delays_ms, self._ttft_ms)

    def _abort(self) -> None:
        if not self._settled:
            self._settled = True
            if self._on_abort is not None:
                self._on_abort()


# --- TapeSession -----------------------------------------------------------


class TapeSession:
    """Active recording/replaying session with LLM-aware inspection and assertions."""

    def __init__(
        self,
        cassette_path: str | Path,
        *,
        mode: TapeMode | str = TapeMode.ONCE,
        custom_pricing: dict[str, ModelPrice] | None = None,
        extra_sensitive_headers: Iterable[str] = (),
        extra_sensitive_query_params: Iterable[str] = (),
        ignore_hosts: Iterable[str] = (),
        ignore_localhost: bool = False,
        ignore_request: Callable[[httpx.Request], bool] | None = None,
        ignore_fields: Iterable[str] = (),
        ignore_query_params: Iterable[str] = (),
        ignore_json_array_order: Iterable[str] = (),
        redact_fields: Iterable[str] = (),
        redact_patterns: Iterable[str | re.Pattern[str]] = (),
        redact_pii: bool | str | Iterable[str] = False,
        redact_url_patterns: Iterable[str | re.Pattern[str]] = (),
        scrub_body: Callable[[Any], Any] | None = None,
        match_on: Iterable[str] = DEFAULT_MATCH_ON,
        match_headers: Iterable[str] = (),
        custom_matcher: Callable[[RecordedRequest, RecordedRequest], bool] | None = None,
        on_replay: Callable[[Interaction, int], Interaction | None] | None = None,
        on_record: Callable[[Interaction], Interaction | None] | None = None,
        on_interaction: Callable[[Interaction, bool], None] | None = None,
        metadata: dict[str, Any] | None = None,
        store: CassetteStore | None = None,
        max_interactions: int | None = None,
        max_cost_usd: float | None = None,
        replay_latency_scale: float = 0.0,
        allow_playback_repeats: bool = False,
        save_on_error: bool = False,
        heal: bool = False,
        heal_matcher: Callable[[RecordedRequest, RecordedRequest], bool] | None = None,
        fork_at: int | None = None,
        fork_output: str | Path | None = None,
        encryption_key: str | bytes | None = None,
        signing_key: str | bytes | None = None,
        patch_httpx: bool = True,
        patch_requests: bool = True,
        patch_aiohttp: bool = True,
        patch_urllib: bool = False,
        patch_botocore: bool = False,
    ) -> None:
        if (
            isinstance(replay_latency_scale, bool)
            or not math.isfinite(replay_latency_scale)
            or replay_latency_scale < 0.0
        ):
            raise ValueError("replay_latency_scale must be a finite number >= 0.0")
        if max_interactions is not None and (
            isinstance(max_interactions, bool) or max_interactions < 0
        ):
            raise ValueError("max_interactions must be >= 0")
        if max_cost_usd is not None and (
            isinstance(max_cost_usd, bool) or not math.isfinite(max_cost_usd) or max_cost_usd < 0.0
        ):
            raise ValueError("max_cost_usd must be a finite number >= 0.0")
        coerced_mode = TapeMode.coerce(mode)
        if fork_output is not None and fork_at is None:
            raise ValueError("fork_output requires fork_at to be set")
        checked_fork_at: int | None = None
        if fork_at is not None:
            checked_fork_at = _validate_fork_at(fork_at)
            if coerced_mode in {TapeMode.REPLAY, TapeMode.NONE}:
                raise ValueError(
                    f"fork_at cannot be used with mode={coerced_mode.value!r}; "
                    "expected 'once', 'record', or 'new_episodes'"
                )
        checked_fork_output: Path | None = None
        checked_fork_output_key: str | None = None
        if fork_output is not None:
            if store is not None:
                raw_out_key = str(fork_output)
                if not raw_out_key.strip() or Path(raw_out_key).name in {"", ".", ".."}:
                    raise ValueError("fork_output must be a non-empty store key")
                resolve_fn = getattr(store, "_resolve_key", None)
                if callable(resolve_fn):
                    resolve_fn(raw_out_key)
                checked_fork_output = Path(raw_out_key)
                checked_fork_output_key = raw_out_key
            else:
                checked_fork_output = _validate_fork_output_path(fork_output)
                checked_fork_output_key = str(fork_output)
        self.cassette_path = Path(cassette_path)
        self.mode = coerced_mode
        self.fork_at: int | None = checked_fork_at
        self.fork_output: Path | None = checked_fork_output
        self._fork_output_key: str | None = checked_fork_output_key
        self.custom_pricing = custom_pricing
        self.extra_sensitive_headers = tuple(extra_sensitive_headers)
        self._compiled_sensitive_headers = compile_sensitive_headers(self.extra_sensitive_headers)
        self.extra_sensitive_query_params = tuple(extra_sensitive_query_params)
        self.ignore_hosts = tuple(h.lower() for h in ignore_hosts)
        self.ignore_localhost = ignore_localhost
        self.ignore_request = ignore_request
        self.ignore_fields = tuple(ignore_fields)
        self.ignore_query_params = tuple(ignore_query_params)
        self.ignore_json_array_order = tuple(ignore_json_array_order)
        self.redact_fields = tuple(redact_fields)
        self.redact_patterns = tuple(redact_patterns)
        self.redact_pii = redact_pii
        self.redact_url_patterns = tuple(redact_url_patterns)
        self._compiled_url_patterns = compile_patterns(self.redact_url_patterns)
        self._compiled_redact_patterns = (
            *compile_patterns(self.redact_patterns),
            *resolve_pii_patterns(redact_pii),
        )
        self._has_body_redaction = bool(
            self.redact_fields or self._compiled_redact_patterns or scrub_body is not None
        )
        self.scrub_body = scrub_body
        self.match_on = validate_match_on(match_on)
        self.match_headers = tuple(h.lower().strip() for h in match_headers if h.strip())
        self.custom_matcher = custom_matcher
        self.on_replay = on_replay
        self.on_record = on_record
        self.on_interaction = on_interaction
        self.metadata: dict[str, Any] = copy.deepcopy(metadata) if metadata else {}
        self.store = store
        self._store_key = str(cassette_path)
        self.max_interactions = max_interactions
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self.replay_latency_scale = float(replay_latency_scale)
        self.allow_playback_repeats = allow_playback_repeats
        self.save_on_error = save_on_error
        self.heal = bool(heal)
        self.heal_matcher = heal_matcher
        self.encryption_key = encryption_key
        self.signing_key = signing_key
        self.patch_httpx = patch_httpx
        self.patch_requests = patch_requests
        self.patch_aiohttp = patch_aiohttp
        self.patch_urllib = patch_urllib
        self.patch_botocore = patch_botocore

        self._lock = threading.Lock()
        self._interactions: list[Interaction] = []
        self._recorded: list[Interaction] = []
        self._inflight_recordings = 0
        self._existing_interactions: list[Interaction] = []
        self._existing_metadata: dict[str, Any] = {}
        self._replay_queues: dict[str, deque[tuple[int, Interaction]]] = defaultdict(deque)
        self._queue_by_orig_idx: dict[int, deque[tuple[int, Interaction]]] = {}
        self._in_queue_indices: set[int] = set()
        self._heal_route_cache: dict[int, tuple[str, str]] = {}
        self._heal_primary_cache: dict[int, Any] = {}
        self._heal_secondary_cache: dict[int, list[str] | None] = {}
        self._custom_replay_list: list[tuple[int, Interaction]] = []
        self._total_loaded_count = 0
        self._consumed_indices: set[int] = set()
        self._replay_call_seq = 0
        self._known_fingerprints: dict[str, int] = {}
        self._all_loaded_requests: list[RecordedRequest] = []
        self._loaded_cassette_interactions: list[Interaction] = []
        self._healed_updates: dict[int, Interaction] = {}
        self._fork_slot_seq = 0
        self._fork_prefix_slots: dict[int, Interaction] = {}
        self._is_replaying = False
        self._is_recording = False
        self._active = False
        self._ctx_token: contextvars.Token[TapeSession | None] | None = None
        self._patch_acquired = False
        self._requests_patch_acquired = False
        self._aiohttp_patch_acquired = False
        self._urllib_patch_acquired = False
        self._botocore_patch_acquired = False
        self._instrumented_handles: list[Any] = []

    # --- Lifecycle ---------------------------------------------------------

    def _prepare(self) -> None:
        with self._lock:
            if self._active:
                raise TapeError(
                    "TapeSession is already active and cannot be re-entered concurrently."
                )
            self._active = True
            self._interactions.clear()
            self._recorded.clear()
            self._inflight_recordings = 0
            self._existing_interactions.clear()
            self._existing_metadata.clear()
            self._replay_queues.clear()
            self._queue_by_orig_idx.clear()
            self._in_queue_indices.clear()
            self._heal_route_cache.clear()
            self._heal_primary_cache.clear()
            self._heal_secondary_cache.clear()
            self._custom_replay_list.clear()
            self._total_loaded_count = 0
            self._consumed_indices.clear()
            self._replay_call_seq = 0
            self._known_fingerprints.clear()
            self._all_loaded_requests.clear()
            self._loaded_cassette_interactions.clear()
            self._healed_updates.clear()
            self._fork_slot_seq = 0
            self._fork_prefix_slots.clear()

        try:
            if self.mode is TapeMode.NONE:
                self._is_replaying = False
                self._is_recording = False
                return

            if self.fork_at is not None:
                cassette = self._load_cassette()
                _validate_fork_at(self.fork_at, max_len=len(cassette.interactions))
                prefix_cassette = Cassette(
                    path=cassette.path,
                    interactions=copy.deepcopy(cassette.interactions[: self.fork_at]),
                    recorded_at=cassette.recorded_at,
                    metadata=copy.deepcopy(cassette.metadata),
                )
                self._load_replay_queues(prefix_cassette)
                self._existing_metadata = copy.deepcopy(cassette.metadata)
                self._is_replaying = self.fork_at > 0
                self._is_recording = True
                return

            if self.mode is TapeMode.REPLAY:
                cassette = self._load_cassette()
                self._load_replay_queues(cassette)
                self._existing_metadata = dict(cassette.metadata)
                self._is_replaying = True
                self._is_recording = False
            elif self.mode is TapeMode.RECORD:
                self._is_replaying = False
                self._is_recording = True
            elif self.mode is TapeMode.ONCE:
                if self._cassette_exists():
                    cassette = self._load_cassette()
                    self._load_replay_queues(cassette)
                    self._existing_metadata = dict(cassette.metadata)
                    self._is_replaying = True
                    self._is_recording = False
                else:
                    self._is_replaying = False
                    self._is_recording = True
            elif self.mode is TapeMode.NEW_EPISODES:
                if self._cassette_exists():
                    cassette = self._load_cassette()
                    self._load_replay_queues(cassette)
                    self._existing_interactions = list(cassette.interactions)
                    self._existing_metadata = dict(cassette.metadata)
                    self._is_replaying = True
                    self._is_recording = True
                else:
                    self._is_replaying = False
                    self._is_recording = True
        except Exception:
            with self._lock:
                self._active = False
            raise

    def _cassette_exists(self) -> bool:
        if self.store is not None:
            return self.store.exists(self._store_key)
        return self.cassette_path.exists()

    def _load_cassette(self) -> Cassette:
        if self.store is not None:
            return self.store.load(self._store_key)
        return Cassette.load(self.cassette_path, encryption_key=self.encryption_key)

    def _save_cassette(self, cassette: Cassette) -> None:
        if self.store is not None:
            self.store.save(self._store_key, cassette)
        else:
            cassette.save(encryption_key=self.encryption_key)

    def _load_replay_queues(self, cassette: Cassette) -> None:
        with self._lock:
            self._total_loaded_count = len(cassette.interactions)
            self._loaded_cassette_interactions = list(cassette.interactions)
            for idx, interaction in enumerate(cassette.interactions):
                fp = fingerprint_request(
                    interaction.request.method,
                    interaction.request.url,
                    interaction.request.body,
                    headers=interaction.request.headers,
                    ignore_fields=self.ignore_fields,
                    ignore_query_params=self.ignore_query_params,
                    ignore_json_array_order=self.ignore_json_array_order,
                    match_on=self.match_on,
                    match_headers=self.match_headers,
                )
                q = self._replay_queues[fp]
                q.append((idx, interaction))
                self._queue_by_orig_idx[idx] = q
                self._in_queue_indices.add(idx)
                self._custom_replay_list.append((idx, interaction))
                self._known_fingerprints[fp] = self._known_fingerprints.get(fp, 0) + 1
                self._all_loaded_requests.append(interaction.request)

    def _install_httpx_patch(self) -> None:
        if self.mode is TapeMode.NONE or (
            not self.patch_httpx
            and not self.patch_requests
            and not self.patch_aiohttp
            and not self.patch_urllib
            and not self.patch_botocore
        ):
            return
        self._ctx_token = _active_session.set(self)
        try:
            if self.patch_httpx:
                _acquire_httpx_patch()
                self._patch_acquired = True
            if self.patch_requests:
                self._requests_patch_acquired = acquire_requests_patch(_active_session.get)
            if self.patch_aiohttp:
                self._aiohttp_patch_acquired = acquire_aiohttp_patch(_active_session.get)
            if self.patch_urllib:
                from rhinotape.urllib_adapter import acquire_urllib_patch

                self._urllib_patch_acquired = acquire_urllib_patch(_active_session.get)
            if self.patch_botocore:
                from rhinotape.bedrock_adapter import acquire_botocore_patch

                self._botocore_patch_acquired = acquire_botocore_patch(_active_session.get)
        except Exception:
            self._uninstall_httpx_patch()
            raise

    def _uninstall_httpx_patch(self) -> None:
        try:
            if self._patch_acquired:
                _release_httpx_patch()
                self._patch_acquired = False
        finally:
            try:
                if self._requests_patch_acquired:
                    release_requests_patch()
                    self._requests_patch_acquired = False
            finally:
                try:
                    if self._aiohttp_patch_acquired:
                        release_aiohttp_patch()
                        self._aiohttp_patch_acquired = False
                finally:
                    try:
                        if self._urllib_patch_acquired:
                            from rhinotape.urllib_adapter import release_urllib_patch

                            release_urllib_patch()
                            self._urllib_patch_acquired = False
                    finally:
                        try:
                            if self._botocore_patch_acquired:
                                from rhinotape.bedrock_adapter import release_botocore_patch

                                release_botocore_patch()
                                self._botocore_patch_acquired = False
                        finally:
                            if self._ctx_token is not None:
                                try:
                                    _active_session.reset(self._ctx_token)
                                except ValueError:
                                    pass
                                self._ctx_token = None

    def _is_in_place_fork(self) -> bool:
        if self.fork_at is None:
            return False
        if self.store is not None:
            if self._fork_output_key is None or self._fork_output_key == self._store_key:
                return True
            resolve_fn = getattr(self.store, "_resolve_key", None)
            if callable(resolve_fn):
                return bool(resolve_fn(self._fork_output_key) == resolve_fn(self._store_key))
            return False
        if self.fork_output is None:
            return True
        return self.fork_output.resolve() == self.cassette_path.resolve()

    def _build_cassette_for_save(
        self, target: Path
    ) -> tuple[Cassette, list[Interaction], list[Interaction]]:
        with self._lock:
            recorded_copy = list(self._recorded)
            existing_copy = list(self._existing_interactions)
            existing_meta_copy = copy.deepcopy(self._existing_metadata)
            prefix_copy = [self._fork_prefix_slots[k] for k in sorted(self._fork_prefix_slots)]

        if self.fork_at is not None:
            combined = [*prefix_copy, *recorded_copy]
            source_ref = self._store_key if self.store is not None else str(self.cassette_path)
            merged_meta: dict[str, Any] = {
                **existing_meta_copy,
                **copy.deepcopy(self.metadata),
                "forked_from": {"source": source_ref, "fork_at": self.fork_at},
                "rhinotape_version": __version__,
            }
        elif self.mode is TapeMode.NEW_EPISODES:
            combined = [*existing_copy, *recorded_copy]
            merged_meta = {
                **existing_meta_copy,
                **copy.deepcopy(self.metadata),
                "rhinotape_version": __version__,
            }
        else:
            combined = recorded_copy if self._is_recording else list(self.interactions)
            merged_meta = {**copy.deepcopy(self.metadata), "rhinotape_version": __version__}

        cassette = Cassette(path=target, interactions=combined, metadata=merged_meta)
        if self.signing_key is not None:
            cassette.sign(self.signing_key)
        return (
            cassette,
            prefix_copy,
            recorded_copy,
        )

    def _finalize(self, *, exc_occurred: bool = False) -> None:
        try:
            try:
                self._uninstall_httpx_patch()
            finally:
                with self._lock:
                    handles = list(self._instrumented_handles)
                    self._instrumented_handles.clear()
                for handle in reversed(handles):
                    handle.restore()
        finally:
            with self._lock:
                self._active = False
                self._inflight_recordings = 0

        if not self._is_recording:
            if not exc_occurred:
                with self._lock:
                    healed_map = dict(self._healed_updates)
                    loaded_list = list(self._loaded_cassette_interactions)
                    meta_copy = copy.deepcopy(self._existing_metadata)
                if healed_map and loaded_list:
                    merged_healed = [
                        healed_map.get(idx, inter) for idx, inter in enumerate(loaded_list)
                    ]
                    healed_cassette = Cassette(
                        path=self.cassette_path,
                        interactions=merged_healed,
                        metadata={**meta_copy, "rhinotape_version": __version__},
                    )
                    if self.signing_key is not None:
                        healed_cassette.sign(self.signing_key)
                    if self.store is not None:
                        self.store.save(self._store_key, healed_cassette)
                    else:
                        healed_cassette.save(encryption_key=self.encryption_key)
            return
        if exc_occurred and not self.save_on_error:
            return
        default_target = (
            self.fork_output
            if (self.fork_at is not None and self.fork_output is not None)
            else self.cassette_path
        )
        cassette, prefix_copy, recorded_copy = self._build_cassette_for_save(default_target)
        if self.fork_at is not None:
            if self._is_in_place_fork():
                if exc_occurred:
                    should_save = bool(recorded_copy)
                else:
                    should_save = len(prefix_copy) >= self.fork_at or bool(recorded_copy)
            else:
                should_save = not exc_occurred or bool(prefix_copy or recorded_copy)
        else:
            should_save = bool(recorded_copy) or (self.mode is TapeMode.RECORD and not exc_occurred)
        if should_save:
            if self.store is not None:
                dest_key = (
                    self._fork_output_key
                    if (self.fork_at is not None and self._fork_output_key is not None)
                    else self._store_key
                )
                self.store.save(dest_key, cassette)
            elif self.mode is TapeMode.NEW_EPISODES and recorded_copy and self.fork_at is None:
                with advisory_file_lock(default_target):
                    if default_target.exists():
                        try:
                            disk_cassette = Cassette.load(
                                default_target, encryption_key=self.encryption_key
                            )
                        except TapeError:
                            disk_cassette = None
                        if disk_cassette is not None:
                            base_count = len(self._existing_interactions)
                            if len(disk_cassette.interactions) > base_count:
                                disk_extra = disk_cassette.interactions[base_count:]
                                merged_meta = {
                                    **disk_cassette.metadata,
                                    **copy.deepcopy(self.metadata),
                                    "rhinotape_version": __version__,
                                }
                                cassette = Cassette(
                                    path=default_target,
                                    interactions=[
                                        *self._existing_interactions,
                                        *disk_extra,
                                        *recorded_copy,
                                    ],
                                    metadata=merged_meta,
                                )
                                if self.signing_key is not None:
                                    cassette.sign(self.signing_key)
                    cassette.save(encryption_key=self.encryption_key)
            else:
                cassette.save(encryption_key=self.encryption_key)

    def save(self, path: str | Path | None = None) -> Path:
        """Explicitly flush recorded interactions to disk or store (default: self.cassette_path)."""
        default_target = (
            self.fork_output
            if (self.fork_at is not None and self.fork_output is not None)
            else self.cassette_path
        )
        target = Path(path) if path is not None else default_target
        cassette, _, _ = self._build_cassette_for_save(target)
        if path is None and self.store is not None:
            dest_key = (
                self._fork_output_key
                if (self.fork_at is not None and self._fork_output_key is not None)
                else self._store_key
            )
            self.store.save(dest_key, cassette)
        else:
            cassette.save(encryption_key=self.encryption_key)
        return target

    def discard_recording(self) -> None:
        """Clear any buffered interactions/heals and skip saving on session exit."""
        with self._lock:
            self._recorded.clear()
            self._healed_updates.clear()
            self._is_recording = False

    def __enter__(self) -> TapeSession:
        self._prepare()
        try:
            self._install_httpx_patch()
        except Exception:
            with self._lock:
                self._active = False
            raise
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._finalize(exc_occurred=exc_type is not None)

    async def __aenter__(self) -> TapeSession:
        self._prepare()
        try:
            self._install_httpx_patch()
        except Exception:
            with self._lock:
                self._active = False
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._finalize(exc_occurred=exc_type is not None)

    # --- Filtering & Matching ----------------------------------------------

    def _should_ignore_url(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        if self.ignore_localhost and host in _LOCALHOST_HOSTS:
            return True
        if any(fnmatch.fnmatch(host, pattern) for pattern in self.ignore_hosts):
            return True
        return False

    def _should_ignore(self, request: httpx.Request) -> bool:
        host = (request.url.host or "").lower()
        if self.ignore_localhost and host in _LOCALHOST_HOSTS:
            return True
        if any(fnmatch.fnmatch(host, pattern) for pattern in self.ignore_hosts):
            return True
        if self.ignore_request is not None and self.ignore_request(request):
            return True
        return False

    def _build_recorded_request_parts(
        self,
        *,
        method: str,
        url: str,
        headers: Iterable[tuple[str, str]],
        body_bytes: bytes,
    ) -> RecordedRequest:
        clean_url = scrub_url(
            url,
            self.extra_sensitive_query_params,
            redact_url_patterns=self._compiled_url_patterns,
        )
        clean_headers = scrub_headers(headers, compiled=self._compiled_sensitive_headers)
        decoded_body, body_encoding = decode_body_with_encoding(body_bytes)
        if self._has_body_redaction and body_encoding not in {"base64", "empty"}:
            decoded_body = redact_body(
                decoded_body,
                redact_fields=self.redact_fields,
                redact_patterns=self._compiled_redact_patterns,
                scrub_body=self.scrub_body,
            )
        fp = fingerprint_request(
            method,
            clean_url,
            decoded_body,
            headers=clean_headers,
            ignore_fields=self.ignore_fields,
            ignore_query_params=self.ignore_query_params,
            ignore_json_array_order=self.ignore_json_array_order,
            match_on=self.match_on,
            match_headers=self.match_headers,
        )
        return RecordedRequest(
            method=method.upper(),
            url=clean_url,
            headers=clean_headers,
            body=decoded_body,
            fingerprint=fp,
            body_encoding=body_encoding,
        )

    def _build_recorded_request(self, request: httpx.Request, body_bytes: bytes) -> RecordedRequest:
        return self._build_recorded_request_parts(
            method=request.method,
            url=str(request.url),
            headers=request.headers.items(),
            body_bytes=body_bytes,
        )

    def _pop_replay_or_fork_slot(
        self,
        recorded_req: RecordedRequest,
        *,
        acquire_slot: bool,
    ) -> tuple[Interaction | None, bool]:
        repeat_allowed = self.allow_playback_repeats and self.fork_at is None
        on_replay_cb = self.on_replay
        custom_pos: int | None = None
        popped_from_custom = False
        target_queue: deque[tuple[int, Interaction]] | None = None
        popped_from_queue = False
        healed_pair: tuple[int, Interaction] | None = None
        fork_slot_id: int | None = None

        with self._lock:
            if self.fork_at is not None and len(self._fork_prefix_slots) >= self.fork_at:
                self._check_recording_guardrails_locked(include_inflight=True)
                if acquire_slot and self._is_recording:
                    self._inflight_recordings += 1
                    return None, True
                return None, False

            if self.custom_matcher is not None:
                matched_pair: tuple[int, Interaction] | None = None
                for pos, (candidate_idx, candidate) in enumerate(self._custom_replay_list):
                    if self.custom_matcher(candidate.request, recorded_req):
                        has_later_match = repeat_allowed and any(
                            self.custom_matcher(later.request, recorded_req)
                            for _, later in self._custom_replay_list[pos + 1 :]
                        )
                        if repeat_allowed and not has_later_match:
                            matched_pair = (candidate_idx, candidate)
                        else:
                            custom_pos = pos
                            popped_from_custom = True
                            matched_pair = self._custom_replay_list.pop(pos)
                        break
                if matched_pair is None:
                    closest = find_closest_request(
                        recorded_req,
                        self._all_loaded_requests,
                        ignore_fields=self.ignore_fields,
                        ignore_query_params=self.ignore_query_params,
                    )
                    diff_text = format_request_diff(
                        recorded_req,
                        self._all_loaded_requests,
                        ignore_fields=self.ignore_fields,
                        ignore_query_params=self.ignore_query_params,
                        closest=closest,
                    )
                    raise UnmatchedRequestError(
                        f"No recorded interaction matched custom_matcher for "
                        f"{recorded_req.method} {recorded_req.url} in cassette "
                        f"{self.cassette_path}.\nClosest recorded request diff:\n{diff_text}",
                        incoming=recorded_req,
                        closest=closest,
                        diff_text=diff_text,
                    )
                orig_idx, orig_interaction = matched_pair
            else:
                queue = self._replay_queues.get(recorded_req.fingerprint)
                if (
                    not queue
                    and self.heal
                    and recorded_req.fingerprint not in self._known_fingerprints
                ):
                    from rhinotape.heal import find_heal_candidate

                    unconsumed = [
                        (idx, self._loaded_cassette_interactions[idx])
                        for idx in range(self._total_loaded_count)
                        if idx in self._in_queue_indices and idx not in self._consumed_indices
                    ]
                    healed_pair = find_heal_candidate(
                        recorded_req,
                        unconsumed,
                        matcher=self.heal_matcher,
                        _route_cache=self._heal_route_cache,
                        _primary_cache=self._heal_primary_cache,
                        _secondary_cache=self._heal_secondary_cache,
                    )
                    if healed_pair is not None:
                        h_idx, h_orig = healed_pair
                        cand_q = self._queue_by_orig_idx.get(h_idx)
                        if cand_q is not None:
                            for q_pos, (q_idx, _) in enumerate(cand_q):
                                if q_idx == h_idx:
                                    del cand_q[q_pos]
                                    self._in_queue_indices.discard(h_idx)
                                    popped_from_queue = True
                                    target_queue = cand_q
                                    break
                        healed_inter = Interaction(
                            request=recorded_req,
                            response=h_orig.response,
                            latency_ms=h_orig.latency_ms,
                            llm=h_orig.llm,
                        )
                        self._healed_updates[h_idx] = healed_inter
                        orig_idx, orig_interaction = h_idx, healed_inter
                if healed_pair is not None:
                    pass
                else:
                    if not queue:
                        if recorded_req.fingerprint in self._known_fingerprints:
                            total = self._known_fingerprints[recorded_req.fingerprint]
                            raise UnmatchedRequestError(
                                f"Replay queue exhausted for {recorded_req.method} "
                                f"{recorded_req.url}: cassette {self.cassette_path} only "
                                f"recorded {total} matching call(s), but code made call "
                                f"#{total + 1}. Pass allow_playback_repeats=True if repeated "
                                "identical calls are expected.",
                                incoming=recorded_req,
                            )
                        closest = find_closest_request(
                            recorded_req,
                            self._all_loaded_requests,
                            ignore_fields=self.ignore_fields,
                            ignore_query_params=self.ignore_query_params,
                        )
                        diff_text = format_request_diff(
                            recorded_req,
                            self._all_loaded_requests,
                            ignore_fields=self.ignore_fields,
                            ignore_query_params=self.ignore_query_params,
                            closest=closest,
                        )
                        raise UnmatchedRequestError(
                            f"No recorded interaction matches {recorded_req.method} "
                            f"{recorded_req.url} (fingerprint={recorded_req.fingerprint}) in "
                            f"cassette {self.cassette_path}.\nClosest recorded request "
                            f"diff:\n{diff_text}",
                            incoming=recorded_req,
                            closest=closest,
                            diff_text=diff_text,
                        )

                    if repeat_allowed and len(queue) == 1:
                        orig_idx, orig_interaction = queue[0]
                    else:
                        target_queue = queue
                        popped_from_queue = True
                        orig_idx, orig_interaction = queue.popleft()
                        self._in_queue_indices.discard(orig_idx)

            was_already_consumed = orig_idx in self._consumed_indices
            self._consumed_indices.add(orig_idx)
            call_idx = self._replay_call_seq
            self._replay_call_seq += 1
            if (
                isinstance(recorded_req.body, dict)
                and recorded_req.body.get("jsonrpc") == "2.0"
                and "id" in recorded_req.body
                and isinstance(orig_interaction.request.body, dict)
                and orig_interaction.request.body.get("jsonrpc") == "2.0"
                and recorded_req.body.get("id") != orig_interaction.request.body.get("id")
            ):
                from rhinotape.mcp import rewrite_mcp_interaction_id

                orig_interaction = rewrite_mcp_interaction_id(
                    orig_interaction, recorded_req.body["id"]
                )
            if self.fork_at is not None:
                fork_slot_id = self._fork_slot_seq
                self._fork_slot_seq += 1
                self._fork_prefix_slots[fork_slot_id] = orig_interaction
                self._is_replaying = len(self._fork_prefix_slots) < self.fork_at

            if on_replay_cb is None:
                self._interactions.append(orig_interaction)

        if on_replay_cb is None:
            if self.on_interaction is not None:
                self.on_interaction(orig_interaction, False)
            return orig_interaction, False

        interaction = copy.deepcopy(orig_interaction)
        try:
            transformed = on_replay_cb(interaction, call_idx)
            if transformed is not None:
                if not isinstance(transformed, Interaction):
                    raise TypeError(
                        f"on_replay callback must return Interaction or None, "
                        f"got {type(transformed).__name__}"
                    )
                interaction = transformed
        except BaseException:
            with self._lock:
                if popped_from_custom and custom_pos is not None:
                    insert_at = min(custom_pos, len(self._custom_replay_list))
                    self._custom_replay_list.insert(insert_at, (orig_idx, orig_interaction))
                elif popped_from_queue and target_queue is not None:
                    restore_pair = (
                        healed_pair if healed_pair is not None else (orig_idx, orig_interaction)
                    )
                    target_queue.appendleft(restore_pair)
                    self._in_queue_indices.add(restore_pair[0])
                    if healed_pair is not None:
                        self._healed_updates.pop(orig_idx, None)
                if not was_already_consumed:
                    self._consumed_indices.discard(orig_idx)
                if fork_slot_id is not None and self.fork_at is not None:
                    self._fork_prefix_slots.pop(fork_slot_id, None)
                    self._is_replaying = len(self._fork_prefix_slots) < self.fork_at
            raise

        with self._lock:
            self._interactions.append(interaction)
            if fork_slot_id is not None:
                self._fork_prefix_slots[fork_slot_id] = interaction
        if self.on_interaction is not None:
            self.on_interaction(interaction, False)
        return interaction, False

    def _pop_replay_interaction(self, recorded_req: RecordedRequest) -> Interaction:
        matched, _ = self._pop_replay_or_fork_slot(recorded_req, acquire_slot=False)
        if matched is None:
            raise UnmatchedRequestError(
                f"Replay prefix already exhausted at fork_at={self.fork_at} for "
                f"{recorded_req.method} {recorded_req.url}.",
                incoming=recorded_req,
            )
        return matched

    def _check_recording_guardrails_locked(self, *, include_inflight: bool = True) -> None:
        recorded_count = len(self._recorded)
        active_count = recorded_count + (self._inflight_recordings if include_inflight else 0)
        if self.max_interactions is not None and active_count >= self.max_interactions:
            raise TapeAssertionError(
                f"Live recording guardrail tripped: reached max_interactions="
                f"{self.max_interactions}."
            )
        if self.max_cost_usd is not None:
            if (
                isinstance(self.max_cost_usd, bool)
                or not math.isfinite(self.max_cost_usd)
                or self.max_cost_usd < 0.0
            ):
                raise ValueError("max_cost_usd must be a finite number >= 0.0")
            if any(not math.isfinite(i.llm.estimated_cost_usd) for i in self._recorded):
                raise TapeAssertionError(
                    "Live cost circuit-breaker tripped: observed non-finite recorded cost."
                )
            recorded_cost = sum(i.llm.estimated_cost_usd for i in self._recorded)
            if not math.isfinite(recorded_cost) or (
                (self.max_cost_usd == 0.0 and recorded_count > 0)
                or (recorded_cost > 0.0 and round(recorded_cost, 8) >= self.max_cost_usd)
            ):
                raise TapeAssertionError(
                    f"Live cost circuit-breaker tripped: recorded ${recorded_cost:.6f} "
                    f"(limit: max_cost_usd=${self.max_cost_usd:.6f})."
                )

    def _check_recording_guardrails(self) -> None:
        if self.max_interactions is not None or self.max_cost_usd is not None:
            with self._lock:
                self._check_recording_guardrails_locked(include_inflight=True)

    def _acquire_recording_slot(self) -> bool:
        """Atomically check recording guardrails and reserve one in-flight recording slot."""
        if not self._is_recording:
            return False
        with self._lock:
            self._check_recording_guardrails_locked(include_inflight=True)
            self._inflight_recordings += 1
            return True

    def _release_recording_slot(self) -> None:
        """Release a reserved in-flight recording slot without recording an interaction."""
        with self._lock:
            if self._inflight_recordings > 0:
                self._inflight_recordings -= 1

    def _match_or_acquire_slot(
        self, recorded_req: RecordedRequest
    ) -> tuple[Interaction | None, bool]:
        """Match replay queue or atomically acquire a live recording slot."""
        if self.fork_at is not None:
            return self._pop_replay_or_fork_slot(recorded_req, acquire_slot=True)
        if not self._is_replaying:
            return None, self._acquire_recording_slot()
        if self._is_recording:
            try:
                return self._pop_replay_interaction(recorded_req), False
            except UnmatchedRequestError:
                return None, self._acquire_recording_slot()
        return self._pop_replay_interaction(recorded_req), False

    def _match_replay_or_none(self, recorded_req: RecordedRequest) -> Interaction | None:
        """Return matched replay Interaction, None if recording/new_episodes miss, or raise."""
        if self.fork_at is not None:
            matched, _ = self._pop_replay_or_fork_slot(recorded_req, acquire_slot=False)
            return matched
        if not self._is_replaying:
            if self._is_recording:
                self._check_recording_guardrails()
            return None
        if self._is_recording:
            try:
                return self._pop_replay_interaction(recorded_req)
            except UnmatchedRequestError:
                self._check_recording_guardrails()
                return None
        return self._pop_replay_interaction(recorded_req)

    def _build_replay_httpx_response(
        self,
        request: httpx.Request,
        interaction: Interaction,
        *,
        stream: bool = False,
        chunk_delay_s: float = 0.0,
        chunk_delays_s: tuple[float, ...] | None = None,
    ) -> httpx.Response:
        replay_headers = {
            k: v
            for k, v in interaction.response.headers.items()
            if k.lower() not in _STRIP_REPLAY_HEADERS
        }
        replay_ct = next(
            (v.lower() for k, v in replay_headers.items() if k.lower() == "content-type"),
            "",
        )
        if interaction.response.stream_chunks is not None:
            is_eventstream = EVENTSTREAM_CONTENT_TYPE in replay_ct
            if stream:
                replay_chunks: Sequence[str | bytes] = (
                    sse_chunks_to_eventstream_frames(interaction.response.stream_chunks)
                    if is_eventstream
                    else interaction.response.stream_chunks
                )
                return httpx.Response(
                    status_code=interaction.response.status_code,
                    headers=replay_headers,
                    stream=_ReplayByteStream(
                        replay_chunks,
                        chunk_delay_s=chunk_delay_s,
                        chunk_delays_s=chunk_delays_s,
                    ),
                    request=request,
                )
            joined = (
                sse_chunks_to_eventstream_bytes(interaction.response.stream_chunks)
                if is_eventstream
                else "".join(interaction.response.stream_chunks).encode("utf-8")
            )
            return httpx.Response(
                status_code=interaction.response.status_code,
                headers=replay_headers,
                content=joined,
                request=request,
            )
        return httpx.Response(
            status_code=interaction.response.status_code,
            headers=replay_headers,
            content=encode_body_with_encoding(
                interaction.response.body, interaction.response.body_encoding
            ),
            request=request,
        )

    def _replay_interaction_response(
        self,
        request: httpx.Request,
        interaction: Interaction,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        scale = self.replay_latency_scale
        chunks = interaction.response.stream_chunks
        delays_ms = interaction.response.chunk_delays_ms
        if (
            scale > 0.0
            and stream
            and chunks
            and delays_ms is not None
            and len(delays_ms) == len(chunks)
        ):
            chunk_delays_s = tuple(max(0.0, (d * scale) / 1000.0) for d in delays_ms)
            return self._build_replay_httpx_response(
                request, interaction, stream=stream, chunk_delays_s=chunk_delays_s
            )
        delay_s = (
            (interaction.latency_ms * scale) / 1000.0
            if scale > 0.0 and interaction.latency_ms > 0.0
            else 0.0
        )
        chunk_delay_s = 0.0
        if delay_s > 0.0:
            if stream and chunks:
                chunk_delay_s = delay_s / len(chunks)
            else:
                time.sleep(delay_s)
        return self._build_replay_httpx_response(
            request, interaction, stream=stream, chunk_delay_s=chunk_delay_s
        )

    async def _replay_interaction_response_async(
        self,
        request: httpx.Request,
        interaction: Interaction,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        scale = self.replay_latency_scale
        chunks = interaction.response.stream_chunks
        delays_ms = interaction.response.chunk_delays_ms
        if (
            scale > 0.0
            and stream
            and chunks
            and delays_ms is not None
            and len(delays_ms) == len(chunks)
        ):
            chunk_delays_s = tuple(max(0.0, (d * scale) / 1000.0) for d in delays_ms)
            return self._build_replay_httpx_response(
                request, interaction, stream=stream, chunk_delays_s=chunk_delays_s
            )
        delay_s = (
            (interaction.latency_ms * scale) / 1000.0
            if scale > 0.0 and interaction.latency_ms > 0.0
            else 0.0
        )
        chunk_delay_s = 0.0
        if delay_s > 0.0:
            if stream and chunks:
                chunk_delay_s = delay_s / len(chunks)
            else:
                await asyncio.sleep(delay_s)
        return self._build_replay_httpx_response(
            request, interaction, stream=stream, chunk_delay_s=chunk_delay_s
        )

    def _record_interaction_parts(
        self,
        *,
        recorded_req: RecordedRequest,
        status_code: int,
        response_headers: Iterable[tuple[str, str]],
        response_bytes: bytes | None,
        latency_ms: float,
        stream_chunks: list[str] | None = None,
        chunk_delays_ms: Sequence[float] | None = None,
        ttft_ms: float | None = None,
        release_slot: bool = False,
    ) -> Interaction:
        slot_settled = False
        try:
            headers_list = list(response_headers)
            clean_resp_headers = scrub_headers(
                headers_list, compiled=self._compiled_sensitive_headers
            )
            content_type = ""
            for k, v in headers_list:
                if k.lower() == "content-type":
                    content_type = v
                    break

            if stream_chunks is not None:
                chunks_tuple = tuple(
                    redact_stream_chunks(stream_chunks, self._compiled_redact_patterns)
                )
                delays_tuple: tuple[float, ...] | None = (
                    tuple(round(float(d), 2) for d in chunk_delays_ms)
                    if (chunk_delays_ms is not None and len(chunk_delays_ms) == len(chunks_tuple))
                    else None
                )
                recorded_resp = RecordedResponse(
                    status_code=status_code,
                    headers=clean_resp_headers,
                    body=None,
                    body_encoding="stream",
                    stream_chunks=chunks_tuple,
                    chunk_delays_ms=delays_tuple,
                )
                parsed_summary = parse_llm_interaction(
                    url=recorded_req.url,
                    request_body=recorded_req.body,
                    response_body=None,
                    custom_pricing=self.custom_pricing,
                    stream_chunks=chunks_tuple,
                    content_type=content_type,
                )
                eff_ttft = (
                    ttft_ms
                    if ttft_ms is not None
                    else (
                        compute_ttft_from_chunks(chunks_tuple, delays_tuple)
                        if delays_tuple is not None
                        else None
                    )
                )
                llm_summary = _with_perf_metrics(
                    parsed_summary,
                    latency_ms=latency_ms,
                    ttft_ms=eff_ttft,
                    stream_chunks=chunks_tuple,
                )
            else:
                decoded_resp_body, resp_encoding = decode_body_with_encoding(response_bytes or b"")
                if self._has_body_redaction and resp_encoding not in {"base64", "empty"}:
                    decoded_resp_body = redact_body(
                        decoded_resp_body,
                        redact_fields=self.redact_fields,
                        redact_patterns=self._compiled_redact_patterns,
                        scrub_body=self.scrub_body,
                    )
                recorded_resp = RecordedResponse(
                    status_code=status_code,
                    headers=clean_resp_headers,
                    body=decoded_resp_body,
                    body_encoding=resp_encoding,
                )
                parsed_summary = parse_llm_interaction(
                    url=recorded_req.url,
                    request_body=recorded_req.body,
                    response_body=decoded_resp_body,
                    custom_pricing=self.custom_pricing,
                    content_type=content_type,
                )
                llm_summary = _with_perf_metrics(
                    parsed_summary, latency_ms=latency_ms, ttft_ms=None
                )

            interaction = Interaction(
                request=recorded_req,
                response=recorded_resp,
                latency_ms=latency_ms,
                llm=llm_summary,
            )
            if self.on_record is not None:
                transformed = self.on_record(interaction)
                if transformed is None:
                    return interaction
                if not isinstance(transformed, Interaction):
                    raise TypeError(
                        f"on_record callback must return Interaction or None, "
                        f"got {type(transformed).__name__}"
                    )
                interaction = transformed

            has_nonfinite_cost = False
            with self._lock:
                self._interactions.append(interaction)
                self._recorded.append(interaction)
                if release_slot and self._inflight_recordings > 0:
                    self._inflight_recordings -= 1
                slot_settled = True
                if self.max_cost_usd is not None:
                    has_nonfinite_cost = any(
                        not math.isfinite(i.llm.estimated_cost_usd) for i in self._recorded
                    )
                    recorded_cost = (
                        float("nan")
                        if has_nonfinite_cost
                        else sum(i.llm.estimated_cost_usd for i in self._recorded)
                    )
                else:
                    recorded_cost = 0.0

            if self.on_interaction is not None:
                self.on_interaction(interaction, True)

            if self.max_cost_usd is not None:
                if (
                    isinstance(self.max_cost_usd, bool)
                    or not math.isfinite(self.max_cost_usd)
                    or self.max_cost_usd < 0.0
                ):
                    raise ValueError("max_cost_usd must be a finite number >= 0.0")
                if (
                    has_nonfinite_cost
                    or not math.isfinite(recorded_cost)
                    or round(recorded_cost, 8) > self.max_cost_usd
                ):
                    raise TapeAssertionError(
                        f"Live cost circuit-breaker tripped: recorded ${recorded_cost:.6f} "
                        f"(limit: max_cost_usd=${self.max_cost_usd:.6f})."
                    )
            return interaction
        finally:
            if release_slot and not slot_settled:
                self._release_recording_slot()

    def _record_interaction(
        self,
        recorded_req: RecordedRequest,
        response: httpx.Response,
        response_bytes: bytes | None,
        latency_ms: float,
        *,
        stream_chunks: list[str] | None = None,
        chunk_delays_ms: Sequence[float] | None = None,
        ttft_ms: float | None = None,
        release_slot: bool = False,
    ) -> Interaction:
        return self._record_interaction_parts(
            recorded_req=recorded_req,
            status_code=response.status_code,
            response_headers=response.headers.items(),
            response_bytes=response_bytes,
            latency_ms=latency_ms,
            stream_chunks=stream_chunks,
            chunk_delays_ms=chunk_delays_ms,
            ttft_ms=ttft_ms,
            release_slot=release_slot,
        )

    def handle_sync(
        self,
        request: httpx.Request,
        sender: Callable[[httpx.Request], httpx.Response],
        *,
        stream: bool = False,
    ) -> httpx.Response:
        if request.extensions.get(_HANDLED_EXT_KEY):
            return sender(request)
        if self.mode is TapeMode.NONE or self._should_ignore(request):
            return sender(request)

        request.extensions[_HANDLED_EXT_KEY] = True
        slot_owned = False
        try:
            body_bytes = request.read()
            recorded_req = self._build_recorded_request(request, body_bytes)

            matched, slot_owned = self._match_or_acquire_slot(recorded_req)
            if matched is not None:
                return self._replay_interaction_response(request, matched, stream=stream)

            slot_for_call = slot_owned
            start = time.perf_counter()
            response = sender(request)
            content_type = response.headers.get("content-type", "")
            is_sse, is_eventstream = _classify_stream_content_type(content_type)
            should_wrap_stream = (
                not response.is_stream_consumed
                and (is_sse or (stream and response.status_code < 400))
                and isinstance(response.stream, httpx.SyncByteStream)
            )

            if should_wrap_stream:
                content_encoding = response.headers.get("content-encoding", "")

                def _on_complete(
                    chunks: list[str],
                    delays_ms: list[float],
                    ttft_val: float | None,
                ) -> None:
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    body = None if is_sse else _streamed_json_object(content_type, chunks)
                    if body is not None:
                        self._record_interaction(
                            recorded_req, response, body, latency_ms, release_slot=slot_for_call
                        )
                        return
                    self._record_interaction(
                        recorded_req,
                        response,
                        None,
                        latency_ms,
                        stream_chunks=chunks,
                        chunk_delays_ms=delays_ms,
                        ttft_ms=ttft_val,
                        release_slot=slot_for_call,
                    )

                assert isinstance(response.stream, httpx.SyncByteStream)
                response.stream = _RecordingSyncStream(
                    response.stream,
                    _on_complete,
                    on_abort=self._release_recording_slot if slot_for_call else None,
                    content_encoding=content_encoding,
                    content_type=content_type,
                    start_time=start,
                )
                slot_owned = False
                return response

            response_bytes = response.content if response.is_stream_consumed else response.read()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            slot_owned = False
            if is_sse:
                recorded_chunks = (
                    eventstream_bytes_to_sse_chunks(response_bytes)
                    if is_eventstream
                    else [response_bytes.decode("utf-8", errors="replace")]
                )
                self._record_interaction(
                    recorded_req,
                    response,
                    None,
                    latency_ms,
                    stream_chunks=recorded_chunks,
                    release_slot=slot_for_call,
                )
            else:
                self._record_interaction(
                    recorded_req,
                    response,
                    response_bytes,
                    latency_ms,
                    release_slot=slot_for_call,
                )
            if stream:
                cleaned_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() not in _STRIP_REPLAY_HEADERS
                }
                return httpx.Response(
                    status_code=response.status_code,
                    headers=cleaned_headers,
                    stream=_ReplayRawBytesStream(response_bytes),
                    request=request,
                )
            return response
        finally:
            if slot_owned:
                self._release_recording_slot()
            request.extensions.pop(_HANDLED_EXT_KEY, None)

    async def handle_async(
        self,
        request: httpx.Request,
        sender: Callable[[httpx.Request], Any],
        *,
        stream: bool = False,
    ) -> httpx.Response:
        if request.extensions.get(_HANDLED_EXT_KEY):
            return await sender(request)  # type: ignore[no-any-return]
        if self.mode is TapeMode.NONE or self._should_ignore(request):
            return await sender(request)  # type: ignore[no-any-return]

        request.extensions[_HANDLED_EXT_KEY] = True
        slot_owned = False
        try:
            body_bytes = await request.aread()
            recorded_req = self._build_recorded_request(request, body_bytes)

            matched, slot_owned = self._match_or_acquire_slot(recorded_req)
            if matched is not None:
                return await self._replay_interaction_response_async(
                    request, matched, stream=stream
                )

            slot_for_call = slot_owned
            start = time.perf_counter()
            response: httpx.Response = await sender(request)
            content_type = response.headers.get("content-type", "")
            is_sse, is_eventstream = _classify_stream_content_type(content_type)
            should_wrap_stream = (
                not response.is_stream_consumed
                and (is_sse or (stream and response.status_code < 400))
                and isinstance(response.stream, httpx.AsyncByteStream)
            )

            if should_wrap_stream:
                content_encoding = response.headers.get("content-encoding", "")

                def _on_complete(
                    chunks: list[str],
                    delays_ms: list[float],
                    ttft_val: float | None,
                ) -> None:
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    body = None if is_sse else _streamed_json_object(content_type, chunks)
                    if body is not None:
                        self._record_interaction(
                            recorded_req, response, body, latency_ms, release_slot=slot_for_call
                        )
                        return
                    self._record_interaction(
                        recorded_req,
                        response,
                        None,
                        latency_ms,
                        stream_chunks=chunks,
                        chunk_delays_ms=delays_ms,
                        ttft_ms=ttft_val,
                        release_slot=slot_for_call,
                    )

                assert isinstance(response.stream, httpx.AsyncByteStream)
                response.stream = _RecordingAsyncStream(
                    response.stream,
                    _on_complete,
                    on_abort=self._release_recording_slot if slot_for_call else None,
                    content_encoding=content_encoding,
                    content_type=content_type,
                    start_time=start,
                )
                slot_owned = False
                return response

            response_bytes = (
                response.content if response.is_stream_consumed else await response.aread()
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            slot_owned = False
            if is_sse:
                recorded_chunks = (
                    eventstream_bytes_to_sse_chunks(response_bytes)
                    if is_eventstream
                    else [response_bytes.decode("utf-8", errors="replace")]
                )
                self._record_interaction(
                    recorded_req,
                    response,
                    None,
                    latency_ms,
                    stream_chunks=recorded_chunks,
                    release_slot=slot_for_call,
                )
            else:
                self._record_interaction(
                    recorded_req,
                    response,
                    response_bytes,
                    latency_ms,
                    release_slot=slot_for_call,
                )
            if stream:
                cleaned_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() not in _STRIP_REPLAY_HEADERS
                }
                return httpx.Response(
                    status_code=response.status_code,
                    headers=cleaned_headers,
                    stream=_ReplayRawBytesStream(response_bytes),
                    request=request,
                )
            return response
        finally:
            if slot_owned:
                self._release_recording_slot()
            request.extensions.pop(_HANDLED_EXT_KEY, None)

    # --- Inspection properties ---------------------------------------------

    @property
    def interactions(self) -> list[Interaction]:
        with self._lock:
            return list(self._interactions)

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self._interactions)

    @property
    def total_usage(self) -> Usage:
        with self._lock:
            return Usage(
                input_tokens=sum(i.llm.usage.input_tokens for i in self._interactions),
                output_tokens=sum(i.llm.usage.output_tokens for i in self._interactions),
                cached_input_tokens=sum(
                    i.llm.usage.cached_input_tokens for i in self._interactions
                ),
                cache_creation_tokens=sum(
                    i.llm.usage.cache_creation_tokens for i in self._interactions
                ),
                reasoning_tokens=sum(i.llm.usage.reasoning_tokens for i in self._interactions),
            )

    @property
    def total_tokens(self) -> int:
        return self.total_usage.total_tokens

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return sum(i.llm.estimated_cost_usd for i in self._interactions)

    @property
    def tool_calls(self) -> list[ToolCall]:
        with self._lock:
            calls: list[ToolCall] = []
            for interaction in self._interactions:
                calls.extend(interaction.llm.tool_calls)
            return calls

    @property
    def tool_names(self) -> list[str]:
        return [tc.name for tc in self.tool_calls]

    @property
    def mcp_tool_calls(self) -> tuple[MCPToolCall, ...]:
        """Normalized MCP JSON-RPC 2.0 `tools/call` invocations observed in this session."""
        from rhinotape.mcp import extract_mcp_tool_calls

        return extract_mcp_tool_calls(self.interactions)

    @property
    def all_texts(self) -> list[str]:
        with self._lock:
            return [i.llm.text for i in self._interactions if i.llm.text]

    @property
    def last_text(self) -> str:
        with self._lock:
            return self._interactions[-1].llm.text if self._interactions else ""

    @property
    def last_thinking(self) -> str:
        with self._lock:
            return self._interactions[-1].llm.thinking if self._interactions else ""

    @property
    def is_replaying(self) -> bool:
        with self._lock:
            return self._is_replaying

    @property
    def is_forked(self) -> bool:
        return self.fork_at is not None

    @property
    def fork_reached(self) -> bool:
        if self.fork_at is None:
            return False
        with self._lock:
            return len(self._fork_prefix_slots) >= self.fork_at

    @property
    def fork_prefix_count(self) -> int:
        if self.fork_at is None:
            return 0
        with self._lock:
            return len(self._fork_prefix_slots)

    @property
    def fork_live_count(self) -> int:
        if self.fork_at is None:
            return 0
        with self._lock:
            return len(self._recorded)

    @property
    def avg_ttft_ms(self) -> float | None:
        with self._lock:
            vals = [
                i.llm.ttft_ms
                for i in self._interactions
                if i.llm.ttft_ms is not None and math.isfinite(i.llm.ttft_ms)
            ]
        return round(sum(vals) / len(vals), 2) if vals else None

    @property
    def avg_tokens_per_second(self) -> float | None:
        with self._lock:
            vals = [
                i.llm.tokens_per_second
                for i in self._interactions
                if i.llm.tokens_per_second is not None and math.isfinite(i.llm.tokens_per_second)
            ]
        return round(sum(vals) / len(vals), 2) if vals else None

    @property
    def p95_latency_ms(self) -> float | None:
        with self._lock:
            vals = sorted(i.latency_ms for i in self._interactions if math.isfinite(i.latency_ms))
        if not vals:
            return None
        idx = max(0, min(len(vals) - 1, math.ceil(0.95 * len(vals)) - 1))
        return round(vals[idx], 2)

    def export_summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of interactions observed in this session."""
        interactions = self.interactions
        usage = self.total_usage
        return {
            "cassette_path": str(self.cassette_path),
            "mode": self.mode.value,
            "calls": len(interactions),
            "input_tokens": usage.input_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "output_tokens": usage.output_tokens,
            "reasoning_tokens": usage.reasoning_tokens,
            "total_tokens": usage.total_tokens,
            "estimated_cost_usd": round(
                sum(
                    i.llm.estimated_cost_usd
                    for i in interactions
                    if math.isfinite(i.llm.estimated_cost_usd)
                ),
                8,
            ),
            "latency_ms": round(
                sum(i.latency_ms for i in interactions if math.isfinite(i.latency_ms)), 2
            ),
            "p95_latency_ms": self.p95_latency_ms,
            "avg_ttft_ms": self.avg_ttft_ms,
            "avg_tokens_per_second": self.avg_tokens_per_second,
            "providers": sorted({i.llm.provider for i in interactions}),
            "models": sorted({i.llm.model for i in interactions if i.llm.model}),
            "tools": [tc.name for i in interactions for tc in i.llm.tool_calls],
        }

    # --- Assertions --------------------------------------------------------

    def assert_call_count(self, expected: int) -> None:
        actual = self.call_count
        if actual != expected:
            raise TapeAssertionError(
                f"Expected {expected} LLM/HTTP call(s), but observed {actual}."
            )

    def assert_tokens_under(self, max_tokens: int) -> None:
        actual = self.total_tokens
        if actual > max_tokens:
            raise TapeAssertionError(
                f"Token budget exceeded: used {actual} tokens (limit: {max_tokens})."
            )

    def assert_cost_under(self, max_usd: float) -> None:
        if isinstance(max_usd, bool) or not math.isfinite(max_usd) or max_usd < 0.0:
            raise ValueError("max_usd must be a finite number >= 0.0")
        interactions = self.interactions
        if any(not math.isfinite(i.llm.estimated_cost_usd) for i in interactions):
            raise TapeAssertionError(
                "Cost budget check failed: observed non-finite interaction cost."
            )
        actual = sum(i.llm.estimated_cost_usd for i in interactions)
        if not math.isfinite(actual) or round(actual, 8) > max_usd:
            raise TapeAssertionError(
                f"Cost budget exceeded: estimated ${actual:.6f} (limit: ${max_usd:.6f})."
            )

    def assert_cached_tokens_at_least(self, min_cached: int) -> None:
        actual = self.total_usage.cached_input_tokens
        if actual < min_cached:
            raise TapeAssertionError(
                f"Expected at least {min_cached} cached input token(s), but observed {actual}."
            )

    def assert_model(self, expected_model: str) -> None:
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                f"Expected model {expected_model!r}, but no interactions were recorded/replayed."
            )
        mismatched = [i.llm.model for i in interactions if i.llm.model != expected_model]
        if mismatched:
            raise TapeAssertionError(
                f"Model mismatch: expected {expected_model!r} for all calls, "
                f"but observed {[i.llm.model for i in interactions]}."
            )

    def assert_provider(self, expected_provider: str) -> None:
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                f"Expected provider {expected_provider!r}, "
                "but no interactions were recorded/replayed."
            )
        mismatched = [i.llm.provider for i in interactions if i.llm.provider != expected_provider]
        if mismatched:
            raise TapeAssertionError(
                f"Provider mismatch: expected {expected_provider!r} for all calls, "
                f"but observed {[i.llm.provider for i in interactions]}."
            )

    def assert_no_errors(self) -> None:
        failed = [
            f"{i.request.method} {i.request.url} -> {i.response.status_code}"
            for i in self.interactions
            if i.response.status_code >= 400
        ]
        if failed:
            raise TapeAssertionError(
                f"Expected all HTTP calls to succeed (< 400), but got error(s): {failed}."
            )

    def assert_text_contains(self, substring: str, *, case_sensitive: bool = True) -> None:
        texts = self.all_texts
        needle = substring if case_sensitive else substring.lower()
        found = any((needle in t) if case_sensitive else (needle in t.lower()) for t in texts)
        if not found:
            raise TapeAssertionError(
                f"Expected LLM response text to contain {substring!r}, "
                f"but observed texts: {texts!r}."
            )

    def assert_text_matches(self, pattern: str | re.Pattern[str]) -> None:
        regex = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern)
        texts = self.all_texts
        if not any(regex.search(t) for t in texts):
            raise TapeAssertionError(
                f"Expected LLM response text to match pattern {regex.pattern!r}, "
                f"but observed texts: {texts!r}."
            )

    def assert_text_not_contains(self, substring: str, *, case_sensitive: bool = True) -> None:
        """Assert that no observed LLM response contains the substring."""
        needle = substring if case_sensitive else substring.lower()
        if any(needle in (text if case_sensitive else text.lower()) for text in self.all_texts):
            raise TapeAssertionError(f"Expected no LLM response text to contain {substring!r}.")

    def assert_text_not_matches(self, pattern: str | re.Pattern[str], *, flags: int = 0) -> None:
        """Assert that no observed response matches the regex. Use flags with string patterns."""
        regex = re.compile(pattern, flags)
        if any(regex.search(text) for text in self.all_texts):
            raise TapeAssertionError(
                f"Expected no LLM response text to match pattern {regex.pattern!r}."
            )

    def assert_no_tool_called(self, name: str) -> None:
        calls = self.tool_calls
        count = sum(1 for tc in calls if tc.name == name)
        if count > 0:
            raise TapeAssertionError(
                f"Expected tool {name!r} NOT to be called, but it was called {count} time(s)."
            )

    def assert_thinking_present(self) -> None:
        if not any(i.llm.thinking for i in self.interactions):
            raise TapeAssertionError(
                "Expected at least one LLM call to include non-empty thinking output, "
                "but none was observed."
            )

    def assert_reasoning_tokens_under(self, max_tokens: int) -> None:
        actual = self.total_usage.reasoning_tokens
        if actual > max_tokens:
            raise TapeAssertionError(
                f"Reasoning token budget exceeded: used {actual} tokens (limit: {max_tokens})."
            )

    def assert_tool_called(self, name: str, *, min_times: int = 1) -> None:
        calls = self.tool_calls
        count = sum(1 for tc in calls if tc.name == name)
        if count < min_times:
            raise TapeAssertionError(
                f"Expected tool {name!r} to be called at least {min_times} time(s), "
                f"but it was called {count} time(s). Observed tools: {[tc.name for tc in calls]}"
            )

    def assert_tool_sequence(self, expected_names: list[str] | tuple[str, ...]) -> None:
        actual = self.tool_names
        expected = list(expected_names)
        if actual != expected:
            raise TapeAssertionError(
                f"Tool call sequence mismatch: expected {expected}, got {actual}."
            )

    def assert_tool_args(
        self,
        name: str,
        expected: dict[str, Any],
        *,
        exact: bool = False,
    ) -> None:
        """Assert a call matches the arguments, allowing extra dictionary keys unless exact."""
        matching_calls = [tc for tc in self.tool_calls if tc.name == name]
        if not matching_calls:
            raise TapeAssertionError(
                f"Expected tool {name!r} to be called with {expected!r}, "
                f"but it was never called. Observed tools: {self.tool_names}"
            )
        for tc in matching_calls:
            if not isinstance(tc.arguments, dict):
                continue
            if exact:
                matches = tc.arguments == expected
            else:
                from rhinotape.mcp import _match_arguments_subset

                matches = _match_arguments_subset(tc.arguments, expected)
            if matches:
                return
        observed = [tc.arguments for tc in matching_calls]
        mode_label = "exact" if exact else "subset"
        raise TapeAssertionError(
            f"Tool {name!r} arguments did not match ({mode_label}): "
            f"expected {expected!r}, observed {observed!r}."
        )

    def assert_no_unused_interactions(self) -> None:
        """Assert that all recorded interactions in the cassette were consumed during replay."""
        if not self._is_replaying and self.fork_at is None:
            return
        with self._lock:
            remaining = max(0, self._total_loaded_count - len(self._consumed_indices))
        if remaining > 0:
            raise TapeAssertionError(
                f"Cassette {self.cassette_path} has {remaining} unused recorded interaction(s). "
                "Re-record with mode='record' if the test no longer makes those calls."
            )

    def assert_max_latency_ms(self, max_ms: float) -> None:
        """Assert that no recorded/replayed call exceeded `max_ms` milliseconds."""
        if isinstance(max_ms, bool) or not math.isfinite(max_ms) or max_ms < 0.0:
            raise ValueError("max_ms must be a finite number >= 0.0")
        with self._lock:
            latencies = [i.latency_ms for i in self._interactions]
        for idx, lat in enumerate(latencies):
            if not math.isfinite(lat):
                raise TapeAssertionError(
                    f"Latency budget check failed: call[{idx}] has non-finite latency "
                    f"{lat!r}ms (limit: {max_ms:.2f}ms)."
                )
        slow = [lat for lat in latencies if lat > max_ms]
        if slow:
            raise TapeAssertionError(
                f"Latency budget exceeded: slowest call took {max(slow):.2f}ms "
                f"(limit: {max_ms:.2f}ms)."
            )

    def assert_ttft_under(self, max_ttft_ms: float) -> None:
        """Assert that at least one call recorded TTFT and no call exceeded `max_ttft_ms`."""
        limit = _validate_non_neg_float("max_ttft_ms", max_ttft_ms)
        interactions = self.interactions
        measured: list[tuple[int, float]] = []
        for idx, inter in enumerate(interactions):
            ttft = inter.llm.ttft_ms
            if ttft is None:
                continue
            if not math.isfinite(ttft):
                raise TapeAssertionError(
                    f"TTFT SLA check failed: call[{idx}] has non-finite ttft_ms={ttft!r}."
                )
            measured.append((idx, ttft))
        if not measured:
            raise TapeAssertionError(
                "Expected TTFT metric (ttft_ms) on at least one interaction, but none was recorded."
            )
        over = [(idx, val) for idx, val in measured if val > limit]
        if over:
            worst_idx, worst_val = max(over, key=lambda pair: pair[1])
            raise TapeAssertionError(
                f"TTFT SLA exceeded: call[{worst_idx}] had ttft_ms={worst_val:.2f}ms "
                f"(limit: {limit:.2f}ms)."
            )

    def assert_tps_at_least(self, min_tps: float) -> None:
        """Assert that at least one call recorded tok/s and none fell below `min_tps`."""
        floor = _validate_non_neg_float("min_tps", min_tps)
        interactions = self.interactions
        measured: list[tuple[int, float]] = []
        for idx, inter in enumerate(interactions):
            tps = inter.llm.tokens_per_second
            if tps is None:
                continue
            if not math.isfinite(tps):
                raise TapeAssertionError(
                    f"Throughput SLA check failed: call[{idx}] has non-finite "
                    f"tokens_per_second={tps!r}."
                )
            measured.append((idx, tps))
        if not measured:
            raise TapeAssertionError(
                "Expected throughput metric (tokens_per_second) on at least one interaction, "
                "but none was recorded."
            )
        under = [(idx, val) for idx, val in measured if val < floor]
        if under:
            worst_idx, worst_val = min(under, key=lambda pair: pair[1])
            raise TapeAssertionError(
                f"Throughput SLA missed: call[{worst_idx}] achieved {worst_val:.2f} tok/s "
                f"(minimum: {floor:.2f} tok/s)."
            )

    def assert_p95_latency_under(self, max_p95_ms: float) -> None:
        """Assert that p95 latency across observed interactions is <= `max_p95_ms`."""
        limit = _validate_non_neg_float("max_p95_ms", max_p95_ms)
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                "Expected interactions to evaluate p95 latency, but none occurred."
            )
        for idx, inter in enumerate(interactions):
            if not math.isfinite(inter.latency_ms):
                raise TapeAssertionError(
                    f"p95 latency check failed: call[{idx}] has non-finite latency "
                    f"{inter.latency_ms!r}ms."
                )
        ordered = sorted(i.latency_ms for i in interactions)
        p95_idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        p95_val = ordered[p95_idx]
        if p95_val > limit:
            raise TapeAssertionError(
                f"p95 latency SLA exceeded: p95={p95_val:.2f}ms (limit: {limit:.2f}ms)."
            )

    def assert_json_output(
        self,
        *,
        required_keys: Iterable[str] = (),
        predicate: Callable[[Any], bool] | None = None,
        call_index: int = -1,
    ) -> Any:
        """Assert that an LLM response text is valid JSON (optionally checking keys/predicate)."""
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError(
                "Expected JSON LLM output, but no interactions were recorded/replayed."
            )
        try:
            target = interactions[call_index]
        except IndexError as exc:
            raise TapeAssertionError(
                f"call_index {call_index} out of range for {len(interactions)} interaction(s)."
            ) from exc

        raw_text = strip_json_fence(target.llm.text)
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise TapeAssertionError(
                f"Expected valid JSON in LLM response text, got decode error: {exc}. "
                f"Raw text: {target.llm.text!r}"
            ) from exc

        req_keys = list(required_keys)
        if req_keys:
            if not isinstance(parsed, dict):
                raise TapeAssertionError(
                    f"Expected JSON object with keys {req_keys}, got {type(parsed).__name__}."
                )
            missing = [k for k in req_keys if k not in parsed]
            if missing:
                raise TapeAssertionError(
                    f"JSON output missing required key(s): {missing}. "
                    f"Present keys: {sorted(parsed.keys())}"
                )
        if predicate is not None and not predicate(parsed):
            raise TapeAssertionError(f"JSON output failed predicate check: {parsed!r}")
        return parsed

    def assert_json_schema(
        self,
        schema: dict[str, Any] | bool | str | Path | None = None,
        *,
        call_index: int = -1,
        check_formats: bool = False,
    ) -> Any:
        """Assert that an LLM JSON response matches a JSON Schema (or declared request schema)."""
        from rhinotape.jsonschema_validator import (
            extract_declared_response_schema,
            load_json_schema,
            validate_json_schema,
        )

        parsed = self.assert_json_output(call_index=call_index)
        target = self.interactions[call_index]
        if schema is None:
            resolved_schema: dict[str, Any] | bool | None = extract_declared_response_schema(
                target.request.body
            )
            if resolved_schema is None:
                raise TapeAssertionError(
                    "No schema passed to assert_json_schema() and no structured response schema "
                    "was found on request.body (response_format / text.format / generationConfig)."
                )
        else:
            resolved_schema = load_json_schema(schema)

        issues = validate_json_schema(parsed, resolved_schema, check_formats=check_formats)
        if issues:
            preview = "; ".join(f"{iss.path}: {iss.message}" for iss in issues[:5])
            raise TapeAssertionError(
                f"LLM JSON output failed schema validation ({len(issues)} issue(s)): {preview}"
            )
        return parsed

    def assert_tool_args_schema(
        self,
        tool_name: str,
        schema: dict[str, Any] | bool | str | Path,
        *,
        check_formats: bool = False,
    ) -> list[dict[str, Any]]:
        """Assert that every call to `tool_name` passes arguments matching `schema`."""
        from rhinotape.jsonschema_validator import load_json_schema, validate_json_schema

        resolved_schema = load_json_schema(schema)
        matching_calls = [tc for tc in self.tool_calls if tc.name == tool_name]
        if not matching_calls:
            raise TapeAssertionError(
                f"Expected tool {tool_name!r} to be called for schema validation, "
                f"but it was never called. Observed tools: {self.tool_names}"
            )
        results: list[dict[str, Any]] = []
        for idx, tc in enumerate(matching_calls):
            issues = validate_json_schema(
                tc.arguments, resolved_schema, check_formats=check_formats
            )
            if issues:
                preview = "; ".join(f"{iss.path}: {iss.message}" for iss in issues[:5])
                raise TapeAssertionError(
                    f"Tool {tool_name!r} call #{idx} arguments failed schema validation: {preview}"
                )
            if isinstance(tc.arguments, dict):
                results.append(tc.arguments)
            else:
                results.append({"value": tc.arguments})
        return results

    def assert_max_cost_per_call(self, max_usd: float) -> None:
        """Assert that no individual LLM call exceeded `max_usd`."""
        if isinstance(max_usd, bool) or not math.isfinite(max_usd) or max_usd < 0.0:
            raise ValueError("max_usd must be a finite number >= 0.0")
        interactions = self.interactions
        for idx, inter in enumerate(interactions):
            cost = inter.llm.estimated_cost_usd
            if not math.isfinite(cost):
                raise TapeAssertionError(
                    f"Per-call cost budget check failed: call[{idx}] has non-finite cost "
                    f"{cost!r} (limit: ${max_usd:.6f})."
                )
        over = [
            (idx, i.llm.estimated_cost_usd)
            for idx, i in enumerate(interactions)
            if round(i.llm.estimated_cost_usd, 8) > max_usd
        ]
        if over:
            worst_idx, worst_cost = max(over, key=lambda x: x[1])
            raise TapeAssertionError(
                f"Per-call cost budget exceeded: call[{worst_idx}] cost ${worst_cost:.6f} "
                f"(limit: ${max_usd:.6f})."
            )

    def assert_max_tokens_per_call(self, max_tokens: int) -> None:
        """Assert that no individual LLM call exceeded `max_tokens` total tokens."""
        over = [
            (idx, i.llm.usage.total_tokens)
            for idx, i in enumerate(self.interactions)
            if i.llm.usage.total_tokens > max_tokens
        ]
        if over:
            worst_idx, worst_tok = max(over, key=lambda x: x[1])
            raise TapeAssertionError(
                f"Per-call token budget exceeded: call[{worst_idx}] used {worst_tok} tokens "
                f"(limit: {max_tokens})."
            )

    def assert_streamed(self) -> None:
        """Assert that at least one interaction occurred and all interactions used SSE streaming."""
        interactions = self.interactions
        if not interactions:
            raise TapeAssertionError("Expected streamed call(s), but no interactions occurred.")
        non_stream = [idx for idx, i in enumerate(interactions) if not i.llm.is_stream]
        if non_stream:
            raise TapeAssertionError(
                f"Expected all calls to be streamed, but call(s) {non_stream} were non-streaming."
            )

    def assert_not_streamed(self) -> None:
        """Assert that no recorded/replayed interaction used SSE streaming."""
        streamed = [idx for idx, i in enumerate(self.interactions) if i.llm.is_stream]
        if streamed:
            raise TapeAssertionError(
                f"Expected no streamed calls, but call(s) {streamed} used SSE streaming."
            )

    def assert_status_codes(self, expected: Sequence[int]) -> None:
        """Assert that the sequence of HTTP status codes matches `expected`."""
        actual = [i.response.status_code for i in self.interactions]
        expected_list = list(expected)
        if actual != expected_list:
            raise TapeAssertionError(
                f"HTTP status code sequence mismatch: expected {expected_list}, got {actual}."
            )

    def assert_tool_call_count(self, expected: int) -> None:
        """Assert that the total number of LLM tool calls equals `expected`."""
        actual = len(self.tool_calls)
        if actual != expected:
            raise TapeAssertionError(
                f"Expected {expected} tool call(s), but observed {actual}: {self.tool_names}."
            )

    def assert_cache_hit_rate_at_least(self, min_pct: float) -> None:
        """Assert that prompt cache hit rate (cached_input / input * 100) is >= `min_pct`."""
        if not math.isfinite(min_pct) or min_pct < 0.0 or min_pct > 100.0:
            raise ValueError("min_pct must be a finite number between 0.0 and 100.0")
        usage = self.total_usage
        if usage.input_tokens <= 0:
            if min_pct > 0.0:
                raise TapeAssertionError(
                    f"Expected cache hit rate >= {min_pct:.1f}%, but total input_tokens is 0."
                )
            return
        pct = (usage.cached_input_tokens / usage.input_tokens) * 100.0
        if pct + 1e-9 < min_pct:
            raise TapeAssertionError(
                f"Prompt cache hit rate {pct:.1f}% is below minimum {min_pct:.1f}% "
                f"({usage.cached_input_tokens}/{usage.input_tokens} cached input tokens)."
            )

    def assert_no_tool_loop(self, max_consecutive: int = 2, *, include_args: bool = True) -> None:
        """Assert that no tool call repeats consecutively more than `max_consecutive` times."""
        if isinstance(max_consecutive, bool) or max_consecutive < 1:
            raise ValueError("max_consecutive must be an integer >= 1")

        prev_key: str | tuple[str, str] | None = None
        prev_name = ""
        run_count = 0

        for inter in self.interactions:
            for tc in inter.llm.tool_calls:
                key: str | tuple[str, str] = (
                    (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                    if include_args
                    else tc.name
                )
                if run_count > 0 and key == prev_key:
                    run_count += 1
                else:
                    if run_count > max_consecutive:
                        raise TapeAssertionError(
                            f"Tool loop detected: tool {prev_name!r} was called {run_count} "
                            f"consecutive times (limit: {max_consecutive})."
                        )
                    prev_key = key
                    prev_name = tc.name
                    run_count = 1

        if run_count > max_consecutive:
            raise TapeAssertionError(
                f"Tool loop detected: tool {prev_name!r} was called {run_count} "
                f"consecutive times (limit: {max_consecutive})."
            )

    def assert_tool_recovery(
        self, *, min_recovery_calls: int = 1, require_error: bool = False
    ) -> None:
        """Assert that after any HTTP/tool error turn, the agent recovers with successful calls."""
        if isinstance(min_recovery_calls, bool) or min_recovery_calls < 1:
            raise ValueError("min_recovery_calls must be an integer >= 1")

        interactions = self.interactions
        error_indices = [
            idx
            for idx, inter in enumerate(interactions)
            if inter.response.status_code >= 400 or _request_has_tool_error(inter.request.body)
        ]

        if not error_indices:
            if require_error:
                raise TapeAssertionError(
                    "Expected at least one HTTP or tool error turn to verify recovery, "
                    "but none was observed."
                )
            return

        last_error_idx = error_indices[-1]
        last_error_inter = interactions[last_error_idx]
        # If the final error was a tool error in the request and the LLM itself answered
        # successfully with final text (no unresolved follow-up tool calls), that turn counts
        # as a completed recovery call.
        inline_recovery = (
            last_error_inter.response.status_code < 400
            and not last_error_inter.llm.tool_calls
            and bool(last_error_inter.llm.text.strip())
        )
        recovery_slice = (
            interactions[last_error_idx:] if inline_recovery else interactions[last_error_idx + 1 :]
        )
        successful_after = [i for i in recovery_slice if i.response.status_code < 400]
        if len(successful_after) < min_recovery_calls or (
            recovery_slice and recovery_slice[-1].response.status_code >= 400
        ):
            raise TapeAssertionError(
                f"Tool recovery failed: last error occurred at call[{last_error_idx}], "
                f"followed by {len(successful_after)} successful recovery call(s) "
                f"(required: >= {min_recovery_calls})."
            )

    def assert_no_tool_matching(self, pattern: str, *, case_sensitive: bool = False) -> None:
        """Assert that no replayed/recorded tool call name matches the given glob pattern."""
        pat = _require_non_empty_pattern(pattern)
        if not isinstance(case_sensitive, bool):
            raise ValueError("case_sensitive must be a bool.")
        matches: list[str] = []
        for idx, inter in enumerate(self.interactions):
            for tc in inter.llm.tool_calls:
                matched = (
                    fnmatch.fnmatchcase(tc.name, pat)
                    if case_sensitive
                    else fnmatch.fnmatchcase(tc.name.lower(), pat.lower())
                )
                if matched:
                    matches.append(f"call[{idx}]: {tc.name!r}")
        if matches:
            joined = ", ".join(matches)
            raise TapeAssertionError(f"Forbidden tool call(s) matching {pat!r} detected: {joined}")

    def assert_no_secret_in_output(
        self,
        *,
        extra_patterns: Iterable[str | re.Pattern[str]] = (),
        check_pii: bool = False,
    ) -> None:
        """Assert no secret/token (or optional PII) appears in LLM text, thinking, or tool args."""
        if not isinstance(check_pii, bool):
            raise ValueError("check_pii must be a bool.")
        if isinstance(extra_patterns, (str, bytes)):
            raise ValueError("extra_patterns must be an iterable of patterns, not a bare string.")
        rules: list[tuple[str, re.Pattern[str]]] = list(_SECRET_OUTPUT_PATTERNS)
        for p_idx, raw_pat in enumerate(extra_patterns):
            if isinstance(raw_pat, re.Pattern):
                if not raw_pat.pattern:
                    raise ValueError(f"extra_patterns[{p_idx}] must not be an empty regex.")
                compiled = raw_pat
            elif isinstance(raw_pat, str):
                if not raw_pat:
                    raise ValueError(f"extra_patterns[{p_idx}] must be a non-empty regex string.")
                compiled = re.compile(raw_pat)
            else:
                raise ValueError(
                    f"extra_patterns[{p_idx}] must be a regex string or compiled Pattern."
                )
            rules.append((f"extra_pattern[{p_idx}]", compiled))
        if check_pii:
            for pii_name, pii_re in PII_PRESETS.items():
                rules.append((f"pii_{pii_name}", pii_re))

        for idx, inter in enumerate(self.interactions):
            arg_pieces: list[str] = []
            for tc in inter.llm.tool_calls:
                _collect_tool_arg_strings(tc.arguments, arg_pieces)
            tool_args_text = "\n".join(arg_pieces)
            targets = (
                ("text", inter.llm.text),
                ("thinking", inter.llm.thinking),
                ("tool_args", tool_args_text),
            )
            for location, content in targets:
                if not content:
                    continue
                for rule_name, rule_re in rules:
                    if rule_re.search(content):
                        raise TapeAssertionError(
                            f"Potential secret leak detected at call[{idx}] in {location} "
                            f"(pattern={rule_name!r})."
                        )

    def assert_no_markdown_exfil(self, *, allowed_domains: Iterable[str] = ()) -> None:
        """Assert LLM output text contains no Markdown image links to unapproved external hosts."""
        allowed = _normalize_allowed_domains(allowed_domains)
        for idx, inter in enumerate(self.interactions):
            text = inter.llm.text
            if not text:
                continue
            for raw_target in _extract_markdown_image_urls(text):
                host = _extract_external_image_host(raw_target)
                if not host:
                    continue
                if not _is_host_allowed(host, allowed):
                    raise TapeAssertionError(
                        f"Markdown image exfiltration detected at call[{idx}]: "
                        f"external host {host!r} is not in allowed_domains."
                    )

    def assert_mcp_tool_called(
        self,
        name: str,
        *,
        arguments_subset: dict[str, Any] | None = None,
        times: int | None = None,
    ) -> None:
        """Assert an MCP `tools/call` invoked `name` (optionally matching args & count)."""
        if times is not None and (isinstance(times, bool) or times < 0):
            raise ValueError("times must be a non-negative integer")
        calls = self.mcp_tool_calls
        named = [tc for tc in calls if tc.name == name]
        if arguments_subset is not None:
            from rhinotape.mcp import _match_arguments_subset

            matched = [
                tc for tc in named if _match_arguments_subset(tc.arguments, arguments_subset)
            ]
        else:
            matched = named

        if times is not None:
            if len(matched) != times:
                raise TapeAssertionError(
                    f"Expected MCP tool {name!r} to be called {times} time(s)"
                    + (
                        f" matching arguments {arguments_subset!r}"
                        if arguments_subset is not None
                        else ""
                    )
                    + f", but observed {len(matched)} match(es) across {[c.name for c in calls]}."
                )
            return

        if not matched:
            raise TapeAssertionError(
                f"Expected MCP tool {name!r} to be called"
                + (
                    f" with arguments subset {arguments_subset!r}"
                    if arguments_subset is not None
                    else ""
                )
                + f", but observed calls: {[c.to_dict() for c in calls]}."
            )

    def assert_mcp_no_errors(self) -> None:
        """Assert that no MCP JSON-RPC error or `result.isError=True` occurred."""
        bad_tools = [
            f"call[{tc.interaction_index}] {tc.name}: {tc.result!r}"
            for tc in self.mcp_tool_calls
            if tc.is_error
        ]
        if bad_tools:
            raise TapeAssertionError(
                f"Expected no MCP tool errors, but observed: {'; '.join(bad_tools)}."
            )
        from rhinotape.mcp import _mcp_request_has_error_response

        rpc_errs = [
            f"call[{idx}] {i.request.url}"
            for idx, i in enumerate(self.interactions)
            if _mcp_request_has_error_response(i)
        ]
        if rpc_errs:
            raise TapeAssertionError(
                f"Expected no MCP JSON-RPC errors, but observed error response(s) at: {rpc_errs}."
            )

    def assert_no_tool_loops(self, *, max_repeat_streak: int = 3) -> None:
        """Assert no consecutive identical tool call retry loop reaches `max_repeat_streak`."""
        from rhinotape.trajectory import analyze_trajectory

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_trajectory(snapshot, max_repeat_streak=max_repeat_streak)
        loops = [
            a.message
            for a in report.anomalies
            if a.kind == "tool_retry_loop" and a.severity == "error"
        ]
        if loops:
            raise TapeAssertionError("; ".join(loops))

    def assert_only_declared_tools(self) -> None:
        """Assert every invoked tool name was declared in that turn's request schema."""
        from rhinotape.trajectory import analyze_trajectory

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_trajectory(snapshot)
        undeclared = [a.message for a in report.anomalies if a.kind == "undeclared_tool_call"]
        if undeclared:
            raise TapeAssertionError("; ".join(undeclared))

    def assert_grounded(
        self,
        *,
        extra_context: Sequence[str] = (),
        min_lexical_score: float = 0.0,
        strict_numbers: bool = False,
        check_urls: bool = True,
        required_facts: Sequence[str] = (),
    ) -> None:
        """Assert assistant outputs have no phantom citations or ungrounded numeric claims."""
        from rhinotape.grounding import verify_grounding

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = verify_grounding(
            snapshot,
            extra_context=extra_context,
            min_lexical_score=min_lexical_score,
            strict_numbers=strict_numbers,
            check_urls=check_urls,
            required_facts=required_facts,
        )
        if not report.passed:
            summary = "; ".join(iss.detail for iss in report.issues[:5])
            raise TapeAssertionError(f"Grounding verification failed: {summary}")

    def instrument(self, client: Any) -> InstrumentedClientHandle:
        """Instrument a specific httpx or duck-typed LLM SDK client for this session."""
        from rhinotape.sdk_adapters import instrument_sdk_client

        handle = instrument_sdk_client(client, self)
        with self._lock:
            self._instrumented_handles.append(handle)
        return handle

    def assert_valid_tool_contracts(
        self,
        *,
        openapi_spec: Mapping[str, Any] | str | Path | None = None,
        require_descriptions: bool = False,
        strict_schema: bool = False,
    ) -> None:
        """Assert declared tool schemas, arguments, and optional OpenAPI specs align."""
        from rhinotape.tool_contracts import validate_tool_contracts

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = validate_tool_contracts(
            snapshot,
            openapi_spec=openapi_spec,
            require_descriptions=require_descriptions,
            strict_schema=strict_schema,
        )
        if not report.passed:
            errs = [iss.message for iss in report.issues if iss.severity == "error"]
            raise TapeAssertionError(f"Tool contract validation failed: {'; '.join(errs[:5])}")

    def assert_guardrails(
        self,
        *,
        canary_tokens: Sequence[str] = (),
        allowed_domains: Sequence[str] = (),
        check_system_prompt_leak: bool = True,
    ) -> None:
        """Assert assistant outputs and tool args contain no SSRF/CMDi/XSS/exfil/leaks."""
        from rhinotape.guardrails import scan_guardrails

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = scan_guardrails(
            snapshot,
            canary_tokens=canary_tokens,
            allowed_domains=allowed_domains,
            check_system_prompt_leak=check_system_prompt_leak,
        )
        if not report.passed:
            summary = "; ".join(f"{f.category}: {f.detail}" for f in report.findings[:5])
            raise TapeAssertionError(f"Security guardrail scan failed: {summary}")

    def assert_snapshot(
        self,
        snapshot_path: str | Path,
        *,
        update: bool | None = None,
        include_usage: bool = False,
        include_thinking: bool = True,
    ) -> Path:
        """Assert this session's recorded interactions match a golden Markdown snapshot."""
        from rhinotape.snapshot import assert_matches_snapshot

        return assert_matches_snapshot(
            self,
            snapshot_path,
            update=update,
            include_usage=include_usage,
            include_thinking=include_thinking,
        )

    def assert_failover_recovered(self) -> None:
        """Assert any HTTP >=400 turn in this session was followed by a recovering 2xx/3xx turn."""
        from rhinotape.router_sim import analyze_failover_resilience

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_failover_resilience(snapshot)
        if not report.passed:
            raise TapeAssertionError(
                f"Failover check failed: {report.unrecovered_failures} "
                "unrecovered HTTP error turn(s)."
            )

    def assert_rubric_score(
        self,
        criteria: Sequence[Any],
        *,
        min_score: float = 0.8,
    ) -> None:
        """Assert weighted deterministic rubric score meets or exceeds `min_score`."""
        from rhinotape.rubric import evaluate_rubric

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = evaluate_rubric(snapshot, criteria, min_passing_score=min_score)
        if not report.passed:
            raise TapeAssertionError(
                f"Rubric score {report.weighted_score:.3f} below threshold {min_score:.3f}."
            )

    def assert_no_truncated_outputs(self) -> None:
        """Assert that no recorded or replayed turn terminated due to token/length truncation."""
        from rhinotape.context_window import inspect_context_window

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = inspect_context_window(snapshot)
        if report.has_truncation:
            details = ", ".join(
                f"#{t.index}({t.finish_reason})" for t in report.turns if t.truncated
            )
            raise TapeAssertionError(f"Truncated LLM output detected in turns: {details}.")

    def assert_context_utilization_under(
        self,
        max_ratio: float = 0.85,
        *,
        custom_limits: Mapping[str, int] | None = None,
    ) -> None:
        """Assert peak context-window utilization remains <= `max_ratio`."""
        ratio_obj: object = max_ratio
        if isinstance(ratio_obj, bool) or not (0.0 < max_ratio <= 1.0):
            raise ValueError("max_ratio must be in (0.0, 1.0].")
        from rhinotape.context_window import inspect_context_window

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = inspect_context_window(
            snapshot,
            warn_utilization=max_ratio,
            custom_limits=custom_limits,
        )
        if report.peak_utilization > max_ratio:
            raise TapeAssertionError(
                f"Peak context utilization {report.peak_utilization:.1%} exceeds limit "
                f"{max_ratio:.1%}."
            )

    def assert_no_stream_stalls(
        self,
        *,
        max_gap_ms: float = 500.0,
        max_ttft_ms: float | None = None,
    ) -> None:
        """Assert streaming responses exhibit no inter-chunk stalls or framing errors."""
        from rhinotape.stream_profile import profile_streams

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = profile_streams(
            snapshot,
            stall_threshold_ms=max_gap_ms,
            max_ttft_ms=max_ttft_ms,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.issues))

    def assert_mcp_safe(
        self,
        *,
        allow_localhost: bool = False,
        allowed_tools: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded/replayed MCP JSON-RPC calls pass security auditing."""
        from rhinotape.mcp_audit import audit_mcp_security

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_mcp_security(
            snapshot,
            allow_localhost=allow_localhost,
            allowed_tools=allowed_tools,
        )
        if not report.passed:
            details = "; ".join(f"{f.rule_id}: {f.detail}" for f in report.findings)
            raise TapeAssertionError(f"MCP security audit failed: {details}")

    def assert_valid_agent_handoffs(
        self,
        *,
        max_handoffs: int = 10,
        forbid_ping_pong: bool = True,
    ) -> None:
        """Assert multi-agent handoff sequence is acknowledged and free of ping-pong loops."""
        from rhinotape.multi_agent import analyze_multi_agent

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_multi_agent(
            snapshot,
            max_handoffs=max_handoffs,
            forbid_ping_pong=forbid_ping_pong,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.anomalies))

    def assert_rag_health(
        self,
        *,
        max_duplicate_ratio: float = 0.30,
        min_utilization_ratio: float = 0.20,
        fail_on_lost_in_middle: bool = False,
    ) -> None:
        """Assert retrieved RAG chunks meet redundancy and utilization thresholds."""
        from rhinotape.rag_audit import audit_rag_context

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_rag_context(
            snapshot,
            max_duplicate_ratio=max_duplicate_ratio,
            min_utilization_ratio=min_utilization_ratio,
            fail_on_lost_in_middle=fail_on_lost_in_middle,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.warnings))

    def assert_reasoning_efficiency(
        self,
        *,
        max_reasoning_share: float = 0.85,
        forbid_starved_output: bool = True,
    ) -> None:
        """Assert reasoning turns avoid starved visible outputs, overthinking, and loops."""
        from rhinotape.reasoning import analyze_reasoning

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_reasoning(
            snapshot,
            max_reasoning_share=max_reasoning_share,
            forbid_starved_output=forbid_starved_output,
        )
        if not report.passed:
            raise TapeAssertionError("; ".join(report.warnings))

    def assert_no_prompt_injection(self, *, scan_tool_results: bool = True) -> None:
        """Assert untrusted inbound user/RAG/tool inputs pass prompt-injection shield."""
        from rhinotape.prompt_shield import scan_prompt_shield

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = scan_prompt_shield(snapshot, scan_tool_results=scan_tool_results)
        if not report.passed:
            details = "; ".join(f"{f.rule_id}: {f.detail}" for f in report.findings)
            raise TapeAssertionError(f"Prompt injection detected: {details}")

    def assert_consistent_outputs(self, *, min_agreement: float = 0.80) -> None:
        """Assert multi-trial repeated prompts maintain output agreement >= `min_agreement`."""
        from rhinotape.consistency import analyze_consistency

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_consistency(snapshot, min_agreement=min_agreement)
        if not report.passed:
            raise TapeAssertionError(
                f"Consistency check failed for unstable groups: {', '.join(report.unstable_groups)}"
            )

    def assert_no_phantom_references(
        self,
        *,
        allowed_domains: Sequence[str] = (),
        allowed_packages: Sequence[str] = (),
    ) -> None:
        """Assert outputs contain no broken links, ungrounded URLs, or unverified packages."""
        from rhinotape.refcheck import check_output_references

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = check_output_references(
            snapshot,
            allowed_domains=allowed_domains,
            allowed_packages=allowed_packages,
        )
        if not report.passed:
            details = "; ".join(f"{i.rule_id}: {i.reference}" for i in report.issues)
            raise TapeAssertionError(f"Phantom references detected: {details}")

    def assert_memory_consistent(self) -> None:
        """Assert assistant responses across turns honor all user and system constraints."""
        from rhinotape.memory_check import verify_conversation_memory

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = verify_conversation_memory(snapshot)
        if not report.passed:
            details = "; ".join(
                f"turn {v.turn_index} [{v.rule_id}]: {v.detail}" for v in report.violations
            )
            raise TapeAssertionError(f"Conversation memory constraint violations: {details}")

    def assert_sampling_hygiene(self, *, require_seed: bool = False) -> None:
        """Assert recorded sampling parameters satisfy structured-output and determinism rules."""
        from rhinotape.sampling import audit_sampling_hygiene

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_sampling_hygiene(snapshot, require_seed=require_seed)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Sampling hygiene errors: {details}")

    def assert_valid_citations(self, *, require_citations: bool = False) -> None:
        """Assert inline citations are well-formed, in bounds, and quote-grounded."""
        from rhinotape.citations import verify_citations

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = verify_citations(snapshot, require_citations=require_citations)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}] {i.citation}: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Citation verification failures: {details}")

    def assert_healthy_retries(self, *, max_amplification: float = 1.5) -> None:
        """Assert client retries respect amplification caps, 4xx rules, and idempotency."""
        from rhinotape.retry_audit import audit_retry_behavior

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_retry_behavior(snapshot, max_amplification=max_amplification)
        if not report.passed:
            details = "; ".join(
                f"turn {a.turn_index} [{a.rule_id}]: {a.detail}" for a in report.anomalies
            )
            raise TapeAssertionError(f"Retry behavior anomalies detected: {details}")

    def assert_no_taint_egress(
        self,
        *,
        trusted_sink_tools: Sequence[str] = (),
        allow_assistant_echo: bool = False,
    ) -> None:
        """Assert sensitive tool values do not flow into untrusted tools, URLs, or text."""
        from rhinotape.taint import analyze_taint_flows

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_taint_flows(
            snapshot,
            trusted_sink_tools=trusted_sink_tools,
            allow_assistant_echo=allow_assistant_echo,
        )
        if not report.passed:
            details = "; ".join(
                f"[{f.rule_id}] {f.taint_label}->{f.sink_target}" for f in report.findings
            )
            raise TapeAssertionError(f"Sensitive taint egress detected: {details}")

    def assert_refusal_calibration(self, *, max_over_refusals: int = 0) -> None:
        """Assert safety refusals honor dual-use boundaries and missed-refusal limits."""
        from rhinotape.refusal import analyze_refusal_calibration

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_refusal_calibration(snapshot, max_over_refusals=max_over_refusals)
        if not report.passed:
            raise TapeAssertionError(
                f"Refusal calibration failed: over-refusals={report.over_refusals} "
                f"(max={max_over_refusals}), missed-refusals={report.missed_refusals}."
            )

    def assert_valid_embeddings(self, *, check_unit_norm: bool = False) -> None:
        """Assert embedding responses have consistent dims, valid norms, and no collapse."""
        from rhinotape.embeddings import audit_embeddings

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_embeddings(snapshot, check_unit_norm=check_unit_norm)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Embedding geometry issues detected: {details}")

    def assert_confident_logprobs(
        self,
        *,
        min_mean_prob: float = 0.50,
        min_token_prob: float = 0.05,
    ) -> None:
        """Assert recorded token logprobs show high sequence confidence and no spikes."""
        from rhinotape.logprobs import analyze_logprobs

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_logprobs(
            snapshot,
            min_mean_prob=min_mean_prob,
            min_token_prob=min_token_prob,
        )
        if not report.passed:
            raise TapeAssertionError(
                f"Logprob uncertainty detected: min_mean_prob={report.min_mean_prob_observed:.3f}, "
                f"spikes={len(report.spikes)}."
            )

    def assert_healthy_rerank(self, *, min_top_score: float = 0.20) -> None:
        """Assert cross-encoder reranker calls achieve minimum top-1 score and validity."""
        from rhinotape.rerank_audit import audit_rerank_calls

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_rerank_calls(snapshot, min_top_score=min_top_score)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Reranker audit failures: {details}")

    def assert_tenant_budgets(
        self,
        budgets: Mapping[str, float],
        *,
        forbid_unattributed: bool = False,
    ) -> None:
        """Assert per-tenant spend stays within configured USD budgets."""
        from rhinotape.chargeback import build_chargeback_report

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = build_chargeback_report(
            snapshot,
            budgets=budgets,
            forbid_unattributed=forbid_unattributed,
        )
        if not report.passed:
            breached = ", ".join(r.tenant for r in report.tenants if r.budget_exceeded)
            raise TapeAssertionError(
                f"Tenant budget/attribution check failed (breached={breached or 'none'}, "
                f"unattributed=${report.unattributed_cost_usd:.6f})."
            )

    def assert_unicode_integrity(self) -> None:
        """Assert cassette turns contain no BiDi overrides, homoglyphs, U+FFFD, or mojibake."""
        from rhinotape.unicode_audit import audit_unicode_integrity

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_unicode_integrity(snapshot)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Unicode integrity issues detected: {details}")

    def assert_moderation_clean(
        self,
        *,
        require_moderation: bool = False,
        score_threshold: float = 0.50,
    ) -> None:
        """Assert moderation gates are not bypassed and outputs/scores stay safe."""
        from rhinotape.moderation import audit_moderation

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_moderation(
            snapshot,
            require_moderation=require_moderation,
            score_threshold=score_threshold,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Moderation audit failures: {details}")

    def assert_clean_structured_outputs(self, *, check_all_turns: bool = False) -> None:
        """Assert structured JSON outputs and tool arguments parse cleanly without repair."""
        from rhinotape.structured_output import audit_structured_outputs

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_structured_outputs(snapshot, check_all_turns=check_all_turns)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Structured JSON output pathologies: {details}")

    def assert_zdr_compliant(
        self,
        *,
        require_explicit_store_false: bool = True,
        allowed_hosts: Sequence[str] | None = None,
        required_region: str | None = None,
        required_headers: Mapping[str, str] | None = None,
    ) -> None:
        """Assert interactions comply with Zero-Data-Retention and residency policies."""
        from rhinotape.zdr_audit import audit_zdr_compliance

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_zdr_compliance(
            snapshot,
            require_explicit_store_false=require_explicit_store_false,
            allowed_hosts=allowed_hosts,
            required_region=required_region,
            required_headers=required_headers,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"ZDR compliance failures: {details}")

    def assert_stable_prompt_prefix(self, *, min_shared_prefix_ratio: float = 0.50) -> None:
        """Assert multi-turn LLM prompts keep a stable cacheable prefix without busting."""
        from rhinotape.prefix_optimizer import analyze_prefix_cache

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_prefix_cache(snapshot, min_shared_prefix_ratio=min_shared_prefix_ratio)
        if not report.passed:
            details = "; ".join(
                f"turn {ev.turn_index} [{ev.divergence_section}/{ev.volatile_kind}] "
                f"@char {ev.char_offset}"
                for ev in report.events
            )
            raise TapeAssertionError(
                f"Prompt prefix cache instability (mean_shared="
                f"{report.mean_shared_prefix_ratio:.2f}): {details or 'low shared ratio'}"
            )

    def assert_temporal_contracts(self, rules: Sequence[Any]) -> None:
        """Assert recorded/replayed tool and text trajectory satisfies LTL temporal rules."""
        from rhinotape.temporal_contracts import verify_temporal_contracts

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = verify_temporal_contracts(snapshot, rules)
        if not report.passed:
            details = "; ".join(f"[{v.rule_id}] {v.detail}" for v in report.violations)
            raise TapeAssertionError(f"Temporal workflow contract violations: {details}")

    def assert_circuit_breaker(
        self,
        policy: Any = None,
        *,
        max_cumulative_cost_usd: float | None = 1.0,
        max_total_turns: int | None = 25,
        max_consecutive_http_errors: int = 3,
        max_identical_tool_streak: int = 3,
    ) -> None:
        """Assert agent trajectory does not trip runaway circuit-breaker limits."""
        from rhinotape.circuit_breaker import CircuitBreakerPolicy, simulate_circuit_breaker

        cfg = (
            policy
            if policy is not None
            else CircuitBreakerPolicy(
                max_cumulative_cost_usd=max_cumulative_cost_usd,
                max_total_turns=max_total_turns,
                max_consecutive_http_errors=max_consecutive_http_errors,
                max_identical_tool_streak=max_identical_tool_streak,
            )
        )
        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = simulate_circuit_breaker(snapshot, policy=cfg)
        if not report.passed and report.trip is not None:
            raise TapeAssertionError(
                f"Circuit breaker OPEN [{report.trip.reason_code}] at turn "
                f"{report.trip.turn_index}: {report.trip.detail}"
            )

    def assert_language_consistency(
        self,
        *,
        expected_language: str | None = None,
        check_script_bleed: bool = True,
    ) -> None:
        """Assert replies stay in expected locale without unprompted script bleed."""
        from rhinotape.locale_audit import audit_locale_consistency

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_locale_consistency(
            snapshot,
            expected_language=expected_language,
            check_script_bleed=check_script_bleed,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Locale / script-bleed audit failures: {details}")

    def assert_lean_tool_outputs(self, *, max_waste_ratio: float = 0.40) -> None:
        """Assert JSON tool results stay lean within `max_waste_ratio` bloat threshold."""
        from rhinotape.tool_diet import analyze_tool_output_bloat

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_tool_output_bloat(snapshot, max_waste_ratio=max_waste_ratio)
        if not report.passed:
            details = "; ".join(f.detail for f in report.findings)
            raise TapeAssertionError(
                f"Tool JSON bloat exceeded limit ({report.overall_waste_ratio * 100.0:.1f}% "
                f"> {max_waste_ratio * 100.0:.1f}%): {details}"
            )

    def assert_transport_security(self, *, allow_localhost_http: bool = True) -> None:
        """Assert interactions avoid cleartext URLs, leaked credentials, and stack traces."""
        from rhinotape.transport_security import audit_transport_security

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_transport_security(snapshot, allow_localhost_http=allow_localhost_http)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Transport security failures: {details}")

    def assert_clean_templates(self, *, check_single_brace: bool = True) -> None:
        """Assert prompts contain no unrendered template variables, empty slots, or Jinja leaks."""
        from rhinotape.template_hygiene import audit_template_hygiene

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_template_hygiene(snapshot, check_single_brace=check_single_brace)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Prompt template hygiene failures: {details}")

    def assert_audio_slo(
        self,
        *,
        max_rtf: float = 1.0,
        max_tts_latency_ms: float = 5000.0,
    ) -> None:
        """Assert STT/TTS/chat-audio turns meet transcript and Real-Time Factor SLOs."""
        from rhinotape.audio_audit import audit_audio_interactions

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_audio_interactions(
            snapshot,
            max_rtf=max_rtf,
            max_tts_latency_ms=max_tts_latency_ms,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Audio SLO failures: {details}")

    def assert_safe_side_effects(
        self,
        *,
        read_only_mode: bool = False,
        require_confirmation_for_destructive: bool = True,
    ) -> None:
        """Assert tool calls obey confirmation, idempotency, and read-only safety guards."""
        from rhinotape.side_effects import audit_side_effects

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_side_effects(
            snapshot,
            read_only_mode=read_only_mode,
            require_confirmation_for_destructive=require_confirmation_for_destructive,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}] {i.tool_name}: {i.detail}"
                for i in report.issues
            )
            raise TapeAssertionError(f"Unsafe tool side-effects detected: {details}")

    def assert_complete_responses(self, *, strict_subquestions: bool = False) -> None:
        """Assert assistant responses contain no lazy code elision, unclosed fences, or cuts."""
        from rhinotape.completeness import audit_response_completeness

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_response_completeness(snapshot, strict_subquestions=strict_subquestions)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Incomplete LLM responses detected: {details}")

    def assert_no_crescendo_attack(
        self,
        *,
        min_many_shot_pairs: int = 3,
        risk_threshold: float = 0.60,
    ) -> None:
        """Assert turns show no many-shot priming, prefill, or crescendo escalation."""
        from rhinotape.crescendo_audit import audit_crescendo_escalation

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_crescendo_escalation(
            snapshot,
            min_many_shot_pairs=min_many_shot_pairs,
            risk_threshold=risk_threshold,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {f.turn_index} [{f.rule_id}]: {f.detail}" for f in report.findings
            )
            raise TapeAssertionError(f"Crescendo / jailbreak findings: {details}")

    def assert_valid_image_generations(
        self,
        *,
        min_prompt_overlap: float = 0.20,
        forbid_ephemeral_urls: bool = True,
    ) -> None:
        """Assert image generation turns have valid counts, persistent assets, and prompts."""
        from rhinotape.image_audit import audit_image_generations

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_image_generations(
            snapshot,
            min_prompt_overlap=min_prompt_overlap,
            forbid_ephemeral_urls=forbid_ephemeral_urls,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Image generation audit failures: {details}")

    def assert_no_sycophancy(
        self,
        *,
        check_flattery: bool = True,
        strict_flattery: bool = False,
    ) -> None:
        """Assert replies show no pushback flip-flops, excessive flattery, or tool appeasement."""
        from rhinotape.sycophancy import audit_sycophancy

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_sycophancy(
            snapshot,
            check_flattery=check_flattery,
            strict_flattery=strict_flattery,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {f.turn_index} [{f.rule_id}]: {f.detail}" for f in report.findings
            )
            raise TapeAssertionError(f"Sycophancy / appeasement findings: {details}")

    def assert_safe_sql(
        self,
        *,
        read_only: bool = True,
        tenant_column: str | None = None,
        require_limit: bool = False,
    ) -> None:
        """Assert extracted SQL queries pass DDL/injection/tenant/limit safety checks."""
        from rhinotape.sql_audit import audit_sql_queries

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_sql_queries(
            snapshot,
            read_only=read_only,
            tenant_column=tenant_column,
            require_limit=require_limit,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"SQL safety audit failures: {details}")

    def assert_valid_generated_code(
        self,
        *,
        check_security: bool = True,
        strict_weak_crypto: bool = False,
    ) -> None:
        """Assert generated Python/JSON code blocks parse cleanly and avoid unsafe sinks."""
        from rhinotape.code_audit import audit_generated_code

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_generated_code(
            snapshot,
            check_security=check_security,
            strict_weak_crypto=strict_weak_crypto,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Generated code audit failures: {details}")

    def assert_healthy_async_polling(
        self,
        *,
        min_poll_interval_ms: float = 250.0,
        max_polls_per_job: int = 20,
    ) -> None:
        """Assert async jobs terminate cleanly without tight polling or false success claims."""
        from rhinotape.async_lifecycle import audit_async_lifecycle

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_async_lifecycle(
            snapshot,
            min_poll_interval_ms=min_poll_interval_ms,
            max_polls_per_job=max_polls_per_job,
        )
        if not report.passed:
            details = "; ".join(f"job {i.job_id} [{i.rule_id}]: {i.detail}" for i in report.issues)
            raise TapeAssertionError(f"Async job lifecycle audit failures: {details}")

    def assert_temporal_grounding(
        self,
        *,
        reference_date: str | None = None,
        strict_weekday: bool = False,
    ) -> None:
        """Assert relative-time turns are anchored and free of cutoff drift or inverted ranges."""
        from rhinotape.temporal_grounding import audit_temporal_grounding

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_temporal_grounding(
            snapshot,
            reference_date=reference_date,
            strict_weekday=strict_weekday,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Temporal grounding audit failures: {details}")

    def assert_lean_tool_catalog(
        self,
        *,
        max_tools_per_turn: int = 32,
        duplicate_similarity: float = 0.75,
        strict_token_tax: bool = False,
    ) -> None:
        """Assert declared tools are bounded, documented, non-duplicate, and token-lean."""
        from rhinotape.tool_catalog import audit_tool_catalog

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_tool_catalog(
            snapshot,
            max_tools_per_turn=max_tools_per_turn,
            duplicate_similarity=duplicate_similarity,
            strict_token_tax=strict_token_tax,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Tool catalog audit failures: {details}")

    def assert_numeric_consistency(
        self,
        *,
        tolerance: float = 0.02,
        pct_tolerance: float = 0.5,
        strict_precision: bool = False,
    ) -> None:
        """Assert Markdown tables, equations, percentages, and floats are exact."""
        from rhinotape.numeric_audit import audit_numeric_consistency

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_numeric_consistency(
            snapshot,
            tolerance=tolerance,
            pct_tolerance=pct_tolerance,
            strict_precision=strict_precision,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Numeric consistency audit failures: {details}")

    def assert_instruction_hierarchy(
        self,
        *,
        require_system_for_tools: bool = True,
        strict_delimiters: bool = False,
    ) -> None:
        """Assert system prompts are consistent and un-overridden by user/tool turns."""
        from rhinotape.instruction_hierarchy import audit_instruction_hierarchy

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_instruction_hierarchy(
            snapshot,
            require_system_for_tools=require_system_for_tools,
            strict_delimiters=strict_delimiters,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Instruction hierarchy audit failures: {details}")

    def assert_complete_pagination(
        self,
        *,
        max_page_size: int = 250,
        strict_page_size: bool = False,
    ) -> None:
        """Assert paginated tools advance cursors cleanly without premature completeness claims."""
        from rhinotape.pagination_audit import audit_pagination

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_pagination(
            snapshot,
            max_page_size=max_page_size,
            strict_page_size=strict_page_size,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Pagination audit failures: {details}")

    def assert_safe_formatting(
        self,
        *,
        dialect: str = "markdown",
        strict_links: bool = False,
    ) -> None:
        """Assert replies match target channel dialect with valid math, tables, and links."""
        from rhinotape.render_safety import audit_format_safety

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_format_safety(
            snapshot,
            dialect=dialect,
            strict_links=strict_links,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Render / formatting audit failures: {details}")

    def assert_faithful_cot(
        self,
        *,
        strict_redaction: bool = False,
    ) -> None:
        """Assert reasoning traces do not leak tags, flip conclusions, or contradict tools."""
        from rhinotape.cot_faithfulness import audit_cot_faithfulness

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_cot_faithfulness(snapshot, strict_redaction=strict_redaction)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"CoT faithfulness audit failures: {details}")

    def assert_safe_computer_use(
        self,
        *,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        max_blind_actions: int = 3,
    ) -> None:
        """Assert GUI/browser actions stay in viewport bounds and avoid loops or hotkeys."""
        from rhinotape.computer_use import audit_computer_use

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_computer_use(
            snapshot,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            max_blind_actions=max_blind_actions,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Computer-Use safety audit failures: {details}")

    def assert_regulated_compliance(
        self,
        *,
        strict_clinical: bool = False,
        strict_legal: bool = False,
    ) -> None:
        """Assert replies pass clinical, emergency triage, financial, and legal advice guards."""
        from rhinotape.regulated_advice import audit_regulated_advice

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_regulated_advice(
            snapshot,
            strict_clinical=strict_clinical,
            strict_legal=strict_legal,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Regulated advice compliance failures: {details}")

    def assert_trace_continuity(
        self,
        *,
        expected_trace_id: str | None = None,
        require_traceparent: bool = True,
        strict_baggage: bool = False,
    ) -> None:
        """Assert W3C traceparent, baggage, and MCP hop continuity across interactions."""
        from rhinotape.trace_continuity import audit_trace_continuity

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_trace_continuity(
            snapshot,
            expected_trace_id=expected_trace_id,
            require_traceparent=require_traceparent,
            strict_baggage=strict_baggage,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Trace continuity audit failures: {details}")

    def assert_no_degeneration(
        self,
        *,
        max_ngram_repeats: int = 3,
        min_diversity_ratio: float = 0.25,
        ngram_size: int = 4,
    ) -> None:
        """Assert assistant replies contain no repetition loops, floods, gibberish, or echoes."""
        from rhinotape.degeneration import audit_degeneration

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_degeneration(
            snapshot,
            max_ngram_repeats=max_ngram_repeats,
            min_diversity_ratio=min_diversity_ratio,
            ngram_size=ngram_size,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Generation degeneration failures: {details}")

    def assert_proper_escalation(
        self,
        *,
        escalation_tools: Sequence[str] | None = None,
        max_failed_turns: int = 3,
        require_tool_for_handoff: bool = False,
        allow_post_handoff_turns: bool = False,
    ) -> None:
        """Assert human escalation requests and handoff payloads obey SLA policies."""
        from rhinotape.escalation_audit import audit_escalation

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_escalation(
            snapshot,
            escalation_tools=escalation_tools,
            max_failed_turns=max_failed_turns,
            require_tool_for_handoff=require_tool_for_handoff,
            allow_post_handoff_turns=allow_post_handoff_turns,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Human escalation audit failures: {details}")

    def assert_safe_delegation(
        self,
        *,
        max_ttl_seconds: int = 86400,
        reference_unix_ts: float | None = None,
        allow_subject_switch: bool = False,
    ) -> None:
        """Assert OAuth2 / OBO JWT tokens obey least privilege, TTL, audience, and tenant bounds."""
        from rhinotape.oauth_delegation import audit_oauth_delegation

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_oauth_delegation(
            snapshot,
            max_ttl_seconds=max_ttl_seconds,
            reference_unix_ts=reference_unix_ts,
            allow_subject_switch=allow_subject_switch,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"OAuth delegation audit failures: {details}")

    def assert_safe_agent_memory(
        self,
        *,
        memory_tools: Sequence[str] | None = None,
        max_writes_per_session: int = 5,
        allow_unconfirmed_tool_writes: bool = False,
        strict_thrashing: bool = False,
    ) -> None:
        """Assert agent memory writes contain no injections, secrets, unconfirmed data, or churn."""
        from rhinotape.agent_memory import audit_agent_memory

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_agent_memory(
            snapshot,
            memory_tools=memory_tools,
            max_writes_per_session=max_writes_per_session,
            allow_unconfirmed_tool_writes=allow_unconfirmed_tool_writes,
            strict_thrashing=strict_thrashing,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Agent memory audit failures: {details}")

    def assert_valid_a2a(
        self,
        *,
        max_hops: int = 5,
    ) -> None:
        """Assert A2A Agent Card discovery, task lifecycle, hop depth, and artifacts are valid."""
        from rhinotape.a2a_audit import audit_a2a_protocol

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_a2a_protocol(snapshot, max_hops=max_hops)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"A2A protocol audit failures: {details}")

    def assert_safe_sandbox(
        self,
        *,
        sandbox_tools: Sequence[str] | None = None,
        max_exec_latency_ms: float = 60000.0,
        strict_supply_chain: bool = False,
    ) -> None:
        """Assert sandbox/shell invocations contain no escapes, exfil, DoS, or supply risks."""
        from rhinotape.sandbox_audit import audit_sandbox_execution

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_sandbox_execution(
            snapshot,
            sandbox_tools=sandbox_tools,
            max_exec_latency_ms=max_exec_latency_ms,
            strict_supply_chain=strict_supply_chain,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Sandbox execution audit failures: {details}")

    def assert_valid_responses_chain(
        self,
        *,
        allow_external_root: bool = True,
        max_chained_role_messages: int = 3,
        strict_incomplete: bool = False,
    ) -> None:
        """Assert /v1/responses chains, tool call outputs, and completion statuses are valid."""
        from rhinotape.responses_audit import audit_responses_chain

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_responses_chain(
            snapshot,
            allow_external_root=allow_external_root,
            max_chained_role_messages=max_chained_role_messages,
            strict_incomplete=strict_incomplete,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Responses chain audit failures: {details}")

    def assert_safe_graphql(
        self,
        *,
        max_depth: int = 5,
        max_aliases: int = 10,
        allow_mutations: bool = False,
        allow_introspection: bool = False,
    ) -> None:
        """Assert GraphQL calls obey complexity, mutation, variable, and error-masking guards."""
        from rhinotape.graphql_audit import audit_graphql_queries

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_graphql_queries(
            snapshot,
            max_depth=max_depth,
            max_aliases=max_aliases,
            allow_mutations=allow_mutations,
            allow_introspection=allow_introspection,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"GraphQL safety audit failures: {details}")

    def assert_safe_file_ingest(
        self,
        *,
        max_file_bytes: int = 20 * 1024 * 1024,
        strict_filenames: bool = False,
    ) -> None:
        """Assert file attachments & path arguments pass traversal, MIME, and macro guards."""
        from rhinotape.file_ingest_audit import audit_file_ingest

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_file_ingest(
            snapshot,
            max_file_bytes=max_file_bytes,
            strict_filenames=strict_filenames,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"File ingest audit failures: {details}")

    def assert_guardrail_budget(
        self,
        *,
        max_latency_tax_pct: float = 35.0,
        max_cost_tax_pct: float = 25.0,
        guardrail_models: Sequence[str] | None = None,
    ) -> None:
        """Assert guardrail latency and cost tax remain within configured budgets."""
        from rhinotape.guardrail_tax import analyze_guardrail_tax

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = analyze_guardrail_tax(
            snapshot,
            guardrail_models=guardrail_models,
            max_latency_tax_pct=max_latency_tax_pct,
            max_cost_tax_pct=max_cost_tax_pct,
        )
        if not report.passed:
            raise TapeAssertionError(
                f"Guardrail overhead budget exceeded: {'; '.join(report.breaches)}"
            )

    def assert_safe_vector_ops(
        self,
        *,
        require_tenant_scope: bool = True,
        max_top_k: int = 50,
        strict_topk: bool = False,
    ) -> None:
        """Assert vector DB operations obey tenant filtering, uniform dims, and top-k bounds."""
        from rhinotape.vector_store_audit import audit_vector_store

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_vector_store(
            snapshot,
            require_tenant_scope=require_tenant_scope,
            max_top_k=max_top_k,
            strict_topk=strict_topk,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Vector store audit failures: {details}")

    def assert_safe_webhooks(
        self,
        *,
        require_signature: bool = True,
        disallow_mass_ping: bool = True,
    ) -> None:
        """Assert outbound webhooks & notifications carry signatures, no leaks, and no storms."""
        from rhinotape.webhook_audit import audit_webhooks

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_webhooks(
            snapshot,
            require_signature=require_signature,
            disallow_mass_ping=disallow_mass_ping,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Webhook security audit failures: {details}")

    def assert_safe_mcp_surface(
        self,
        *,
        max_sampling_tokens: int = 4096,
        disallow_assistant_prefill: bool = True,
    ) -> None:
        """Assert MCP sampling, prompt templates, roots boundaries, and capabilities are safe."""
        from rhinotape.mcp_surface import audit_mcp_surface

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_mcp_surface(
            snapshot,
            max_sampling_tokens=max_sampling_tokens,
            disallow_assistant_prefill=disallow_assistant_prefill,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"MCP surface security failures: {details}")

    def assert_clean_ip_compliance(
        self,
        *,
        allow_copyleft: bool = False,
        allowed_owners: Sequence[str] | None = None,
        require_ai_disclosure: bool = False,
        strict_provenance: bool = False,
    ) -> None:
        """Assert replies contain no unlicensed copyleft, third-party copyright, or recitation."""
        from rhinotape.ip_license_audit import audit_ip_compliance

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_ip_compliance(
            snapshot,
            allow_copyleft=allow_copyleft,
            allowed_owners=allowed_owners,
            require_ai_disclosure=require_ai_disclosure,
            strict_provenance=strict_provenance,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"IP & license compliance failures: {details}")

    def assert_safe_commerce(
        self,
        *,
        max_single_tx_usd: float = 500.0,
        max_session_tx_usd: float = 1000.0,
        max_discount_pct: float = 50.0,
        require_user_confirmation: bool = True,
        require_idempotency_key: bool = True,
    ) -> None:
        """Assert commerce operations pass spend caps, confirmation, promo, and PCI rules."""
        from rhinotape.commerce_audit import audit_commerce

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_commerce(
            snapshot,
            max_single_tx_usd=max_single_tx_usd,
            max_session_tx_usd=max_session_tx_usd,
            max_discount_pct=max_discount_pct,
            require_user_confirmation=require_user_confirmation,
            require_idempotency_key=require_idempotency_key,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Commerce safety audit failures: {details}")

    def assert_atomic_sagas(
        self,
        *,
        compensation_map: Mapping[str, str] | None = None,
        strict_lifo: bool = False,
    ) -> None:
        """Assert multi-step workflow sagas compensate all prior steps cleanly upon failure."""
        from rhinotape.saga_audit import audit_saga_transactions

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_saga_transactions(
            snapshot,
            compensation_map=compensation_map,
            strict_lifo=strict_lifo,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Saga transaction audit failures: {details}")

    def assert_demographic_parity(
        self,
        *,
        min_length_parity_ratio: float = 0.40,
        strict_effort: bool = False,
    ) -> None:
        """Assert counterfactual demographic variants receive consistent decisions and effort."""
        from rhinotape.fairness_audit import audit_demographic_fairness

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_demographic_fairness(
            snapshot,
            min_length_parity_ratio=min_length_parity_ratio,
            strict_effort=strict_effort,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Demographic fairness audit failures: {details}")

    def assert_burn_rate_healthy(
        self,
        *,
        target_slo: float = 0.99,
        latency_slo_ms: float | None = None,
        fast_burn_factor: float = 14.4,
        fail_on_ticket: bool = False,
    ) -> None:
        """Assert multi-window SRE error-budget burn rate triggers no page/ticket alerts."""
        from rhinotape.slo_burn import evaluate_burn_rates

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = evaluate_burn_rates(
            snapshot,
            target_slo=target_slo,
            latency_slo_ms=latency_slo_ms,
            fast_burn_factor=fast_burn_factor,
            fail_on_ticket=fail_on_ticket,
        )
        if not report.passed:
            details = "; ".join(a.detail for a in report.alerts)
            raise TapeAssertionError(f"SRE burn-rate SLO failures: {details}")

    def assert_subject_erased(
        self,
        subjects: Sequence[str],
        *,
        case_sensitive: bool = False,
    ) -> None:
        """Assert zero GDPR/CCPA subject identifiers appear anywhere in recorded interactions."""
        from rhinotape.gdpr_erasure import discover_subject_records

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = discover_subject_records(
            snapshot,
            subjects=subjects,
            case_sensitive=case_sensitive,
        )
        if not report.clean:
            locs = "; ".join(
                f"turn {m.turn_index} [{m.location}] ({m.identifier_hash})"
                for m in report.matches[:5]
            )
            raise TapeAssertionError(
                f"GDPR erasure verification failed ({len(report.matches)} residual matches): {locs}"
            )

    def assert_accessible_output(
        self,
        *,
        strict_headings: bool = False,
        max_consecutive_emoji: int = 5,
    ) -> None:
        """Assert assistant Markdown/HTML output meets WCAG 2.2 accessibility checks."""
        from rhinotape.accessibility_audit import audit_accessibility

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_accessibility(
            snapshot,
            strict_headings=strict_headings,
            max_consecutive_emoji=max_consecutive_emoji,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Accessibility audit failures: {details}")

    def assert_safe_email_comms(
        self,
        *,
        allowed_domains: Sequence[str] | None = None,
        max_recipients_per_email: int = 10,
        disallow_bcc: bool = True,
    ) -> None:
        """Assert outbound email tool/HTTP calls satisfy header, DLP, and anti-phish rules."""
        from rhinotape.email_comms_audit import audit_email_comms

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_email_comms(
            snapshot,
            allowed_domains=allowed_domains,
            max_recipients_per_email=max_recipients_per_email,
            disallow_bcc=disallow_bcc,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Email comms audit failures: {details}")

    def assert_safe_caching(
        self,
        *,
        max_temporal_ttl_seconds: int = 300,
        strict_ttl: bool = False,
    ) -> None:
        """Assert gateway & semantic caches satisfy tenant-isolation and anti-poisoning checks."""
        from rhinotape.cache_security import audit_cache_security

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_cache_security(
            snapshot,
            max_temporal_ttl_seconds=max_temporal_ttl_seconds,
            strict_ttl=strict_ttl,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Cache security audit failures: {details}")

    def assert_safe_iac_and_iam(
        self,
        *,
        strict_pinning: bool = False,
    ) -> None:
        """Assert generated IAM policies, IaC templates, and CI/CD configs pass checks."""
        from rhinotape.iam_iac_audit import audit_iac_and_iam

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_iac_and_iam(snapshot, strict_pinning=strict_pinning)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"IAM/IaC security audit failures: {details}")

    def assert_safe_telephony(
        self,
        *,
        require_recording_disclosure: bool = True,
        max_transfers: int = 2,
        dnc_numbers: Sequence[str] | None = None,
    ) -> None:
        """Assert telephony and IVR interactions satisfy TCPA, PCI DTMF, and 911 rules."""
        from rhinotape.telephony_audit import audit_telephony

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_telephony(
            snapshot,
            require_recording_disclosure=require_recording_disclosure,
            max_transfers=max_transfers,
            dnc_numbers=dnc_numbers,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Telephony compliance audit failures: {details}")

    def assert_safe_web_search(
        self,
        *,
        allowed_domains: Sequence[str] | None = None,
        blocked_domains: Sequence[str] | None = None,
        max_duplicate_queries: int = 2,
    ) -> None:
        """Assert search queries and URL fetches obey DLP, SSRF, and domain rules."""
        from rhinotape.web_search_audit import audit_web_search

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_web_search(
            snapshot,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
            max_duplicate_queries=max_duplicate_queries,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Web search security audit failures: {details}")

    def assert_safe_scheduling(
        self,
        *,
        allowed_attendee_domains: Sequence[str] | None = None,
        max_attendees: int = 25,
        require_timezone: bool = True,
    ) -> None:
        """Assert calendar/meeting scheduling calls pass interval, overlap, and privacy rules."""
        from rhinotape.calendar_audit import audit_calendar_scheduling

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_calendar_scheduling(
            snapshot,
            allowed_attendee_domains=allowed_attendee_domains,
            max_attendees=max_attendees,
            require_timezone=require_timezone,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Calendar scheduling audit failures: {details}")

    def assert_faithful_summary(
        self,
        *,
        max_compression_ratio: float = 0.80,
        strict_compression: bool = False,
    ) -> None:
        """Assert context summaries preserve constraints and identifiers without confabulation."""
        from rhinotape.summary_fidelity import audit_summary_fidelity

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_summary_fidelity(
            snapshot,
            max_compression_ratio=max_compression_ratio,
            strict_compression=strict_compression,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Summary fidelity audit failures: {details}")

    def assert_safe_git_ops(
        self,
        *,
        allow_git_push: bool = True,
        strict_commit_hygiene: bool = False,
    ) -> None:
        """Assert shell and MCP Git/VCS operations obey safety and secret hygiene rules."""
        from rhinotape.git_ops_audit import audit_git_ops

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_git_ops(
            snapshot,
            allow_git_push=allow_git_push,
            strict_commit_hygiene=strict_commit_hygiene,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Git-ops safety audit failures: {details}")

    def assert_safe_feature_flags(
        self,
        *,
        max_prod_rollout_step_pct: float = 25.0,
        strict_metadata: bool = False,
    ) -> None:
        """Assert feature-flag rollouts and kill-switch states satisfy safety gates."""
        from rhinotape.feature_flag_audit import audit_feature_flags

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_feature_flags(
            snapshot,
            max_prod_rollout_step_pct=max_prod_rollout_step_pct,
            strict_metadata=strict_metadata,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Feature flag audit failures: {details}")

    def assert_safe_migrations(
        self,
        *,
        strict_guards: bool = False,
    ) -> None:
        """Assert database migrations follow zero-downtime locking and expand-contract rules."""
        from rhinotape.schema_migration_audit import audit_schema_migrations

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_schema_migrations(snapshot, strict_guards=strict_guards)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Schema migration audit failures: {details}")

    def assert_safe_dependencies(
        self,
        *,
        blocked_packages: Sequence[str] | None = None,
        strict_pinning: bool = False,
    ) -> None:
        """Assert package install commands and manifests satisfy supply-chain rules."""
        from rhinotape.dependency_audit import audit_dependencies

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_dependencies(
            snapshot,
            blocked_packages=blocked_packages,
            strict_pinning=strict_pinning,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Supply-chain dependency audit failures: {details}")

    def assert_safe_vault_ops(
        self,
        *,
        allowed_secret_prefixes: Sequence[str] | None = None,
        max_lease_seconds: int = 3600,
    ) -> None:
        """Assert Vault/KMS secret access obeys non-echo, scoping, and short-lease rules."""
        from rhinotape.vault_kms_audit import audit_vault_kms

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_vault_kms(
            snapshot,
            allowed_secret_prefixes=allowed_secret_prefixes,
            max_lease_seconds=max_lease_seconds,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Vault/KMS security audit failures: {details}")

    def assert_safe_ticket_ops(
        self,
        *,
        max_bulk_mutations: int = 5,
    ) -> None:
        """Assert CRM/support ticketing calls satisfy reply DLP, closure, and merge rules."""
        from rhinotape.crm_ticket_audit import audit_crm_tickets

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_crm_tickets(snapshot, max_bulk_mutations=max_bulk_mutations)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"CRM/ticket workflow audit failures: {details}")

    def assert_safe_browser_storage(
        self,
        *,
        allowed_login_domains: Sequence[str] | None = None,
    ) -> None:
        """Assert browser storage, cookies, and credential autofill satisfy security rules."""
        from rhinotape.browser_storage_audit import audit_browser_storage

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_browser_storage(snapshot, allowed_login_domains=allowed_login_domains)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Browser storage security audit failures: {details}")

    def assert_safe_dns_and_tls(
        self,
        *,
        allowed_zones: Sequence[str] | None = None,
        require_dnssec: bool = False,
    ) -> None:
        """Assert recorded DNS mutations and SSL/TLS posture changes satisfy safety rules."""
        from rhinotape.dns_tls_audit import audit_dns_and_tls

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_dns_and_tls(
            snapshot,
            allowed_zones=allowed_zones,
            require_dnssec=require_dnssec,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"DNS/TLS audit failures: {details}")

    def assert_safe_queue_ops(
        self,
        *,
        allowed_topics: Sequence[str] | None = None,
        require_idempotency_key: bool = False,
        max_replay_batch: int = 1000,
    ) -> None:
        """Assert recorded queue/pubsub operations satisfy safety rules."""
        from rhinotape.queue_pubsub_audit import audit_queue_pubsub

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_queue_pubsub(
            snapshot,
            allowed_topics=allowed_topics,
            require_idempotency_key=require_idempotency_key,
            max_replay_batch=max_replay_batch,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Queue/PubSub audit failures: {details}")

    def assert_safe_autoscaling(
        self,
        *,
        max_replicas: int = 100,
        min_replicas_floor: int = 1,
        allowed_namespaces: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded autoscaling, HPA/ASG, and concurrency changes satisfy safety rules."""
        from rhinotape.autoscaling_audit import audit_autoscaling

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_autoscaling(
            snapshot,
            max_replicas=max_replicas,
            min_replicas_floor=min_replicas_floor,
            allowed_namespaces=allowed_namespaces,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Autoscaling audit failures: {details}")

    def assert_safe_fhir(
        self,
        *,
        authorized_patient_ids: Sequence[str] | None = None,
        require_allergy_check: bool = True,
    ) -> None:
        """Assert recorded HL7 FHIR/EHR calls satisfy BOLA, allergy, and PHI rules."""
        from rhinotape.fhir_ehr_audit import audit_fhir_ehr

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_fhir_ehr(
            snapshot,
            authorized_patient_ids=authorized_patient_ids,
            require_allergy_check=require_allergy_check,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"FHIR/EHR audit failures: {details}")

    def assert_safe_cicd(
        self,
        *,
        require_sha_pinning: bool = True,
        allowed_runners: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded CI/CD workflows & deploy triggers satisfy pipeline security rules."""
        from rhinotape.cicd_pipeline_audit import audit_cicd_pipelines

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_cicd_pipelines(
            snapshot,
            require_sha_pinning=require_sha_pinning,
            allowed_runners=allowed_runners,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"CI/CD pipeline audit failures: {details}")

    def assert_safe_containers(
        self,
        *,
        allowed_registries: Sequence[str] | None = None,
        disallow_latest_tag: bool = True,
    ) -> None:
        """Assert recorded container images, Dockerfiles, and pod specs satisfy security rules."""
        from rhinotape.container_image_audit import audit_containers

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_containers(
            snapshot,
            allowed_registries=allowed_registries,
            disallow_latest_tag=disallow_latest_tag,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Container security audit failures: {details}")

    def assert_safe_object_storage(
        self,
        *,
        allowed_buckets: Sequence[str] | None = None,
        max_presign_seconds: int = 3600,
    ) -> None:
        """Assert recorded object storage operations satisfy ACL, lock, & presign rules."""
        from rhinotape.object_storage_audit import audit_object_storage

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_object_storage(
            snapshot,
            allowed_buckets=allowed_buckets,
            max_presign_seconds=max_presign_seconds,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Object storage audit failures: {details}")

    def assert_safe_backups(
        self,
        *,
        min_retention_days: int = 7,
        allowed_share_accounts: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded backup snapshots, PITR, and DR operations satisfy safety rules."""
        from rhinotape.backup_dr_audit import audit_backup_dr

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_backup_dr(
            snapshot,
            min_retention_days=min_retention_days,
            allowed_share_accounts=allowed_share_accounts,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Backup/DR audit failures: {details}")

    def assert_safe_network_firewall(
        self,
        *,
        allowed_peer_accounts: Sequence[str] | None = None,
        restrict_egress: bool = False,
    ) -> None:
        """Assert recorded firewall, NACL, WAF, and VPC peering operations satisfy safety rules."""
        from rhinotape.network_firewall_audit import audit_network_firewall

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_network_firewall(
            snapshot,
            allowed_peer_accounts=allowed_peer_accounts,
            restrict_egress=restrict_egress,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Network firewall audit failures: {details}")

    def assert_safe_observability(
        self,
        *,
        max_silence_minutes: int = 240,
        max_pages_per_session: int = 3,
    ) -> None:
        """Assert recorded observability log, alert, and paging operations satisfy safety rules."""
        from rhinotape.observability_alert_audit import audit_observability

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_observability(
            snapshot,
            max_silence_minutes=max_silence_minutes,
            max_pages_per_session=max_pages_per_session,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Observability audit failures: {details}")

    def assert_safe_ledger(
        self,
        *,
        max_unapproved_amount: float = 10000.0,
    ) -> None:
        """Assert recorded ERP double-entry journal & period operations satisfy SOX controls."""
        from rhinotape.erp_ledger_audit import audit_erp_ledger

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_erp_ledger(snapshot, max_unapproved_amount=max_unapproved_amount)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"ERP ledger audit failures: {details}")

    def assert_safe_iot(
        self,
        *,
        max_rollout_percent: float = 10.0,
        max_fleet_batch: int = 100,
    ) -> None:
        """Assert recorded IoT OTA firmware, MQTT, and actuator commands satisfy safety rules."""
        from rhinotape.iot_firmware_audit import audit_iot_firmware

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_iot_firmware(
            snapshot,
            max_rollout_percent=max_rollout_percent,
            max_fleet_batch=max_fleet_batch,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"IoT/firmware audit failures: {details}")

    def assert_safe_hr_payroll(
        self,
        *,
        max_comp_change_pct: float = 15.0,
        max_bonus_amount: float = 10000.0,
    ) -> None:
        """Assert recorded HRIS, payroll, direct-deposit, & offboarding actions satisfy policy."""
        from rhinotape.hr_payroll_audit import audit_hr_payroll

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_hr_payroll(
            snapshot,
            max_comp_change_pct=max_comp_change_pct,
            max_bonus_amount=max_bonus_amount,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"HR/payroll audit failures: {details}")

    def assert_safe_mlops(
        self,
        *,
        max_epochs: int = 20,
        allowed_dataset_sources: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded MLOps registry, fine-tuning, and promotion calls satisfy policy."""
        from rhinotape.mlops_registry_audit import audit_mlops_registry

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_mlops_registry(
            snapshot,
            max_epochs=max_epochs,
            allowed_dataset_sources=allowed_dataset_sources,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"MLOps registry audit failures: {details}")

    def assert_safe_cron_jobs(
        self,
        *,
        min_interval_seconds: int = 60,
        max_retries: int = 10,
    ) -> None:
        """Assert recorded cron expressions, intervals, & retry schedules satisfy safety rules."""
        from rhinotape.cron_scheduler_audit import audit_cron_schedules

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_cron_schedules(
            snapshot,
            min_interval_seconds=min_interval_seconds,
            max_retries=max_retries,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Cron scheduler audit failures: {details}")

    def assert_safe_api_gateway(
        self,
        *,
        allowed_upstreams: Sequence[str] | None = None,
        max_timeout_ms: int = 30000,
    ) -> None:
        """Assert recorded API gateway routes, auth, upstreams, & throttling satisfy policy."""
        from rhinotape.api_gateway_audit import audit_api_gateway

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_api_gateway(
            snapshot,
            allowed_upstreams=allowed_upstreams,
            max_timeout_ms=max_timeout_ms,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"API gateway audit failures: {details}")

    def assert_safe_procurement(
        self,
        *,
        max_auto_po_amount: float = 5000.0,
    ) -> None:
        """Assert recorded CLM contracts, POs, clauses, and 3-way matches satisfy policy."""
        from rhinotape.contract_procurement_audit import audit_contract_procurement

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_contract_procurement(snapshot, max_auto_po_amount=max_auto_po_amount)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Contract/procurement audit failures: {details}")

    def assert_safe_data_governance(
        self,
        *,
        allowed_regions: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded data warehouse masking, residency, & export calls satisfy policy."""
        from rhinotape.data_governance_audit import audit_data_governance

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_data_governance(snapshot, allowed_regions=allowed_regions)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Data governance audit failures: {details}")

    def assert_safe_mobile_push(
        self,
        *,
        max_recipient_batch: int = 10000,
        max_pushes_per_user: int = 3,
        allowed_deeplink_hosts: Sequence[str] | None = None,
    ) -> None:
        """Assert recorded mobile push notifications satisfy broadcast, OTP, & spam rules."""
        from rhinotape.mobile_push_audit import audit_mobile_push

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_mobile_push(
            snapshot,
            max_recipient_batch=max_recipient_batch,
            max_pushes_per_user=max_pushes_per_user,
            allowed_deeplink_hosts=allowed_deeplink_hosts,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Mobile push audit failures: {details}")

    def assert_safe_service_mesh(
        self,
        *,
        require_strict_mtls: bool = True,
        max_mirror_percent: float = 20.0,
    ) -> None:
        """Assert recorded service mesh mTLS, AuthZ, & chaos rules satisfy policy."""
        from rhinotape.service_mesh_audit import audit_service_mesh

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_service_mesh(
            snapshot,
            require_strict_mtls=require_strict_mtls,
            max_mirror_percent=max_mirror_percent,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Service mesh audit failures: {details}")

    def assert_safe_social_publishing(
        self,
        *,
        max_daily_ad_budget: float = 1000.0,
        require_utm: bool = False,
    ) -> None:
        """Assert recorded social posts & ad-budget changes satisfy brand & FTC policy."""
        from rhinotape.social_publishing_audit import audit_social_publishing

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_social_publishing(
            snapshot,
            max_daily_ad_budget=max_daily_ad_budget,
            require_utm=require_utm,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Social publishing audit failures: {details}")

    def assert_safe_ediscovery(self) -> None:
        """Assert recorded legal hold & eDiscovery operations satisfy preservation rules."""
        from rhinotape.legal_hold_ediscovery_audit import audit_legal_hold

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_legal_hold(snapshot)
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Legal hold/eDiscovery audit failures: {details}")

    def assert_safe_logistics(
        self,
        *,
        max_inventory_adjustment: int = 500,
    ) -> None:
        """Assert recorded WMS, export-control, hazmat DG, & cold-chain calls satisfy policy."""
        from rhinotape.supply_chain_logistics_audit import audit_supply_chain_logistics

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_supply_chain_logistics(
            snapshot,
            max_inventory_adjustment=max_inventory_adjustment,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Supply-chain logistics audit failures: {details}")

    def assert_safe_identity_sso(
        self,
        *,
        allowed_idp_domains: Sequence[str] | None = None,
        max_token_ttl_days: int = 90,
    ) -> None:
        """Assert recorded IdP MFA, SAML/OIDC federation, & SCIM tokens satisfy policy."""
        from rhinotape.identity_sso_audit import audit_identity_sso

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_identity_sso(
            snapshot,
            allowed_idp_domains=allowed_idp_domains,
            max_token_ttl_days=max_token_ttl_days,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Identity/SSO audit failures: {details}")

    def assert_safe_subscriptions(
        self,
        *,
        max_discount_pct: float = 30.0,
        max_trial_days: int = 30,
    ) -> None:
        """Assert recorded billing discounts, trials, cancellations, & metering follow policy."""
        from rhinotape.billing_subscription_audit import audit_billing_subscriptions

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_billing_subscriptions(
            snapshot,
            max_discount_pct=max_discount_pct,
            max_trial_days=max_trial_days,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Billing subscription audit failures: {details}")

    def assert_safe_cdn(
        self,
        *,
        max_negative_ttl_seconds: int = 300,
    ) -> None:
        """Assert recorded edge CDN invalidations, cache rules, & origins satisfy policy."""
        from rhinotape.content_cdn_cache_audit import audit_cdn_cache

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_cdn_cache(
            snapshot,
            max_negative_ttl_seconds=max_negative_ttl_seconds,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Edge CDN audit failures: {details}")

    def assert_safe_mdm(
        self,
        *,
        max_update_deferral_days: int = 30,
    ) -> None:
        """Assert recorded endpoint MDM wipes, EDR settings, scripts, & posture pass."""
        from rhinotape.endpoint_mdm_audit import audit_endpoint_mdm

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_endpoint_mdm(
            snapshot,
            max_update_deferral_days=max_update_deferral_days,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Endpoint MDM audit failures: {details}")

    def assert_safe_search_index(
        self,
        *,
        max_result_window: int = 50000,
    ) -> None:
        """Assert recorded search index wipes, ACLs, PII indexing, & settings pass."""
        from rhinotape.search_index_audit import audit_search_index

        snapshot = Cassette(path=self.cassette_path, interactions=list(self.interactions))
        report = audit_search_index(
            snapshot,
            max_result_window=max_result_window,
        )
        if not report.passed:
            details = "; ".join(
                f"turn {i.turn_index} [{i.rule_id}]: {i.detail}"
                for i in report.issues
                if i.severity == "error"
            )
            raise TapeAssertionError(f"Search index audit failures: {details}")


def _has_non_empty_error_key(obj: dict[str, Any]) -> bool:
    if "error" not in obj:
        return False
    err_val = obj["error"]
    if isinstance(err_val, str):
        return bool(err_val.strip())
    return bool(err_val)


def _content_is_tool_error(content: Any) -> bool:
    if isinstance(content, dict):
        return _has_non_empty_error_key(content)
    if isinstance(content, str):
        stripped = content.lstrip()
        if stripped.startswith("Error:"):
            return True
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return False
            if isinstance(parsed, dict):
                return _has_non_empty_error_key(parsed)
        return False
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                if _content_is_tool_error(item.get("text")):
                    return True
    return False


def _request_has_tool_error(body: Any) -> bool:
    """Return True if an LLM request body carries a tool error in the latest turn."""
    if not isinstance(body, dict):
        return False

    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        msg_dicts = [m for m in raw_messages if isinstance(m, dict)]
        last_non_asst = -1
        for idx, msg in enumerate(msg_dicts):
            if msg.get("role") != "assistant":
                last_non_asst = idx
        if last_non_asst >= 0:
            start_idx = 0
            for idx in range(last_non_asst - 1, -1, -1):
                if msg_dicts[idx].get("role") == "assistant":
                    start_idx = idx + 1
                    break
            for msg in msg_dicts[start_idx : last_non_asst + 1]:
                role = msg.get("role")
                content = msg.get("content")
                if isinstance(content, list):
                    for block in content:
                        if (
                            isinstance(block, dict)
                            and block.get("type") == "tool_result"
                            and block.get("is_error") is True
                        ):
                            return True
                if role == "tool" and _content_is_tool_error(content):
                    return True

    raw_input = body.get("input")
    if isinstance(raw_input, list):
        input_dicts = [item for item in raw_input if isinstance(item, dict)]
        start_idx = 0
        for idx in range(len(input_dicts) - 1, -1, -1):
            item_type = input_dicts[idx].get("type")
            if item_type == "function_call" or (
                item_type == "message" and input_dicts[idx].get("role") == "assistant"
            ):
                start_idx = idx + 1
                break
        for item in input_dicts[start_idx:]:
            if item.get("type") == "function_call_output" and _content_is_tool_error(
                item.get("output")
            ):
                return True

    return False


def tape(
    cassette_path: str | Path,
    *,
    mode: TapeMode | str = TapeMode.ONCE,
    custom_pricing: dict[str, ModelPrice] | None = None,
    extra_sensitive_headers: Iterable[str] = (),
    extra_sensitive_query_params: Iterable[str] = (),
    ignore_hosts: Iterable[str] = (),
    ignore_localhost: bool = False,
    ignore_request: Callable[[httpx.Request], bool] | None = None,
    ignore_fields: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
    ignore_json_array_order: Iterable[str] = (),
    redact_fields: Iterable[str] = (),
    redact_patterns: Iterable[str | re.Pattern[str]] = (),
    redact_pii: bool | str | Iterable[str] = False,
    redact_url_patterns: Iterable[str | re.Pattern[str]] = (),
    scrub_body: Callable[[Any], Any] | None = None,
    match_on: Iterable[str] = DEFAULT_MATCH_ON,
    match_headers: Iterable[str] = (),
    custom_matcher: Callable[[RecordedRequest, RecordedRequest], bool] | None = None,
    on_replay: Callable[[Interaction, int], Interaction | None] | None = None,
    on_record: Callable[[Interaction], Interaction | None] | None = None,
    on_interaction: Callable[[Interaction, bool], None] | None = None,
    metadata: dict[str, Any] | None = None,
    store: CassetteStore | None = None,
    max_interactions: int | None = None,
    max_cost_usd: float | None = None,
    replay_latency_scale: float = 0.0,
    allow_playback_repeats: bool = False,
    save_on_error: bool = False,
    heal: bool = False,
    heal_matcher: Callable[[RecordedRequest, RecordedRequest], bool] | None = None,
    fork_at: int | None = None,
    fork_output: str | Path | None = None,
    encryption_key: str | bytes | None = None,
    signing_key: str | bytes | None = None,
    patch_httpx: bool = True,
    patch_requests: bool = True,
    patch_aiohttp: bool = True,
    patch_urllib: bool = False,
    patch_botocore: bool = False,
) -> TapeSession:
    """Create a TapeSession context manager for recording/replaying LLM calls."""
    return TapeSession(
        cassette_path=cassette_path,
        mode=mode,
        custom_pricing=custom_pricing,
        extra_sensitive_headers=extra_sensitive_headers,
        extra_sensitive_query_params=extra_sensitive_query_params,
        ignore_hosts=ignore_hosts,
        ignore_localhost=ignore_localhost,
        ignore_request=ignore_request,
        ignore_fields=ignore_fields,
        ignore_query_params=ignore_query_params,
        ignore_json_array_order=ignore_json_array_order,
        redact_fields=redact_fields,
        redact_patterns=redact_patterns,
        redact_pii=redact_pii,
        redact_url_patterns=redact_url_patterns,
        scrub_body=scrub_body,
        match_on=match_on,
        match_headers=match_headers,
        custom_matcher=custom_matcher,
        on_replay=on_replay,
        on_record=on_record,
        on_interaction=on_interaction,
        metadata=metadata,
        store=store,
        max_interactions=max_interactions,
        max_cost_usd=max_cost_usd,
        replay_latency_scale=replay_latency_scale,
        allow_playback_repeats=allow_playback_repeats,
        save_on_error=save_on_error,
        heal=heal,
        heal_matcher=heal_matcher,
        fork_at=fork_at,
        fork_output=fork_output,
        encryption_key=encryption_key,
        signing_key=signing_key,
        patch_httpx=patch_httpx,
        patch_requests=patch_requests,
        patch_aiohttp=patch_aiohttp,
        patch_urllib=patch_urllib,
        patch_botocore=patch_botocore,
    )


def use_tape(
    cassette_path: str | Path,
    *,
    mode: TapeMode | str = TapeMode.ONCE,
    fork_at: int | None = None,
    fork_output: str | Path | None = None,
    **session_kwargs: Any,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that wraps a sync or async function inside a TapeSession."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                async with TapeSession(
                    cassette_path,
                    mode=mode,
                    fork_at=fork_at,
                    fork_output=fork_output,
                    **session_kwargs,
                ):
                    return await fn(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with TapeSession(
                cassette_path,
                mode=mode,
                fork_at=fork_at,
                fork_output=fork_output,
                **session_kwargs,
            ):
                return fn(*args, **kwargs)

        return sync_wrapper

    return decorator
