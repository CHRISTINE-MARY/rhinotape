"""Local HTTP replay & reverse-proxy server with polyglot control plane for any HTTP client."""

from __future__ import annotations

import codecs
import contextlib
import copy
import hmac
import http.server
import io
import json
import math
import os
import random
import re
import select
import socket
import ssl
import struct
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit, urlunsplit

import httpx

from rhinotape._version import __version__
from rhinotape.cassette import (
    CASSETTE_EXTENSIONS,
    MAX_CASSETTE_BYTES,
    Cassette,
    _validate_fork_at,
    _validate_fork_output_path,
    is_cassette_file,
    iter_cassette_files,
)
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeMode,
)
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks, split_sse_chunks
from rhinotape.pricing import ModelPrice
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    compile_patterns,
    compile_sensitive_headers,
    decode_body_with_encoding,
    encode_body_with_encoding,
    fingerprint_request,
    redact_body,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
    validate_match_on,
)
from rhinotape.server_ui import render_live_console_html
from rhinotape.websocket_tape import (
    WSCassette,
    WSFrame,
    _decode_raw_ws_payload,
    _encode_ws_outbound_frame,
    _normalize_ws_compare_key,
    _scrub_ws_payload,
    compute_ws_accept_key,
    encode_ws_wire_frame,
    is_ws_cassette_path,
    read_ws_wire_frame,
)

_STRIP_HEADERS = frozenset(
    {"content-encoding", "transfer-encoding", "content-length", "connection", "keep-alive"}
)
_HOP_BY_HOP_REQ_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
        "accept-encoding",
        "x-tape-upstream",
        "x-tape-name",
        "x-tape-admin-token",
    }
)


class _PrefixedBinaryReader:
    """Expose pre-drained buffered bytes followed by an unbuffered socket stream."""

    def __init__(self, prefix: bytes, raw: Any) -> None:
        self._buf = prefix
        self._pos = 0
        self._raw = raw

    def has_buffered(self) -> bool:
        return self._pos < len(self._buf)

    def read(self, n: int = -1) -> bytes:
        if n == 0:
            return b""
        if self._pos < len(self._buf):
            if n < 0:
                chunk = self._buf[self._pos :]
                self._buf = b""
                self._pos = 0
                return chunk
            end = min(len(self._buf), self._pos + n)
            chunk = self._buf[self._pos : end]
            self._pos = end
            if self._pos >= len(self._buf):
                self._buf = b""
                self._pos = 0
            return chunk
        data = self._raw.read(n)
        return data if data is not None else b""


def _open_ws_client_reader(rfile: Any, sock: Any) -> tuple[Any, Callable[[], bool], Any]:
    """Drain excess bytes from `rfile` and switch client WS reads to unbuffered I/O."""
    if not isinstance(rfile, io.BufferedReader) or not hasattr(sock, "makefile"):
        return rfile, lambda: False, None
    chunks: list[bytes] = []
    orig_timeout = sock.gettimeout() if hasattr(sock, "gettimeout") else None
    try:
        sock.settimeout(0.0)
        while True:
            try:
                chunk = rfile.read1(65536)
            except (BlockingIOError, ssl.SSLWantReadError):
                break
            if not chunk:
                break
            chunks.append(chunk)
    except OSError:
        return rfile, lambda: False, None
    finally:
        with contextlib.suppress(OSError):
            sock.settimeout(orig_timeout)
    raw_client = sock.makefile("rb", buffering=0)
    reader = _PrefixedBinaryReader(b"".join(chunks), raw_client)
    return reader, reader.has_buffered, raw_client


AUTO_PROVIDER_ROUTES: dict[str, str] = {
    "/openai": "https://api.openai.com",
    "/anthropic": "https://api.anthropic.com",
    "/gemini": "https://generativelanguage.googleapis.com",
    "/cohere": "https://api.cohere.com",
    "/ollama": "http://127.0.0.1:11434",
}
_CORS_ALLOW_METHODS = "GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD"
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
_MAX_CHUNK_LINE_BYTES = 4096
_MAX_TRAILER_LINES = 64
_HANDLED_EXT_KEY = "_rhinotape_handled"
_VALID_ASSERT_KEYS = frozenset(
    {
        "call_count",
        "max_tokens",
        "max_cost_usd",
        "max_latency_ms",
        "no_errors",
        "tool_called",
        "no_tool_called",
        "tool_sequence",
        "text_contains",
        "no_unused_interactions",
    }
)
_VALID_CHAOS_KEYS = frozenset(
    {
        "enabled",
        "fail_status",
        "fail_rate",
        "seed",
        "extra_latency_ms",
        "corrupt_json",
        "truncate_stream_chunks",
    }
)
_VALID_PATCH_KEYS = frozenset({"status_code", "body", "headers", "latency_ms"})
_MAX_EVENT_HISTORY = 200
_MAX_SSE_SUBSCRIBERS = 16
_CORRUPT_JSON_BYTES = b'{"choices":[{"message":'
_UI_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)


_SSE_EVENT_BOUNDARY_RE = re.compile(rb"\r?\n\r?\n")


def _extract_complete_sse_events(buf: bytearray) -> list[bytes]:
    """Pop complete SSE frames (delimited by blank lines) from `buf` in place."""
    events: list[bytes] = []
    while True:
        match = _SSE_EVENT_BOUNDARY_RE.search(buf)
        if match is None:
            break
        end = match.end()
        events.append(bytes(buf[:end]))
        del buf[:end]
    return events


def _default_chaos_state() -> dict[str, Any]:
    return {
        "enabled": False,
        "fail_status": None,
        "fail_rate": 1.0,
        "seed": None,
        "extra_latency_ms": 0.0,
        "corrupt_json": False,
        "truncate_stream_chunks": None,
    }


def _serialize_interaction_detail(
    inter: Interaction,
    *,
    index: int | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "method": inter.request.method,
        "url": inter.request.url,
        "status_code": inter.response.status_code,
        "latency_ms": round(inter.latency_ms, 2) if math.isfinite(inter.latency_ms) else 0.0,
        "provider": inter.llm.provider,
        "model": inter.llm.model,
        "usage": inter.llm.usage.to_dict(),
        "estimated_cost_usd": round(inter.llm.estimated_cost_usd, 8)
        if math.isfinite(inter.llm.estimated_cost_usd)
        else 0.0,
        "tool_calls": [tc.to_dict() for tc in inter.llm.tool_calls],
        "text": inter.llm.text,
        "thinking": inter.llm.thinking,
        "is_stream": inter.llm.is_stream,
        "request_headers": dict(inter.request.headers),
        "request_body": inter.request.body,
        "response_headers": dict(inter.response.headers),
        "response_body": inter.response.body,
        "body_encoding": inter.response.body_encoding,
        "stream_chunks": (
            list(inter.response.stream_chunks) if inter.response.stream_chunks is not None else None
        ),
    }
    if index is not None:
        payload["index"] = index
    if source is not None:
        payload["source"] = source
    return payload


def _extract_path_and_query(raw_target: str) -> tuple[str, str]:
    """Extract normalized HTTP path and query from a request target safely via urlsplit."""
    if raw_target.startswith("//"):
        parts = urlsplit("/" + raw_target.lstrip("/"))
    else:
        parts = urlsplit(raw_target)
    req_path = parts.path if parts.path.startswith("/") else f"/{parts.path}"
    return req_path, parts.query


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {val!r} is not allowed")


def _parse_json_object_strict(raw_bytes: bytes) -> dict[str, Any] | None:
    try:
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(text, parse_constant=_reject_nonfinite_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


class _BorrowedSyncTransport(httpx.BaseTransport):
    """Delegates to a caller-owned httpx.BaseTransport without closing it on Client.close()."""

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._inner.handle_request(request)

    def close(self) -> None:
        pass


class _KeepAliveThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer with HTTP/1.1 daemon worker threads for instant shutdown."""

    daemon_threads = True
    block_on_close = False


class TapeReplayServer:
    """Thread-safe local HTTP reverse-proxy & replay server with `/__tape__/*` control plane.

    Matches incoming requests by ``(method, path, body)`` by default so SDKs in Python,
    Node/TypeScript, Go, Rust, Java, Ruby, or browsers pointed at ``http://127.0.0.1:<port>``
    transparently record and replay cassettes offline.
    """

    def __init__(
        self,
        source: str | Path | Cassette | WSCassette,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        mode: TapeMode | str = TapeMode.REPLAY,
        upstream_url: str | None = None,
        upstream_transport: httpx.BaseTransport | None = None,
        routes: Mapping[str, str] | None = None,
        allow_header_upstream: bool = False,
        allowed_upstream_hosts: Iterable[str] = (),
        admin_token: str | None = None,
        allow_playback_repeats: bool = True,
        ignore_fields: Iterable[str] = (),
        ignore_query_params: Iterable[str] = (),
        ignore_json_array_order: Iterable[str] = (),
        match_on: Iterable[str] = ("method", "path", "body"),
        match_headers: Iterable[str] = (),
        extra_sensitive_headers: Iterable[str] = (),
        extra_sensitive_query_params: Iterable[str] = (),
        redact_fields: Iterable[str] = (),
        redact_patterns: Iterable[str | re.Pattern[str]] = (),
        redact_pii: bool | str | Iterable[str] = False,
        redact_url_patterns: Iterable[str | re.Pattern[str]] = (),
        custom_pricing: dict[str, ModelPrice] | None = None,
        enable_cors: bool = False,
        enable_ui: bool = False,
        cassette_dir: str | Path | None = None,
        auto_save: bool = True,
        fork_at: int | None = None,
        fork_output: str | Path | None = None,
        encryption_key: str | bytes | None = None,
        replay_latency_scale: float = 0.0,
        max_request_bytes: int = 10 * 1024 * 1024,
        request_timeout: float = 30.0,
        ws_source: str | Path | WSCassette | None = None,
    ) -> None:
        coerced_mode = TapeMode.coerce(mode)
        if coerced_mode is TapeMode.NONE:
            raise ValueError(
                "TapeReplayServer does not support mode='none'; "
                "expected replay, once, record, or new_episodes."
            )
        if (
            isinstance(replay_latency_scale, bool)
            or not math.isfinite(replay_latency_scale)
            or replay_latency_scale < 0.0
        ):
            raise ValueError("replay_latency_scale must be a finite number >= 0.0")
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes < 0
        ):
            raise ValueError("max_request_bytes must be an integer >= 0")
        if (
            isinstance(request_timeout, bool)
            or not math.isfinite(request_timeout)
            or request_timeout <= 0.0
        ):
            raise ValueError("request_timeout must be a finite number > 0.0")

        cleaned_upstream: str | None = None
        if upstream_url is not None:
            cleaned_upstream = upstream_url.strip().rstrip("/")
            up_parts = urlsplit(cleaned_upstream)
            if up_parts.scheme.lower() not in {"http", "https", "ws", "wss"} or not up_parts.netloc:
                raise ValueError(
                    f"Invalid upstream_url {upstream_url!r}: expected http(s):// or ws(s)://host[:port]"
                )

        normalized_routes: dict[str, str] = {}
        if routes is not None:
            for raw_prefix, raw_target in routes.items():
                cleaned_prefix = "/" + raw_prefix.strip().strip("/")
                if cleaned_prefix == "/" or not cleaned_prefix[1:]:
                    raise ValueError(f"Invalid route prefix {raw_prefix!r}: must be non-empty")
                cleaned_target = raw_target.strip().rstrip("/")
                r_parts = urlsplit(cleaned_target)
                if (
                    r_parts.scheme.lower() not in {"http", "https", "ws", "wss"}
                    or not r_parts.netloc
                ):
                    raise ValueError(
                        f"Invalid route upstream {raw_target!r} for {raw_prefix!r}: "
                        "expected http(s):// or ws(s)://host[:port]"
                    )
                normalized_routes[cleaned_prefix] = cleaned_target

        if admin_token is not None and not admin_token:
            raise ValueError("admin_token must not be empty when explicitly provided.")
        resolved_admin_token: str | None = (
            admin_token
            if admin_token is not None
            else (os.environ.get("RHINOTAPE_ADMIN_TOKEN", "") or None)
        )

        if fork_output is not None and fork_at is None:
            raise ValueError("fork_output requires fork_at to be set")
        checked_fork_at: int | None = None
        if fork_at is not None:
            checked_fork_at = _validate_fork_at(fork_at)
            if coerced_mode is TapeMode.REPLAY:
                raise ValueError(
                    "fork_at cannot be used with mode='replay'; "
                    "expected 'once', 'record', or 'new_episodes'."
                )
            if cleaned_upstream is None and not normalized_routes:
                raise ValueError("upstream_url or routes is required when fork_at is set")
        checked_fork_output = (
            _validate_fork_output_path(fork_output) if fork_output is not None else None
        )

        self.host = host
        self.requested_port = port
        self.mode: TapeMode = coerced_mode
        self.fork_at: int | None = checked_fork_at
        self.fork_output: Path | None = checked_fork_output
        self.encryption_key = encryption_key
        self.upstream_url = cleaned_upstream
        self.upstream_transport = upstream_transport
        self.routes: dict[str, str] = normalized_routes
        self._sorted_routes: list[tuple[str, str]] = sorted(
            normalized_routes.items(), key=lambda kv: len(kv[0]), reverse=True
        )
        self.allow_header_upstream = bool(allow_header_upstream)
        self.allowed_upstream_hosts: frozenset[str] = frozenset(
            h.strip().lower() for h in allowed_upstream_hosts if h.strip()
        )
        self.admin_token: str | None = resolved_admin_token
        self.allow_playback_repeats = allow_playback_repeats
        self.ignore_fields = tuple(ignore_fields)
        self.ignore_query_params = tuple(ignore_query_params)
        self.ignore_json_array_order = tuple(ignore_json_array_order)
        self.match_on = validate_match_on(match_on)
        self.match_headers = tuple(h.lower().strip() for h in match_headers if h.strip())
        self._needs_headers_for_fp = ("headers" in self.match_on) or bool(self.match_headers)
        self.extra_sensitive_headers = tuple(extra_sensitive_headers)
        self._compiled_sensitive_headers = compile_sensitive_headers(self.extra_sensitive_headers)
        self.extra_sensitive_query_params = tuple(extra_sensitive_query_params)
        self.redact_fields = tuple(f.strip() for f in redact_fields if f.strip())
        self.redact_patterns = tuple(redact_patterns)
        self.redact_pii = redact_pii
        self.redact_url_patterns = tuple(redact_url_patterns)
        self._compiled_url_patterns = compile_patterns(self.redact_url_patterns)
        self._needs_url_scrub_for_fp = (
            ("url" in self.match_on)
            or ("query" in self.match_on)
            or ("host" in self.match_on)
            or bool(self._compiled_url_patterns)
        )
        self._compiled_redact_patterns = (
            *compile_patterns(self.redact_patterns),
            *resolve_pii_patterns(redact_pii),
        )
        self._has_body_redaction = bool(self.redact_fields or self._compiled_redact_patterns)
        self.custom_pricing = custom_pricing
        self.enable_cors = bool(enable_cors)
        self.enable_ui = bool(enable_ui)
        self.auto_save = bool(auto_save)
        self.replay_latency_scale = float(replay_latency_scale)
        self.max_request_bytes = max_request_bytes
        self.request_timeout = float(request_timeout)

        if cassette_dir is not None:
            self.cassette_dir = Path(cassette_dir).resolve()
        elif isinstance(source, (Cassette, WSCassette)):
            self.cassette_dir = source.path.parent.resolve()
        else:
            src_path = Path(source)
            self.cassette_dir = (
                src_path.resolve() if src_path.is_dir() else src_path.parent.resolve()
            )

        self._lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._conns_lock = threading.Lock()
        self._active_conns: set[socket.socket] = set()
        self._ws_cassette: WSCassette | None = None
        self._active_ws_path: Path | None = None
        self._queues: dict[str, deque[tuple[int, Interaction]]] = defaultdict(deque)
        self._initial_interactions: list[Interaction] = []
        self._initial_fps: list[str] = []
        self._encoded_resp_cache: dict[int, tuple[RecordedResponse, bytes]] = {}
        self._recording_source_indices: range | None = None
        self._existing_metadata: dict[str, Any] = {}
        self._recorded: list[Interaction] = []
        self._observed_interactions: list[Interaction] = []
        self._consumed_indices: set[int] = set()
        self._fork_source_ref = ""
        self._fork_source_prefix: list[Interaction] = []
        self._fork_source_fps: list[str] = []
        self._fork_source_metadata: dict[str, Any] = {}
        self._fork_replayed_prefix: list[Interaction] = []
        self._fork_in_place = False
        self._active_cassette_path: Path | None = None
        self._is_replaying = True
        self._is_recording = False
        self._dirty = False
        self._loaded_count = 0
        self._served_count = 0
        self._unmatched_count = 0
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._http_client: httpx.Client | None = None
        self._chaos: dict[str, Any] = _default_chaos_state()
        self._chaos_rng = random.Random()
        self._stop_event = threading.Event()
        self._events_cond = threading.Condition()
        self._event_history: deque[tuple[int, str, dict[str, Any] | tuple[Interaction, str]]] = (
            deque(maxlen=_MAX_EVENT_HISTORY)
        )
        self._next_event_seq = 1
        self._active_sse_subscribers = 0

        self._configure_source(source, self.mode, apply_fork=self.fork_at is not None)
        if ws_source is not None:
            self._configure_ws_source(ws_source, self.mode)

    def _configure_ws_source(
        self,
        ws_src: str | Path | WSCassette,
        mode: TapeMode,
    ) -> None:
        if isinstance(ws_src, WSCassette):
            with self._lock:
                self._ws_cassette = ws_src
                self._active_ws_path = ws_src.path.resolve()
                if mode is TapeMode.RECORD:
                    self._is_replaying = False
                    self._is_recording = True
                elif mode is TapeMode.ONCE and not ws_src.frames:
                    self._is_replaying = False
                    self._is_recording = True
                else:
                    self._is_replaying = True
                    self._is_recording = mode is TapeMode.NEW_EPISODES
            return

        p = Path(ws_src)
        resolved = p.resolve()
        loaded_ws: WSCassette | None = None
        if mode is TapeMode.REPLAY:
            if not p.is_file():
                raise FileNotFoundError(f"WebSocket cassette source not found: {p}")
            loaded_ws = WSCassette.load(p, encryption_key=self.encryption_key)
            is_rep, is_rec = True, False
        elif mode is TapeMode.RECORD:
            is_rep, is_rec = False, True
        elif mode is TapeMode.ONCE:
            if p.is_file():
                loaded_ws = WSCassette.load(p, encryption_key=self.encryption_key)
                is_rep, is_rec = True, False
            else:
                is_rep, is_rec = False, True
        else:  # NEW_EPISODES
            if p.is_file():
                loaded_ws = WSCassette.load(p, encryption_key=self.encryption_key)
            is_rep, is_rec = loaded_ws is not None, True

        with self._lock:
            self._ws_cassette = loaded_ws
            self._active_ws_path = resolved
            self._is_replaying = is_rep
            self._is_recording = is_rec

    def _compute_interaction_fp(self, inter: Interaction) -> str:
        clean_inter_url = (
            scrub_url(
                inter.request.url,
                self.extra_sensitive_query_params,
                redact_url_patterns=self._compiled_url_patterns,
            )
            if self._needs_url_scrub_for_fp
            else inter.request.url
        )
        clean_inter_headers = (
            scrub_headers(inter.request.headers, compiled=self._compiled_sensitive_headers)
            if self._needs_headers_for_fp
            else None
        )
        return fingerprint_request(
            inter.request.method,
            clean_inter_url,
            inter.request.body,
            headers=clean_inter_headers,
            ignore_fields=self.ignore_fields,
            ignore_query_params=self.ignore_query_params,
            ignore_json_array_order=self.ignore_json_array_order,
            match_on=self.match_on,
            match_headers=self.match_headers,
        )

    def _rebuild_queues_locked(self, *, recompute_fps: bool = True) -> None:
        self._queues.clear()
        if recompute_fps or len(self._initial_fps) != len(self._initial_interactions):
            self._initial_fps = [
                self._compute_interaction_fp(inter) for inter in self._initial_interactions
            ]
        for idx, (fp, inter) in enumerate(
            zip(self._initial_fps, self._initial_interactions, strict=True)
        ):
            self._queues[fp].append((idx, inter))
        self._loaded_count = len(self._initial_interactions)

    def _configure_source(
        self,
        source: str | Path | Cassette | WSCassette,
        mode: TapeMode,
        *,
        apply_fork: bool = False,
    ) -> None:
        if isinstance(source, WSCassette) or (
            isinstance(source, (str, Path)) and is_ws_cassette_path(source)
        ):
            self._configure_ws_source(source, mode)
            return
        initial: list[Interaction] = []
        recording_source_indices: range | None = None
        existing_meta: dict[str, Any] = {}
        active_path: Path | None = None
        is_replaying = False
        is_recording = False
        fork_source_ref = ""
        fork_in_place = False

        if apply_fork and self.fork_at is not None:
            if isinstance(source, Cassette):
                src_interactions = list(source.interactions)
                existing_meta = copy.deepcopy(source.metadata)
                fork_source_ref = str(source.path)
                default_dest = source.path.resolve()
            else:
                p = Path(source)
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    src_interactions = list(c.interactions)
                    existing_meta = copy.deepcopy(c.metadata)
                    fork_source_ref = str(p)
                    default_dest = p.resolve()
                elif p.is_dir():
                    files = iter_cassette_files(p)
                    if not files:
                        raise FileNotFoundError(f"Cassette source not found: {p}")
                    src_interactions = []
                    for file_path in files:
                        src_interactions.extend(
                            Cassette.load(
                                file_path, encryption_key=self.encryption_key
                            ).interactions
                        )
                    fork_source_ref = str(p)
                    default_dest = (p / "recorded.tape.json").resolve()
                else:
                    raise FileNotFoundError(f"Cassette source not found: {p}")
            _validate_fork_at(self.fork_at, max_len=len(src_interactions))
            initial = copy.deepcopy(src_interactions[: self.fork_at])
            active_path = (
                self.fork_output.resolve() if self.fork_output is not None else default_dest
            )
            fork_in_place = self.fork_output is None or active_path == default_dest
            is_replaying = self.fork_at > 0
            is_recording = True
        elif isinstance(source, Cassette):
            active_path = source.path.resolve()
            if mode is TapeMode.RECORD:
                is_replaying = False
                is_recording = True
            elif mode is TapeMode.ONCE:
                if source.interactions or active_path.is_file():
                    loaded = (
                        source
                        if source.interactions
                        else Cassette.load(active_path, encryption_key=self.encryption_key)
                    )
                    initial = list(loaded.interactions)
                    existing_meta = dict(loaded.metadata)
                    is_replaying = True
                    is_recording = False
                else:
                    is_replaying = False
                    is_recording = True
            elif mode is TapeMode.NEW_EPISODES:
                initial = list(source.interactions)
                existing_meta = dict(source.metadata)
                is_replaying = True
                is_recording = True
            else:  # REPLAY
                initial = list(source.interactions)
                existing_meta = dict(source.metadata)
                is_replaying = True
                is_recording = False
        else:
            p = Path(source)
            if mode is TapeMode.REPLAY:
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    active_path = p.resolve()
                    initial = list(c.interactions)
                    existing_meta = dict(c.metadata)
                elif p.is_dir():
                    for file_path in iter_cassette_files(p):
                        initial.extend(
                            Cassette.load(
                                file_path, encryption_key=self.encryption_key
                            ).interactions
                        )
                else:
                    raise FileNotFoundError(f"Cassette source not found: {p}")
                is_replaying = True
                is_recording = False
            elif mode is TapeMode.RECORD:
                active_path = (p / "recorded.tape.json").resolve() if p.is_dir() else p.resolve()
                is_replaying = False
                is_recording = True
            elif mode is TapeMode.ONCE:
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    active_path = p.resolve()
                    initial = list(c.interactions)
                    existing_meta = dict(c.metadata)
                    is_replaying = True
                    is_recording = False
                elif p.is_dir():
                    files = iter_cassette_files(p)
                    if files:
                        for file_path in files:
                            initial.extend(
                                Cassette.load(
                                    file_path, encryption_key=self.encryption_key
                                ).interactions
                            )
                        is_replaying = True
                        is_recording = False
                    else:
                        active_path = (p / "recorded.tape.json").resolve()
                        is_replaying = False
                        is_recording = True
                else:
                    active_path = p.resolve()
                    is_replaying = False
                    is_recording = True
            elif mode is TapeMode.NEW_EPISODES:
                if p.is_file():
                    c = Cassette.load(p, encryption_key=self.encryption_key)
                    active_path = p.resolve()
                    initial = list(c.interactions)
                    existing_meta = dict(c.metadata)
                    is_replaying = True
                    is_recording = True
                elif p.is_dir():
                    active_path = (p / "recorded.tape.json").resolve()
                    recording_path = p / "recorded.tape.json"
                    recording_start = 0
                    recording_count = 0
                    for file_path in iter_cassette_files(p):
                        interactions = Cassette.load(
                            file_path, encryption_key=self.encryption_key
                        ).interactions
                        if file_path.resolve() == active_path:
                            recording_count = len(interactions)
                        elif file_path < recording_path:
                            recording_start += len(interactions)
                        initial.extend(interactions)
                    recording_source_indices = range(
                        recording_start, recording_start + recording_count
                    )
                    is_replaying = True
                    is_recording = True
                else:
                    active_path = p.resolve()
                    is_replaying = False
                    is_recording = True

        with self._lock:
            if not apply_fork:
                self.fork_at = None
                self.fork_output = None
                self._fork_source_ref = ""
                self._fork_source_prefix.clear()
                self._fork_source_fps.clear()
                self._fork_source_metadata.clear()
                self._fork_in_place = False
            else:
                self._fork_source_ref = fork_source_ref
                self._fork_source_prefix = copy.deepcopy(initial)
                self._fork_source_metadata = copy.deepcopy(existing_meta)
                self._fork_in_place = fork_in_place
            self._fork_replayed_prefix.clear()
            self.mode = mode
            self._active_cassette_path = active_path
            self._initial_interactions = initial
            self._encoded_resp_cache.clear()
            self._recording_source_indices = recording_source_indices
            self._existing_metadata = existing_meta
            self._recorded.clear()
            self._observed_interactions.clear()
            self._consumed_indices.clear()
            self._served_count = 0
            self._unmatched_count = 0
            self._is_replaying = is_replaying
            self._is_recording = is_recording
            self._dirty = False
            self._rebuild_queues_locked(recompute_fps=True)
            if apply_fork:
                self._fork_source_fps = list(self._initial_fps)

    def _resolve_route_target(self, req_path: str) -> tuple[str | None, str]:
        for prefix, upstream in self._sorted_routes:
            if req_path == prefix:
                return upstream, "/"
            if req_path.startswith(f"{prefix}/"):
                return upstream, req_path[len(prefix) :]
        return self.upstream_url, req_path

    def _resolve_request_upstream(
        self,
        req_path: str,
        header_upstream: str | None = None,
    ) -> tuple[str | None, str, bool]:
        """Resolve (upstream_url, effective_path, forbidden) for an incoming request."""
        if header_upstream is not None:
            if not self.allow_header_upstream:
                return None, req_path, True
            cleaned = header_upstream.strip().rstrip("/")
            parts = urlsplit(cleaned)
            host = (parts.hostname or "").lower()
            if (
                parts.scheme.lower() not in {"http", "https", "ws", "wss"}
                or not parts.netloc
                or host not in self.allowed_upstream_hosts
            ):
                return None, req_path, True
            _routed_up, stripped_path = self._resolve_route_target(req_path)
            return cleaned, stripped_path, False
        upstream, stripped_path = self._resolve_route_target(req_path)
        return upstream, stripped_path, False

    def _join_upstream_path(self, req_path: str, upstream_base: str | None = None) -> str:
        target_base = self.upstream_url if upstream_base is None else upstream_base
        if not target_base:
            return req_path
        base_path = urlsplit(target_base).path.rstrip("/")
        if not base_path or req_path == base_path or req_path.startswith(f"{base_path}/"):
            return req_path
        return f"{base_path}{req_path}"

    def _build_scrubbed_synthetic_url(
        self, raw_target: str, *, header_upstream: str | None = None
    ) -> str:
        req_path, req_query = _extract_path_and_query(raw_target)
        resolved_upstream, stripped_path, forbidden = self._resolve_request_upstream(
            req_path, header_upstream
        )
        if forbidden:
            resolved_upstream, stripped_path = self._resolve_route_target(req_path)
        effective_path = self._join_upstream_path(stripped_path, resolved_upstream)
        if resolved_upstream:
            up_parts = urlsplit(resolved_upstream)
            scheme = up_parts.scheme or "http"
            netloc = up_parts.netloc or "localhost"
        else:
            scheme = "http"
            netloc = "localhost"
        raw_synthetic = urlunsplit((scheme, netloc, effective_path, req_query, ""))
        return scrub_url(
            raw_synthetic,
            self.extra_sensitive_query_params,
            redact_url_patterns=self._compiled_url_patterns,
        )

    def _compute_request_fp(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
        *,
        header_upstream: str | None = None,
    ) -> str:
        decoded_body, body_enc = decode_body_with_encoding(body_bytes)
        if self._has_body_redaction and body_enc not in {"base64", "empty"}:
            decoded_body = redact_body(
                decoded_body,
                redact_fields=self.redact_fields,
                redact_patterns=self._compiled_redact_patterns,
            )
        if self._needs_url_scrub_for_fp:
            synthetic_url = self._build_scrubbed_synthetic_url(
                path, header_upstream=header_upstream
            )
        else:
            req_path, _req_query = _extract_path_and_query(path)
            resolved_upstream, stripped_path, forbidden = self._resolve_request_upstream(
                req_path, header_upstream
            )
            if forbidden:
                resolved_upstream, stripped_path = self._resolve_route_target(req_path)
            effective_path = self._join_upstream_path(stripped_path, resolved_upstream)
            synthetic_url = f"http://localhost{effective_path}"
        return fingerprint_request(
            method,
            synthetic_url,
            decoded_body,
            headers=headers,
            ignore_fields=self.ignore_fields,
            ignore_query_params=self.ignore_query_params,
            ignore_json_array_order=self.ignore_json_array_order,
            match_on=self.match_on,
            match_headers=self.match_headers,
        )

    def _match_fork(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
        *,
        header_upstream: str | None = None,
    ) -> tuple[str, Interaction | None]:
        fp = self._compute_request_fp(
            method, path, body_bytes, headers=headers, header_upstream=header_upstream
        )
        with self._lock:
            if self.fork_at is None:
                return "not_forked", None
            if len(self._fork_replayed_prefix) >= self.fork_at:
                return "proxy", None
            q = self._queues.get(fp)
            if not q:
                self._unmatched_count += 1
                return "unmatched", None
            orig_idx, inter = q.popleft()
            self._consumed_indices.add(orig_idx)
            self._served_count += 1
            self._observed_interactions.append(inter)
            self._fork_replayed_prefix.append(inter)
            reached = len(self._fork_replayed_prefix) >= self.fork_at
            if reached or not self._fork_in_place:
                self._dirty = True
            if reached:
                self._is_replaying = False
            return "replay", inter

    def _match(
        self,
        method: str,
        path: str,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
        *,
        count_unmatched: bool = True,
        header_upstream: str | None = None,
    ) -> Interaction | None:
        fp = self._compute_request_fp(
            method, path, body_bytes, headers=headers, header_upstream=header_upstream
        )
        with self._lock:
            q = self._queues.get(fp)
            if not q:
                if count_unmatched:
                    self._unmatched_count += 1
                return None
            repeat_allowed = self.allow_playback_repeats and self.fork_at is None
            orig_idx, inter = q[0] if (repeat_allowed and len(q) == 1) else q.popleft()
            self._consumed_indices.add(orig_idx)
            self._served_count += 1
            self._observed_interactions.append(inter)
            if self.fork_at is not None:
                self._fork_replayed_prefix.append(inter)
                reached = len(self._fork_replayed_prefix) >= self.fork_at
                if reached or not self._fork_in_place:
                    self._dirty = True
                if reached:
                    self._is_replaying = False
            return inter

    def _get_upstream_client(self) -> httpx.Client:
        with self._lock:
            if self._http_client is None:
                transport = (
                    _BorrowedSyncTransport(self.upstream_transport)
                    if self.upstream_transport is not None
                    else None
                )
                self._http_client = httpx.Client(
                    transport=transport,
                    timeout=self.request_timeout,
                    follow_redirects=True,
                )
            return self._http_client

    def _build_upstream_target_url(
        self, raw_target: str, *, upstream_base: str | None = None
    ) -> str:
        req_path, req_query = _extract_path_and_query(raw_target)
        routed_base, stripped_path = self._resolve_route_target(req_path)
        eff_base = upstream_base if upstream_base is not None else routed_base
        assert eff_base is not None
        up_parts = urlsplit(eff_base)
        joined_path = self._join_upstream_path(stripped_path, eff_base)
        http_scheme = {"ws": "http", "wss": "https"}.get(up_parts.scheme.lower(), up_parts.scheme)
        return urlunsplit((http_scheme, up_parts.netloc, joined_path, req_query, ""))

    def _switch_cassette_for_header(self, raw_name: str) -> tuple[int, dict[str, Any] | None]:
        cleaned = raw_name.strip()
        lower = cleaned.lower()
        if not any(lower.endswith(ext) for ext in CASSETTE_EXTENSIONS):
            cleaned = f"{cleaned}.tape.json"
        candidate = self._resolve_safe_cassette_path(cleaned)
        if candidate is None:
            return 400, {"error": "invalid_tape_name", "cassette": raw_name}
        with self._lock:
            cur_active = self._active_cassette_path
            should_flush = self._dirty and cur_active is not None and self.auto_save
        if cur_active is not None and cur_active.resolve() == candidate.resolve():
            return 200, None
        if should_flush:
            self.save_cassette()
        try:
            self._configure_source(candidate, self.mode)
        except FileNotFoundError:
            return 404, {"error": "cassette_not_found", "cassette": raw_name}
        except CorruptCassetteError as exc:
            return 400, {"error": "corrupt_cassette", "detail": str(exc)}
        return 200, None

    def _current_cassette_interactions_locked(self) -> list[Interaction]:
        if self.fork_at is not None:
            return [*self._fork_replayed_prefix, *self._recorded]
        if self.mode is TapeMode.NEW_EPISODES:
            return [*self._initial_interactions, *self._recorded]
        if self._is_recording:
            return list(self._recorded)
        return list(self._initial_interactions)

    def save_cassette(self, target_path: Path | None = None) -> tuple[Path, int]:
        """Atomically persist current session interactions to `target_path` or active cassette."""
        with self._save_lock:
            with self._lock:
                dest = target_path if target_path is not None else self._active_cassette_path
                if dest is None:
                    raise ValueError("No active cassette file path configured to save.")
                interactions = self._current_cassette_interactions_locked()
                if (
                    self._recording_source_indices is not None
                    and dest.resolve() == self._active_cassette_path
                ):
                    # Other directory tapes are replay inputs, not recording output.
                    interactions = [
                        interaction
                        for index, interaction in enumerate(self._initial_interactions)
                        if index in self._recording_source_indices
                    ] + self._recorded
                meta = copy.deepcopy(self._existing_metadata)
                if self.fork_at is not None:
                    meta["forked_from"] = {
                        "source": self._fork_source_ref,
                        "fork_at": self.fork_at,
                    }
                meta["rhinotape_version"] = __version__
                if target_path is None:
                    self._dirty = False
            Cassette(path=dest, interactions=interactions, metadata=meta).save(
                encryption_key=self.encryption_key
            )
            return dest, len(interactions)

    def _record_live_interaction(
        self,
        *,
        method: str,
        target_url: str,
        req_headers: Iterable[tuple[str, str]],
        req_body_bytes: bytes,
        status_code: int,
        resp_headers: Iterable[tuple[str, str]],
        resp_bytes: bytes | None,
        latency_ms: float,
        stream_chunks: list[str] | None = None,
    ) -> Interaction:
        clean_url = scrub_url(
            target_url,
            self.extra_sensitive_query_params,
            redact_url_patterns=self._compiled_url_patterns,
        )
        clean_req_headers = scrub_headers(req_headers, compiled=self._compiled_sensitive_headers)
        decoded_req_body, req_enc = decode_body_with_encoding(req_body_bytes)
        if self._has_body_redaction and req_enc not in {"base64", "empty"}:
            decoded_req_body = redact_body(
                decoded_req_body,
                redact_fields=self.redact_fields,
                redact_patterns=self._compiled_redact_patterns,
            )
        stored_match_on = (
            DEFAULT_MATCH_ON if self.match_on == ("method", "path", "body") else self.match_on
        )
        fp = fingerprint_request(
            method,
            clean_url,
            decoded_req_body,
            headers=clean_req_headers,
            ignore_fields=self.ignore_fields,
            ignore_query_params=self.ignore_query_params,
            ignore_json_array_order=self.ignore_json_array_order,
            match_on=stored_match_on,
            match_headers=self.match_headers,
        )
        recorded_req = RecordedRequest(
            method=method.upper(),
            url=clean_url,
            headers=clean_req_headers,
            body=decoded_req_body,
            fingerprint=fp,
            body_encoding=req_enc,
        )

        resp_headers_list = list(resp_headers)
        clean_resp_headers = scrub_headers(
            resp_headers_list, compiled=self._compiled_sensitive_headers
        )
        content_type = ""
        for k, v in resp_headers_list:
            if k.lower() == "content-type":
                content_type = v
                break

        if stream_chunks is not None:
            chunks = (
                split_sse_chunks(stream_chunks[0])
                if len(stream_chunks) == 1
                else list(stream_chunks)
            )
            chunks_tuple = tuple(redact_stream_chunks(chunks, self._compiled_redact_patterns))
            recorded_resp = RecordedResponse(
                status_code=status_code,
                headers=clean_resp_headers,
                body=None,
                body_encoding="stream",
                stream_chunks=chunks_tuple,
            )
            llm_summary = parse_llm_interaction(
                url=clean_url,
                request_body=decoded_req_body,
                response_body=None,
                custom_pricing=self.custom_pricing,
                stream_chunks=chunks_tuple,
                content_type=content_type,
            )
        else:
            decoded_resp_body, resp_enc = decode_body_with_encoding(resp_bytes or b"")
            if self._has_body_redaction and resp_enc not in {"base64", "empty"}:
                decoded_resp_body = redact_body(
                    decoded_resp_body,
                    redact_fields=self.redact_fields,
                    redact_patterns=self._compiled_redact_patterns,
                )
            recorded_resp = RecordedResponse(
                status_code=status_code,
                headers=clean_resp_headers,
                body=decoded_resp_body,
                body_encoding=resp_enc,
            )
            llm_summary = parse_llm_interaction(
                url=clean_url,
                request_body=decoded_req_body,
                response_body=decoded_resp_body,
                custom_pricing=self.custom_pricing,
                content_type=content_type,
            )

        inter = Interaction(
            request=recorded_req,
            response=recorded_resp,
            latency_ms=latency_ms,
            llm=llm_summary,
        )
        should_autosave = False
        with self._lock:
            self._recorded.append(inter)
            self._observed_interactions.append(inter)
            self._dirty = True
            should_autosave = self.auto_save and self._active_cassette_path is not None
        if should_autosave:
            self.save_cassette()
        self._publish_interaction_event(inter, source="live")
        return inter

    def _resolve_safe_cassette_path(self, raw_rel: Any) -> Path | None:
        if not isinstance(raw_rel, str):
            return None
        cleaned = raw_rel.strip()
        if not cleaned or "\x00" in cleaned or cleaned.startswith(("/", "\\")):
            return None
        rel_path = Path(cleaned)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            return None
        base_dir = self.cassette_dir.resolve()
        candidate = (base_dir / rel_path).resolve()
        if candidate == base_dir or not candidate.is_relative_to(base_dir):
            return None
        if not is_cassette_file(candidate):
            return None
        if candidate.exists() and candidate.is_dir():
            return None
        return candidate

    def health_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "mode": self.mode.value,
                "loaded_interactions": self._loaded_count,
                "active_cassette": (
                    str(self._active_cassette_path)
                    if self._active_cassette_path is not None
                    else None
                ),
            }

    def stats(self) -> dict[str, Any]:
        """Return live server replay/record counters and LLM usage summary."""
        with self._lock:
            fork_reached = (
                self.fork_at is not None and len(self._fork_replayed_prefix) >= self.fork_at
            )
            return {
                "loaded_interactions": self._loaded_count,
                "served_requests": self._served_count,
                "unmatched_requests": self._unmatched_count,
                "recorded_interactions": len(self._recorded),
                "fork_at": self.fork_at,
                "fork_reached": fork_reached,
                "fork_prefix_count": len(self._fork_replayed_prefix),
                "fork_live_count": len(self._recorded) if self.fork_at is not None else 0,
                "total_tokens": sum(i.llm.usage.total_tokens for i in self._observed_interactions),
                "estimated_cost_usd": round(
                    sum(
                        i.llm.estimated_cost_usd
                        for i in self._observed_interactions
                        if math.isfinite(i.llm.estimated_cost_usd)
                    ),
                    8,
                ),
                "tool_calls": [
                    tc.name for i in self._observed_interactions for tc in i.llm.tool_calls
                ],
            }

    def reset(self) -> dict[str, Any]:
        """Reset replay queues, counters, and observed interactions."""
        reload_path: Path | None = None
        with self._lock:
            should_reload_disk = (not self._is_replaying) or (
                bool(self._recorded) and self.auto_save
            )
            if (
                self.fork_at is None
                and should_reload_disk
                and self.mode in {TapeMode.ONCE, TapeMode.NEW_EPISODES}
                and self._active_cassette_path is not None
                and self._active_cassette_path.is_file()
            ):
                reload_path = self._active_cassette_path

        reloaded_cassette = (
            Cassette.load(reload_path, encryption_key=self.encryption_key)
            if reload_path is not None
            else None
        )

        with self._lock:
            recompute_fps = False
            if self.fork_at is not None:
                self._initial_interactions = copy.deepcopy(self._fork_source_prefix)
                self._initial_fps = list(self._fork_source_fps)
                self._encoded_resp_cache.clear()
                self._existing_metadata = copy.deepcopy(self._fork_source_metadata)
                self._fork_replayed_prefix.clear()
                self._is_replaying = self.fork_at > 0
                self._is_recording = True
            elif reloaded_cassette is not None:
                self._encoded_resp_cache.clear()
                if self._recording_source_indices is not None:
                    # Keep the other directory tapes available after resetting replay.
                    initial: list[Interaction] = []
                    initial_fps: list[str] = []
                    for index, (interaction, fp) in enumerate(
                        zip(self._initial_interactions, self._initial_fps, strict=True)
                    ):
                        if index not in self._recording_source_indices:
                            initial.append(interaction)
                            initial_fps.append(fp)
                    start = self._recording_source_indices.start
                    reloaded_inters = list(reloaded_cassette.interactions)
                    reloaded_fps = [self._compute_interaction_fp(i) for i in reloaded_inters]
                    initial[start:start] = reloaded_inters
                    initial_fps[start:start] = reloaded_fps
                    self._recording_source_indices = range(start, start + len(reloaded_inters))
                    self._initial_interactions = initial
                    self._initial_fps = initial_fps
                else:
                    self._initial_interactions = list(reloaded_cassette.interactions)
                    self._existing_metadata = dict(reloaded_cassette.metadata)
                    recompute_fps = True
                self._is_replaying = True
                self._is_recording = self.mode is TapeMode.NEW_EPISODES
            elif self.mode is TapeMode.RECORD:
                self._initial_interactions = []
                self._initial_fps = []
                self._encoded_resp_cache.clear()
                self._is_replaying = False
                self._is_recording = True
            self._recorded.clear()
            self._observed_interactions.clear()
            self._consumed_indices.clear()
            self._served_count = 0
            self._unmatched_count = 0
            self._dirty = False
            self._rebuild_queues_locked(recompute_fps=recompute_fps)
            loaded_after = self._loaded_count
        self._publish_event("reset", {"type": "reset", "loaded_interactions": loaded_after})
        return {"status": "reset", "loaded_interactions": loaded_after}

    def _publish_event(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._events_cond:
            seq = self._next_event_seq
            self._next_event_seq += 1
            self._event_history.append((seq, event_type, payload))
            if self._active_sse_subscribers > 0:
                self._events_cond.notify_all()

    def _publish_interaction_event(self, inter: Interaction, *, source: str) -> None:
        with self._events_cond:
            seq = self._next_event_seq
            self._next_event_seq += 1
            self._event_history.append((seq, "interaction", (inter, source)))
            if self._active_sse_subscribers > 0:
                self._events_cond.notify_all()

    def chaos_state(self) -> dict[str, Any]:
        """Return a snapshot of the active live chaos configuration."""
        with self._lock:
            return dict(self._chaos)

    def update_chaos(self, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and atomically replace live chaos configuration."""
        unknown = [k for k in spec if k not in _VALID_CHAOS_KEYS]
        if unknown:
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": f"Unknown chaos key(s): {sorted(unknown)}",
                },
            )

        enabled = spec.get("enabled", True)
        if not isinstance(enabled, bool):
            return 400, {"error": "invalid_chaos_config", "detail": "enabled must be a boolean."}

        fail_status = spec.get("fail_status", None)
        if fail_status is not None and (
            isinstance(fail_status, bool)
            or not isinstance(fail_status, int)
            or not (400 <= fail_status <= 599)
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "fail_status must be an integer in 400..599 or null.",
                },
            )

        raw_rate = spec.get("fail_rate", 1.0)
        if (
            isinstance(raw_rate, bool)
            or not isinstance(raw_rate, (int, float))
            or not math.isfinite(raw_rate)
            or not (0.0 <= float(raw_rate) <= 1.0)
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "fail_rate must be a finite float between 0.0 and 1.0.",
                },
            )
        fail_rate = float(raw_rate)

        seed = spec.get("seed", None)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            return (
                400,
                {"error": "invalid_chaos_config", "detail": "seed must be an integer or null."},
            )

        raw_lat = spec.get("extra_latency_ms", 0.0)
        if (
            isinstance(raw_lat, bool)
            or not isinstance(raw_lat, (int, float))
            or not math.isfinite(raw_lat)
            or float(raw_lat) < 0.0
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "extra_latency_ms must be a finite float >= 0.0.",
                },
            )
        extra_latency_ms = float(raw_lat)

        corrupt_json = spec.get("corrupt_json", False)
        if not isinstance(corrupt_json, bool):
            return (
                400,
                {"error": "invalid_chaos_config", "detail": "corrupt_json must be a boolean."},
            )

        trunc = spec.get("truncate_stream_chunks", None)
        if trunc is not None and (
            isinstance(trunc, bool) or not isinstance(trunc, int) or trunc < 0
        ):
            return (
                400,
                {
                    "error": "invalid_chaos_config",
                    "detail": "truncate_stream_chunks must be an integer >= 0 or null.",
                },
            )

        new_state: dict[str, Any] = {
            "enabled": enabled,
            "fail_status": fail_status,
            "fail_rate": fail_rate,
            "seed": seed,
            "extra_latency_ms": extra_latency_ms,
            "corrupt_json": corrupt_json,
            "truncate_stream_chunks": trunc,
        }
        with self._lock:
            self._chaos = dict(new_state)
            self._chaos_rng = random.Random(seed)
        self._publish_event("chaos", {"type": "chaos", "chaos": new_state})
        return 200, new_state

    def reset_chaos(self) -> dict[str, Any]:
        """Reset and disable live chaos configuration."""
        clean = _default_chaos_state()
        with self._lock:
            self._chaos = dict(clean)
            self._chaos_rng = random.Random()
        self._publish_event("chaos", {"type": "chaos", "chaos": clean})
        return clean

    def _sample_chaos_action(self) -> dict[str, Any]:
        with self._lock:
            cfg = self._chaos
            if not cfg["enabled"]:
                return {"enabled": False}
            fail_status: int | None = cfg["fail_status"]
            chosen_fail: int | None = None
            if fail_status is not None:
                rate = float(cfg["fail_rate"])
                if rate >= 1.0 or (rate > 0.0 and self._chaos_rng.random() < rate):
                    chosen_fail = fail_status
            return {
                "enabled": True,
                "fail_status": chosen_fail,
                "extra_latency_ms": float(cfg["extra_latency_ms"]),
                "corrupt_json": bool(cfg["corrupt_json"]),
                "truncate_stream_chunks": cfg["truncate_stream_chunks"],
            }

    def patch_interaction(self, index: int, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Patch a loaded cassette interaction in memory without modifying source file on disk."""
        unknown = [k for k in spec if k not in _VALID_PATCH_KEYS]
        if unknown:
            return (
                400,
                {
                    "error": "invalid_patch_payload",
                    "detail": f"Unknown patch field(s): {sorted(unknown)}",
                },
            )

        if "status_code" in spec:
            sc = spec["status_code"]
            if isinstance(sc, bool) or not isinstance(sc, int) or not (100 <= sc <= 599):
                return (
                    400,
                    {
                        "error": "invalid_patch_payload",
                        "detail": "status_code must be an integer in 100..599.",
                    },
                )

        if "latency_ms" in spec:
            lat = spec["latency_ms"]
            if (
                isinstance(lat, bool)
                or not isinstance(lat, (int, float))
                or not math.isfinite(lat)
                or float(lat) < 0.0
            ):
                return (
                    400,
                    {
                        "error": "invalid_patch_payload",
                        "detail": "latency_ms must be a finite float >= 0.0.",
                    },
                )

        if "headers" in spec:
            hdrs = spec["headers"]
            if not isinstance(hdrs, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in hdrs.items()
            ):
                return (
                    400,
                    {
                        "error": "invalid_patch_payload",
                        "detail": "headers must be a JSON object mapping string keys to strings.",
                    },
                )
            for hk, hv in hdrs.items():
                if (
                    not hk
                    or any(ch in hk for ch in " \t\r\n:")
                    or any(ord(ch) < 32 or ord(ch) == 127 for ch in hk)
                    or "\r" in hv
                    or "\n" in hv
                ):
                    return (
                        400,
                        {
                            "error": "invalid_patch_payload",
                            "detail": "headers contain invalid characters or CRLF sequences.",
                        },
                    )

        with self._lock:
            if index < 0 or index >= len(self._initial_interactions):
                return 404, {"error": "interaction_not_found", "index": index}
            orig = self._initial_interactions[index]

        new_status = (
            int(spec["status_code"]) if "status_code" in spec else orig.response.status_code
        )
        new_latency = float(spec["latency_ms"]) if "latency_ms" in spec else orig.latency_ms
        new_headers = dict(spec["headers"]) if "headers" in spec else dict(orig.response.headers)

        if "body" in spec:
            raw_new_body = spec["body"]
            new_chunks: tuple[str, ...] | None = None
            new_delays: tuple[float, ...] | None = None
            if raw_new_body is None:
                new_body: Any = None
                new_encoding = "empty"
            elif isinstance(raw_new_body, str):
                new_body = raw_new_body
                new_encoding = "text"
            else:
                try:
                    json.dumps(raw_new_body, allow_nan=False)
                except (TypeError, ValueError):
                    return (
                        400,
                        {
                            "error": "invalid_patch_payload",
                            "detail": "body must be valid JSON-serializable data.",
                        },
                    )
                new_body = copy.deepcopy(raw_new_body)
                new_encoding = "json"
            if "headers" not in spec:
                ct_keys = [k for k in new_headers if k.lower() == "content-type"]
                for k in ct_keys:
                    del new_headers[k]
                if new_encoding == "json":
                    new_headers["content-type"] = "application/json"
                elif new_encoding == "text":
                    new_headers["content-type"] = "text/plain; charset=utf-8"
        else:
            new_body = orig.response.body
            new_encoding = orig.response.body_encoding
            new_chunks = orig.response.stream_chunks
            new_delays = orig.response.chunk_delays_ms

        ct = ""
        for k, v in new_headers.items():
            if k.lower() == "content-type":
                ct = v
                break
        new_llm = parse_llm_interaction(
            url=orig.request.url,
            request_body=orig.request.body,
            response_body=None if new_chunks is not None else new_body,
            custom_pricing=self.custom_pricing,
            stream_chunks=new_chunks,
            content_type=ct,
        )
        patched = Interaction(
            request=orig.request,
            response=RecordedResponse(
                status_code=new_status,
                headers=new_headers,
                body=new_body,
                body_encoding=new_encoding,
                stream_chunks=new_chunks,
                chunk_delays_ms=new_delays,
            ),
            latency_ms=new_latency,
            llm=new_llm,
        )

        with self._lock:
            if index < 0 or index >= len(self._initial_interactions):
                return 404, {"error": "interaction_not_found", "index": index}
            old_resp = self._initial_interactions[index].response
            self._encoded_resp_cache.pop(id(old_resp), None)
            self._initial_interactions[index] = patched
            fp = (
                self._initial_fps[index]
                if index < len(self._initial_fps)
                else self._compute_interaction_fp(patched)
            )
            q = self._queues[fp]
            found_in_queue = False
            for pos, (orig_idx, _old_inter) in enumerate(q):
                if orig_idx == index:
                    q[pos] = (orig_idx, patched)
                    found_in_queue = True
                    break
            if not found_in_queue:
                q.append((index, patched))
                self._consumed_indices.discard(index)

        serialized = _serialize_interaction_detail(patched, index=index)
        self._publish_event(
            "patch",
            {
                "type": "patch",
                "index": index,
                "status_code": patched.response.status_code,
                "interaction": serialized,
            },
        )
        return 200, {"status": "patched", "index": index, "interaction": serialized}

    def interactions_summary(self) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self._observed_interactions)
            loaded_snapshot = list(self._initial_interactions)
        items = [_serialize_interaction_detail(inter) for inter in snapshot]
        loaded_items = [
            _serialize_interaction_detail(inter, index=idx)
            for idx, inter in enumerate(loaded_snapshot)
        ]
        return {"interactions": items, "loaded": loaded_items}

    def evaluate_assertions(self, spec: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        unknown = [k for k in spec if k not in _VALID_ASSERT_KEYS]
        if unknown:
            return (
                400,
                {
                    "ok": False,
                    "error": "invalid_assertion_spec",
                    "failures": [f"Unknown assertion key(s): {sorted(unknown)}"],
                },
            )

        # Validate assertion parameter types & finite bounds up front
        if "call_count" in spec:
            v = spec["call_count"]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return (
                    400,
                    {"ok": False, "failures": ["call_count must be an integer >= 0."]},
                )
        if "max_tokens" in spec:
            v = spec["max_tokens"]
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return (
                    400,
                    {"ok": False, "failures": ["max_tokens must be an integer >= 0."]},
                )
        if "max_cost_usd" in spec:
            v = spec["max_cost_usd"]
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0.0
            ):
                return (
                    400,
                    {"ok": False, "failures": ["max_cost_usd must be a finite number >= 0.0."]},
                )
        if "max_latency_ms" in spec:
            v = spec["max_latency_ms"]
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0.0
            ):
                return (
                    400,
                    {
                        "ok": False,
                        "failures": ["max_latency_ms must be a finite number >= 0.0."],
                    },
                )
        for bool_key in ("no_errors", "no_unused_interactions"):
            if bool_key in spec and not isinstance(spec[bool_key], bool):
                return (
                    400,
                    {"ok": False, "failures": [f"{bool_key} must be a boolean."]},
                )
        for str_or_list_key in ("tool_called", "no_tool_called", "text_contains"):
            if str_or_list_key in spec:
                v = spec[str_or_list_key]
                if not isinstance(v, str) and not (
                    isinstance(v, list) and all(isinstance(x, str) for x in v)
                ):
                    return (
                        400,
                        {
                            "ok": False,
                            "failures": [f"{str_or_list_key} must be a string or list of strings."],
                        },
                    )
        if "tool_sequence" in spec:
            v = spec["tool_sequence"]
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                return (
                    400,
                    {"ok": False, "failures": ["tool_sequence must be a list of strings."]},
                )

        with self._lock:
            observed = list(self._observed_interactions)
            total_initial = len(self._initial_interactions)
            consumed_count = len(self._consumed_indices)
            is_replaying = self._is_replaying or (self.fork_at is not None)

        failures: list[str] = []
        observed_tools = [tc.name for i in observed for tc in i.llm.tool_calls]

        if "call_count" in spec:
            expected_calls = int(spec["call_count"])
            if len(observed) != expected_calls:
                failures.append(
                    f"call_count: expected {expected_calls} call(s), observed {len(observed)}."
                )

        if "max_tokens" in spec:
            max_tok = int(spec["max_tokens"])
            actual_tok = sum(i.llm.usage.total_tokens for i in observed)
            if actual_tok > max_tok:
                failures.append(f"max_tokens: used {actual_tok} tokens (limit: {max_tok}).")

        if "max_cost_usd" in spec:
            max_usd = float(spec["max_cost_usd"])
            if any(not math.isfinite(i.llm.estimated_cost_usd) for i in observed):
                failures.append("max_cost_usd: observed non-finite interaction cost.")
            else:
                actual_cost = sum(i.llm.estimated_cost_usd for i in observed)
                if not math.isfinite(actual_cost) or round(actual_cost, 8) > max_usd:
                    failures.append(
                        f"max_cost_usd: estimated ${actual_cost:.6f} exceeded limit ${max_usd:.6f}."
                    )

        if "max_latency_ms" in spec:
            max_ms = float(spec["max_latency_ms"])
            if any(not math.isfinite(i.latency_ms) for i in observed):
                failures.append("max_latency_ms: observed non-finite interaction latency.")
            else:
                slow = [i.latency_ms for i in observed if i.latency_ms > max_ms]
                if slow:
                    failures.append(
                        f"max_latency_ms: slowest call took {max(slow):.2f}ms "
                        f"(limit: {max_ms:.2f}ms)."
                    )

        if spec.get("no_errors") is True:
            failed_http = [
                f"{i.request.method} {i.request.url} -> {i.response.status_code}"
                for i in observed
                if i.response.status_code >= 400
            ]
            if failed_http:
                failures.append(f"no_errors: observed HTTP error(s): {failed_http}.")

        if "tool_called" in spec:
            raw_tc = spec["tool_called"]
            req_tools = [raw_tc] if isinstance(raw_tc, str) else list(raw_tc)
            for tname in req_tools:
                if tname not in observed_tools:
                    failures.append(
                        f"tool_called: expected tool {tname!r} to be called, "
                        f"observed {observed_tools}."
                    )

        if "no_tool_called" in spec:
            raw_ntc = spec["no_tool_called"]
            forbidden = [raw_ntc] if isinstance(raw_ntc, str) else list(raw_ntc)
            for tname in forbidden:
                cnt = sum(1 for n in observed_tools if n == tname)
                if cnt > 0:
                    failures.append(
                        f"no_tool_called: expected tool {tname!r} NOT to be called, "
                        f"but it was called {cnt} time(s)."
                    )

        if "tool_sequence" in spec:
            expected_seq = list(spec["tool_sequence"])
            if observed_tools != expected_seq:
                failures.append(f"tool_sequence: expected {expected_seq}, got {observed_tools}.")

        if "text_contains" in spec:
            raw_txt = spec["text_contains"]
            needles = [raw_txt] if isinstance(raw_txt, str) else list(raw_txt)
            texts = [i.llm.text for i in observed if i.llm.text]
            for needle in needles:
                if not any(needle in t for t in texts):
                    failures.append(
                        f"text_contains: expected response text containing {needle!r}, "
                        f"observed {texts!r}."
                    )

        if spec.get("no_unused_interactions") is True and is_replaying:
            remaining = max(0, total_initial - consumed_count)
            if remaining > 0:
                failures.append(
                    f"no_unused_interactions: {remaining} recorded interaction(s) unused."
                )

        if failures:
            return 400, {"ok": False, "failures": failures}
        return 200, {"ok": True, "failures": []}

    def _make_handler_cls(self) -> type[http.server.BaseHTTPRequestHandler]:
        server_ref = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def setup(self) -> None:
                self.request.settimeout(server_ref.request_timeout)
                with server_ref._conns_lock:
                    server_ref._active_conns.add(self.request)
                super().setup()

            def finish(self) -> None:
                try:
                    super().finish()
                finally:
                    with server_ref._conns_lock:
                        server_ref._active_conns.discard(self.request)

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def _send_cors_headers(self) -> None:
                if server_ref.enable_cors:
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Methods", _CORS_ALLOW_METHODS)
                    self.send_header("Access-Control-Allow-Headers", "*")

            def _write_filtered_headers(self, headers_items: Iterable[tuple[str, str]]) -> None:
                for k, v in headers_items:
                    low_k = k.lower()
                    if low_k in _STRIP_HEADERS:
                        continue
                    if server_ref.enable_cors and low_k.startswith("access-control-"):
                        continue
                    self.send_header(k, v)

            def _send_json(
                self,
                status_code: int,
                payload: dict[str, Any],
                *,
                extra_headers: dict[str, str] | None = None,
                close_conn: bool = False,
            ) -> None:
                data = json.dumps(payload).encode("utf-8")
                if close_conn:
                    self.close_connection = True
                try:
                    self.send_response(status_code)
                    self._send_cors_headers()
                    if extra_headers:
                        for hk, hv in extra_headers.items():
                            self.send_header(hk, hv)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    if close_conn:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(data)
                    if close_conn:
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True

            def _serve_ui(self) -> None:
                if not server_ref.enable_ui:
                    self._send_json(
                        404,
                        {
                            "error": "ui_disabled",
                            "detail": (
                                "Live web console is disabled; pass enable_ui=True or "
                                "start with `rhinotape serve --ui`."
                            ),
                        },
                    )
                    return
                html_bytes = render_live_console_html().encode("utf-8")
                try:
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Security-Policy", _UI_CSP)
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(html_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def _is_client_disconnected(self) -> bool:
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0.0)
                    if not readable:
                        return False
                    peeked = self.connection.recv(1, socket.MSG_PEEK)
                    return bool(peeked == b"")
                except (BlockingIOError, InterruptedError):
                    return False
                except (OSError, ValueError):
                    return True

            def _serve_sse_events(self, req_query: str) -> None:
                qs = parse_qs(req_query, keep_blank_values=True)
                raw_replay = (qs.get("replay_history", ["0"])[0] or "0").strip().lower()
                replay_history = raw_replay in {"1", "true", "yes", "on"}

                max_events: int | None = None
                if "max_events" in qs:
                    raw_max = (qs["max_events"][0] or "").strip()
                    if (
                        not raw_max
                        or not raw_max.isascii()
                        or not re.fullmatch(r"[+-]?\d+", raw_max)
                    ):
                        self._send_json(400, {"error": "invalid_max_events"}, close_conn=True)
                        return
                    parsed_max = int(raw_max)
                    if parsed_max <= 0:
                        self._send_json(400, {"error": "invalid_max_events"}, close_conn=True)
                        return
                    max_events = parsed_max

                subscribed = self.command != "HEAD"
                with server_ref._events_cond:
                    if server_ref._stop_event.is_set():
                        self._send_json(503, {"error": "server_shutting_down"}, close_conn=True)
                        return
                    if server_ref._active_sse_subscribers >= _MAX_SSE_SUBSCRIBERS:
                        self._send_json(
                            503,
                            {
                                "error": "too_many_subscribers",
                                "max_subscribers": _MAX_SSE_SUBSCRIBERS,
                            },
                            close_conn=True,
                        )
                        return
                    if subscribed:
                        server_ref._active_sse_subscribers += 1
                    cursor = 0 if replay_history else server_ref._next_event_seq

                try:
                    self.close_connection = True
                    self.send_response(200)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-store")
                    self.send_header("Connection", "close")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    if not subscribed:
                        return
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()

                    emitted = 0
                    idle_ticks = 0
                    while not server_ref._stop_event.is_set():
                        if self._is_client_disconnected():
                            return
                        with server_ref._events_cond:
                            pending = [
                                item for item in server_ref._event_history if item[0] >= cursor
                            ]
                            if not pending and not server_ref._stop_event.is_set():
                                server_ref._events_cond.wait(timeout=0.1)
                                pending = [
                                    item for item in server_ref._event_history if item[0] >= cursor
                                ]
                        if server_ref._stop_event.is_set() or self._is_client_disconnected():
                            return

                        if pending:
                            idle_ticks = 0
                            for seq, ev_type, ev_raw in pending:
                                cursor = seq + 1
                                ev_data = (
                                    {
                                        "type": "interaction",
                                        **_serialize_interaction_detail(
                                            ev_raw[0], source=ev_raw[1]
                                        ),
                                    }
                                    if isinstance(ev_raw, tuple)
                                    else ev_raw
                                )
                                frame = (
                                    f"id: {seq}\nevent: {ev_type}\ndata: {json.dumps(ev_data)}\n\n"
                                ).encode()
                                self.wfile.write(frame)
                                self.wfile.flush()
                                emitted += 1
                                if max_events is not None and emitted >= max_events:
                                    return
                                if server_ref._stop_event.is_set():
                                    return
                        else:
                            idle_ticks += 1
                            if idle_ticks >= 5:
                                idle_ticks = 0
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
                finally:
                    if subscribed:
                        with server_ref._events_cond:
                            if server_ref._active_sse_subscribers > 0:
                                server_ref._active_sse_subscribers -= 1

            def _read_exact(self, n: int) -> bytes | None:
                chunks: list[bytes] = []
                remaining = n
                while remaining > 0:
                    piece = self.rfile.read(min(remaining, 65536))
                    if not piece:
                        return None
                    chunks.append(piece)
                    remaining -= len(piece)
                return b"".join(chunks)

            def _read_chunked_body(self) -> bytes | None:
                out: list[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
                    if not line or len(line) > _MAX_CHUNK_LINE_BYTES or not line.endswith(b"\r\n"):
                        self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                        return None
                    size_token = line[:-2].split(b";", 1)[0].strip()
                    if not size_token or not all(b in _HEX_DIGITS for b in size_token):
                        self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                        return None
                    chunk_size = int(size_token, 16)
                    if chunk_size == 0:
                        for _ in range(_MAX_TRAILER_LINES + 1):
                            trailer = self.rfile.readline(_MAX_CHUNK_LINE_BYTES + 1)
                            if (
                                not trailer
                                or len(trailer) > _MAX_CHUNK_LINE_BYTES
                                or not trailer.endswith(b"\r\n")
                            ):
                                self._send_json(
                                    400, {"error": "invalid_chunked_encoding"}, close_conn=True
                                )
                                return None
                            if trailer == b"\r\n":
                                return b"".join(out)
                        self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                        return None

                    if total + chunk_size > server_ref.max_request_bytes:
                        self._send_json(413, {"error": "payload_too_large"}, close_conn=True)
                        return None

                    chunk_data = self._read_exact(chunk_size)
                    if chunk_data is None:
                        self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                        return None
                    crlf = self._read_exact(2)
                    if crlf != b"\r\n":
                        self._send_json(400, {"error": "invalid_chunked_encoding"}, close_conn=True)
                        return None
                    out.append(chunk_data)
                    total += chunk_size

            def _drain_unread_before_close(self, max_bytes: int = 65536) -> None:
                """Drain unread request bytes before close to avoid Winsock TCP RST."""
                conn = self.connection
                prev_timeout: float | None = None
                try:
                    prev_timeout = conn.gettimeout()
                    conn.settimeout(0.05)
                    remaining = max_bytes
                    while remaining > 0:
                        readable, _, _ = select.select([conn], [], [], 0.02)
                        if not readable:
                            break
                        chunk = conn.recv(min(remaining, 16384))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                    with contextlib.suppress(OSError):
                        conn.shutdown(socket.SHUT_WR)
                except (OSError, ValueError):
                    pass
                finally:
                    if prev_timeout is not None:
                        with contextlib.suppress(OSError):
                            conn.settimeout(prev_timeout)

            def _read_request_body(self) -> bytes | None:
                te_raw = self.headers.get("Transfer-Encoding")
                if te_raw is not None:
                    encodings = [t.strip().lower() for t in te_raw.split(",") if t.strip()]
                    if "chunked" in encodings:
                        return self._read_chunked_body()
                    self._send_json(
                        400, {"error": "unsupported_transfer_encoding"}, close_conn=True
                    )
                    self._drain_unread_before_close()
                    return None

                raw_len = self.headers.get("Content-Length", "0") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(400, {"error": "invalid_content_length"}, close_conn=True)
                    self._drain_unread_before_close()
                    return None
                if length < 0:
                    self._send_json(400, {"error": "invalid_content_length"}, close_conn=True)
                    self._drain_unread_before_close()
                    return None
                if length > server_ref.max_request_bytes:
                    self._send_json(413, {"error": "payload_too_large"}, close_conn=True)
                    self._drain_unread_before_close(min(length, 65536))
                    return None
                return self.rfile.read(length) if length > 0 else b""

            def _is_control_authorized(self) -> bool:
                expected = server_ref.admin_token
                if expected is None:
                    return True
                exp_bytes = expected.encode("utf-8")
                hdr_tok = self.headers.get("X-Tape-Admin-Token")
                if hdr_tok is not None and hmac.compare_digest(hdr_tok.encode("utf-8"), exp_bytes):
                    return True
                auth_hdr = self.headers.get("Authorization") or ""
                if auth_hdr.lower().startswith("bearer "):
                    bearer = auth_hdr[7:].strip()
                    if hmac.compare_digest(bearer.encode("utf-8"), exp_bytes):
                        return True
                return False

            def _handle_control_plane(
                self, method: str, req_path: str, req_query: str = ""
            ) -> bool:
                if not req_path.startswith("/__tape__/"):
                    return False

                if method in {"GET", "HEAD"} and req_path == "/__tape__/health":
                    self._send_json(200, server_ref.health_payload())
                    return True
                if not self._is_control_authorized():
                    self._send_json(
                        401,
                        {"error": "unauthorized", "detail": "Valid admin token required."},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return True

                if method in {"GET", "HEAD"} and req_path in {"/__tape__/ui", "/__tape__/ui/"}:
                    self._serve_ui()
                    return True
                if method in {"GET", "HEAD"} and req_path == "/__tape__/events":
                    self._serve_sse_events(req_query)
                    return True
                if method in {"GET", "HEAD"} and req_path == "/__tape__/stats":
                    self._send_json(200, server_ref.stats())
                    return True
                if method in {"GET", "HEAD"} and req_path == "/__tape__/interactions":
                    self._send_json(200, server_ref.interactions_summary())
                    return True
                if method in {"GET", "HEAD"} and req_path == "/__tape__/chaos":
                    self._send_json(200, server_ref.chaos_state())
                    return True

                if method == "POST" and req_path == "/__tape__/chaos":
                    body = self._read_request_body()
                    if body is None:
                        return True
                    spec = _parse_json_object_strict(body) if body.strip() else {}
                    if spec is None:
                        self._send_json(400, {"error": "invalid_json"})
                        return True
                    code, chaos_res = server_ref.update_chaos(spec)
                    self._send_json(code, chaos_res)
                    return True

                if method == "DELETE" and req_path == "/__tape__/chaos":
                    body = self._read_request_body()
                    if body is None:
                        return True
                    self._send_json(200, server_ref.reset_chaos())
                    return True

                if method in {"PATCH", "POST"} and req_path.startswith("/__tape__/interactions/"):
                    raw_idx = req_path[len("/__tape__/interactions/") :]
                    body = self._read_request_body()
                    if body is None:
                        return True
                    if not re.fullmatch(r"-?\d+", raw_idx):
                        self._send_json(400, {"error": "invalid_interaction_index"})
                        return True
                    idx = int(raw_idx)
                    payload = _parse_json_object_strict(body)
                    if payload is None:
                        self._send_json(400, {"error": "invalid_json"})
                        return True
                    code, patch_res = server_ref.patch_interaction(idx, payload)
                    self._send_json(code, patch_res)
                    return True

                if method == "POST" and req_path == "/__tape__/reset":
                    body = self._read_request_body()
                    if body is None:
                        return True
                    self._send_json(200, server_ref.reset())
                    return True

                if method == "POST" and req_path == "/__tape__/load":
                    body = self._read_request_body()
                    if body is None:
                        return True
                    payload = _parse_json_object_strict(body)
                    if payload is None:
                        self._send_json(400, {"error": "invalid_json"})
                        return True
                    candidate = server_ref._resolve_safe_cassette_path(payload.get("cassette"))
                    if candidate is None:
                        self._send_json(400, {"error": "invalid_cassette_path"})
                        return True
                    raw_mode = payload.get("mode")
                    if raw_mode is not None:
                        if not isinstance(raw_mode, str):
                            self._send_json(400, {"error": "invalid_mode"})
                            return True
                        try:
                            target_mode = TapeMode.coerce(raw_mode)
                        except ValueError:
                            self._send_json(400, {"error": "invalid_mode"})
                            return True
                        if target_mode is TapeMode.NONE:
                            self._send_json(400, {"error": "invalid_mode"})
                            return True
                    else:
                        target_mode = server_ref.mode

                    with server_ref._lock:
                        should_flush = (
                            server_ref._dirty and server_ref._active_cassette_path is not None
                        )
                    if should_flush:
                        server_ref.save_cassette()

                    try:
                        server_ref._configure_source(candidate, target_mode)
                    except FileNotFoundError:
                        self._send_json(
                            404,
                            {"error": "cassette_not_found", "cassette": payload.get("cassette")},
                        )
                        return True
                    except CorruptCassetteError as exc:
                        self._send_json(400, {"error": "corrupt_cassette", "detail": str(exc)})
                        return True

                    rel_str = str(candidate.relative_to(server_ref.cassette_dir.resolve()))
                    self._send_json(
                        200,
                        {
                            "status": "loaded",
                            "cassette": rel_str,
                            "mode": server_ref.mode.value,
                            "loaded_interactions": server_ref._loaded_count,
                        },
                    )
                    return True

                if method == "POST" and req_path == "/__tape__/save":
                    body = self._read_request_body()
                    if body is None:
                        return True
                    target_path: Path | None = None
                    if body.strip():
                        payload = _parse_json_object_strict(body)
                        if payload is None:
                            self._send_json(400, {"error": "invalid_json"})
                            return True
                        if payload.get("cassette") is not None:
                            target_path = server_ref._resolve_safe_cassette_path(
                                payload.get("cassette")
                            )
                            if target_path is None:
                                self._send_json(400, {"error": "invalid_cassette_path"})
                                return True
                    try:
                        saved_path, count = server_ref.save_cassette(target_path)
                    except ValueError as exc:
                        self._send_json(400, {"error": "no_active_cassette", "detail": str(exc)})
                        return True
                    self._send_json(
                        200,
                        {"status": "saved", "path": str(saved_path), "interactions": count},
                    )
                    return True

                if method == "POST" and req_path == "/__tape__/assert":
                    body = self._read_request_body()
                    if body is None:
                        return True
                    spec = _parse_json_object_strict(body) if body.strip() else {}
                    if spec is None:
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": "invalid_json",
                                "failures": ["Invalid JSON assertion payload."],
                            },
                        )
                        return True
                    code, result = server_ref.evaluate_assertions(spec)
                    self._send_json(code, result)
                    return True

                self._send_json(404, {"error": "unknown_control_endpoint", "path": req_path})
                return True

            def _proxy_and_record(
                self,
                method: str,
                body_bytes: bytes,
                *,
                corrupt_json: bool = False,
                truncate_chunks: int | None = None,
            ) -> None:
                req_path, _req_query = _extract_path_and_query(self.path)
                header_up = self.headers.get("X-Tape-Upstream")
                resolved_upstream, _stripped, forbidden = server_ref._resolve_request_upstream(
                    req_path, header_up
                )
                if forbidden:
                    self._send_json(403, {"error": "forbidden_upstream"})
                    return
                if resolved_upstream is None:
                    self._send_json(502, {"error": "upstream_not_configured"})
                    return

                target_url = server_ref._build_upstream_target_url(
                    self.path, upstream_base=resolved_upstream
                )
                raw_req_headers = list(self.headers.items())
                forward_headers = [
                    (k, v) for k, v in raw_req_headers if k.lower() not in _HOP_BY_HOP_REQ_HEADERS
                ]
                client = server_ref._get_upstream_client()
                req = client.build_request(
                    method=method,
                    url=target_url,
                    headers=forward_headers,
                    content=body_bytes,
                    extensions={_HANDLED_EXT_KEY: True},
                )

                start = time.perf_counter()
                try:
                    up_resp = client.send(req, stream=True)
                except httpx.HTTPError as exc:
                    self._send_json(502, {"error": "upstream_error", "detail": str(exc)})
                    return

                try:
                    resp_headers_list = list(up_resp.headers.items())
                    resp_ct = up_resp.headers.get("content-type", "").lower()
                    is_sse = (
                        (
                            "text/event-stream" in resp_ct
                            or "application/x-ndjson" in resp_ct
                            or "application/ndjson" in resp_ct
                        )
                        and up_resp.status_code < 400
                        and self.command != "HEAD"
                    )

                    if is_sse:
                        utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        text_chunks: list[str] = []
                        recorded_bytes = 0
                        oversized = False
                        sent_chunks = 0
                        sse_wire_buf = bytearray()

                        if not corrupt_json:
                            self.close_connection = True
                            self.send_response(up_resp.status_code)
                            self._send_cors_headers()
                            self._write_filtered_headers(resp_headers_list)
                            self.send_header("Connection", "close")
                            self.end_headers()

                        for raw_chunk in up_resp.iter_bytes():
                            if not raw_chunk:
                                continue
                            recorded_bytes += len(raw_chunk)
                            if recorded_bytes <= MAX_CASSETTE_BYTES:
                                decoded_piece = utf8_decoder.decode(raw_chunk, final=False)
                                if decoded_piece:
                                    text_chunks.append(decoded_piece)
                            else:
                                oversized = True

                            if corrupt_json:
                                continue
                            if truncate_chunks is None:
                                try:
                                    self.wfile.write(raw_chunk)
                                    self.wfile.flush()
                                except (BrokenPipeError, ConnectionResetError, OSError):
                                    self.close_connection = True
                                    return
                            elif sent_chunks < truncate_chunks:
                                sse_wire_buf.extend(raw_chunk)
                                for event_bytes in _extract_complete_sse_events(sse_wire_buf):
                                    if sent_chunks >= truncate_chunks:
                                        break
                                    try:
                                        self.wfile.write(event_bytes)
                                        self.wfile.flush()
                                        sent_chunks += 1
                                    except (BrokenPipeError, ConnectionResetError, OSError):
                                        self.close_connection = True
                                        return

                        if (
                            not corrupt_json
                            and truncate_chunks is not None
                            and sent_chunks < truncate_chunks
                            and sse_wire_buf
                        ):
                            try:
                                self.wfile.write(bytes(sse_wire_buf))
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                self.close_connection = True
                                return

                        if not oversized:
                            tail = utf8_decoder.decode(b"", final=True)
                            if tail:
                                text_chunks.append(tail)
                            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                            server_ref._record_live_interaction(
                                method=method,
                                target_url=target_url,
                                req_headers=raw_req_headers,
                                req_body_bytes=body_bytes,
                                status_code=up_resp.status_code,
                                resp_headers=resp_headers_list,
                                resp_bytes=None,
                                latency_ms=latency_ms,
                                stream_chunks=text_chunks,
                            )

                        if corrupt_json:
                            try:
                                self.send_response(up_resp.status_code)
                                self._send_cors_headers()
                                filtered_ct = [
                                    (k, v)
                                    for k, v in resp_headers_list
                                    if k.lower() != "content-type"
                                ]
                                self._write_filtered_headers(filtered_ct)
                                self.send_header("Content-Type", "application/json")
                                self.send_header("Content-Length", str(len(_CORRUPT_JSON_BYTES)))
                                self.end_headers()
                                if self.command != "HEAD":
                                    self.wfile.write(_CORRUPT_JSON_BYTES)
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                self.close_connection = True
                        return

                    buf: list[bytes] = []
                    total_up = 0
                    for piece in up_resp.iter_bytes():
                        if not piece:
                            continue
                        total_up += len(piece)
                        if total_up > MAX_CASSETTE_BYTES:
                            self._send_json(
                                502,
                                {"error": "upstream_response_too_large"},
                                close_conn=True,
                            )
                            return
                        buf.append(piece)
                    resp_bytes = b"".join(buf)
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    server_ref._record_live_interaction(
                        method=method,
                        target_url=target_url,
                        req_headers=raw_req_headers,
                        req_body_bytes=body_bytes,
                        status_code=up_resp.status_code,
                        resp_headers=resp_headers_list,
                        resp_bytes=resp_bytes,
                        latency_ms=latency_ms,
                    )
                    wire_bytes = _CORRUPT_JSON_BYTES if corrupt_json else resp_bytes
                    try:
                        self.send_response(up_resp.status_code)
                        self._send_cors_headers()
                        if corrupt_json:
                            filtered_hdrs = [
                                (k, v) for k, v in resp_headers_list if k.lower() != "content-type"
                            ]
                            self._write_filtered_headers(filtered_hdrs)
                            self.send_header("Content-Type", "application/json")
                        else:
                            self._write_filtered_headers(resp_headers_list)
                        self.send_header("Content-Length", str(len(wire_bytes)))
                        self.end_headers()
                        if self.command != "HEAD" and wire_bytes:
                            self.wfile.write(wire_bytes)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        self.close_connection = True
                finally:
                    up_resp.close()

            def _handle(self, method: str) -> None:
                req_path, req_query = _extract_path_and_query(self.path)
                if self._handle_control_plane(method, req_path, req_query):
                    return

                body_bytes = self._read_request_body()
                if body_bytes is None:
                    return
                header_up = self.headers.get("X-Tape-Upstream")
                if header_up is not None:
                    _u, _p, forbidden_up = server_ref._resolve_request_upstream(req_path, header_up)
                    if forbidden_up:
                        self._send_json(403, {"error": "forbidden_upstream"})
                        return
                tape_name = self.headers.get("X-Tape-Name")
                if tape_name is not None:
                    sw_code, sw_err = server_ref._switch_cassette_for_header(tape_name)
                    if sw_err is not None:
                        self._send_json(sw_code, sw_err)
                        return
                clean_headers: dict[str, str] | None = (
                    scrub_headers(
                        self.headers.items(), compiled=server_ref._compiled_sensitive_headers
                    )
                    if server_ref._needs_headers_for_fp
                    else None
                )

                chaos_act = server_ref._sample_chaos_action()
                extra_lat_ms = float(chaos_act.get("extra_latency_ms", 0.0))
                if chaos_act.get("enabled") and extra_lat_ms > 0.0:
                    if server_ref._stop_event.wait(timeout=extra_lat_ms / 1000.0):
                        self._send_json(503, {"error": "server_shutting_down"}, close_conn=True)
                        return

                chaos_fail_status: int | None = chaos_act.get("fail_status")
                if chaos_act.get("enabled") and chaos_fail_status is not None:
                    if clean_headers is None:
                        clean_headers = scrub_headers(
                            self.headers.items(), compiled=server_ref._compiled_sensitive_headers
                        )
                    fault_body = {
                        "error": {
                            "message": f"Chaos fault injected (HTTP {chaos_fail_status})",
                            "type": "chaos_fault",
                            "status": chaos_fail_status,
                        }
                    }
                    fault_headers = {"Retry-After": "1"} if chaos_fail_status == 429 else None
                    self._send_json(chaos_fail_status, fault_body, extra_headers=fault_headers)
                    decoded_req, req_enc = decode_body_with_encoding(body_bytes)
                    if server_ref._has_body_redaction and req_enc not in {"base64", "empty"}:
                        decoded_req = redact_body(
                            decoded_req,
                            redact_fields=server_ref.redact_fields,
                            redact_patterns=server_ref._compiled_redact_patterns,
                        )
                    safe_target = server_ref._build_scrubbed_synthetic_url(self.path)
                    server_ref._publish_event(
                        "interaction",
                        {
                            "type": "interaction",
                            "source": "chaos",
                            "method": method,
                            "url": safe_target,
                            "status_code": chaos_fail_status,
                            "latency_ms": round(extra_lat_ms, 2),
                            "provider": "chaos",
                            "model": None,
                            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                            "estimated_cost_usd": 0.0,
                            "tool_calls": [],
                            "text": "",
                            "thinking": "",
                            "is_stream": False,
                            "request_headers": clean_headers,
                            "request_body": decoded_req,
                            "response_headers": fault_headers or {},
                            "response_body": fault_body,
                        },
                    )
                    return

                corrupt_json = bool(chaos_act.get("corrupt_json", False))
                truncate_chunks: int | None = chaos_act.get("truncate_stream_chunks")

                with server_ref._lock:
                    is_forked = server_ref.fork_at is not None
                    is_replaying = server_ref._is_replaying
                    is_recording = server_ref._is_recording

                if is_forked:
                    action, fork_inter = server_ref._match_fork(
                        method,
                        self.path,
                        body_bytes,
                        headers=clean_headers,
                        header_upstream=header_up,
                    )
                    if action == "replay":
                        assert fork_inter is not None
                        self._write_interaction(fork_inter)
                        return
                    if action == "proxy":
                        self._proxy_and_record(method, body_bytes)
                        return
                    if action == "unmatched":
                        safe_url = server_ref._build_scrubbed_synthetic_url(self.path)
                        safe_parts = urlsplit(safe_url)
                        safe_path = (
                            f"{safe_parts.path}?{safe_parts.query}"
                            if safe_parts.query
                            else safe_parts.path
                        )
                        self._send_json(
                            404,
                            {"error": "unmatched_request", "method": method, "path": safe_path},
                        )
                        return
                    with server_ref._lock:
                        is_replaying = server_ref._is_replaying
                        is_recording = server_ref._is_recording

                if is_replaying:
                    inter = server_ref._match(
                        method,
                        self.path,
                        body_bytes,
                        headers=clean_headers,
                        count_unmatched=not is_recording,
                        header_upstream=header_up,
                    )
                    if inter is not None:
                        self._write_interaction(
                            inter,
                            corrupt_json=corrupt_json,
                            truncate_chunks=truncate_chunks,
                        )
                        server_ref._publish_interaction_event(inter, source="replay")
                        return

                if is_recording:
                    self._proxy_and_record(
                        method,
                        body_bytes,
                        corrupt_json=corrupt_json,
                        truncate_chunks=truncate_chunks,
                    )
                    return

                safe_url = server_ref._build_scrubbed_synthetic_url(self.path)
                safe_parts = urlsplit(safe_url)
                safe_path = (
                    f"{safe_parts.path}?{safe_parts.query}" if safe_parts.query else safe_parts.path
                )
                self._send_json(
                    404,
                    {"error": "unmatched_request", "method": method, "path": safe_path},
                )

            def _write_interaction(
                self,
                inter: Interaction,
                *,
                corrupt_json: bool = False,
                truncate_chunks: int | None = None,
            ) -> None:
                delay_s = (
                    (inter.latency_ms * server_ref.replay_latency_scale) / 1000.0
                    if server_ref.replay_latency_scale > 0.0 and inter.latency_ms > 0.0
                    else 0.0
                )
                try:
                    if corrupt_json:
                        if delay_s > 0.0 and server_ref._stop_event.wait(timeout=delay_s):
                            self.close_connection = True
                            return
                        self.send_response(inter.response.status_code)
                        self._send_cors_headers()
                        filtered = [
                            (k, v)
                            for k, v in inter.response.headers.items()
                            if k.lower() != "content-type"
                        ]
                        self._write_filtered_headers(filtered)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(_CORRUPT_JSON_BYTES)))
                        self.end_headers()
                        if self.command != "HEAD":
                            self.wfile.write(_CORRUPT_JSON_BYTES)
                        return

                    if inter.response.stream_chunks is not None:
                        raw_chunks = inter.response.stream_chunks
                        chunks = (
                            split_sse_chunks("".join(raw_chunks))[:truncate_chunks]
                            if truncate_chunks is not None
                            else raw_chunks
                        )
                        encoded_chunks = [c.encode("utf-8") for c in chunks]
                        total_len = sum(len(b) for b in encoded_chunks)
                        chunk_delay = (
                            delay_s / len(encoded_chunks)
                            if (delay_s > 0 and encoded_chunks)
                            else 0.0
                        )
                        self.send_response(inter.response.status_code)
                        self._send_cors_headers()
                        self._write_filtered_headers(inter.response.headers.items())
                        self.send_header("Content-Length", str(total_len))
                        self.end_headers()
                        if self.command == "HEAD":
                            return
                        for chunk_bytes in encoded_chunks:
                            if chunk_delay > 0.0 and server_ref._stop_event.wait(
                                timeout=chunk_delay
                            ):
                                self.close_connection = True
                                return
                            if chunk_bytes:
                                self.wfile.write(chunk_bytes)
                                self.wfile.flush()
                        return

                    if delay_s > 0.0 and server_ref._stop_event.wait(timeout=delay_s):
                        self.close_connection = True
                        return
                    resp_obj = inter.response
                    cached_entry = server_ref._encoded_resp_cache.get(id(resp_obj))
                    if cached_entry is not None and cached_entry[0] is resp_obj:
                        payload = cached_entry[1]
                    else:
                        payload = encode_body_with_encoding(resp_obj.body, resp_obj.body_encoding)
                        if len(server_ref._encoded_resp_cache) < 4096:
                            server_ref._encoded_resp_cache[id(resp_obj)] = (resp_obj, payload)
                    self.send_response(inter.response.status_code)
                    self._send_cors_headers()
                    self._write_filtered_headers(inter.response.headers.items())
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    if self.command != "HEAD" and payload:
                        self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True

            def _handle_websocket_upgrade(self) -> None:
                self.close_connection = True
                sec_key = self.headers.get("Sec-WebSocket-Key")
                if not sec_key or not sec_key.strip():
                    self._send_json(400, {"error": "missing_sec_websocket_key"}, close_conn=True)
                    return

                with server_ref._lock:
                    ws_cas = server_ref._ws_cassette
                    ws_path = server_ref._active_ws_path
                    is_rec = server_ref._is_recording
                    is_rep = server_ref._is_replaying

                if is_rep and ws_cas is not None and ws_cas.frames:
                    accept = compute_ws_accept_key(sec_key)
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    self.end_headers()
                    self.wfile.flush()

                    frames = list(ws_cas.frames)
                    cursor = 0
                    ignore_tuple = tuple(server_ref.ignore_fields)
                    try:
                        while cursor < len(frames) and frames[cursor].direction == "recv":
                            out_payload = _encode_ws_outbound_frame(frames[cursor])
                            if isinstance(out_payload, str):
                                wire = encode_ws_wire_frame(0x1, out_payload.encode("utf-8"))
                            else:
                                wire = encode_ws_wire_frame(0x2, out_payload)
                            self.wfile.write(wire)
                            self.wfile.flush()
                            cursor += 1

                        while cursor < len(frames) and not server_ref._stop_event.is_set():
                            parsed = read_ws_wire_frame(
                                self.rfile, max_bytes=server_ref.max_request_bytes
                            )
                            if parsed is None:
                                break
                            opcode, payload_bytes = parsed
                            if opcode == 0x8:
                                self.wfile.write(encode_ws_wire_frame(0x8, payload_bytes[:2]))
                                self.wfile.flush()
                                return
                            if opcode == 0x9:
                                self.wfile.write(encode_ws_wire_frame(0xA, payload_bytes))
                                self.wfile.flush()
                                continue
                            if opcode not in {0x1, 0x2}:
                                continue

                            raw_msg: str | bytes = (
                                payload_bytes.decode("utf-8", errors="replace")
                                if opcode == 0x1
                                else payload_bytes
                            )
                            inc_op, inc_val, _ = _decode_raw_ws_payload(raw_msg)
                            cleaned_inc = _scrub_ws_payload(
                                inc_val, server_ref._compiled_redact_patterns
                            )
                            exp_frame = frames[cursor]
                            inc_key = _normalize_ws_compare_key(
                                inc_op, cleaned_inc, ignore_fields=ignore_tuple
                            )
                            exp_key = _normalize_ws_compare_key(
                                exp_frame.opcode, exp_frame.payload, ignore_fields=ignore_tuple
                            )
                            if exp_frame.direction != "send" or inc_key != exp_key:
                                with server_ref._lock:
                                    server_ref._unmatched_count += 1
                                close_payload = struct.pack("!H", 1008) + b"unmatched_ws_frame"
                                self.wfile.write(encode_ws_wire_frame(0x8, close_payload))
                                self.wfile.flush()
                                return

                            cursor += 1
                            with server_ref._lock:
                                server_ref._served_count += 1
                            while cursor < len(frames) and frames[cursor].direction == "recv":
                                resp_f = frames[cursor]
                                delay_s = (
                                    (resp_f.delay_ms * server_ref.replay_latency_scale) / 1000.0
                                    if server_ref.replay_latency_scale > 0.0
                                    and resp_f.delay_ms > 0.0
                                    else 0.0
                                )
                                if delay_s > 0.0 and server_ref._stop_event.wait(timeout=delay_s):
                                    return
                                out_payload = _encode_ws_outbound_frame(resp_f)
                                wire = (
                                    encode_ws_wire_frame(0x1, out_payload.encode("utf-8"))
                                    if isinstance(out_payload, str)
                                    else encode_ws_wire_frame(0x2, out_payload)
                                )
                                self.wfile.write(wire)
                                self.wfile.flush()
                                cursor += 1

                        self.wfile.write(encode_ws_wire_frame(0x8, struct.pack("!H", 1000)))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                if not is_rec:
                    self._send_json(404, {"error": "unmatched_websocket_session"}, close_conn=True)
                    return

                req_path, _ = _extract_path_and_query(self.path)
                resolved_up, _, forbidden = server_ref._resolve_request_upstream(
                    req_path, self.headers.get("X-Tape-Upstream")
                )
                if forbidden:
                    self._send_json(403, {"error": "forbidden_upstream"}, close_conn=True)
                    return
                if resolved_up is None:
                    self._send_json(502, {"error": "upstream_not_configured"}, close_conn=True)
                    return

                up_http_url = server_ref._build_upstream_target_url(
                    self.path, upstream_base=resolved_up
                )
                up_parts = urlsplit(up_http_url)
                use_tls = up_parts.scheme.lower() in {"wss", "https"}
                ws_scheme = "wss" if use_tls else "ws"
                up_host = up_parts.hostname or "127.0.0.1"
                up_port = up_parts.port or (443 if use_tls else 80)
                up_req_target = (
                    f"{up_parts.path or '/'}?{up_parts.query}"
                    if up_parts.query
                    else (up_parts.path or "/")
                )
                up_ws_url = urlunsplit(
                    (ws_scheme, up_parts.netloc, up_parts.path or "/", up_parts.query, "")
                )

                up_key = os.urandom(16)
                import base64 as _b64

                up_sec_key = _b64.b64encode(up_key).decode("ascii")
                raw_sock: socket.socket | None = None
                up_rfile: Any = None
                raw_client_rfile: Any = None
                try:
                    raw_sock = socket.create_connection(
                        (up_host, up_port), timeout=server_ref.request_timeout
                    )
                    raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    if use_tls:
                        ctx = ssl.create_default_context()
                        raw_sock = ctx.wrap_socket(raw_sock, server_hostname=up_host)

                    req_lines = [
                        f"GET {up_req_target} HTTP/1.1",
                        f"Host: {up_parts.netloc}",
                        "Upgrade: websocket",
                        "Connection: Upgrade",
                        f"Sec-WebSocket-Key: {up_sec_key}",
                        "Sec-WebSocket-Version: 13",
                    ]
                    for hk, hv in self.headers.items():
                        low = hk.lower()
                        if low in _HOP_BY_HOP_REQ_HEADERS or (
                            low.startswith("sec-websocket-") and low != "sec-websocket-protocol"
                        ):
                            continue
                        if "\r" not in hv and "\n" not in hv:
                            req_lines.append(f"{hk}: {hv}")
                    raw_sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8"))

                    up_rfile = raw_sock.makefile("rb", buffering=0)
                    status_line = up_rfile.readline(8192).decode("latin-1", errors="replace")
                    if " 101 " not in status_line:
                        self._send_json(
                            502,
                            {
                                "error": "upstream_ws_handshake_failed",
                                "detail": status_line.strip(),
                            },
                            close_conn=True,
                        )
                        return
                    negotiated_ws_proto: str | None = None
                    while True:
                        hline = up_rfile.readline(8192)
                        if not hline or hline in {b"\r\n", b"\n"}:
                            break
                        if b":" in hline:
                            hname, hval = hline.split(b":", 1)
                            if hname.strip().lower() == b"sec-websocket-protocol":
                                cleaned = hval.decode("latin-1", errors="replace").strip()
                                if cleaned and "\r" not in cleaned and "\n" not in cleaned:
                                    negotiated_ws_proto = cleaned

                    accept = compute_ws_accept_key(sec_key)
                    self.send_response(101, "Switching Protocols")
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.send_header("Sec-WebSocket-Accept", accept)
                    if negotiated_ws_proto is not None:
                        self.send_header("Sec-WebSocket-Protocol", negotiated_ws_proto)
                    self.end_headers()
                    self.wfile.flush()

                    recorded_frames: list[WSFrame] = []
                    last_tick = time.perf_counter()
                    client_sock = self.connection
                    client_rfile, client_has_buffered, raw_client_rfile = _open_ws_client_reader(
                        self.rfile, client_sock
                    )

                    while not server_ref._stop_event.is_set():
                        readable: list[Any] = []
                        if client_has_buffered() or (
                            isinstance(client_sock, ssl.SSLSocket) and client_sock.pending() > 0
                        ):
                            readable.append(client_sock)
                        if isinstance(raw_sock, ssl.SSLSocket) and raw_sock.pending() > 0:
                            readable.append(raw_sock)
                        if not readable:
                            readable, _, _ = select.select([client_sock, raw_sock], [], [], 0.05)
                        if not readable:
                            continue
                        if client_sock in readable:
                            c_frame = read_ws_wire_frame(
                                client_rfile, max_bytes=server_ref.max_request_bytes
                            )
                            if c_frame is None:
                                break
                            c_op, c_payload = c_frame
                            raw_sock.sendall(
                                encode_ws_wire_frame(c_op, c_payload, mask_key=os.urandom(4))
                            )
                            if c_op == 0x8:
                                break
                            if c_op in {0x1, 0x2}:
                                now = time.perf_counter()
                                delay_ms = (now - last_tick) * 1000.0
                                last_tick = now
                                raw_c: str | bytes = (
                                    c_payload.decode("utf-8", errors="replace")
                                    if c_op == 0x1
                                    else c_payload
                                )
                                f_op, f_val, f_ev = _decode_raw_ws_payload(raw_c)
                                recorded_frames.append(
                                    WSFrame(
                                        direction="send",
                                        opcode=f_op,
                                        payload=_scrub_ws_payload(
                                            f_val, server_ref._compiled_redact_patterns
                                        ),
                                        delay_ms=delay_ms,
                                        event_type=f_ev,
                                    )
                                )
                        if raw_sock in readable:
                            u_frame = read_ws_wire_frame(up_rfile, max_bytes=MAX_CASSETTE_BYTES)
                            if u_frame is None:
                                break
                            u_op, u_payload = u_frame
                            self.wfile.write(encode_ws_wire_frame(u_op, u_payload))
                            self.wfile.flush()
                            if u_op == 0x8:
                                break
                            if u_op in {0x1, 0x2}:
                                now = time.perf_counter()
                                delay_ms = (now - last_tick) * 1000.0
                                last_tick = now
                                raw_u: str | bytes = (
                                    u_payload.decode("utf-8", errors="replace")
                                    if u_op == 0x1
                                    else u_payload
                                )
                                f_op, f_val, f_ev = _decode_raw_ws_payload(raw_u)
                                recorded_frames.append(
                                    WSFrame(
                                        direction="recv",
                                        opcode=f_op,
                                        payload=_scrub_ws_payload(
                                            f_val, server_ref._compiled_redact_patterns
                                        ),
                                        delay_ms=delay_ms,
                                        event_type=f_ev,
                                    )
                                )

                    dest_ws_path = ws_path or (server_ref.cassette_dir / "recorded.ws.tape.json")
                    new_ws_cas = WSCassette(
                        path=dest_ws_path,
                        url=up_ws_url,
                        headers=scrub_headers(
                            self.headers.items(),
                            compiled=server_ref._compiled_sensitive_headers,
                        ),
                        frames=recorded_frames,
                    )
                    with server_ref._lock:
                        server_ref._ws_cassette = new_ws_cas
                        server_ref._active_ws_path = dest_ws_path
                        server_ref._served_count += 1
                    if server_ref.auto_save:
                        new_ws_cas.save(encryption_key=server_ref.encryption_key)
                except (OSError, CorruptCassetteError):
                    pass
                finally:
                    for handle in (up_rfile, raw_client_rfile, raw_sock):
                        if handle is not None:
                            with contextlib.suppress(OSError):
                                handle.close()

            def do_GET(self) -> None:
                if (self.headers.get("Upgrade") or "").strip().lower() == "websocket":
                    self._handle_websocket_upgrade()
                    return
                self._handle("GET")

            def do_HEAD(self) -> None:
                self._handle("HEAD")

            def do_OPTIONS(self) -> None:
                if server_ref.enable_cors:
                    if self._read_request_body() is None:
                        return
                    self.send_response(204)
                    self._send_cors_headers()
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._handle("OPTIONS")

            def do_POST(self) -> None:
                self._handle("POST")

            def do_PUT(self) -> None:
                self._handle("PUT")

            def do_PATCH(self) -> None:
                self._handle("PATCH")

            def do_DELETE(self) -> None:
                self._handle("DELETE")

        return _Handler

    @property
    def port(self) -> int:
        if self._httpd is None:
            return self.requested_port
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    def start(self) -> TapeReplayServer:
        if self._httpd is not None:
            return self
        self._stop_event.clear()
        self._httpd = _KeepAliveThreadingHTTPServer(
            (self.host, self.requested_port), self._make_handler_cls()
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        with self._events_cond:
            self._events_cond.notify_all()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        with self._conns_lock:
            stale_conns = list(self._active_conns)
            self._active_conns.clear()
        for conn in stale_conns:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                conn.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            client = self._http_client
            self._http_client = None
            should_save = (
                self.auto_save
                and self._active_cassette_path is not None
                and (self._dirty or (self.fork_at == 0 and not self._fork_in_place))
            )
        if client is not None:
            client.close()
        if should_save:
            self.save_cassette()

    def __enter__(self) -> TapeReplayServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.stop()
