"""Bidirectional WebSocket & Realtime API (OpenAI Realtime, Gemini Live) tape recording & replay."""

from __future__ import annotations

import asyncio
import base64
import copy
import gzip
import hashlib
import io
import json
import math
import os
import struct
import tempfile
import threading
import time
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rhinotape.cassette import MAX_CASSETTE_BYTES, SCHEMA_VERSION
from rhinotape.crypto import (
    decrypt_bytes,
    encrypt_bytes,
    is_encrypted_cassette_path,
    is_encrypted_envelope,
    resolve_encryption_key,
    sign_canonical_payload,
    verify_canonical_signature,
)
from rhinotape.models import (
    CorruptCassetteError,
    TapeAssertionError,
    TapeError,
    TapeMode,
    TapeNotFoundError,
    ToolCall,
    UnmatchedRequestError,
    Usage,
)
from rhinotape.pricing import ModelPrice, estimate_cost_usd
from rhinotape.scrubbing import (
    DEFAULT_SENSITIVE_HEADERS,
    REDACTED,
    redact_body,
    redact_text,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
    strip_ignored_fields,
)

__all__ = [
    "RecordingWebSocket",
    "ReplayWebSocket",
    "WSCassette",
    "WSFrame",
    "WSRealtimeSummary",
    "compute_ws_accept_key",
    "encode_ws_wire_frame",
    "is_ws_cassette_path",
    "read_ws_wire_frame",
    "summarize_ws_realtime",
    "ws_tape",
]

WS_SCHEMA_VERSION = 1
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_CASSETTE_EXTENSIONS: tuple[str, ...] = (
    ".ws.tape.json",
    ".ws.tape.json.gz",
    ".ws.tape.json.enc",
    ".ws.tape.json.gz.enc",
)
_GZIP_MAGIC = b"\x1f\x8b"


@dataclass(frozen=True)
class WSFrame:
    """Single recorded bidirectional WebSocket frame (text/JSON or base64 binary)."""

    direction: str  # "send" | "recv"
    opcode: str  # "text" | "binary"
    payload: Any
    delay_ms: float = 0.0
    event_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "direction": self.direction,
            "opcode": self.opcode,
            "payload": self.payload,
            "delay_ms": round(self.delay_ms, 2),
        }
        if self.event_type is not None:
            out["event_type"] = self.event_type
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WSFrame:
        if not isinstance(data, dict):
            raise TypeError(f"WSFrame must be a dict, got {type(data).__name__}")
        direction = str(data.get("direction", ""))
        if direction not in {"send", "recv"}:
            raise ValueError(f"Invalid WSFrame direction {direction!r}; expected 'send' or 'recv'.")
        opcode = str(data.get("opcode", "text"))
        if opcode not in {"text", "binary"}:
            raise ValueError(f"Invalid WSFrame opcode {opcode!r}; expected 'text' or 'binary'.")
        raw_delay = data.get("delay_ms", 0.0)
        if isinstance(raw_delay, bool) or not isinstance(raw_delay, (int, float)):
            raise TypeError("WSFrame delay_ms must be a number")
        ev_type = data.get("event_type")
        return cls(
            direction=direction,
            opcode=opcode,
            payload=data.get("payload"),
            delay_ms=max(0.0, float(raw_delay)),
            event_type=None if ev_type is None else str(ev_type),
        )


@dataclass(frozen=True)
class WSRealtimeSummary:
    """Aggregated transcript, tool calls, audio telemetry, usage, and cost for a WS session."""

    provider: str = "unknown"
    model: str = ""
    transcript_text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    estimated_cost_usd: float = 0.0
    sent_frames: int = 0
    received_frames: int = 0
    audio_bytes_sent: int = 0
    audio_bytes_received: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "transcript_text": self.transcript_text,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "usage": self.usage.to_dict(),
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "sent_frames": self.sent_frames,
            "received_frames": self.received_frames,
            "audio_bytes_sent": self.audio_bytes_sent,
            "audio_bytes_received": self.audio_bytes_received,
        }


def _decoded_b64_len(raw: Any) -> int:
    if not isinstance(raw, str) or not raw:
        return 0
    try:
        return len(base64.b64decode(raw.encode("ascii"), validate=False))
    except (ValueError, UnicodeEncodeError):
        return 0


def _detect_ws_provider(url: str, frames: Sequence[WSFrame]) -> str:
    low_url = url.lower()
    if "generativelanguage.googleapis.com" in low_url or "aiplatform.googleapis.com" in low_url:
        return "gemini"
    if "openai.com" in low_url or "openai.azure.com" in low_url:
        return "openai"
    for frame in frames:
        if isinstance(frame.payload, dict):
            if any(
                k in frame.payload for k in ("setup", "realtimeInput", "serverContent", "toolCall")
            ):
                return "gemini"
            ptype = str(frame.payload.get("type", ""))
            if ptype.startswith(("session.", "response.", "input_audio_buffer.", "conversation.")):
                return "openai"
    return "unknown"


def _parse_ws_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return {"raw": raw}
    return {}


def summarize_ws_realtime(
    url: str,
    frames: Sequence[WSFrame],
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> WSRealtimeSummary:
    """Summarize OpenAI Realtime / Gemini Multimodal Live frames into structured telemetry."""
    provider = _detect_ws_provider(url, frames)
    model = ""
    transcript_parts: list[str] = []
    done_transcripts: list[str] = []
    tools: list[ToolCall] = []
    in_tok = out_tok = cached_tok = reason_tok = 0
    sent_cnt = recv_cnt = audio_sent = audio_recv = 0

    for frame in frames:
        if frame.direction == "send":
            sent_cnt += 1
            if frame.opcode == "binary":
                audio_sent += _decoded_b64_len(frame.payload)
                continue
        else:
            recv_cnt += 1
            if frame.opcode == "binary":
                audio_recv += _decoded_b64_len(frame.payload)
                continue

        if not isinstance(frame.payload, dict):
            continue
        p = frame.payload
        ptype = str(p.get("type", ""))

        # OpenAI Realtime
        if ptype in {"session.created", "session.updated", "session.update"}:
            sess = p.get("session")
            if isinstance(sess, dict) and isinstance(sess.get("model"), str):
                model = sess["model"]
        elif ptype == "input_audio_buffer.append":
            audio_sent += _decoded_b64_len(p.get("audio"))
        elif ptype in {"response.audio.delta", "response.output_audio.delta"}:
            audio_recv += _decoded_b64_len(p.get("delta"))
        elif ptype in {
            "response.audio_transcript.delta",
            "response.output_audio_transcript.delta",
            "response.text.delta",
            "response.output_text.delta",
        }:
            if isinstance(p.get("delta"), str):
                transcript_parts.append(p["delta"])
        elif ptype in {
            "response.audio_transcript.done",
            "response.output_audio_transcript.done",
        }:
            val = p.get("transcript")
            if isinstance(val, str) and val:
                done_transcripts.append(val)
        elif ptype == "response.function_call_arguments.done":
            fn_name = p.get("name")
            if isinstance(fn_name, str) and fn_name:
                tools.append(
                    ToolCall(
                        name=fn_name,
                        arguments=_parse_ws_json_args(p.get("arguments")),
                        call_id=str(p["call_id"]) if p.get("call_id") is not None else None,
                    )
                )
        elif ptype == "response.done":
            resp_obj = p.get("response")
            if isinstance(resp_obj, dict) and isinstance(resp_obj.get("usage"), dict):
                u = resp_obj["usage"]
                in_tok += int(u.get("input_tokens", 0) or 0)
                out_tok += int(u.get("output_tokens", 0) or 0)
                in_det = u.get("input_token_details")
                if isinstance(in_det, dict):
                    cached_tok += int(in_det.get("cached_tokens", 0) or 0)
                out_det = u.get("output_token_details")
                if isinstance(out_det, dict):
                    reason_tok += int(out_det.get("reasoning_tokens", 0) or 0)

        # Gemini Multimodal Live (BidiGenerateContent)
        if isinstance(p.get("setup"), dict):
            raw_m = p["setup"].get("model")
            if isinstance(raw_m, str) and raw_m:
                model = raw_m.removeprefix("models/")
        if isinstance(p.get("realtimeInput"), dict):
            for chunk in p["realtimeInput"].get("mediaChunks") or ():
                if isinstance(chunk, dict) and str(chunk.get("mimeType", "")).startswith("audio/"):
                    audio_sent += _decoded_b64_len(chunk.get("data"))
        if isinstance(p.get("serverContent"), dict):
            mt = p["serverContent"].get("modelTurn")
            if isinstance(mt, dict):
                for part in mt.get("parts") or ():
                    if not isinstance(part, dict):
                        continue
                    if isinstance(part.get("text"), str):
                        transcript_parts.append(part["text"])
                    inline = part.get("inlineData")
                    if isinstance(inline, dict) and str(inline.get("mimeType", "")).startswith(
                        "audio/"
                    ):
                        audio_recv += _decoded_b64_len(inline.get("data"))
        if isinstance(p.get("toolCall"), dict):
            for fc in p["toolCall"].get("functionCalls") or ():
                if isinstance(fc, dict) and isinstance(fc.get("name"), str):
                    tools.append(
                        ToolCall(
                            name=fc["name"],
                            arguments=_parse_ws_json_args(fc.get("args")),
                            call_id=str(fc["id"]) if fc.get("id") is not None else None,
                        )
                    )
        if isinstance(p.get("usageMetadata"), dict):
            um = p["usageMetadata"]
            in_tok = int(um.get("promptTokenCount", in_tok) or in_tok)
            out_tok = int(um.get("candidatesTokenCount", out_tok) or out_tok)
            cached_tok = int(um.get("cachedContentTokenCount", cached_tok) or cached_tok)
            reason_tok = int(um.get("thoughtsTokenCount", reason_tok) or reason_tok)

    transcript = "".join(transcript_parts) if transcript_parts else "".join(done_transcripts)
    usage = Usage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_input_tokens=cached_tok,
        reasoning_tokens=reason_tok,
    )
    cost = estimate_cost_usd(
        model,
        usage.input_tokens,
        usage.output_tokens,
        custom_pricing=custom_pricing,
        cached_input_tokens=usage.cached_input_tokens,
    )
    return WSRealtimeSummary(
        provider=provider,
        model=model,
        transcript_text=transcript,
        tool_calls=tuple(tools),
        usage=usage,
        estimated_cost_usd=cost,
        sent_frames=sent_cnt,
        received_frames=recv_cnt,
        audio_bytes_sent=audio_sent,
        audio_bytes_received=audio_recv,
    )


def _decode_raw_ws_payload(raw: str | bytes) -> tuple[str, Any, str | None]:
    if isinstance(raw, bytes):
        return "binary", base64.b64encode(raw).decode("ascii"), None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return "text", raw, None
    ev_type: str | None = None
    if isinstance(parsed, dict) and isinstance(parsed.get("type"), str):
        ev_type = parsed["type"]
    elif isinstance(parsed, dict):
        for k in ("setup", "realtimeInput", "serverContent", "toolCall"):
            if k in parsed:
                ev_type = k
                break
    return "text", parsed, ev_type


def _encode_ws_outbound_frame(frame: WSFrame) -> str | bytes:
    if frame.opcode == "binary":
        return base64.b64decode(str(frame.payload).encode("ascii"))
    if isinstance(frame.payload, str):
        return frame.payload
    return json.dumps(frame.payload, ensure_ascii=False)


def _scrub_ws_payload(payload: Any, pii_patterns: tuple[Any, ...]) -> Any:
    cleaned = copy.deepcopy(payload)
    if pii_patterns:
        cleaned = redact_body(cleaned, redact_fields=(), redact_patterns=pii_patterns)
    return cleaned


def _normalize_ws_compare_key(
    opcode: str,
    payload: Any,
    *,
    ignore_fields: tuple[str, ...],
) -> str:
    if opcode == "binary":
        return f"bin:{payload}"
    norm = strip_ignored_fields(payload, ignore_fields) if ignore_fields else payload
    if isinstance(norm, (dict, list)):
        return "json:" + json.dumps(norm, sort_keys=True, ensure_ascii=False)
    return f"txt:{norm}"


class WSCassette:
    """Recorded bidirectional WebSocket session with atomic gzip/encrypted/HMAC persistence."""

    def __init__(
        self,
        *,
        path: str | Path,
        url: str = "",
        headers: dict[str, str] | None = None,
        frames: list[WSFrame] | None = None,
        recorded_at: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.url = scrub_url(url) if url else ""
        self.headers = scrub_headers(headers or {}, DEFAULT_SENSITIVE_HEADERS)
        self.frames: list[WSFrame] = list(frames) if frames is not None else []
        self.recorded_at = recorded_at or datetime.now(timezone.utc).isoformat()
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

    @property
    def summary(self) -> WSRealtimeSummary:
        return summarize_ws_realtime(self.url, self.frames)

    def _canonical_signing_bytes(self) -> bytes:
        payload = {
            "ws_schema_version": WS_SCHEMA_VERSION,
            "schema_version": SCHEMA_VERSION,
            "url": self.url,
            "frames": [f.to_dict() for f in self.frames],
        }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

    def sign(self, key: str | bytes | None = None) -> WSCassette:
        """Compute and attach an HMAC-SHA256 integrity signature in metadata."""
        sig = sign_canonical_payload(self._canonical_signing_bytes(), key)
        self.metadata["signature"] = sig
        return self

    def verify_signature(self, key: str | bytes | None = None) -> bool:
        """Verify stored HMAC-SHA256 signature against canonical frames & URL."""
        sig = self.metadata.get("signature")
        return verify_canonical_signature(self._canonical_signing_bytes(), sig, key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ws_schema_version": WS_SCHEMA_VERSION,
            "url": self.url,
            "headers": self.headers,
            "recorded_at": self.recorded_at,
            "metadata": self.metadata,
            "summary": self.summary.to_dict(),
            "frames": [f.to_dict() for f in self.frames],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def to_bytes(
        self,
        *,
        compress: bool = False,
        encryption_key: str | bytes | None = None,
        encryption_alg: str = "auto",
    ) -> bytes:
        raw = self.to_json().encode("utf-8")
        if encryption_key is not None:
            resolved = resolve_encryption_key(encryption_key)
            return encrypt_bytes(raw, resolved, alg=encryption_alg, compress_inner=True)
        if compress:
            return gzip.compress(raw)
        return raw

    def save(
        self,
        path: str | Path | None = None,
        *,
        compress: bool | None = None,
        encryption_key: str | bytes | None = None,
        signing_key: str | bytes | None = None,
    ) -> Path:
        target = Path(path) if path is not None else self.path
        self.path = target
        target.parent.mkdir(parents=True, exist_ok=True)
        if signing_key is not None:
            self.sign(signing_key)
        is_enc = encryption_key is not None or is_encrypted_cassette_path(target.name)
        if is_enc:
            data = self.to_bytes(encryption_key=resolve_encryption_key(encryption_key))
        else:
            use_gz = target.suffix.lower() == ".gz" if compress is None else compress
            data = self.to_bytes(compress=use_gz)

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        return target

    @classmethod
    def from_json(cls, raw_text: str, *, path: str | Path = Path("ws.tape.json")) -> WSCassette:
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise CorruptCassetteError(f"Malformed WebSocket cassette JSON {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise CorruptCassetteError(f"WebSocket cassette {path} must be a JSON object.")
        if data.get("ws_schema_version") != WS_SCHEMA_VERSION:
            raise CorruptCassetteError(
                f"Unsupported ws_schema_version {data.get('ws_schema_version')!r} in {path}"
            )
        raw_frames = data.get("frames")
        if not isinstance(raw_frames, list):
            raise CorruptCassetteError(f"WebSocket cassette {path} missing 'frames' list.")
        frames = [WSFrame.from_dict(f) for f in raw_frames]
        hdrs = data.get("headers") or {}
        meta = data.get("metadata") or {}
        return cls(
            path=path,
            url=str(data.get("url", "")),
            headers={str(k): str(v) for k, v in hdrs.items()} if isinstance(hdrs, dict) else {},
            frames=frames,
            recorded_at=data.get("recorded_at"),
            metadata=dict(meta) if isinstance(meta, dict) else {},
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        encryption_key: str | bytes | None = None,
    ) -> WSCassette:
        p = Path(path)
        try:
            raw = p.read_bytes()
        except FileNotFoundError as exc:
            raise TapeNotFoundError(f"WebSocket cassette not found: {p}") from exc
        except OSError as exc:
            raise CorruptCassetteError(f"Failed to read WebSocket cassette {p}: {exc}") from exc
        if len(raw) > MAX_CASSETTE_BYTES:
            raise CorruptCassetteError(f"WebSocket cassette {p} exceeds size limit.")
        if raw.startswith(_GZIP_MAGIC):
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
                text = gz.read(MAX_CASSETTE_BYTES + 1).decode("utf-8")
        elif is_encrypted_cassette_path(p.name) or is_encrypted_envelope(raw):
            text = decrypt_bytes(raw, encryption_key, max_bytes=MAX_CASSETTE_BYTES).decode("utf-8")
        else:
            text = raw.decode("utf-8")
        return cls.from_json(text, path=p)

    def assert_healthy_realtime(
        self,
        *,
        max_turnaround_ms: float = 1500.0,
        max_post_barge_in_deltas: int = 2,
        strict_latency: bool = False,
    ) -> None:
        """Assert WebSocket session has clean barge-in handling, closures, and latency."""
        from rhinotape.realtime_audit import audit_realtime_session

        report = audit_realtime_session(
            self,
            max_turnaround_ms=max_turnaround_ms,
            max_post_barge_in_deltas=max_post_barge_in_deltas,
            strict_latency=strict_latency,
        )
        if not report.passed:
            details = "; ".join(
                f"frame {i.frame_index} [{i.rule_id}]: {i.detail}" for i in report.issues
            )
            raise TapeAssertionError(f"Realtime WebSocket audit failures: {details}")


class _WSAssertionsMixin:
    @property
    def summary(self) -> WSRealtimeSummary:
        raise NotImplementedError

    @property
    def frames(self) -> list[WSFrame]:
        raise NotImplementedError

    def assert_healthy_realtime(
        self,
        *,
        max_turnaround_ms: float = 1500.0,
        max_post_barge_in_deltas: int = 2,
        strict_latency: bool = False,
    ) -> None:
        """Assert replayed/recorded WebSocket frames pass realtime barge-in & closure checks."""
        cas = WSCassette(path=Path("memory.ws.tape.json"), frames=self.frames)
        cas.assert_healthy_realtime(
            max_turnaround_ms=max_turnaround_ms,
            max_post_barge_in_deltas=max_post_barge_in_deltas,
            strict_latency=strict_latency,
        )

    def assert_transcript_contains(self, substring: str, *, case_sensitive: bool = True) -> None:
        text = self.summary.transcript_text
        ok = substring in text if case_sensitive else substring.lower() in text.lower()
        if not ok:
            raise TapeAssertionError(
                f"Expected WebSocket transcript to contain {substring!r}, got {text!r}."
            )

    def assert_tool_called(self, name: str, *, min_times: int = 1) -> None:
        calls = [tc for tc in self.summary.tool_calls if tc.name == name]
        if len(calls) < min_times:
            observed = [tc.name for tc in self.summary.tool_calls]
            raise TapeAssertionError(
                f"Expected WebSocket tool {name!r} >= {min_times} time(s), "
                f"observed {len(calls)} time(s) ({observed})."
            )

    def assert_cost_under(self, max_usd: float) -> None:
        if isinstance(max_usd, bool) or not math.isfinite(max_usd) or max_usd < 0.0:
            raise ValueError("max_usd must be a finite number >= 0.0")
        cost = self.summary.estimated_cost_usd
        if cost > max_usd:
            raise TapeAssertionError(
                f"WebSocket session cost ${cost:.6f} exceeded max_usd=${max_usd:.6f}."
            )


class ReplayWebSocket(_WSAssertionsMixin):
    """Offline async WebSocket replaying recorded frames and validating outbound sends."""

    def __init__(
        self,
        cassette: WSCassette,
        *,
        latency_scale: float = 0.0,
        strict_outbound: bool = True,
        ignore_fields: Iterable[str] = ("event_id",),
        redact_pii: bool | str | Iterable[str] = False,
    ) -> None:
        self.cassette = cassette
        self._latency_scale = float(latency_scale)
        self._strict_outbound = strict_outbound
        self._ignore_fields = tuple(ignore_fields)
        self._pii_patterns = resolve_pii_patterns(redact_pii)
        self._send_queue: deque[WSFrame] = deque(
            f for f in cassette.frames if f.direction == "send"
        )
        self._recv_queue: deque[WSFrame] = deque(
            f for f in cassette.frames if f.direction == "recv"
        )
        self.closed = False

    @property
    def frames(self) -> list[WSFrame]:
        return list(self.cassette.frames)

    @property
    def summary(self) -> WSRealtimeSummary:
        return self.cassette.summary

    async def send(self, data: str | bytes) -> None:
        if self.closed:
            raise TapeError("Cannot send on a closed ReplayWebSocket.")
        opcode, parsed, _ = _decode_raw_ws_payload(data)
        if self._pii_patterns:
            parsed = _scrub_ws_payload(parsed, self._pii_patterns)
        incoming_key = _normalize_ws_compare_key(opcode, parsed, ignore_fields=self._ignore_fields)
        if not self._send_queue:
            if self._strict_outbound:
                raise UnmatchedRequestError(
                    f"Unexpected extra outbound WebSocket frame: {parsed!r}"
                )
            return
        expected = self._send_queue[0]
        expected_key = _normalize_ws_compare_key(
            expected.opcode, expected.payload, ignore_fields=self._ignore_fields
        )
        if incoming_key != expected_key:
            if self._strict_outbound:
                raise UnmatchedRequestError(
                    f"Outbound WebSocket frame mismatch: "
                    f"expected {expected.payload!r}, got {parsed!r}"
                )
            return
        self._send_queue.popleft()

    async def send_json(self, obj: Any) -> None:
        await self.send(json.dumps(obj, ensure_ascii=False))

    async def recv(self) -> str | bytes:
        if self.closed or not self._recv_queue:
            self.closed = True
            raise EOFError("No more recorded WebSocket frames.")
        frame = self._recv_queue.popleft()
        if frame.delay_ms > 0.0 and self._latency_scale > 0.0:
            await asyncio.sleep((frame.delay_ms * self._latency_scale) / 1000.0)
        return _encode_ws_outbound_frame(frame)

    async def receive_json(self) -> Any:
        raw = await self.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def __aiter__(self) -> ReplayWebSocket:
        return self

    async def __anext__(self) -> str | bytes:
        try:
            return await self.recv()
        except EOFError as exc:
            raise StopAsyncIteration from exc

    async def close(self) -> None:
        self.closed = True


class RecordingWebSocket(_WSAssertionsMixin):
    """Wraps a live async WebSocket object and records sanitized bidirectional frames."""

    def __init__(
        self,
        inner: Any,
        *,
        path: str | Path,
        url: str = "",
        headers: dict[str, str] | None = None,
        redact_pii: bool | str | Iterable[str] = False,
    ) -> None:
        self._inner = inner
        self._path = Path(path)
        self._url = url
        self._headers = dict(headers) if headers else {}
        self._pii_patterns = resolve_pii_patterns(redact_pii)
        self._frames: list[WSFrame] = []
        self._last_ts = time.monotonic()
        self.closed = False

    def _next_delay_ms(self) -> float:
        now = time.monotonic()
        delta = max(0.0, (now - self._last_ts) * 1000.0)
        self._last_ts = now
        return delta

    def _sanitize(self, payload: Any) -> Any:
        if isinstance(payload, dict):
            cleaned = copy.deepcopy(payload)
            for k in list(cleaned.keys()):
                if k.lower() in DEFAULT_SENSITIVE_HEADERS:
                    cleaned[k] = REDACTED
            return _scrub_ws_payload(cleaned, self._pii_patterns)
        if isinstance(payload, str) and self._pii_patterns:
            return redact_text(payload, self._pii_patterns)
        return _scrub_ws_payload(payload, self._pii_patterns)

    @property
    def frames(self) -> list[WSFrame]:
        return list(self._frames)

    @property
    def summary(self) -> WSRealtimeSummary:
        return summarize_ws_realtime(self._url, self._frames)

    def build_cassette(self) -> WSCassette:
        return WSCassette(
            path=self._path,
            url=self._url,
            headers=self._headers,
            frames=list(self._frames),
        )

    async def send(self, data: str | bytes) -> None:
        await self._inner.send(data)
        opcode, parsed, ev_type = _decode_raw_ws_payload(data)
        sanitized = parsed if opcode == "binary" else self._sanitize(parsed)
        self._frames.append(
            WSFrame(
                direction="send",
                opcode=opcode,
                payload=sanitized,
                delay_ms=self._next_delay_ms(),
                event_type=ev_type,
            )
        )

    async def send_json(self, obj: Any) -> None:
        await self.send(json.dumps(obj, ensure_ascii=False))

    async def recv(self) -> str | bytes:
        raw = await self._inner.recv()
        opcode, parsed, ev_type = _decode_raw_ws_payload(raw)
        sanitized = parsed if opcode == "binary" else self._sanitize(parsed)
        self._frames.append(
            WSFrame(
                direction="recv",
                opcode=opcode,
                payload=sanitized,
                delay_ms=self._next_delay_ms(),
                event_type=ev_type,
            )
        )
        return raw  # type: ignore[no-any-return]

    async def receive_json(self) -> Any:
        raw = await self.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    def __aiter__(self) -> RecordingWebSocket:
        return self

    async def __anext__(self) -> str | bytes:
        try:
            return await self.recv()
        except (StopAsyncIteration, EOFError) as exc:
            raise StopAsyncIteration from exc

    async def close(self) -> None:
        self.closed = True
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                await res


@asynccontextmanager
async def ws_tape(
    path: str | Path,
    *,
    url: str = "",
    headers: dict[str, str] | None = None,
    mode: TapeMode | str = TapeMode.ONCE,
    connect: Callable[..., Any] | None = None,
    redact_pii: bool | str | Iterable[str] = False,
    latency_scale: float = 0.0,
    strict_outbound: bool = True,
    ignore_fields: Iterable[str] = ("event_id",),
    encryption_key: str | bytes | None = None,
    signing_key: str | bytes | None = None,
    compress: bool | None = None,
) -> AsyncIterator[ReplayWebSocket | RecordingWebSocket]:
    """Async context manager for offline replay or live recording of WebSocket LLM sessions."""
    cas_path = Path(path)
    eff_mode = TapeMode.coerce(mode)
    if eff_mode == TapeMode.ONCE:
        use_replay = cas_path.exists()
    elif eff_mode == TapeMode.REPLAY:
        use_replay = True
    elif eff_mode == TapeMode.RECORD:
        use_replay = False
    else:
        raise ValueError(f"ws_tape supports mode='once', 'replay', or 'record'; got {mode!r}")

    if use_replay:
        cassette = WSCassette.load(cas_path, encryption_key=encryption_key)
        ws = ReplayWebSocket(
            cassette,
            latency_scale=latency_scale,
            strict_outbound=strict_outbound,
            ignore_fields=ignore_fields,
            redact_pii=redact_pii,
        )
        try:
            yield ws
        finally:
            await ws.close()
        return

    if connect is None:
        raise TapeError("Recording WebSocket tape requires a `connect` factory.")
    conn_obj = connect(url) if url else connect()
    entered_cm = False
    if hasattr(conn_obj, "__aenter__"):
        inner_ws = await conn_obj.__aenter__()
        entered_cm = True
    elif asyncio.iscoroutine(conn_obj):
        inner_ws = await conn_obj
    else:
        inner_ws = conn_obj

    rec = RecordingWebSocket(
        inner_ws,
        path=cas_path,
        url=url,
        headers=headers,
        redact_pii=redact_pii,
    )
    exc_occurred = False
    try:
        yield rec
    except BaseException:
        exc_occurred = True
        raise
    finally:
        await rec.close()
        if entered_cm:
            await conn_obj.__aexit__(None, None, None)
        if not exc_occurred:
            cas = rec.build_cassette()
            cas.save(
                compress=compress,
                encryption_key=encryption_key,
                signing_key=signing_key,
            )


def is_ws_cassette_path(path: str | Path) -> bool:
    """Return True if path uses a WebSocket cassette extension (.ws.tape.json*)."""
    name = path if isinstance(path, str) else path.name
    return name.lower().endswith(WS_CASSETTE_EXTENSIONS)


def compute_ws_accept_key(sec_websocket_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept header value."""
    digest = hashlib.sha1((sec_websocket_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _xor_ws_mask(data: bytes, mask_key: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    repeated = (mask_key * ((n // 4) + 1))[:n]
    return (int.from_bytes(data, "big") ^ int.from_bytes(repeated, "big")).to_bytes(n, "big")


def encode_ws_wire_frame(
    opcode: int,
    payload: bytes,
    *,
    mask_key: bytes | None = None,
) -> bytes:
    """Encode a single FIN=1 RFC 6455 WebSocket frame."""
    first_byte = 0x80 | (opcode & 0x0F)
    mask_bit = 0x80 if mask_key is not None else 0x00
    length = len(payload)
    header = bytearray([first_byte])
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if mask_key is not None:
        if len(mask_key) != 4:
            raise ValueError("WebSocket mask_key must be exactly 4 bytes.")
        header.extend(mask_key)
        return bytes(header) + _xor_ws_mask(payload, mask_key)
    return bytes(header) + payload


def _read_exact_stream(reader: Any, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = reader.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


_WS_FRAG_LOCK = threading.Lock()
_WS_FRAG_STATE: weakref.WeakKeyDictionary[Any, tuple[int, list[bytes], int]] = (
    weakref.WeakKeyDictionary()
)


def read_ws_wire_frame(
    reader: Any,
    *,
    max_bytes: int = MAX_CASSETTE_BYTES,
) -> tuple[int, bytes] | None:
    """Read and reassemble one RFC 6455 WebSocket message `(opcode, payload)` or `None` on EOF."""
    msg_opcode: int | None = None
    fragments: list[bytes] = []
    total_len = 0
    try:
        with _WS_FRAG_LOCK:
            saved = _WS_FRAG_STATE.pop(reader, None)
    except TypeError:
        saved = None
    if saved is not None:
        msg_opcode, fragments, total_len = saved

    while True:
        hdr = _read_exact_stream(reader, 2)
        if hdr is None:
            return None
        b0, b1 = hdr[0], hdr[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            ext = _read_exact_stream(reader, 2)
            if ext is None:
                return None
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            ext = _read_exact_stream(reader, 8)
            if ext is None:
                return None
            length = struct.unpack("!Q", ext)[0]

        if opcode >= 0x8 and (not fin or length > 125):
            raise CorruptCassetteError(
                "WebSocket control frames must be unfragmented and <= 125 bytes."
            )
        if total_len + length > max_bytes:
            raise CorruptCassetteError(f"WebSocket frame exceeds max_bytes ({max_bytes}).")

        mask_key = _read_exact_stream(reader, 4) if masked else None
        if masked and mask_key is None:
            return None

        raw_payload = _read_exact_stream(reader, length) if length > 0 else b""
        if raw_payload is None:
            return None
        payload = _xor_ws_mask(raw_payload, mask_key) if mask_key is not None else raw_payload

        # Control frames (close=0x8, ping=0x9, pong=0xA) can arrive mid-fragmentation;
        # preserve accumulated fragments on `reader` so continuation resumes seamlessly.
        if opcode >= 0x8:
            if msg_opcode is not None:
                try:
                    with _WS_FRAG_LOCK:
                        _WS_FRAG_STATE[reader] = (msg_opcode, fragments, total_len)
                except TypeError:
                    pass
            return opcode, payload

        if opcode == 0x0:
            if msg_opcode is None:
                raise CorruptCassetteError("Unexpected WebSocket continuation frame.")
        elif msg_opcode is not None:
            raise CorruptCassetteError(
                "Unexpected non-continuation frame during fragmented WebSocket message."
            )
        else:
            msg_opcode = opcode
        fragments.append(payload)
        total_len += len(payload)
        if fin:
            return msg_opcode, b"".join(fragments)
