"""Pure-Python AWS EventStream (application/vnd.amazon.eventstream) binary codec."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rhinotape.models import CorruptCassetteError

_DEFAULT_MAX_BYTES = 100 * 1024 * 1024
_PRELUDE_LEN = 12
_TRAILER_LEN = 4
_MIN_MSG_LEN = _PRELUDE_LEN + _TRAILER_LEN

_HDR_BOOL_TRUE = 0
_HDR_BOOL_FALSE = 1
_HDR_INT8 = 2
_HDR_INT16 = 3
_HDR_INT32 = 4
_HDR_INT64 = 5
_HDR_BYTES = 6
_HDR_STRING = 7
_HDR_TIMESTAMP = 8
_HDR_UUID = 9

__all__ = [
    "EVENTSTREAM_CONTENT_TYPE",
    "EventStreamIncrementalDecoder",
    "EventStreamMessage",
    "decode_eventstream_messages",
    "encode_eventstream_message",
    "encode_eventstream_stream",
    "eventstream_bytes_to_sse_chunks",
    "sse_chunks_to_eventstream_bytes",
    "sse_chunks_to_eventstream_frames",
]

EVENTSTREAM_CONTENT_TYPE = "application/vnd.amazon.eventstream"


@dataclass(frozen=True)
class EventStreamMessage:
    """Single decoded frame from an AWS binary EventStream payload."""

    headers: dict[str, Any]
    payload: bytes

    @property
    def event_type(self) -> str | None:
        val = self.headers.get(":event-type")
        return str(val) if val is not None else None

    @property
    def message_type(self) -> str | None:
        val = self.headers.get(":message-type")
        return str(val) if val is not None else None

    def json_payload(self) -> Any:
        if not self.payload:
            return {}
        return json.loads(self.payload.decode("utf-8"))


def _encode_string_header(name: str, value: str) -> bytes:
    name_b = name.encode("utf-8")
    val_b = value.encode("utf-8")
    if len(name_b) > 255:
        raise ValueError(f"EventStream header name too long: {name!r}")
    if len(val_b) > 65535:
        raise ValueError(f"EventStream header value too long for {name!r}")
    return (
        struct.pack("!B", len(name_b))
        + name_b
        + struct.pack("!BH", _HDR_STRING, len(val_b))
        + val_b
    )


def encode_eventstream_message(
    event_type: str,
    payload: dict[str, Any] | bytes | str = b"",
    *,
    message_type: str = "event",
    content_type: str = "application/json",
    extra_headers: dict[str, str] | None = None,
) -> bytes:
    """Encode a single EventStream frame with valid prelude and trailing CRC32 checksums."""
    headers_map: dict[str, str] = {
        ":message-type": message_type,
        ":event-type": event_type,
        ":content-type": content_type,
    }
    if extra_headers:
        headers_map.update(extra_headers)
    headers_bytes = b"".join(_encode_string_header(k, v) for k, v in headers_map.items())

    if isinstance(payload, bytes):
        payload_bytes = payload
    elif isinstance(payload, str):
        payload_bytes = payload.encode("utf-8")
    else:
        payload_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )

    headers_len = len(headers_bytes)
    total_len = _PRELUDE_LEN + headers_len + len(payload_bytes) + _TRAILER_LEN
    prelude_head = struct.pack("!II", total_len, headers_len)
    prelude_crc = zlib.crc32(prelude_head) & 0xFFFFFFFF
    body = prelude_head + struct.pack("!I", prelude_crc) + headers_bytes + payload_bytes
    msg_crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("!I", msg_crc)


def encode_eventstream_stream(events: Sequence[tuple[str | None, Any]]) -> bytes:
    """Encode a sequence of `(event_type, payload)` pairs into AWS binary EventStream bytes."""
    frames: list[bytes] = []
    for ev_name, payload in events:
        etype = ev_name or "event"
        frames.append(encode_eventstream_message(etype, payload))
    return b"".join(frames)


def _decode_headers(buf: bytes) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    pos = 0
    total = len(buf)
    while pos < total:
        if pos + 2 > total:
            raise CorruptCassetteError("Truncated EventStream header.")
        name_len = buf[pos]
        pos += 1
        if pos + name_len + 1 > total:
            raise CorruptCassetteError("Truncated EventStream header name.")
        name = buf[pos : pos + name_len].decode("utf-8", errors="replace")
        pos += name_len
        htype = buf[pos]
        pos += 1

        if htype == _HDR_BOOL_TRUE:
            headers[name] = True
        elif htype == _HDR_BOOL_FALSE:
            headers[name] = False
        elif htype == _HDR_INT8:
            if pos + 1 > total:
                raise CorruptCassetteError("Truncated EventStream int8 header.")
            headers[name] = struct.unpack_from("!b", buf, pos)[0]
            pos += 1
        elif htype == _HDR_INT16:
            if pos + 2 > total:
                raise CorruptCassetteError("Truncated EventStream int16 header.")
            headers[name] = struct.unpack_from("!h", buf, pos)[0]
            pos += 2
        elif htype == _HDR_INT32:
            if pos + 4 > total:
                raise CorruptCassetteError("Truncated EventStream int32 header.")
            headers[name] = struct.unpack_from("!i", buf, pos)[0]
            pos += 4
        elif htype in {_HDR_INT64, _HDR_TIMESTAMP}:
            if pos + 8 > total:
                raise CorruptCassetteError("Truncated EventStream int64 header.")
            headers[name] = struct.unpack_from("!q", buf, pos)[0]
            pos += 8
        elif htype in {_HDR_BYTES, _HDR_STRING}:
            if pos + 2 > total:
                raise CorruptCassetteError("Truncated EventStream string/bytes header length.")
            vlen = struct.unpack_from("!H", buf, pos)[0]
            pos += 2
            if pos + vlen > total:
                raise CorruptCassetteError("Truncated EventStream string/bytes header value.")
            raw_val = buf[pos : pos + vlen]
            headers[name] = (
                raw_val.decode("utf-8", errors="replace") if htype == _HDR_STRING else raw_val
            )
            pos += vlen
        elif htype == _HDR_UUID:
            if pos + 16 > total:
                raise CorruptCassetteError("Truncated EventStream UUID header.")
            headers[name] = buf[pos : pos + 16].hex()
            pos += 16
        else:
            raise CorruptCassetteError(f"Unsupported EventStream header type: {htype}")
    return headers


def _decode_one_frame(
    view: memoryview, offset: int, *, max_bytes: int
) -> tuple[EventStreamMessage, int]:
    remaining = len(view) - offset
    if remaining < _MIN_MSG_LEN:
        raise CorruptCassetteError("Truncated EventStream frame prelude.")
    total_len, headers_len, expected_prelude_crc = struct.unpack_from("!III", view, offset)
    actual_prelude_crc = zlib.crc32(view[offset : offset + 8]) & 0xFFFFFFFF
    if actual_prelude_crc != expected_prelude_crc:
        raise CorruptCassetteError("EventStream prelude CRC32 mismatch.")
    if total_len < _MIN_MSG_LEN or total_len > max_bytes:
        raise CorruptCassetteError(f"Invalid EventStream frame total_length: {total_len}.")
    if headers_len > total_len - _MIN_MSG_LEN:
        raise CorruptCassetteError(
            f"Invalid EventStream headers_length ({headers_len}) for frame length {total_len}."
        )
    if offset + total_len > len(view):
        raise CorruptCassetteError("Truncated EventStream frame body.")

    expected_msg_crc = struct.unpack_from("!I", view, offset + total_len - _TRAILER_LEN)[0]
    actual_msg_crc = zlib.crc32(view[offset : offset + total_len - _TRAILER_LEN]) & 0xFFFFFFFF
    if actual_msg_crc != expected_msg_crc:
        raise CorruptCassetteError("EventStream message CRC32 mismatch.")

    hdr_start = offset + _PRELUDE_LEN
    hdr_end = hdr_start + headers_len
    payload_end = offset + total_len - _TRAILER_LEN
    headers = _decode_headers(bytes(view[hdr_start:hdr_end]))
    payload = bytes(view[hdr_end:payload_end])
    return EventStreamMessage(headers=headers, payload=payload), offset + total_len


def decode_eventstream_messages(
    data: bytes, *, max_bytes: int = _DEFAULT_MAX_BYTES
) -> list[EventStreamMessage]:
    """Decode all binary EventStream frames in `data` with strict CRC32 and bounds checks."""
    if len(data) > max_bytes:
        raise CorruptCassetteError(
            f"EventStream payload exceeds maximum allowed size ({max_bytes} bytes)."
        )
    messages: list[EventStreamMessage] = []
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        msg, offset = _decode_one_frame(view, offset, max_bytes=max_bytes)
        messages.append(msg)
    return messages


def _message_to_sse_chunk(msg: EventStreamMessage) -> str:
    ev_type = msg.event_type or msg.message_type or "event"
    if not msg.payload:
        data_str = "{}"
    else:
        try:
            decoded_txt = msg.payload.decode("utf-8")
            parsed = json.loads(decoded_txt)
            data_str = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        except (UnicodeDecodeError, json.JSONDecodeError):
            data_str = json.dumps(
                {"__raw_b64__": base64.b64encode(msg.payload).decode("ascii")},
                separators=(",", ":"),
            )
    return f"event: {ev_type}\ndata: {data_str}\n\n"


def eventstream_bytes_to_sse_chunks(
    data: bytes, *, max_bytes: int = _DEFAULT_MAX_BYTES
) -> list[str]:
    """Decode binary EventStream bytes into canonical `event:/data:` SSE-formatted chunks."""
    return [
        _message_to_sse_chunk(msg) for msg in decode_eventstream_messages(data, max_bytes=max_bytes)
    ]


def _sse_event_to_frame(event_name: str | None, payload: Any) -> bytes:
    etype = event_name or "event"
    if isinstance(payload, dict) and set(payload.keys()) == {"__raw_b64__"}:
        raw_bytes = base64.b64decode(str(payload["__raw_b64__"]).encode("ascii"))
        return encode_eventstream_message(etype, raw_bytes, content_type="application/octet-stream")
    if isinstance(payload, str):
        return encode_eventstream_message(etype, payload, content_type="text/plain")
    return encode_eventstream_message(etype, payload if payload is not None else {})


def _parse_sse_chunk_pairs(raw_text: str) -> list[tuple[str | None, Any]]:
    pairs: list[tuple[str | None, Any]] = []
    cur_event: str | None = None
    data_lines: list[str] = []

    def _flush() -> None:
        nonlocal cur_event, data_lines
        if cur_event is None and not data_lines:
            return
        joined = "\n".join(data_lines)
        parsed: Any
        if not joined:
            parsed = {}
        else:
            try:
                parsed = json.loads(joined)
            except json.JSONDecodeError:
                parsed = joined
        pairs.append((cur_event, parsed))
        cur_event = None
        data_lines = []

    for line in raw_text.splitlines():
        if line == "":
            _flush()
        elif line.startswith("event:"):
            cur_event = line[6:].strip() or None
        elif line.startswith("data:"):
            raw_d = line[5:]
            data_lines.append(raw_d[1:] if raw_d.startswith(" ") else raw_d)
    _flush()
    return pairs


def sse_chunks_to_eventstream_frames(chunks: Sequence[str]) -> list[bytes]:
    """Re-encode SSE-formatted cassette chunks back into per-chunk binary EventStream frames."""
    frames: list[bytes] = []
    carry = ""
    for chunk in chunks:
        combined = carry + chunk
        parts = combined.split("\n\n")
        carry = parts.pop()
        frame_buf: list[bytes] = []
        for block in parts:
            for ev_name, payload in _parse_sse_chunk_pairs(block + "\n\n"):
                frame_buf.append(_sse_event_to_frame(ev_name, payload))
        if frame_buf:
            frames.append(b"".join(frame_buf))
        else:
            frames.append(b"")
    if carry.strip():
        tail_frames = [
            _sse_event_to_frame(ev_name, payload)
            for ev_name, payload in _parse_sse_chunk_pairs(carry)
        ]
        if tail_frames:
            frames.append(b"".join(tail_frames))
    return frames


def sse_chunks_to_eventstream_bytes(chunks: Sequence[str]) -> bytes:
    """Re-encode SSE-formatted cassette chunks into a single binary EventStream buffer."""
    return b"".join(sse_chunks_to_eventstream_frames(chunks))


class EventStreamIncrementalDecoder:
    """Incrementally decodes incoming EventStream wire bytes into SSE-formatted chunks."""

    def __init__(self, *, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._buf = bytearray()
        self._total_seen = 0

    def feed(self, chunk: bytes) -> list[str]:
        if not chunk:
            return []
        self._total_seen += len(chunk)
        if self._total_seen > self._max_bytes:
            raise CorruptCassetteError(
                f"EventStream exceeds maximum allowed size ({self._max_bytes} bytes)."
            )
        self._buf.extend(chunk)
        emitted: list[str] = []
        while len(self._buf) >= _MIN_MSG_LEN:
            total_len, headers_len, expected_prelude_crc = struct.unpack_from("!III", self._buf, 0)
            actual_prelude_crc = zlib.crc32(self._buf[:8]) & 0xFFFFFFFF
            if actual_prelude_crc != expected_prelude_crc:
                raise CorruptCassetteError("EventStream prelude CRC32 mismatch.")
            if total_len < _MIN_MSG_LEN or total_len > self._max_bytes:
                raise CorruptCassetteError(f"Invalid EventStream frame total_length: {total_len}.")
            if headers_len > total_len - _MIN_MSG_LEN:
                raise CorruptCassetteError("Invalid EventStream headers_length.")
            if len(self._buf) < total_len:
                break
            frame_bytes = bytes(self._buf[:total_len])
            del self._buf[:total_len]
            msg, _ = _decode_one_frame(memoryview(frame_bytes), 0, max_bytes=self._max_bytes)
            emitted.append(_message_to_sse_chunk(msg))
        return emitted

    def finish(self) -> None:
        if self._buf:
            raise CorruptCassetteError("Incomplete trailing bytes in EventStream.")
