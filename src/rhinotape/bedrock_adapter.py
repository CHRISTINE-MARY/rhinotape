"""Optional botocore / AWS Bedrock interceptor with zero hard botocore dependency."""

from __future__ import annotations

import contextvars
import importlib
import io
import threading
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from rhinotape.eventstream import EVENTSTREAM_CONTENT_TYPE, sse_chunks_to_eventstream_bytes
from rhinotape.models import TapeMode
from rhinotape.scrubbing import encode_body_with_encoding

if TYPE_CHECKING:
    from rhinotape.session import TapeSession

__all__ = [
    "BEDROCK_VOLATILE_HEADERS",
    "acquire_botocore_patch",
    "handle_botocore_request",
    "release_botocore_patch",
    "wrap_botocore_client",
]

BEDROCK_VOLATILE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-amz-date",
        "x-amz-content-sha256",
        "x-amz-security-token",
        "amz-sdk-invocation-id",
        "amz-sdk-request",
    }
)
_STRIP_REPLAY_HEADERS = frozenset({"content-encoding", "transfer-encoding", "content-length"})

_patch_lock = threading.Lock()
_patch_refcount = 0
_orig_urllib3_send: Any = None
_session_getter: Callable[[], TapeSession | None] | None = None
_in_botocore_send: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rhinotape_in_botocore_send", default=False
)


class _BotocoreReplayRaw:
    """Minimal stream object compatible with botocore's AWSResponse.raw interface."""

    def __init__(self, data: bytes) -> None:
        self._bio = io.BytesIO(data)
        self.closed = False

    def read(self, amt: int | None = None) -> bytes:
        return self._bio.read() if amt is None or amt < 0 else self._bio.read(amt)

    def stream(self, amt: int = 1024, decode_content: bool = True) -> Iterator[bytes]:
        del decode_content
        while True:
            chunk = self._bio.read(max(1, amt))
            if not chunk:
                break
            yield chunk

    def close(self) -> None:
        self.closed = True
        self._bio.close()


def _extract_req_headers(request: Any) -> list[tuple[str, str]]:
    raw_hdrs = getattr(request, "headers", None)
    if not raw_hdrs:
        return []
    out: list[tuple[str, str]] = []
    if hasattr(raw_hdrs, "items"):
        for k, v in raw_hdrs.items():
            k_str = k.decode("utf-8", errors="replace") if isinstance(k, bytes) else str(k)
            v_str = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
            if k_str.lower() in BEDROCK_VOLATILE_HEADERS:
                continue
            out.append((k_str, v_str))
    return out


def _extract_req_body(request: Any) -> bytes:
    body = getattr(request, "body", None)
    if body is None:
        return b""
    if isinstance(body, bytes):
        return body
    if isinstance(body, (bytearray, memoryview)):
        return bytes(body)
    if isinstance(body, str):
        return body.encode("utf-8")
    if hasattr(body, "read"):
        raw = body.read()
        data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        request.body = data
        return data
    return str(body).encode("utf-8")


def _extract_resp_bytes(aws_resp: Any) -> bytes:
    content = getattr(aws_resp, "_content", None)
    if isinstance(content, bytes):
        return content
    raw = getattr(aws_resp, "raw", None)
    if raw is not None and hasattr(raw, "read"):
        data = bytes(raw.read())
        fresh = _BotocoreReplayRaw(data)
        try:
            aws_resp.raw = fresh
            aws_resp._content = data
        except Exception:
            pass
        return data
    alt = getattr(aws_resp, "content", None)
    if isinstance(alt, bytes):
        return alt
    return b""


def _build_botocore_response(
    url: str,
    status_code: int,
    headers: dict[str, str],
    body_bytes: bytes,
) -> Any:
    raw_stream = _BotocoreReplayRaw(body_bytes)
    try:
        aws_mod = importlib.import_module("botocore.awsrequest")
        resp = aws_mod.AWSResponse(url, status_code, headers, raw_stream)
        resp._content = body_bytes
        return resp
    except ImportError:
        from types import SimpleNamespace

        return SimpleNamespace(
            url=url,
            status_code=status_code,
            headers=headers,
            raw=raw_stream,
            content=body_bytes,
            text=body_bytes.decode("utf-8", errors="replace"),
        )


def handle_botocore_request(
    session: TapeSession,
    prepared_request: Any,
    real_send: Callable[[Any], Any],
) -> Any:
    """Record or replay a botocore AWSPreparedRequest through `session`."""
    if session.mode is TapeMode.NONE or _in_botocore_send.get():
        return real_send(prepared_request)

    method = str(getattr(prepared_request, "method", "POST")).upper()
    url = str(getattr(prepared_request, "url", ""))
    if session._should_ignore_url(url):
        token = _in_botocore_send.set(True)
        try:
            return real_send(prepared_request)
        finally:
            _in_botocore_send.reset(token)
    req_headers = _extract_req_headers(prepared_request)
    body_bytes = _extract_req_body(prepared_request)
    recorded_req = session._build_recorded_request_parts(
        method=method,
        url=url,
        headers=req_headers,
        body_bytes=body_bytes,
    )

    matched, slot_owned = session._match_or_acquire_slot(recorded_req)
    if matched is not None:
        if session.replay_latency_scale > 0.0 and matched.latency_ms > 0.0:
            time.sleep((matched.latency_ms * session.replay_latency_scale) / 1000.0)
        replay_headers = {
            k: v
            for k, v in matched.response.headers.items()
            if k.lower() not in _STRIP_REPLAY_HEADERS
        }
        ct = next(
            (v.lower() for k, v in replay_headers.items() if k.lower() == "content-type"),
            "",
        )
        if matched.response.stream_chunks is not None:
            if EVENTSTREAM_CONTENT_TYPE in ct:
                resp_bytes = sse_chunks_to_eventstream_bytes(matched.response.stream_chunks)
            else:
                resp_bytes = "".join(matched.response.stream_chunks).encode("utf-8")
        else:
            resp_bytes = encode_body_with_encoding(
                matched.response.body, matched.response.body_encoding
            )
        return _build_botocore_response(
            url, matched.response.status_code, replay_headers, resp_bytes
        )

    tok = _in_botocore_send.set(True)
    try:
        start = time.perf_counter()
        try:
            resp = real_send(prepared_request)
        except BaseException:
            if slot_owned:
                session._release_recording_slot()
            raise
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    finally:
        _in_botocore_send.reset(tok)

    raw_hdrs = getattr(resp, "headers", {})
    resp_hdrs = (
        [(str(k), str(v)) for k, v in raw_hdrs.items()] if hasattr(raw_hdrs, "items") else []
    )
    resp_ct = next((v.lower() for k, v in resp_hdrs if k.lower() == "content-type"), "")
    resp_bytes = _extract_resp_bytes(resp)
    status_code = int(getattr(resp, "status_code", 200))

    if EVENTSTREAM_CONTENT_TYPE in resp_ct:
        from rhinotape.eventstream import eventstream_bytes_to_sse_chunks

        sse_chunks = eventstream_bytes_to_sse_chunks(resp_bytes)
        session._record_interaction_parts(
            recorded_req=recorded_req,
            status_code=status_code,
            response_headers=resp_hdrs,
            response_bytes=None,
            latency_ms=latency_ms,
            stream_chunks=sse_chunks,
            release_slot=slot_owned,
        )
    else:
        session._record_interaction_parts(
            recorded_req=recorded_req,
            status_code=status_code,
            response_headers=resp_hdrs,
            response_bytes=resp_bytes,
            latency_ms=latency_ms,
            release_slot=slot_owned,
        )
    return resp


def wrap_botocore_client(client: Any, session: TapeSession | None = None) -> Any:
    """Attach rhinotape recording/replay interception to a botocore/boto3 client's http_session."""
    endpoint = getattr(client, "_endpoint", None)
    http_session = getattr(endpoint, "http_session", None)
    if http_session is None:
        raise TypeError("Expected a botocore/boto3 client with _endpoint.http_session.")
    if getattr(http_session, "_rhinotape_wrapped", False):
        return client
    orig_send = http_session.send

    def _wrapped_send(request: Any, **kwargs: Any) -> Any:
        active = session
        if active is None and _session_getter is not None:
            active = _session_getter()
        if active is None:
            from rhinotape.integrations import current_session

            active = current_session()
        if active is None:
            return orig_send(request, **kwargs)
        return handle_botocore_request(active, request, lambda req: orig_send(req, **kwargs))

    http_session.send = _wrapped_send
    http_session._rhinotape_wrapped = True
    return client


def acquire_botocore_patch(get_session: Callable[[], TapeSession | None]) -> bool:
    """Install ref-counted botocore URLLib3Session.send patch if botocore is installed."""
    global _patch_refcount, _orig_urllib3_send, _session_getter
    try:
        httpsession = importlib.import_module("botocore.httpsession")
    except ImportError:
        return False
    session_cls = getattr(httpsession, "URLLib3Session", None)
    if session_cls is None:
        return False
    with _patch_lock:
        _session_getter = get_session
        if _patch_refcount == 0:
            _orig_urllib3_send = session_cls.send

            def _patched_send(self_sess: Any, request: Any, **kwargs: Any) -> Any:
                with _patch_lock:
                    orig = _orig_urllib3_send
                    getter = _session_getter
                sess = getter() if getter is not None else None
                if sess is None or _in_botocore_send.get():
                    return orig(self_sess, request, **kwargs)
                return handle_botocore_request(
                    sess, request, lambda req: orig(self_sess, req, **kwargs)
                )

            session_cls.send = _patched_send
        _patch_refcount += 1
    return True


def release_botocore_patch() -> None:
    """Release one reference to the global botocore URLLib3Session.send patch."""
    global _patch_refcount, _orig_urllib3_send
    with _patch_lock:
        if _patch_refcount <= 0:
            return
        _patch_refcount -= 1
        if _patch_refcount == 0 and _orig_urllib3_send is not None:
            try:
                httpsession = importlib.import_module("botocore.httpsession")
                httpsession.URLLib3Session.send = _orig_urllib3_send
            except ImportError:
                pass
            _orig_urllib3_send = None
