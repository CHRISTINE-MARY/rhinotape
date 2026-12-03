"""Direct per-instance instrumentation for httpx and LLM SDK clients (no global monkeypatch)."""

from __future__ import annotations

import threading
from collections import deque
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from rhinotape.session import TapeSession

__all__ = [
    "InstrumentedClientHandle",
    "instrument_sdk_client",
]

_SDK_ATTR_CANDIDATES: tuple[str, ...] = (
    "_client",
    "_http_client",
    "_httpx_client",
    "_async_httpx_client",
    "_api_client",
    "_sync_client",
    "_async_client",
    "http_client",
    "root_client",
    "root_async_client",
    "httpx_client",
    "sync_client",
    "async_client",
)


class InstrumentedClientHandle:
    """Restore handle for one or more httpx clients wrapped on behalf of a TapeSession."""

    def __init__(
        self,
        entries: list[
            tuple[
                httpx.Client | httpx.AsyncClient,
                httpx.BaseTransport | httpx.AsyncBaseTransport,
                httpx.BaseTransport | httpx.AsyncBaseTransport,
            ]
        ],
    ) -> None:
        self._entries = entries
        self._lock = threading.Lock()
        self._restored = False

    @property
    def client_count(self) -> int:
        return len(self._entries)

    @property
    def restored(self) -> bool:
        with self._lock:
            return self._restored

    def restore(self) -> None:
        """Restore every instrumented client's original `_transport` idempotently."""
        with self._lock:
            if self._restored:
                return
            self._restored = True
            entries = list(self._entries)

        for hc, orig_transport, wrapped_transport in reversed(entries):
            if getattr(hc, "_transport", None) is wrapped_transport:
                if isinstance(hc, httpx.AsyncClient) and isinstance(
                    orig_transport, httpx.AsyncBaseTransport
                ):
                    hc._transport = orig_transport
                elif isinstance(hc, httpx.Client) and isinstance(
                    orig_transport, httpx.BaseTransport
                ):
                    hc._transport = orig_transport

    def __enter__(self) -> InstrumentedClientHandle:
        return self

    def __exit__(self, *args: object) -> None:
        self.restore()

    async def __aenter__(self) -> InstrumentedClientHandle:
        return self

    async def __aexit__(self, *args: object) -> None:
        self.restore()


def _discover_httpx_clients(root: Any) -> list[httpx.Client | httpx.AsyncClient]:
    found: list[httpx.Client | httpx.AsyncClient] = []
    seen_found_ids: set[int] = set()
    visited_ids: set[int] = set()
    queue: deque[tuple[Any, int]] = deque([(root, 0)])

    while queue:
        obj, depth = queue.popleft()
        if obj is None:
            continue
        obj_id = id(obj)
        if obj_id in visited_ids:
            continue
        visited_ids.add(obj_id)

        if isinstance(obj, (httpx.Client, httpx.AsyncClient)):
            if obj_id not in seen_found_ids:
                seen_found_ids.add(obj_id)
                found.append(obj)
            continue

        if depth >= 3:
            continue

        for attr in _SDK_ATTR_CANDIDATES:
            child = getattr(obj, attr, None)
            if child is not None:
                queue.append((child, depth + 1))

    return found


def instrument_sdk_client(client: Any, session: TapeSession) -> InstrumentedClientHandle:
    """Attach `session` directly to an httpx client or duck-typed LLM SDK client instance."""
    from rhinotape.transport import AsyncTapeTransport, TapeTransport

    targets = _discover_httpx_clients(client)
    if not targets:
        raise TypeError(
            f"Could not locate an underlying httpx.Client or httpx.AsyncClient on "
            f"{type(client).__name__!r}."
        )

    entries: list[
        tuple[
            httpx.Client | httpx.AsyncClient,
            httpx.BaseTransport | httpx.AsyncBaseTransport,
            httpx.BaseTransport | httpx.AsyncBaseTransport,
        ]
    ] = []
    for hc in targets:
        orig_transport = hc._transport
        if isinstance(hc, httpx.AsyncClient):
            assert isinstance(orig_transport, httpx.AsyncBaseTransport)
            async_wrapped = AsyncTapeTransport(session, orig_transport, owns_upstream=False)
            hc._transport = async_wrapped
            entries.append((hc, orig_transport, async_wrapped))
        else:
            assert isinstance(orig_transport, httpx.BaseTransport)
            sync_wrapped = TapeTransport(session, orig_transport, owns_upstream=False)
            hc._transport = sync_wrapped
            entries.append((hc, orig_transport, sync_wrapped))

    return InstrumentedClientHandle(entries)
