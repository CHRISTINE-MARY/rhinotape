"""Direct per-instance instrumentation for httpx and LLM SDK clients (no global monkeypatch)."""

from __future__ import annotations

import threading
from collections import deque
from typing import TYPE_CHECKING, Any, overload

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


@overload
def _unlink_transport(
    root: httpx.BaseTransport,
    wrapped_transport: httpx.BaseTransport,
) -> httpx.BaseTransport: ...


@overload
def _unlink_transport(
    root: httpx.AsyncBaseTransport,
    wrapped_transport: httpx.AsyncBaseTransport,
) -> httpx.AsyncBaseTransport: ...


def _unlink_transport(
    root: httpx.BaseTransport | httpx.AsyncBaseTransport,
    wrapped_transport: httpx.BaseTransport | httpx.AsyncBaseTransport,
) -> httpx.BaseTransport | httpx.AsyncBaseTransport:
    from rhinotape.transport import AsyncTapeTransport, TapeTransport

    if root is wrapped_transport:
        if isinstance(root, (TapeTransport, AsyncTapeTransport)):
            return root._upstream
        return root

    seen: set[int] = set()
    cur: httpx.BaseTransport | httpx.AsyncBaseTransport = root
    while isinstance(cur, (TapeTransport, AsyncTapeTransport)) and id(cur) not in seen:
        seen.add(id(cur))
        nxt = cur._upstream
        if nxt is wrapped_transport and isinstance(nxt, (TapeTransport, AsyncTapeTransport)):
            if isinstance(cur, TapeTransport) and isinstance(nxt._upstream, httpx.BaseTransport):
                cur._upstream = nxt._upstream
            elif isinstance(cur, AsyncTapeTransport) and isinstance(
                nxt._upstream, httpx.AsyncBaseTransport
            ):
                cur._upstream = nxt._upstream
            break
        cur = nxt
    return root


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
        mount_entries: list[
            tuple[
                httpx.Client | httpx.AsyncClient,
                Any,
                httpx.BaseTransport | httpx.AsyncBaseTransport,
            ]
        ]
        | None = None,
    ) -> None:
        self._entries = entries
        self._mount_entries = mount_entries or []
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
        """Unlink every instrumented client's wrapped `_transport` and `_mounts` idempotently."""
        with self._lock:
            if self._restored:
                return
            self._restored = True
            entries = list(self._entries)
            mount_entries = list(self._mount_entries)

        for hc, pattern, wrapped_mount in reversed(mount_entries):
            mounts = getattr(hc, "_mounts", None)
            if not isinstance(mounts, dict) or pattern not in mounts:
                continue
            cur_mount = mounts[pattern]
            if (
                isinstance(hc, httpx.AsyncClient)
                and isinstance(cur_mount, httpx.AsyncBaseTransport)
                and isinstance(wrapped_mount, httpx.AsyncBaseTransport)
            ):
                new_async_mount = _unlink_transport(cur_mount, wrapped_mount)
                if new_async_mount is not cur_mount:
                    mounts[pattern] = new_async_mount
            elif (
                isinstance(hc, httpx.Client)
                and isinstance(cur_mount, httpx.BaseTransport)
                and isinstance(wrapped_mount, httpx.BaseTransport)
            ):
                new_sync_mount = _unlink_transport(cur_mount, wrapped_mount)
                if new_sync_mount is not cur_mount:
                    mounts[pattern] = new_sync_mount

        for hc, _orig_transport, wrapped_transport in reversed(entries):
            cur_transport = getattr(hc, "_transport", None)
            if (
                isinstance(hc, httpx.AsyncClient)
                and isinstance(cur_transport, httpx.AsyncBaseTransport)
                and isinstance(wrapped_transport, httpx.AsyncBaseTransport)
            ):
                new_async_transport = _unlink_transport(cur_transport, wrapped_transport)
                if new_async_transport is not cur_transport:
                    hc._transport = new_async_transport
            elif (
                isinstance(hc, httpx.Client)
                and isinstance(cur_transport, httpx.BaseTransport)
                and isinstance(wrapped_transport, httpx.BaseTransport)
            ):
                new_sync_transport = _unlink_transport(cur_transport, wrapped_transport)
                if new_sync_transport is not cur_transport:
                    hc._transport = new_sync_transport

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
    mount_entries: list[
        tuple[
            httpx.Client | httpx.AsyncClient,
            Any,
            httpx.BaseTransport | httpx.AsyncBaseTransport,
        ]
    ] = []
    for hc in targets:
        orig_transport = hc._transport
        mounts = getattr(hc, "_mounts", None)
        if isinstance(hc, httpx.AsyncClient):
            assert isinstance(orig_transport, httpx.AsyncBaseTransport)
            async_wrapped = AsyncTapeTransport(session, orig_transport, owns_upstream=False)
            hc._transport = async_wrapped
            entries.append((hc, orig_transport, async_wrapped))
            if isinstance(mounts, dict):
                for pattern, mount_transport in list(mounts.items()):
                    if mount_transport is None:
                        continue
                    assert isinstance(mount_transport, httpx.AsyncBaseTransport)
                    async_mount = AsyncTapeTransport(session, mount_transport, owns_upstream=False)
                    mounts[pattern] = async_mount
                    mount_entries.append((hc, pattern, async_mount))
        else:
            assert isinstance(orig_transport, httpx.BaseTransport)
            sync_wrapped = TapeTransport(session, orig_transport, owns_upstream=False)
            hc._transport = sync_wrapped
            entries.append((hc, orig_transport, sync_wrapped))
            if isinstance(mounts, dict):
                for pattern, mount_transport in list(mounts.items()):
                    if mount_transport is None:
                        continue
                    assert isinstance(mount_transport, httpx.BaseTransport)
                    sync_mount = TapeTransport(session, mount_transport, owns_upstream=False)
                    mounts[pattern] = sync_mount
                    mount_entries.append((hc, pattern, sync_mount))

    return InstrumentedClientHandle(entries, mount_entries)
