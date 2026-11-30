from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest

from rhinotape import HTTPCassetteStore, MemoryCassetteStore, S3CassetteStore, TieredCassetteStore


class CountingTransport(httpx.MockTransport):
    def __init__(self) -> None:
        super().__init__(lambda request: httpx.Response(404))
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        super().close()


@pytest.fixture(params=["http", "s3"])
def remote_store(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[HTTPCassetteStore | S3CassetteStore, CountingTransport]]:
    transport = CountingTransport()
    if request.param == "http":
        store = HTTPCassetteStore("https://example.com/tapes", transport=transport)
    else:
        store = S3CassetteStore(
            "example-bucket",
            access_key="test-access-key",
            secret_key="test-secret-key",
            transport=transport,
        )
    try:
        yield store, transport
    finally:
        store.close()


def test_remote_context_returns_store_and_closes_client(
    remote_store: tuple[HTTPCassetteStore | S3CassetteStore, CountingTransport],
) -> None:
    store, transport = remote_store
    with store as entered:
        assert entered is store
        assert not store._client.is_closed
        assert store.exists("missing.tape.json") is False
    assert store._client.is_closed
    assert transport.close_calls == 1


def test_remote_context_preserves_body_exception(
    remote_store: tuple[HTTPCassetteStore | S3CassetteStore, CountingTransport],
) -> None:
    store, transport = remote_store
    error = RuntimeError("body failed")
    with pytest.raises(RuntimeError) as caught, store:
        raise error
    assert caught.value is error
    assert store._client.is_closed
    assert transport.close_calls == 1


def test_explicit_close_inside_remote_context_is_safe(
    remote_store: tuple[HTTPCassetteStore | S3CassetteStore, CountingTransport],
) -> None:
    store, transport = remote_store
    with store:
        store.close()
    assert store._client.is_closed
    assert transport.close_calls == 1


class CloseableMemoryStore(MemoryCassetteStore):
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.close_calls = 0
        self.fail = fail

    def close(self) -> None:
        self.close_calls += 1
        if self.fail:
            raise RuntimeError("local close failed")


def test_tiered_closes_both_backends_once() -> None:
    local, remote = CloseableMemoryStore(), CloseableMemoryStore()
    tiered = TieredCassetteStore(local, remote)
    with tiered as entered:
        assert entered is tiered
        assert tiered.list_keys() == []
    tiered.close()
    assert local.close_calls == remote.close_calls == 1


def test_tiered_closes_remote_if_local_close_fails() -> None:
    local, remote = CloseableMemoryStore(fail=True), CloseableMemoryStore()
    with pytest.raises(RuntimeError, match="local close failed"):
        TieredCassetteStore(local, remote).close()
    assert local.close_calls == remote.close_calls == 1


def test_tiered_does_not_close_shared_backend_twice() -> None:
    shared = CloseableMemoryStore()
    with TieredCassetteStore(shared, shared):
        pass
    assert shared.close_calls == 1


def test_tiered_accepts_backend_without_close_and_preserves_exception() -> None:
    transport = CountingTransport()
    remote = HTTPCassetteStore("https://example.com/tapes", transport=transport)
    error = RuntimeError("body failed")
    with pytest.raises(RuntimeError) as caught, TieredCassetteStore(MemoryCassetteStore(), remote):
        raise error
    assert caught.value is error
    assert remote._client.is_closed
    assert transport.close_calls == 1
