"""Explicit botocore wrappers respect session URL filters and context routing."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rhinotape import Cassette, TapeSession, bedrock_adapter, wrap_botocore_client


class _HttpSession:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def send(self, request: Any, **kwargs: Any) -> Any:
        self.calls.append((request, kwargs))
        return SimpleNamespace(
            url=request.url,
            status_code=200,
            headers={"content-type": "application/json"},
            raw=io.BytesIO(b'{"output":{"message":{"content":[{"text":"offline"}]}}}'),
        )


def _request(
    url: str = "https://bedrock-runtime.us-east-1.amazonaws.com/model/test/converse",
) -> Any:
    return SimpleNamespace(method="POST", url=url, headers={}, body=b"{}")


def _client() -> tuple[Any, _HttpSession]:
    http = _HttpSession()
    return SimpleNamespace(_endpoint=SimpleNamespace(http_session=http)), http


@pytest.mark.parametrize("mode", ["record", "replay"])
@pytest.mark.parametrize(
    ("url", "filters"),
    [
        ("http://localhost:4566/model/test/converse", {"ignore_localhost": True}),
        ("http://127.0.0.1:4566/model/test/converse", {"ignore_localhost": True}),
        ("https://private.example.test/model/test/converse", {"ignore_hosts": ["*.example.test"]}),
    ],
)
def test_botocore_ignored_urls_bypass_recording_and_matching(
    tmp_path: Path, mode: str, url: str, filters: dict[str, Any]
) -> None:
    path = tmp_path / "ignored.tape.json"
    Cassette(path=path, interactions=[]).save()
    client, http = _client()
    request = _request(url)
    with TapeSession(path, mode=mode, patch_botocore=False, **filters) as session:
        wrap_botocore_client(client, session=session)
        response = http.send(request, marker="preserved")
        assert response.status_code == 200
        assert session.interactions == []
    assert http.calls == [(request, {"marker": "preserved"})]
    assert Cassette.load(path).interactions == []


def test_botocore_wrapper_resolves_each_active_context_without_global_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bedrock_adapter, "_session_getter", None)
    client, http = _client()
    wrap_botocore_client(client)
    request = _request()
    assert http.send(request).status_code == 200  # no context is ordinary passthrough
    path = tmp_path / "context.tape.json"
    with TapeSession(path, mode="record", patch_botocore=False) as session:
        assert http.send(request).status_code == 200
        session.assert_call_count(1)
    assert http.send(request).status_code == 200  # exited context is no longer selected
    with TapeSession(path, mode="replay", patch_botocore=False) as session:
        assert http.send(request).status_code == 200
        session.assert_call_count(1)
    assert len(http.calls) == 3


@pytest.mark.parametrize("source", ["explicit", "getter", "context"])
def test_botocore_wrapper_session_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    client, http = _client()
    with TapeSession(tmp_path / "outer.tape.json", mode="record", patch_botocore=False) as outer:
        with TapeSession(
            tmp_path / "inner.tape.json", mode="record", patch_botocore=False
        ) as inner:
            monkeypatch.setattr(
                bedrock_adapter,
                "_session_getter",
                lambda: None if source == "context" else inner if source == "explicit" else outer,
            )
            wrap_botocore_client(client, session=outer if source == "explicit" else None)
            assert http.send(_request()).status_code == 200
            outer.assert_call_count(0 if source == "context" else 1)
            inner.assert_call_count(1 if source == "context" else 0)
    assert len(http.calls) == 1


def test_botocore_ignored_explicit_wrapper_bypasses_active_global_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from types import ModuleType

    fake_botocore = ModuleType("botocore")
    fake_httpsession = ModuleType("botocore.httpsession")
    fake_httpsession.URLLib3Session = _HttpSession  # type: ignore[attr-defined]
    fake_botocore.httpsession = fake_httpsession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.httpsession", fake_httpsession)
    original = _HttpSession.send
    with TapeSession(
        tmp_path / "explicit.tape.json", mode="record", patch_botocore=False, ignore_localhost=True
    ) as explicit:
        with TapeSession(
            tmp_path / "global.tape.json", mode="record", patch_botocore=True
        ) as active:
            client, http = _client()
            wrap_botocore_client(client, session=explicit)
            assert (
                http.send(_request("http://localhost:4566/model/test/converse")).status_code == 200
            )
            explicit.assert_call_count(0)
            active.assert_call_count(0)
            assert len(http.calls) == 1
    assert _HttpSession.send is original


def test_botocore_ignored_transport_error_releases_recursion_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, http = _client()
    original = http.send

    def send(request: Any, **kwargs: Any) -> Any:
        if request.url.startswith("http://localhost:"):
            raise OSError("offline transport failure")
        return original(request, **kwargs)

    monkeypatch.setattr(http, "send", send)
    with TapeSession(
        tmp_path / "failure.tape.json", mode="record", patch_botocore=False, ignore_localhost=True
    ) as session:
        wrap_botocore_client(client, session=session)
        with pytest.raises(OSError, match="offline transport failure"):
            http.send(_request("http://localhost:4566/model/test/converse"))
        assert http.send(_request()).status_code == 200
        session.assert_call_count(1)
    assert len(http.calls) == 1
