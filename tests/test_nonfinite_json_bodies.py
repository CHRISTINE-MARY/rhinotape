"""Bodies with NaN/Infinity are not strict JSON and must be recorded as text (#67)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape import Cassette, tape
from rhinotape.scrubbing import decode_body_with_encoding


@pytest.mark.parametrize(
    "raw",
    [
        b'{"score": NaN}',
        b"NaN",
        b"Infinity",
        b"-Infinity",
        b'{"scores": [1, -Infinity]}',
        b"[1e999]",
        b'{"big": -1e400}',
    ],
)
def test_non_finite_json_is_kept_as_text(raw: bytes) -> None:
    assert decode_body_with_encoding(raw) == (raw.decode("utf-8"), "text")


def test_finite_json_numbers_still_decode_as_json() -> None:
    assert decode_body_with_encoding(b'{"score": 1.5e3, "n": -0.25, "i": 7}') == (
        {"score": 1500.0, "n": -0.25, "i": 7},
        "json",
    )


def test_non_finite_response_records_loads_and_replays(tmp_path: Path) -> None:
    path = tmp_path / "nan.tape.json"
    raw = b'{"score": NaN}'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw, headers={"content-type": "application/json"})

    with tape(path, mode="record"):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            client.post("https://api.example.com/v1/score", json={"q": 1})

    loaded = Cassette.load(path)
    response = loaded.interactions[0].response
    assert response.body == raw.decode("utf-8")
    assert response.body_encoding == "text"

    with tape(path, mode="replay"):
        with httpx.Client() as client:
            replayed = client.post("https://api.example.com/v1/score", json={"q": 1})
    assert replayed.content == raw
