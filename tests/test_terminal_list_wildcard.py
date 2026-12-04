"""Terminal list wildcards remove values from request matching without mutating input."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import TapeTransport, tape
from rhinotape.scrubbing import fingerprint_request, strip_ignored_fields


@pytest.mark.parametrize(
    ("body", "fields", "expected"),
    [
        ({"tags": ["a", {"nested": [1]}, None]}, ["tags.*"], {"tags": []}),
        ({"tags": []}, ["tags.*"], {"tags": []}),
        (["a", {"nested": [1]}], ["*"], []),
        ({"rows": [[1, 2], [3]]}, ["rows.*.*"], {"rows": [[], []]}),
        (
            {"rows": [{"tags": [1]}, {"tags": [2], "keep": True}]},
            ["rows.*.tags.*"],
            {"rows": [{"tags": []}, {"tags": [], "keep": True}]},
        ),
        ({"tags": ["a", "b", "c"]}, ["tags.0", "tags.2"], {"tags": ["b"]}),
        ({"tags": {"a": 1, "b": 2}}, ["tags.*"], {"tags": {}}),
        ({"tags": "abc"}, ["tags.*"], {"tags": "abc"}),
    ],
)
def test_terminal_wildcard_stripping(body: Any, fields: list[str], expected: Any) -> None:
    original = copy.deepcopy(body)
    assert strip_ignored_fields(body, fields) == expected
    assert body == original


def test_terminal_list_wildcard_fingerprints_preserve_other_fields() -> None:
    untouched = {"content": "same prompt"}
    body = {"tags": ["a", "b"], "message": untouched}
    stripped = strip_ignored_fields(body, ["tags.*"])
    assert stripped == {"tags": [], "message": untouched}
    assert stripped["message"] is untouched
    url = "https://example.test/chat"
    original = fingerprint_request("POST", url, body, ignore_fields=["tags.*"])
    changed_tags = fingerprint_request(
        "POST", url, {"tags": [1], "message": untouched}, ignore_fields=["tags.*"]
    )
    assert original == changed_tags
    assert original != fingerprint_request(
        "POST", url, {"tags": [], "message": {"content": "other"}}, ignore_fields=["tags.*"]
    )


def test_terminal_list_wildcard_replays_different_tag_values(tmp_path: Path) -> None:
    path = tmp_path / "tags.tape.json"
    url = "https://example.test/chat"
    hits: list[httpx.Request] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        hits.append(request)
        return httpx.Response(200, json={"reply": "recorded"})

    with tape(path, mode="record", ignore_fields=["tags.*"], patch_httpx=False) as session:
        with httpx.Client(
            transport=TapeTransport(session, upstream=httpx.MockTransport(upstream))
        ) as c:
            assert c.post(url, json={"prompt": "hello", "tags": ["a", "b"]}).json() == {
                "reply": "recorded"
            }
    with tape(path, mode="replay", ignore_fields=["tags.*"], patch_httpx=False) as session:
        with httpx.Client(
            transport=TapeTransport(session, upstream=httpx.MockTransport(upstream))
        ) as c:
            assert c.post(url, json={"prompt": "hello", "tags": ["different"]}).json() == {
                "reply": "recorded"
            }
    assert len(hits) == 1
