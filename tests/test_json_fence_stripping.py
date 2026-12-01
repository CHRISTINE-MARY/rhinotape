"""Single-line and multi-line Markdown fences around JSON are stripped everywhere (#69)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape import TapeMode, eval_runner, rubric, shadow, tape
from rhinotape.parsers import strip_json_fence


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('```{"ok": true}```', '{"ok": true}'),
        ('```json {"ok": true}```', '{"ok": true}'),
        ('```json{"ok": true}```', '{"ok": true}'),
        ("```[1, 2]```", "[1, 2]"),
        ("```true```", "true"),
        ('  ```json {"ok": true} ```  ', '{"ok": true}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('```jsonc\n{"a": 1}\n   ```', '{"a": 1}'),
        ('```json\n{"code": "```"}\n```', '{"code": "```"}'),
        ('{"a": 1}', '{"a": 1}'),
        ('```json\n{"a": 1}', '```json\n{"a": 1}'),
    ],
)
def test_strip_json_fence(raw: str, expected: str) -> None:
    assert strip_json_fence(raw) == expected


def test_every_module_uses_the_shared_helper() -> None:
    assert eval_runner._strip_json_fence is strip_json_fence
    assert rubric._strip_json_fence is strip_json_fence
    assert shadow._strip_json_fence is strip_json_fence


@pytest.mark.parametrize("content", ['```{"status": "ok"}```', '```json {"status": "ok"}```'])
def test_assert_json_output_accepts_single_line_fences(tmp_path: Path, content: str) -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "gpt-4o",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
    )
    with tape(tmp_path / "fence.tape.json", mode=TapeMode.RECORD) as session:
        with httpx.Client(transport=transport) as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert session.assert_json_output(required_keys=["status"]) == {"status": "ok"}
