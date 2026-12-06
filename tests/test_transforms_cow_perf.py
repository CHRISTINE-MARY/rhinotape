from __future__ import annotations

import base64
import json
from pathlib import Path

from rhinotape.bundle import create_bundle
from rhinotape.mock import CassetteBuilder
from rhinotape.multimodal import compact_inline_media
from rhinotape.tool_diet import slim_cassette_tool_outputs


def test_tool_diet_copy_on_write_reuses_untouched_turns_and_keeps_source_intact(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder(tmp_path / "diet.tape.json")
    builder.add_openai_chat("Simple turn without tools", reply="Plain answer.")
    bloated_payload = json.dumps({"value": 42, "empty": None, "nested": {}})
    builder.add_openai_chat(
        [
            {"role": "user", "content": "Check status"},
            {"role": "tool", "tool_call_id": "call_1", "content": bloated_payload},
        ],
        reply="Status is 42.",
    )
    cas = builder.build()

    slimmed, summary = slim_cassette_tool_outputs(cas)
    assert summary.turns_modified == 1
    assert slimmed.interactions[0] is cas.interactions[0]
    assert slimmed.interactions[1] is not cas.interactions[1]
    assert cas.interactions[1].request.body["messages"][1]["content"] == bloated_payload
    assert slimmed.interactions[1].request.body["messages"][1]["content"] == '{"value":42}'


def test_multimodal_compact_skips_deepcopy_on_text_turns_and_compacts_large_media(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder(tmp_path / "media.tape.json")
    builder.add_openai_chat("Pure text prompt", reply="Pure text reply.")
    big_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"A" * 2048).decode("ascii")
    builder.add_openai_chat(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe image"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{big_b64}"}},
                ],
            }
        ],
        reply="An image.",
    )
    cas = builder.build()

    compacted, saved = compact_inline_media(cas, min_bytes=512)
    assert saved > 1000
    assert compacted.interactions[0] is cas.interactions[0]
    assert compacted.interactions[1] is not cas.interactions[1]
    orig_url = cas.interactions[1].request.body["messages"][0]["content"][1]["image_url"]["url"]
    assert big_b64 in orig_url


def test_bundle_scrub_preserves_source_cassette_without_double_deepcopy(tmp_path: Path) -> None:
    cas_path = tmp_path / "secret.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Email alice@example.com about key sk-ant-abcdefghijklmnopqrstuvwxyz1234",
            reply="Contacted alice@example.com.",
        )
        .build()
    )
    cas.save()

    bundle_path = tmp_path / "repro.tar.gz"
    manifest = create_bundle([cas_path], bundle_path, redact_pii=True)
    assert manifest.scrubbed_pii is True
    assert manifest.cassette_count == 1
    assert "alice@example.com" in cas.interactions[0].llm.text
