"""Tests for Wave 30 multimodal attachment inspector & inline base64 compactor."""

from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    MediaAuditReport,
    audit_media,
    compact_inline_media,
    parse_image_dimensions,
)
from rhinotape.cli import main as cli_main


def _make_png(width: int, height: int, pad_bytes: int = 0) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"".join(b"\x00" + (b"\x7f\x00\x00\xff" * width) for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw_rows))
    )
    if pad_bytes > 0:
        png += _chunk(b"tEXt", b"Comment\x00" + (b"x" * pad_bytes))
    return png + _chunk(b"IEND", b"")


def test_parse_image_dimensions_png_gif_and_jpeg() -> None:
    png_bytes = _make_png(320, 240)
    assert parse_image_dimensions(png_bytes) == (320, 240)

    gif_hdr = b"GIF89a" + struct.pack("<HH", 640, 480) + b"\x00\x00\x00"
    assert parse_image_dimensions(gif_hdr) == (640, 480)

    # Minimal JPEG SOI + SOF0 marker segment (height=120, width=200)
    sof0_payload = struct.pack(">BHHB", 8, 120, 200, 3) + (b"\x01\x11\x00" * 3)
    jpg_bytes = (
        b"\xff\xd8\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload + b"\xff\xd9"
    )
    assert parse_image_dimensions(jpg_bytes) == (200, 120)
    assert parse_image_dimensions(b"not an image") is None


def test_audit_and_compact_inline_media_across_providers_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big_png = _make_png(64, 64, pad_bytes=2048)
    big_b64 = base64.b64encode(big_png).decode("ascii")
    oai_uri = f"data:image/png;base64,{big_b64}"

    cas_path = tmp_path / "vision.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect"},
                        {"type": "image_url", "image_url": {"url": oai_uri}},
                    ],
                }
            ],
            reply="Looks crisp.",
        )
        .add_anthropic_message(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": big_b64,
                            },
                        }
                    ],
                }
            ],
            reply="Anthropic vision ok.",
        )
        .build()
    )
    cas.save()

    rep = audit_media(cas_path)
    assert isinstance(rep, MediaAuditReport)
    assert rep.total_attachments == 2
    assert rep.total_media_bytes == 2 * len(big_png)
    assert all(a.dimensions == (64, 64) for a in rep.attachments)

    compacted, saved = compact_inline_media(cas, min_bytes=1024, rehash=True)
    assert saved > 3000
    assert compacted.interactions[0].request.fingerprint != cas.interactions[0].request.fingerprint
    assert len(compacted.metadata["compacted_media"]) == 2

    re_audit = audit_media(compacted)
    assert re_audit.total_attachments == 2
    assert all(a.dimensions == (1, 1) for a in re_audit.attachments)

    out_path = tmp_path / "vision_compact.tape.json"
    rc = cli_main(["media", str(cas_path), "--compact", "-o", str(out_path), "--json"])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["bytes_saved"] == saved
    assert Cassette.load(out_path).metadata["compacted_media"]
