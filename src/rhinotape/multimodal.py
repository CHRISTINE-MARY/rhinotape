"""Multimodal image/audio attachment inspector and inline base64 cassette compactor."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, RecordedRequest
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "MINIMAL_1X1_PNG_B64",
    "MediaAttachment",
    "MediaAuditReport",
    "audit_media",
    "compact_inline_media",
    "parse_image_dimensions",
]


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


_MINIMAL_1X1_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
    + _png_chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\x00"))
    + _png_chunk(b"IEND", b"")
)
MINIMAL_1X1_PNG_B64: str = base64.b64encode(_MINIMAL_1X1_PNG_BYTES).decode("ascii")
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE)
_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


@dataclass(frozen=True)
class MediaAttachment:
    """Metadata describing a single base64 media attachment found in a request."""

    turn_index: int
    kind: str
    mime_type: str
    size_bytes: int
    sha256: str
    dimensions: tuple[int, int] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "kind": self.kind,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "dimensions": list(self.dimensions) if self.dimensions is not None else None,
        }


@dataclass(frozen=True)
class MediaAuditReport:
    """Summary of embedded base64 images and audio payloads across a cassette."""

    path: str
    total_attachments: int
    total_media_bytes: int
    attachments: tuple[MediaAttachment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_attachments": self.total_attachments,
            "total_media_bytes": self.total_media_bytes,
            "attachments": [a.to_dict() for a in self.attachments],
        }


def parse_image_dimensions(raw: bytes) -> tuple[int, int] | None:
    """Parse `(width, height)` from PNG, GIF, or JPEG image headers without third-party libs."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        return (w, h) if w > 0 and h > 0 else None

    if len(raw) >= 10 and raw[:6] in (b"GIF87a", b"GIF89a"):
        w, h = struct.unpack("<HH", raw[6:10])
        return (w, h) if w > 0 and h > 0 else None

    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        pos = 2
        n = len(raw)
        while pos < n:
            while pos < n and raw[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0xDA) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
                if marker in (0xD9, 0xDA):
                    break
                continue
            if marker in _JPEG_SOF_MARKERS:
                if pos + 7 <= n:
                    h, w = struct.unpack(">HH", raw[pos + 3 : pos + 7])
                    return (w, h) if w > 0 and h > 0 else None
                break
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
            if seg_len < 2:
                break
            pos += seg_len

    return None


def _decode_b64_safe(b64_text: str) -> bytes | None:
    try:
        cleaned = "".join(b64_text.split())
        if not cleaned:
            return b""
        return base64.b64decode(cleaned, validate=True)
    except Exception:
        return None


def _scan_or_compact_node(
    node: Any,
    *,
    turn_index: int,
    attachments: list[MediaAttachment],
    min_bytes: int | None,
    compacted_records: list[dict[str, Any]],
) -> int:
    """Recursively inspect (and optionally compact) base64 media payloads; return bytes saved."""
    saved = 0
    if isinstance(node, list):
        for item in node:
            saved += _scan_or_compact_node(
                item,
                turn_index=turn_index,
                attachments=attachments,
                min_bytes=min_bytes,
                compacted_records=compacted_records,
            )
        return saved

    if not isinstance(node, dict):
        return 0

    # 1. OpenAI image_url (string or {"url": "data:...;base64,..."})
    if "image_url" in node:
        raw_iu = node["image_url"]
        url_str: str | None = (
            raw_iu
            if isinstance(raw_iu, str)
            else raw_iu.get("url")
            if isinstance(raw_iu, dict) and isinstance(raw_iu.get("url"), str)
            else None
        )
        if url_str:
            m = _DATA_URI_RE.match(url_str.strip())
            if m:
                mime, b64_part = m.group(1).lower(), m.group(2)
                raw_bytes = _decode_b64_safe(b64_part)
                if raw_bytes is not None:
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    dims = parse_image_dimensions(raw_bytes)
                    attachments.append(
                        MediaAttachment(
                            turn_index=turn_index,
                            kind="openai_image_url",
                            mime_type=mime,
                            size_bytes=len(raw_bytes),
                            sha256=digest,
                            dimensions=dims,
                        )
                    )
                    if min_bytes is not None and len(raw_bytes) >= min_bytes:
                        new_uri = f"data:image/png;base64,{MINIMAL_1X1_PNG_B64}"
                        if isinstance(raw_iu, dict):
                            raw_iu["url"] = new_uri
                        else:
                            node["image_url"] = new_uri
                        saved += max(0, len(raw_bytes) - len(_MINIMAL_1X1_PNG_BYTES))
                        compacted_records.append(
                            {
                                "turn_index": turn_index,
                                "kind": "openai_image_url",
                                "orig_sha256": digest,
                                "orig_bytes": len(raw_bytes),
                                "mime_type": mime,
                            }
                        )

    # 2. OpenAI input_audio
    if node.get("type") == "input_audio" and isinstance(node.get("input_audio"), dict):
        ia = node["input_audio"]
        b64_data = ia.get("data")
        if isinstance(b64_data, str):
            raw_bytes = _decode_b64_safe(b64_data)
            if raw_bytes is not None:
                fmt = str(ia.get("format") or "wav").lower()
                mime = f"audio/{fmt}"
                digest = hashlib.sha256(raw_bytes).hexdigest()
                attachments.append(
                    MediaAttachment(
                        turn_index=turn_index,
                        kind="openai_input_audio",
                        mime_type=mime,
                        size_bytes=len(raw_bytes),
                        sha256=digest,
                        dimensions=None,
                    )
                )
                if min_bytes is not None and len(raw_bytes) >= min_bytes:
                    ia["data"] = ""
                    saved += len(raw_bytes)
                    compacted_records.append(
                        {
                            "turn_index": turn_index,
                            "kind": "openai_input_audio",
                            "orig_sha256": digest,
                            "orig_bytes": len(raw_bytes),
                            "mime_type": mime,
                        }
                    )

    # 3. Anthropic base64 source block
    if node.get("type") == "base64" and isinstance(node.get("data"), str):
        raw_bytes = _decode_b64_safe(node["data"])
        if raw_bytes is not None:
            mime = str(node.get("media_type") or "application/octet-stream").lower()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            dims = parse_image_dimensions(raw_bytes)
            attachments.append(
                MediaAttachment(
                    turn_index=turn_index,
                    kind="anthropic_base64",
                    mime_type=mime,
                    size_bytes=len(raw_bytes),
                    sha256=digest,
                    dimensions=dims,
                )
            )
            if min_bytes is not None and len(raw_bytes) >= min_bytes:
                node["data"] = MINIMAL_1X1_PNG_B64
                if mime.startswith("image/"):
                    node["media_type"] = "image/png"
                saved += max(0, len(raw_bytes) - len(_MINIMAL_1X1_PNG_BYTES))
                compacted_records.append(
                    {
                        "turn_index": turn_index,
                        "kind": "anthropic_base64",
                        "orig_sha256": digest,
                        "orig_bytes": len(raw_bytes),
                        "mime_type": mime,
                    }
                )

    # 4. Gemini inlineData / inline_data
    for gd_key in ("inlineData", "inline_data"):
        if gd_key in node and isinstance(node[gd_key], dict):
            gd = node[gd_key]
            b64_data = gd.get("data")
            if isinstance(b64_data, str):
                raw_bytes = _decode_b64_safe(b64_data)
                if raw_bytes is not None:
                    mime = str(
                        gd.get("mimeType") or gd.get("mime_type") or "application/octet-stream"
                    ).lower()
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    dims = parse_image_dimensions(raw_bytes)
                    attachments.append(
                        MediaAttachment(
                            turn_index=turn_index,
                            kind="gemini_inline_data",
                            mime_type=mime,
                            size_bytes=len(raw_bytes),
                            sha256=digest,
                            dimensions=dims,
                        )
                    )
                    if min_bytes is not None and len(raw_bytes) >= min_bytes:
                        gd["data"] = MINIMAL_1X1_PNG_B64
                        if "mimeType" in gd and mime.startswith("image/"):
                            gd["mimeType"] = "image/png"
                        elif "mime_type" in gd and mime.startswith("image/"):
                            gd["mime_type"] = "image/png"
                        saved += max(0, len(raw_bytes) - len(_MINIMAL_1X1_PNG_BYTES))
                        compacted_records.append(
                            {
                                "turn_index": turn_index,
                                "kind": "gemini_inline_data",
                                "orig_sha256": digest,
                                "orig_bytes": len(raw_bytes),
                                "mime_type": mime,
                            }
                        )

    for v in node.values():
        if isinstance(v, (dict, list)):
            saved += _scan_or_compact_node(
                v,
                turn_index=turn_index,
                attachments=attachments,
                min_bytes=min_bytes,
                compacted_records=compacted_records,
            )
    return saved


def audit_media(
    cassette_or_path: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> MediaAuditReport:
    """Inspect all inline base64 image/audio attachments across a cassette."""
    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )
    attachments: list[MediaAttachment] = []
    for idx, inter in enumerate(cas.interactions):
        if inter.request.body_encoding in {"empty", "base64"}:
            continue
        _scan_or_compact_node(
            inter.request.body,
            turn_index=idx,
            attachments=attachments,
            min_bytes=None,
            compacted_records=[],
        )

    total_bytes = sum(a.size_bytes for a in attachments)
    return MediaAuditReport(
        path=str(cas.path),
        total_attachments=len(attachments),
        total_media_bytes=total_bytes,
        attachments=tuple(attachments),
    )


def _has_compactable_media(node: Any, min_bytes: int) -> bool:
    if isinstance(node, list):
        return any(_has_compactable_media(item, min_bytes) for item in node)
    if not isinstance(node, dict):
        return False

    if "image_url" in node:
        raw_iu = node["image_url"]
        url_str = (
            raw_iu.get("url")
            if isinstance(raw_iu, dict)
            else (raw_iu if isinstance(raw_iu, str) else None)
        )
        if isinstance(url_str, str) and "base64," in url_str:
            m = _DATA_URI_RE.match(url_str.strip())
            if m:
                raw_bytes = _decode_b64_safe(m.group(2))
                if raw_bytes is not None and len(raw_bytes) >= min_bytes:
                    return True

    if node.get("type") == "input_audio" and isinstance(node.get("input_audio"), dict):
        b64_data = node["input_audio"].get("data")
        if isinstance(b64_data, str):
            raw_bytes = _decode_b64_safe(b64_data)
            if raw_bytes is not None and len(raw_bytes) >= min_bytes:
                return True

    if node.get("type") == "base64" and isinstance(node.get("data"), str):
        raw_bytes = _decode_b64_safe(node["data"])
        if raw_bytes is not None and len(raw_bytes) >= min_bytes:
            return True

    for gd_key in ("inlineData", "inline_data"):
        if gd_key in node and isinstance(node[gd_key], dict):
            b64_data = node[gd_key].get("data")
            if isinstance(b64_data, str):
                raw_bytes = _decode_b64_safe(b64_data)
                if raw_bytes is not None and len(raw_bytes) >= min_bytes:
                    return True

    return any(
        _has_compactable_media(v, min_bytes) for v in node.values() if isinstance(v, (dict, list))
    )


def compact_inline_media(
    cassette: Cassette,
    *,
    min_bytes: int = 1024,
    rehash: bool = True,
) -> tuple[Cassette, int]:
    """Replace large inline base64 media payloads with 1x1 PNG stubs, returning byte savings."""
    min_obj: object = min_bytes
    if isinstance(min_obj, bool) or not isinstance(min_obj, int) or min_obj < 0:
        raise ValueError(f"min_bytes must be an integer >= 0, got {min_bytes!r}")

    new_interactions: list[Interaction] = []
    total_saved = 0
    compacted_records: list[dict[str, Any]] = []

    for idx, inter in enumerate(cassette.interactions):
        req = inter.request
        if (
            req.body_encoding in {"empty", "base64"}
            or not isinstance(req.body, (dict, list))
            or not _has_compactable_media(req.body, min_bytes)
        ):
            new_interactions.append(inter)
            continue

        body_copy = copy.deepcopy(req.body)
        dummy_att: list[MediaAttachment] = []
        saved = _scan_or_compact_node(
            body_copy,
            turn_index=idx,
            attachments=dummy_att,
            min_bytes=min_bytes,
            compacted_records=compacted_records,
        )
        if saved <= 0:
            new_interactions.append(inter)
            continue

        total_saved += saved
        new_fp = (
            fingerprint_request(req.method, req.url, body_copy, headers=req.headers)
            if rehash
            else req.fingerprint
        )
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=body_copy,
            fingerprint=new_fp,
            body_encoding=req.body_encoding,
        )
        new_interactions.append(
            Interaction(
                request=new_req,
                response=inter.response,
                latency_ms=inter.latency_ms,
                llm=inter.llm,
            )
        )

    meta_copy = copy.deepcopy(cassette.metadata)
    if compacted_records:
        existing = meta_copy.get("compacted_media")
        prior = list(existing) if isinstance(existing, list) else []
        meta_copy["compacted_media"] = [*prior, *compacted_records]

    out_cas = Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=meta_copy,
    )
    return out_cas, total_saved


def run_media_cli(
    target: Path,
    *,
    compact: bool = False,
    output: Path | None = None,
    min_bytes: int = 1024,
    no_rehash: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape media` CLI subcommand."""
    cas = Cassette.load(target, encryption_key=encryption_key)
    report = audit_media(cas)
    if compact:
        if output is None:
            raise ValueError("-o/--output is required when --compact is set.")
        compacted, bytes_saved = compact_inline_media(
            cas,
            min_bytes=min_bytes,
            rehash=not no_rehash,
        )
        compacted.clone(output).save(encryption_key=encryption_key)
        if as_json:
            payload = report.to_dict()
            payload["bytes_saved"] = bytes_saved
            payload["output"] = str(output)
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Compacted {report.total_attachments} attachment(s), "
                f"saved {bytes_saved} byte(s) -> {output}"
            )
        return 0

    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"Media Audit: {report.path} | attachments={report.total_attachments} | "
            f"total_bytes={report.total_media_bytes}"
        )
        for att in report.attachments:
            dim_s = f" {att.dimensions[0]}x{att.dimensions[1]}" if att.dimensions else ""
            print(
                f"  - turn {att.turn_index} [{att.kind}] {att.mime_type}{dim_s} "
                f"{att.size_bytes}B sha256={att.sha256[:12]}"
            )
    return 0
