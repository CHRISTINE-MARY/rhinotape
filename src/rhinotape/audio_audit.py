"""Voice / audio STT, TTS, and chat-audio WAV duration and RTF latency profiler."""

from __future__ import annotations

import base64
import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "AudioAuditIssue",
    "AudioAuditReport",
    "AudioTurnMetrics",
    "audit_audio_interactions",
    "parse_wav_duration_seconds",
    "render_audio_markdown",
    "render_audio_text",
]


@dataclass(frozen=True)
class AudioTurnMetrics:
    """Telemetry and Real-Time Factor metrics for a single audio-bearing turn."""

    turn_index: int
    modality: str
    audio_bytes: int
    duration_seconds: float | None
    rtf: float | None
    transcript_chars: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize audio turn metrics to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "modality": self.modality,
            "audio_bytes": self.audio_bytes,
            "duration_seconds": (
                round(self.duration_seconds, 4) if self.duration_seconds is not None else None
            ),
            "rtf": round(self.rtf, 4) if self.rtf is not None else None,
            "transcript_chars": self.transcript_chars,
        }


@dataclass(frozen=True)
class AudioAuditIssue:
    """Single voice/audio quality or latency SLO failure."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AudioAuditReport:
    """Aggregated audio STT/TTS/chat-audio telemetry and SLO report."""

    audio_turns: int
    total_audio_bytes: int
    total_duration_seconds: float
    max_observed_rtf: float | None
    turns: list[AudioTurnMetrics]
    issues: list[AudioAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize audio audit report to a JSON-compatible dict."""
        return {
            "audio_turns": self.audio_turns,
            "total_audio_bytes": self.total_audio_bytes,
            "total_duration_seconds": round(self.total_duration_seconds, 4),
            "max_observed_rtf": (
                round(self.max_observed_rtf, 4) if self.max_observed_rtf is not None else None
            ),
            "turns": [t.to_dict() for t in self.turns],
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def parse_wav_duration_seconds(raw_bytes: bytes) -> float | None:
    """Parse exact duration in seconds from PCM/RIFF WAV headers, or return None if not WAV."""
    if len(raw_bytes) < 44 or raw_bytes[:4] != b"RIFF" or raw_bytes[8:12] != b"WAVE":
        return None

    pos = 12
    total_len = len(raw_bytes)
    byte_rate = 0
    data_bytes: int | None = None

    while pos + 8 <= total_len:
        chunk_id = raw_bytes[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
        payload_start = pos + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and payload_start + 16 <= total_len:
            byte_rate = struct.unpack_from("<I", raw_bytes, payload_start + 8)[0]
        elif chunk_id == b"data":
            avail = max(0, total_len - payload_start)
            data_bytes = min(int(chunk_size), avail)
        next_pos = payload_start + int(chunk_size) + (int(chunk_size) % 2)
        if next_pos <= pos:
            break
        pos = next_pos

    if byte_rate > 0 and data_bytes is not None:
        return data_bytes / byte_rate
    return None


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Audio audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _decode_b64(text: str) -> bytes | None:
    cleaned = text.strip()
    if not cleaned:
        return b""
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1].strip()
    try:
        return base64.b64decode(cleaned, validate=True)
    except (ValueError, TypeError):
        return None


def _extract_bytes_field(body: Any, encoding: str) -> bytes | None:
    if body is None or body == "":
        return None
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    if isinstance(body, str):
        if encoding == "base64":
            decoded = _decode_b64(body)
            return decoded if decoded is not None else body.encode("utf-8")
        if body.startswith("UklGR"):
            decoded = _decode_b64(body)
            if decoded is not None:
                return decoded
        return body.encode("latin1", errors="ignore")
    if isinstance(body, Mapping):
        for key in ("data", "audio", "audioContent", "file"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                decoded = _decode_b64(val)
                if decoded is not None:
                    return decoded
                return val.encode("latin1", errors="ignore")
    return None


def _extract_chat_audio_io(
    req_body: Any, resp_body: Any
) -> tuple[list[bytes], list[tuple[bytes, str]]]:
    in_blobs: list[bytes] = []
    out_items: list[tuple[bytes, str]] = []

    if isinstance(req_body, Mapping) and isinstance(req_body.get("messages"), list):
        for msg in req_body["messages"]:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") == "input_audio":
                        ia = part.get("input_audio")
                        if isinstance(ia, Mapping) and isinstance(ia.get("data"), str):
                            decoded = _decode_b64(ia["data"])
                            if decoded is not None:
                                in_blobs.append(decoded)

    if isinstance(resp_body, Mapping) and isinstance(resp_body.get("choices"), list):
        for choice in resp_body["choices"]:
            if not isinstance(choice, Mapping):
                continue
            msg_obj = choice.get("message")
            if isinstance(msg_obj, Mapping) and isinstance(msg_obj.get("audio"), Mapping):
                aud = msg_obj["audio"]
                data_s = str(aud.get("data") or "")
                transcript_s = str(aud.get("transcript") or "")
                decoded = _decode_b64(data_s) if data_s else b""
                if decoded is not None and (len(decoded) > 0 or transcript_s):
                    out_items.append((decoded, transcript_s))

    return (in_blobs, out_items)


def audit_audio_interactions(
    cassette: Cassette | Path | str,
    *,
    max_rtf: float = 1.0,
    max_tts_latency_ms: float = 5000.0,
    require_chat_transcript: bool = True,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> AudioAuditReport:
    """Audit STT, TTS, and chat-audio turns for WAV durations, transcripts, and RTF SLOs."""
    rtf_obj: object = max_rtf
    if isinstance(rtf_obj, bool) or not isinstance(rtf_obj, (int, float)):
        raise ValueError("max_rtf must be a positive finite float.")
    rtf_limit = float(rtf_obj)
    if not math.isfinite(rtf_limit) or rtf_limit <= 0.0:
        raise ValueError("max_rtf must be > 0.0.")

    tts_obj: object = max_tts_latency_ms
    if isinstance(tts_obj, bool) or not isinstance(tts_obj, (int, float)):
        raise ValueError("max_tts_latency_ms must be a positive finite float.")
    tts_limit_ms = float(tts_obj)
    if not math.isfinite(tts_limit_ms) or tts_limit_ms <= 0.0:
        raise ValueError("max_tts_latency_ms must be > 0.0.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    turns: list[AudioTurnMetrics] = []
    issues: list[AudioAuditIssue] = []
    total_bytes = 0
    total_duration = 0.0
    observed_rtfs: list[float] = []
    global_idx = 0

    for item in cassettes:
        for inter in item.interactions:
            path_lower = (urlsplit(inter.request.url).path or "").rstrip("/").lower()
            status = inter.response.status_code
            latency_ms = max(0.0, float(inter.latency_ms))

            is_stt = path_lower.endswith("/audio/transcriptions") or path_lower.endswith(
                "/audio/translations"
            )
            is_tts = path_lower.endswith("/audio/speech") or "/text-to-speech" in path_lower

            if is_stt:
                in_raw = _extract_bytes_field(inter.request.body, inter.request.body_encoding)
                audio_len = len(in_raw) if in_raw is not None else 0
                dur = parse_wav_duration_seconds(in_raw) if in_raw is not None else None
                rtf = (latency_ms / 1000.0) / dur if (dur is not None and dur > 0.0) else None

                resp_b = inter.response.body
                if isinstance(resp_b, Mapping):
                    transcript = str(resp_b.get("text") or "")
                elif isinstance(resp_b, str) and status < 400:
                    transcript = resp_b
                else:
                    transcript = ""

                if status < 400 and not transcript.strip():
                    issues.append(
                        AudioAuditIssue(
                            turn_index=global_idx,
                            rule_id="AUD001",
                            severity="error",
                            detail="STT 2xx response returned an empty transcript.",
                        )
                    )
                if rtf is not None and rtf > rtf_limit:
                    issues.append(
                        AudioAuditIssue(
                            turn_index=global_idx,
                            rule_id="AUD004",
                            severity="error",
                            detail=(
                                f"STT Real-Time Factor {rtf:.2f} exceeded max_rtf={rtf_limit:.2f}."
                            ),
                        )
                    )

                total_bytes += audio_len
                if dur is not None:
                    total_duration += dur
                if rtf is not None:
                    observed_rtfs.append(rtf)
                turns.append(
                    AudioTurnMetrics(
                        turn_index=global_idx,
                        modality="stt",
                        audio_bytes=audio_len,
                        duration_seconds=dur,
                        rtf=rtf,
                        transcript_chars=len(transcript.strip()),
                    )
                )

            elif is_tts:
                out_raw = _extract_bytes_field(inter.response.body, inter.response.body_encoding)
                audio_len = len(out_raw) if out_raw is not None else 0
                dur = parse_wav_duration_seconds(out_raw) if out_raw is not None else None
                rtf = (latency_ms / 1000.0) / dur if (dur is not None and dur > 0.0) else None

                if status < 400 and audio_len == 0:
                    issues.append(
                        AudioAuditIssue(
                            turn_index=global_idx,
                            rule_id="AUD002",
                            severity="error",
                            detail="TTS 2xx response returned 0 audio bytes.",
                        )
                    )
                if status < 400 and (
                    latency_ms > tts_limit_ms or (rtf is not None and rtf > rtf_limit)
                ):
                    issues.append(
                        AudioAuditIssue(
                            turn_index=global_idx,
                            rule_id="AUD004",
                            severity="error",
                            detail=(
                                f"TTS latency ({latency_ms:.1f}ms, rtf={rtf}) exceeded SLO "
                                f"(max_latency={tts_limit_ms:.1f}ms, max_rtf={rtf_limit:.2f})."
                            ),
                        )
                    )

                total_bytes += audio_len
                if dur is not None:
                    total_duration += dur
                if rtf is not None:
                    observed_rtfs.append(rtf)
                turns.append(
                    AudioTurnMetrics(
                        turn_index=global_idx,
                        modality="tts",
                        audio_bytes=audio_len,
                        duration_seconds=dur,
                        rtf=rtf,
                        transcript_chars=0,
                    )
                )

            else:
                in_blobs, out_items = _extract_chat_audio_io(
                    inter.request.body, inter.response.body
                )
                if in_blobs or out_items:
                    all_blobs = [*in_blobs, *(b for b, _ in out_items)]
                    audio_len = sum(len(b) for b in all_blobs)
                    parsed_durs = [parse_wav_duration_seconds(b) for b in all_blobs]
                    valid_durs = [d for d in parsed_durs if d is not None]
                    dur = sum(valid_durs) if valid_durs else None
                    rtf = (latency_ms / 1000.0) / dur if (dur is not None and dur > 0.0) else None

                    transcripts = [tr for _, tr in out_items]
                    t_chars = sum(len(tr.strip()) for tr in transcripts)
                    if require_chat_transcript and any(
                        len(b) > 0 and not tr.strip() for b, tr in out_items
                    ):
                        issues.append(
                            AudioAuditIssue(
                                turn_index=global_idx,
                                rule_id="AUD003",
                                severity="error",
                                detail=(
                                    "Chat audio response missing 'transcript' alongside audio."
                                ),
                            )
                        )
                    if rtf is not None and rtf > rtf_limit:
                        issues.append(
                            AudioAuditIssue(
                                turn_index=global_idx,
                                rule_id="AUD004",
                                severity="error",
                                detail=(
                                    f"Chat audio RTF {rtf:.2f} exceeded max_rtf={rtf_limit:.2f}."
                                ),
                            )
                        )

                    total_bytes += audio_len
                    if dur is not None:
                        total_duration += dur
                    if rtf is not None:
                        observed_rtfs.append(rtf)
                    turns.append(
                        AudioTurnMetrics(
                            turn_index=global_idx,
                            modality="chat_audio",
                            audio_bytes=audio_len,
                            duration_seconds=dur,
                            rtf=rtf,
                            transcript_chars=t_chars,
                        )
                    )

            global_idx += 1

    max_obs_rtf = max(observed_rtfs) if observed_rtfs else None
    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return AudioAuditReport(
        audio_turns=len(turns),
        total_audio_bytes=total_bytes,
        total_duration_seconds=total_duration,
        max_observed_rtf=max_obs_rtf,
        turns=turns,
        issues=issues,
        passed=passed,
    )


def render_audio_text(report: AudioAuditReport) -> str:
    """Format AudioAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    rtf_s = f"{report.max_observed_rtf:.3f}" if report.max_observed_rtf is not None else "n/a"
    lines = [
        f"Voice / Audio & RTF SLO Audit: {status}",
        f"  Audio Turns      : {report.audio_turns}",
        f"  Audio Bytes      : {report.total_audio_bytes}",
        f"  Total Duration   : {report.total_duration_seconds:.2f}s",
        f"  Max Observed RTF : {rtf_s}",
        f"  Issues Found     : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_audio_markdown(report: AudioAuditReport) -> str:
    """Format AudioAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    rtf_s = f"`{report.max_observed_rtf:.3f}`" if report.max_observed_rtf is not None else "`n/a`"
    lines = [
        f"## Voice / Audio & RTF SLO Audit: `{status}`",
        "",
        f"- **Audio Turns**: {report.audio_turns}",
        f"- **Total Audio Bytes**: {report.total_audio_bytes}",
        f"- **Total Duration**: {report.total_duration_seconds:.2f} s",
        f"- **Max Observed RTF**: {rtf_s}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_audio_audit_cli(
    target: Path,
    *,
    max_rtf: float = 1.0,
    max_tts_latency_ms: float = 5000.0,
    require_chat_transcript: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run voice/audio STT, TTS, and RTF latency profiler via CLI."""
    report = audit_audio_interactions(
        target,
        max_rtf=max_rtf,
        max_tts_latency_ms=max_tts_latency_ms,
        require_chat_transcript=require_chat_transcript,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_audio_markdown(report)
    else:
        rendered = render_audio_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
