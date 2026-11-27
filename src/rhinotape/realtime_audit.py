"""Realtime WebSocket voice barge-in, turn-taking latency, and response lifecycle auditor."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import is_cassette_file
from rhinotape.models import TapeNotFoundError
from rhinotape.websocket_tape import WSCassette, WSFrame

__all__ = [
    "RealtimeAuditIssue",
    "RealtimeAuditReport",
    "audit_realtime_session",
    "render_realtime_markdown",
    "render_realtime_text",
]

_OUTPUT_DELTA_TYPES: frozenset[str] = frozenset(
    {
        "response.audio.delta",
        "response.output_audio.delta",
        "response.text.delta",
        "response.output_text.delta",
        "response.audio_transcript.delta",
    }
)
_AUDIO_DELTA_TYPES: frozenset[str] = frozenset(
    {"response.audio.delta", "response.output_audio.delta"}
)
_TURN_COMMIT_TYPES: frozenset[str] = frozenset(
    {"input_audio_buffer.speech_stopped", "input_audio_buffer.commit", "response.create"}
)
_RESPONSE_CLOSE_TYPES: frozenset[str] = frozenset(
    {"response.done", "response.cancelled", "response.incomplete", "response.failed"}
)
_BARGE_IN_CANCEL_TYPES: frozenset[str] = frozenset(
    {"response.cancel", "response.cancelled", "conversation.item.truncate"}
)


@dataclass(frozen=True)
class RealtimeAuditIssue:
    """Single unhandled barge-in, unclosed response, error event, or slow turnaround issue."""

    frame_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "frame_index": self.frame_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RealtimeAuditReport:
    """Aggregated WebSocket Realtime / Gemini Live session health report."""

    sessions_checked: int
    frames_checked: int
    barge_in_events: int
    max_turnaround_ms: float
    issues: list[RealtimeAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize realtime audit report to a JSON-compatible dict."""
        return {
            "sessions_checked": self.sessions_checked,
            "frames_checked": self.frames_checked,
            "barge_in_events": self.barge_in_events,
            "max_turnaround_ms": round(self.max_turnaround_ms, 2),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_ws_cassettes(
    target: WSCassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[WSCassette]:
    if isinstance(target, WSCassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Realtime audit target not found: {path}")
    if path.is_file():
        return [WSCassette.load(path, encryption_key=encryption_key)]

    found: list[WSCassette] = []
    candidates = sorted(p for p in path.rglob("*") if p.is_file())
    for fp in candidates:
        name_low = fp.name.lower()
        if not (is_cassette_file(fp) or name_low.endswith(".ws.json")):
            continue
        try:
            loaded = WSCassette.load(fp, encryption_key=encryption_key)
        except Exception:
            continue
        found.append(loaded)
    if not found:
        raise TapeNotFoundError(f"No WebSocket cassettes found under {path}")
    return found


def _frame_type(frame: WSFrame) -> str:
    if isinstance(frame.payload, Mapping) and isinstance(frame.payload.get("type"), str):
        return str(frame.payload["type"]).strip()
    return (frame.event_type or "").strip()


def _error_message(payload: Any) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    if payload.get("type") == "error":
        err = payload.get("error")
        if isinstance(err, Mapping):
            return str(err.get("message") or err.get("code") or "realtime error")
        return str(payload.get("message") or "realtime error")
    err_obj = payload.get("error")
    if isinstance(err_obj, Mapping) and err_obj:
        return str(err_obj.get("message") or err_obj)
    return None


def _is_gemini_server_output(payload: Any) -> tuple[bool, bool, bool]:
    """Return (has_model_turn, turn_complete, interrupted) for Gemini Live payloads."""
    if not isinstance(payload, Mapping):
        return False, False, False
    sc = payload.get("serverContent")
    if not isinstance(sc, Mapping):
        return False, False, False
    return (
        isinstance(sc.get("modelTurn"), Mapping),
        bool(sc.get("turnComplete")),
        bool(sc.get("interrupted")),
    )


def audit_realtime_session(
    target: WSCassette | Path | str,
    *,
    max_turnaround_ms: float = 1500.0,
    max_post_barge_in_deltas: int = 2,
    strict_latency: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> RealtimeAuditReport:
    """Audit WebSocket Realtime / Gemini Live sessions for barge-in, closes, and latency."""
    if (
        isinstance(max_turnaround_ms, bool)
        or not math.isfinite(max_turnaround_ms)
        or max_turnaround_ms <= 0.0
    ):
        raise ValueError("max_turnaround_ms must be a finite number > 0.0")
    if isinstance(max_post_barge_in_deltas, bool) or max_post_barge_in_deltas < 0:
        raise ValueError("max_post_barge_in_deltas must be an integer >= 0")

    sessions = _resolve_ws_cassettes(target, encryption_key=encryption_key)
    issues: list[RealtimeAuditIssue] = []
    frames_checked = 0
    barge_in_events = 0
    max_observed_turnaround = 0.0

    for sess in sessions:
        active_response = False
        streaming_audio = False
        barge_in_pending = False
        barge_in_start_idx = 0
        barge_in_reported = False
        post_barge_deltas = 0

        turn_wait_active = False
        turn_wait_ms = 0.0

        for frame in sess.frames:
            global_idx = frames_checked
            frames_checked += 1

            if turn_wait_active:
                turn_wait_ms += max(0.0, float(frame.delay_ms))

            ftype = _frame_type(frame)
            payload = frame.payload
            gem_turn, gem_done, gem_interrupted = _is_gemini_server_output(payload)

            # RTM003: Explicit server error frames
            if frame.direction == "recv":
                err_msg = _error_message(payload)
                if err_msg is not None:
                    issues.append(
                        RealtimeAuditIssue(
                            frame_index=global_idx,
                            rule_id="RTM003",
                            severity="error",
                            detail=f"Realtime server returned error frame: {err_msg}.",
                        )
                    )

            # Response lifecycle tracking
            if ftype in {"response.created", "response.create"}:
                active_response = True
            if ftype in _RESPONSE_CLOSE_TYPES or gem_done:
                active_response = False
                streaming_audio = False
                barge_in_pending = False

            # Cancellation / interruption closes active barge-in cleanly
            if ftype in _BARGE_IN_CANCEL_TYPES or gem_interrupted:
                barge_in_pending = False
                streaming_audio = False
                if ftype == "response.cancelled" or gem_interrupted:
                    active_response = False

            # User speech_started while assistant audio is streaming triggers barge-in tracking
            if ftype == "input_audio_buffer.speech_started" and (
                streaming_audio or active_response
            ):
                barge_in_events += 1
                barge_in_pending = True
                barge_in_start_idx = global_idx
                barge_in_reported = False
                post_barge_deltas = 0

            # Track server output deltas + post-barge-in deltas + turnaround latency
            is_audio_delta = frame.direction == "recv" and (ftype in _AUDIO_DELTA_TYPES or gem_turn)
            is_output_delta = frame.direction == "recv" and (
                ftype in _OUTPUT_DELTA_TYPES or gem_turn
            )
            if is_audio_delta:
                active_response = True
                streaming_audio = True
                if barge_in_pending:
                    post_barge_deltas += 1
                    if post_barge_deltas > max_post_barge_in_deltas and not barge_in_reported:
                        barge_in_reported = True
                        issues.append(
                            RealtimeAuditIssue(
                                frame_index=barge_in_start_idx,
                                rule_id="RTM001",
                                severity="error",
                                detail=(
                                    f"Unhandled user barge-in: server streamed "
                                    f"{post_barge_deltas}+ audio deltas without "
                                    "response.cancel/interrupted."
                                ),
                            )
                        )

            if is_output_delta and turn_wait_active:
                max_observed_turnaround = max(max_observed_turnaround, turn_wait_ms)
                if turn_wait_ms > max_turnaround_ms:
                    issues.append(
                        RealtimeAuditIssue(
                            frame_index=global_idx,
                            rule_id="RTM004",
                            severity="error" if strict_latency else "warning",
                            detail=(
                                f"Voice turn-around latency {turn_wait_ms:.1f} ms exceeded "
                                f"max_turnaround_ms={max_turnaround_ms:.1f} ms."
                            ),
                        )
                    )
                turn_wait_active = False
                turn_wait_ms = 0.0

            # Turn-taking commit / end-of-speech starts turnaround timer AFTER frame delay
            if ftype in _TURN_COMMIT_TYPES:
                turn_wait_active = True
                turn_wait_ms = 0.0

        # RTM002: Dangling unclosed realtime response at end of session
        if active_response:
            last_idx = max(0, frames_checked - 1)
            issues.append(
                RealtimeAuditIssue(
                    frame_index=last_idx,
                    rule_id="RTM002",
                    severity="error",
                    detail="Realtime session ended with unclosed active response.",
                )
            )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return RealtimeAuditReport(
        sessions_checked=len(sessions),
        frames_checked=frames_checked,
        barge_in_events=barge_in_events,
        max_turnaround_ms=max_observed_turnaround,
        issues=issues,
        passed=passed,
    )


def render_realtime_text(report: RealtimeAuditReport) -> str:
    """Format RealtimeAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"WebSocket Realtime Voice & Barge-In Audit: {status}",
        f"  Sessions Checked   : {report.sessions_checked}",
        f"  Frames Checked     : {report.frames_checked}",
        f"  Barge-In Events    : {report.barge_in_events}",
        f"  Max Turnaround ms  : {report.max_turnaround_ms:.1f}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] frame #{issue.frame_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_realtime_markdown(report: RealtimeAuditReport) -> str:
    """Format RealtimeAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## WebSocket Realtime Voice & Barge-In Audit: `{status}`",
        "",
        f"- **Sessions Checked**: {report.sessions_checked}",
        f"- **Frames Checked**: {report.frames_checked}",
        f"- **Barge-In Events**: {report.barge_in_events}",
        f"- **Max Turnaround Latency**: {report.max_turnaround_ms:.1f} ms",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Frame | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.frame_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_realtime_audit_cli(
    target: Path,
    *,
    max_turnaround_ms: float = 1500.0,
    max_post_barge_in_deltas: int = 2,
    strict_latency: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run WebSocket Realtime voice barge-in & lifecycle audit via CLI."""
    try:
        report = audit_realtime_session(
            target,
            max_turnaround_ms=max_turnaround_ms,
            max_post_barge_in_deltas=max_post_barge_in_deltas,
            strict_latency=strict_latency,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_realtime_markdown(report)
    else:
        rendered = render_realtime_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
