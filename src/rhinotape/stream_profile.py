"""SSE streaming fidelity, inter-chunk jitter, stall, and framing profiler."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import (
    Interaction,
    TapeNotFoundError,
    compute_ttft_from_chunks,
    is_meaningful_stream_chunk,
)
from rhinotape.parsers import split_sse_chunks
from rhinotape.slo import percentile

__all__ = [
    "StreamProfileReport",
    "StreamTurnProfile",
    "profile_streams",
    "render_stream_profile_markdown",
    "render_stream_profile_text",
]


@dataclass(frozen=True)
class StreamTurnProfile:
    """Streaming latency, jitter, stall, and SSE framing breakdown for one interaction."""

    index: int
    provider: str
    model: str | None
    is_stream: bool
    chunk_count: int
    meaningful_chunk_count: int
    keepalive_chunk_count: int
    ttft_ms: float | None
    total_stream_ms: float
    p50_gap_ms: float
    p95_gap_ms: float
    max_gap_ms: float
    stall_count: int
    malformed_frames: int
    missing_terminator: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "provider": self.provider,
            "model": self.model,
            "is_stream": self.is_stream,
            "chunk_count": self.chunk_count,
            "meaningful_chunk_count": self.meaningful_chunk_count,
            "keepalive_chunk_count": self.keepalive_chunk_count,
            "ttft_ms": self.ttft_ms,
            "total_stream_ms": self.total_stream_ms,
            "p50_gap_ms": self.p50_gap_ms,
            "p95_gap_ms": self.p95_gap_ms,
            "max_gap_ms": self.max_gap_ms,
            "stall_count": self.stall_count,
            "malformed_frames": self.malformed_frames,
            "missing_terminator": self.missing_terminator,
        }


@dataclass(frozen=True)
class StreamProfileReport:
    """Aggregated SSE streaming fidelity and stall report across a cassette."""

    target: str
    total_calls: int
    stream_calls: int
    total_stalls: int
    malformed_frames: int
    missing_terminators: int
    p95_ttft_ms: float | None
    p95_gap_ms: float
    turns: tuple[StreamTurnProfile, ...]
    issues: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_calls": self.total_calls,
            "stream_calls": self.stream_calls,
            "total_stalls": self.total_stalls,
            "malformed_frames": self.malformed_frames,
            "missing_terminators": self.missing_terminators,
            "p95_ttft_ms": self.p95_ttft_ms,
            "p95_gap_ms": self.p95_gap_ms,
            "turns": [t.to_dict() for t in self.turns],
            "issues": list(self.issues),
            "passed": self.passed,
        }


def _inspect_sse_framing(chunks: Sequence[str]) -> tuple[int, bool]:
    """Return `(malformed_frames, missing_terminator)` across recorded chunks."""
    if not chunks:
        return (0, False)

    joined = "".join(chunks)
    events = split_sse_chunks(joined) if ("data:" in joined or "event:" in joined) else list(chunks)
    malformed = 0
    saw_data_line = False
    saw_done = False
    saw_openai_choices = False
    saw_openai_finish = False
    saw_anthropic_ev = False
    saw_anthropic_stop = False
    saw_gemini_finish = False
    saw_ollama_done = False
    # Track each protocol separately so another provider's marker cannot mask truncation.
    saw_responses_event = False
    saw_responses_end = False
    saw_cohere_event = False
    saw_cohere_end = False

    for piece in events:
        for raw_line in piece.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            low = line.lower()
            if low.startswith("event:"):
                ev_name = line[6:].strip()
                # SSE event names may identify the protocol even without a JSON type.
                if ev_name.startswith("response."):
                    saw_responses_event = True
                    saw_responses_end |= ev_name in {
                        "response.completed",
                        "response.failed",
                        "response.incomplete",
                    }
                elif ev_name in {
                    "message-start",
                    "content-start",
                    "content-delta",
                    "content-end",
                    "tool-call-start",
                    "tool-call-delta",
                    "tool-call-end",
                    "message-end",
                }:
                    saw_cohere_event = True
                    saw_cohere_end |= ev_name == "message-end"
                if ev_name in {"message_start", "content_block_start", "content_block_delta"}:
                    saw_anthropic_ev = True
                elif ev_name == "message_stop":
                    saw_anthropic_stop = True
                continue
            if low.startswith(("id:", "retry:")):
                continue
            if low.startswith("data:"):
                saw_data_line = True
                payload = line[5:].strip()
                if not payload:
                    continue
                if payload == "[DONE]":
                    saw_done = True
                    continue
            else:
                payload = line

            if not payload.startswith(("{", "[")):
                if saw_data_line:
                    malformed += 1
                continue

            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                malformed += 1
                continue

            if not isinstance(obj, dict):
                continue
            ev_type = obj.get("type")
            # Some streams identify events only in the JSON payload.
            if isinstance(ev_type, str) and ev_type.startswith("response."):
                saw_responses_event = True
                saw_responses_end |= ev_type in {
                    "response.completed",
                    "response.failed",
                    "response.incomplete",
                }
            elif ev_type in {
                "message-start",
                "content-start",
                "content-delta",
                "content-end",
                "tool-call-start",
                "tool-call-delta",
                "tool-call-end",
                "message-end",
            }:
                saw_cohere_event = True
                saw_cohere_end |= ev_type == "message-end"
            if ev_type in {"message_start", "content_block_start", "content_block_delta"}:
                saw_anthropic_ev = True
            elif ev_type == "message_stop":
                saw_anthropic_stop = True

            choices = obj.get("choices")
            if isinstance(choices, list) and choices:
                saw_openai_choices = True
                first = choices[0]
                if isinstance(first, dict) and first.get("finish_reason") is not None:
                    saw_openai_finish = True

            cands = obj.get("candidates")
            if isinstance(cands, list) and cands:
                first = cands[0]
                if isinstance(first, dict) and first.get("finishReason") is not None:
                    saw_gemini_finish = True

            if obj.get("done") is True:
                saw_ollama_done = True

    # Failed and incomplete Responses events also terminate the transport cleanly;
    # the profiler checks framing, not whether the model response succeeded.
    if saw_responses_event:
        missing_term = not saw_responses_end
    elif saw_cohere_event:
        missing_term = not saw_cohere_end
    elif saw_anthropic_ev:
        missing_term = not saw_anthropic_stop
    elif saw_openai_choices:
        missing_term = not (saw_done or saw_openai_finish)
    elif saw_data_line:
        missing_term = not (
            saw_done
            or saw_openai_finish
            or saw_anthropic_stop
            or saw_gemini_finish
            or saw_ollama_done
        )
    else:
        missing_term = False
    return (malformed, missing_term)


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            cas = Cassette.load(path, encryption_key=encryption_key)
            return (str(path), list(cas.interactions))
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return (str(path), merged)
    return ("<interactions>", list(target))


def profile_streams(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    stall_threshold_ms: float = 500.0,
    max_ttft_ms: float | None = None,
    encryption_key: str | None = None,
) -> StreamProfileReport:
    """Profile chunk-level timing, jitter, stalls, and SSE framing across a cassette."""
    thresh_obj: object = stall_threshold_ms
    if (
        isinstance(thresh_obj, bool)
        or not math.isfinite(stall_threshold_ms)
        or stall_threshold_ms < 0
    ):
        raise ValueError("stall_threshold_ms must be a finite number >= 0.")
    if max_ttft_ms is not None:
        ttft_obj: object = max_ttft_ms
        if isinstance(ttft_obj, bool) or not math.isfinite(max_ttft_ms) or max_ttft_ms < 0:
            raise ValueError("max_ttft_ms must be a finite number >= 0.")

    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    turns: list[StreamTurnProfile] = []
    issues: list[str] = []
    all_ttfts: list[float] = []
    all_gaps: list[float] = []
    stream_calls = 0

    for idx, inter in enumerate(interactions):
        chunks = list(inter.response.stream_chunks or ())
        is_stream = bool(inter.llm.is_stream or inter.response.stream_chunks is not None)
        if not is_stream:
            turns.append(
                StreamTurnProfile(
                    index=idx,
                    provider=inter.llm.provider,
                    model=inter.llm.model,
                    is_stream=False,
                    chunk_count=0,
                    meaningful_chunk_count=0,
                    keepalive_chunk_count=0,
                    ttft_ms=None,
                    total_stream_ms=round(inter.latency_ms, 2),
                    p50_gap_ms=0.0,
                    p95_gap_ms=0.0,
                    max_gap_ms=0.0,
                    stall_count=0,
                    malformed_frames=0,
                    missing_terminator=False,
                )
            )
            continue

        stream_calls += 1
        meaningful = sum(1 for c in chunks if is_meaningful_stream_chunk(c))
        keepalive = len(chunks) - meaningful

        raw_delays = inter.response.chunk_delays_ms
        if raw_delays is not None and len(raw_delays) == len(chunks):
            delays = [float(d) for d in raw_delays]
            ttft_ms = compute_ttft_from_chunks(chunks, delays)
            if ttft_ms is None:
                ttft_ms = inter.llm.ttft_ms
            total_ms = round(sum(delays), 2)
            inter_gaps = delays[1:] if len(delays) > 1 else []
        else:
            ttft_ms = inter.llm.ttft_ms
            total_ms = round(inter.latency_ms, 2)
            inter_gaps = []

        if ttft_ms is not None and math.isfinite(ttft_ms):
            all_ttfts.append(ttft_ms)
        all_gaps.extend(inter_gaps)

        p50_gap = round(percentile(inter_gaps, 50.0), 2) if inter_gaps else 0.0
        p95_gap = round(percentile(inter_gaps, 95.0), 2) if inter_gaps else 0.0
        max_gap = round(max(inter_gaps), 2) if inter_gaps else 0.0
        stalls = sum(1 for g in inter_gaps if g > stall_threshold_ms)
        malformed, missing_term = _inspect_sse_framing(chunks)

        if stalls > 0:
            issues.append(
                f"Turn {idx}: {stalls} mid-stream stall(s) > {stall_threshold_ms:.0f}ms "
                f"(max gap {max_gap:.1f}ms)."
            )
        if max_ttft_ms is not None and ttft_ms is not None and ttft_ms > max_ttft_ms:
            issues.append(f"Turn {idx}: TTFT {ttft_ms:.1f}ms exceeds budget {max_ttft_ms:.1f}ms.")
        if malformed > 0:
            issues.append(f"Turn {idx}: {malformed} malformed SSE JSON frame(s).")
        if missing_term:
            issues.append(f"Turn {idx}: stream ended without protocol terminator.")

        turns.append(
            StreamTurnProfile(
                index=idx,
                provider=inter.llm.provider,
                model=inter.llm.model,
                is_stream=True,
                chunk_count=len(chunks),
                meaningful_chunk_count=meaningful,
                keepalive_chunk_count=keepalive,
                ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
                total_stream_ms=total_ms,
                p50_gap_ms=p50_gap,
                p95_gap_ms=p95_gap,
                max_gap_ms=max_gap,
                stall_count=stalls,
                malformed_frames=malformed,
                missing_terminator=missing_term,
            )
        )

    total_stalls = sum(t.stall_count for t in turns)
    total_malformed = sum(t.malformed_frames for t in turns)
    total_missing = sum(1 for t in turns if t.missing_terminator)
    p95_ttft = round(percentile(all_ttfts, 95.0), 2) if all_ttfts else None
    overall_p95_gap = round(percentile(all_gaps, 95.0), 2) if all_gaps else 0.0

    return StreamProfileReport(
        target=label,
        total_calls=len(turns),
        stream_calls=stream_calls,
        total_stalls=total_stalls,
        malformed_frames=total_malformed,
        missing_terminators=total_missing,
        p95_ttft_ms=p95_ttft,
        p95_gap_ms=overall_p95_gap,
        turns=tuple(turns),
        issues=tuple(issues),
        passed=len(issues) == 0,
    )


def render_stream_profile_text(report: StreamProfileReport) -> str:
    """Render concise plain-text streaming jitter & SSE fidelity report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Streaming Fidelity Profile [{status}]: {report.target}",
        f"Calls: {report.total_calls} ({report.stream_calls} streams) | "
        f"Stalls: {report.total_stalls} | Malformed: {report.malformed_frames} | "
        f"Missing Terminator: {report.missing_terminators}",
        f"P95 TTFT: {f'{report.p95_ttft_ms:.1f}ms' if report.p95_ttft_ms is not None else 'n/a'} "
        f"| P95 Gap: {report.p95_gap_ms:.1f}ms",
    ]
    for t in report.turns:
        if not t.is_stream:
            continue
        lines.append(
            f"  #{t.index} ({t.model or t.provider}): chunks={t.chunk_count} "
            f"(meaningful={t.meaningful_chunk_count}, keepalive={t.keepalive_chunk_count}), "
            f"ttft={t.ttft_ms}, p95_gap={t.p95_gap_ms}ms, max_gap={t.max_gap_ms}ms, "
            f"stalls={t.stall_count}, malformed={t.malformed_frames}, "
            f"missing_term={t.missing_terminator}"
        )
    if report.issues:
        lines.append("Issues:")
        for issue in report.issues:
            lines.append(f"  - {issue}")
    return "\n".join(lines) + "\n"


def render_stream_profile_markdown(report: StreamProfileReport) -> str:
    """Render GFM Markdown streaming fidelity report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Streaming Fidelity Profile (`{report.target}`) — {status}",
        "",
        f"- **Streams:** {report.stream_calls}/{report.total_calls}",
        f"- **Stalls / Malformed / Missing Terminator:** "
        f"{report.total_stalls} / {report.malformed_frames} / {report.missing_terminators}",
        f"- **P95 TTFT / P95 Gap:** {report.p95_ttft_ms}ms / {report.p95_gap_ms:.1f}ms",
        "",
        "| Turn | Model | Chunks | Meaningful | TTFT (ms) | P95 Gap | Max Gap "
        "| Stalls | Malformed | Missing Term |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for t in report.turns:
        if not t.is_stream:
            continue
        ttft_s = f"{t.ttft_ms:.1f}" if t.ttft_ms is not None else "-"
        lines.append(
            f"| {t.index} | {t.model or t.provider} | {t.chunk_count} | "
            f"{t.meaningful_chunk_count} | {ttft_s} | {t.p95_gap_ms:.1f} | "
            f"{t.max_gap_ms:.1f} | {t.stall_count} | {t.malformed_frames} | "
            f"{t.missing_terminator} |"
        )
    if report.issues:
        lines.extend(["", "### Issues", ""])
        for issue in report.issues:
            lines.append(f"- {issue}")
    return "\n".join(lines) + "\n"


def run_stream_profile_cli(
    target: Path,
    *,
    stall_threshold_ms: float = 500.0,
    max_ttft_ms: float | None = None,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape stream-profile` CLI subcommand."""
    report = profile_streams(
        target,
        stall_threshold_ms=stall_threshold_ms,
        max_ttft_ms=max_ttft_ms,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_stream_profile_markdown(report)
    else:
        rendered = render_stream_profile_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0
