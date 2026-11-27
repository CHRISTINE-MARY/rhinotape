"""Provider RPM/TPM quota simulator and live token-bucket HTTP 429 replay hook."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.chaos import ReplayHook
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.session import replace_response

__all__ = [
    "BUILTIN_QUOTA_TIERS",
    "QuotaSimulationReport",
    "QuotaThrottleEvent",
    "QuotaTier",
    "enforce_rate_limit",
    "render_quota_markdown",
    "render_quota_text",
    "simulate_quota",
]

_WINDOW_MS = 60_000.0
_WINDOW_S = 60.0


@dataclass(frozen=True)
class QuotaTier:
    """Rate limit quotas for a model provider tier (per minute)."""

    name: str
    rpm: int | None = None
    tpm: int | None = None
    itpm: int | None = None
    otpm: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rpm": self.rpm,
            "tpm": self.tpm,
            "itpm": self.itpm,
            "otpm": self.otpm,
        }


@dataclass(frozen=True)
class QuotaThrottleEvent:
    """Simulated throttle event where a request burst exceeds a tier limit."""

    call_index: int
    timestamp_ms: float
    reason: str
    wait_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_index": self.call_index,
            "timestamp_ms": round(self.timestamp_ms, 2),
            "reason": self.reason,
            "wait_ms": round(self.wait_ms, 2),
        }


@dataclass(frozen=True)
class QuotaSimulationReport:
    """Outcome of replaying recorded call traffic against a provider quota tier."""

    tier: QuotaTier
    total_calls: int
    peak_rpm: int
    peak_tpm: int
    peak_itpm: int
    peak_otpm: int
    throttled_calls: int
    total_wait_ms: float
    events: tuple[QuotaThrottleEvent, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.to_dict(),
            "total_calls": self.total_calls,
            "peak_rpm": self.peak_rpm,
            "peak_tpm": self.peak_tpm,
            "peak_itpm": self.peak_itpm,
            "peak_otpm": self.peak_otpm,
            "throttled_calls": self.throttled_calls,
            "total_wait_ms": round(self.total_wait_ms, 2),
            "events": [e.to_dict() for e in self.events],
            "passed": self.passed,
        }


BUILTIN_QUOTA_TIERS: dict[str, QuotaTier] = {
    "openai-tier1": QuotaTier(name="openai-tier1", rpm=500, tpm=30_000),
    "openai-tier2": QuotaTier(name="openai-tier2", rpm=5_000, tpm=450_000),
    "openai-tier4": QuotaTier(name="openai-tier4", rpm=10_000, tpm=2_000_000),
    "anthropic-tier1": QuotaTier(
        name="anthropic-tier1", rpm=50, tpm=40_000, itpm=40_000, otpm=8_000
    ),
    "anthropic-tier2": QuotaTier(
        name="anthropic-tier2", rpm=1_000, tpm=80_000, itpm=80_000, otpm=16_000
    ),
    "gemini-free": QuotaTier(name="gemini-free", rpm=15, tpm=250_000),
    "gemini-paygo": QuotaTier(name="gemini-paygo", rpm=1_000, tpm=4_000_000),
}


def _resolve_quota_tier(tier: QuotaTier | str) -> QuotaTier:
    if isinstance(tier, QuotaTier):
        return tier
    key = tier.strip().lower()
    if key in BUILTIN_QUOTA_TIERS:
        return BUILTIN_QUOTA_TIERS[key]
    available = ", ".join(sorted(BUILTIN_QUOTA_TIERS))
    raise ValueError(f"Unknown quota tier {tier!r}; built-in tiers: {available}")


def _load_interactions_for_target(
    target: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Interaction]:
    if isinstance(target, Cassette):
        return list(target.interactions)
    target_path = Path(target)
    if not target_path.exists():
        raise TapeNotFoundError(f"Quota simulation target not found: {target_path}")
    if target_path.is_file():
        return list(Cassette.load(target_path, encryption_key=encryption_key).interactions)
    interactions: list[Interaction] = []
    for fpath in iter_cassette_files(target_path):
        interactions.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
    return interactions


def _required_wait_for_rpm(
    window: deque[tuple[float, int, int, int]],
    now: float,
    limit: int,
    window_span: float,
) -> float:
    needed_evictions = (len(window) + 1) - limit
    if needed_evictions <= 0 or not window:
        return 0.0
    idx = min(needed_evictions - 1, len(window) - 1)
    oldest_ts = window[idx][0]
    return max(0.0, (oldest_ts + window_span) - now)


def _required_wait_for_tokens(
    window: deque[tuple[float, int, int, int]],
    now: float,
    incoming: int,
    current_sum: int,
    limit: int,
    tok_pos: Literal[1, 2, 3],
    window_span: float,
) -> float:
    excess = (current_sum + incoming) - limit
    if excess <= 0 or not window:
        return 0.0
    freed = 0
    for entry in window:
        freed += entry[tok_pos]
        if freed >= excess:
            return max(0.0, (entry[0] + window_span) - now)
    return max(0.0, (window[-1][0] + window_span) - now)


def simulate_quota(
    target: Cassette | str | Path,
    tier: QuotaTier | str,
    *,
    burst_interval_ms: float | None = None,
    encryption_key: str | bytes | None = None,
) -> QuotaSimulationReport:
    """Simulate a 60-second sliding RPM/TPM quota window over recorded traffic."""
    resolved = _resolve_quota_tier(tier)
    if burst_interval_ms is not None:
        raw_bi: object = burst_interval_ms
        if (
            isinstance(raw_bi, bool)
            or not isinstance(raw_bi, (int, float))
            or not math.isfinite(float(raw_bi))
            or float(raw_bi) < 0.0
        ):
            raise ValueError(
                f"burst_interval_ms must be finite and >= 0.0, got {burst_interval_ms!r}"
            )

    interactions = _load_interactions_for_target(target, encryption_key=encryption_key)
    window: deque[tuple[float, int, int, int]] = deque()
    events: list[QuotaThrottleEvent] = []
    cur_ts = 0.0
    peak_rpm = 0
    peak_tpm = 0
    peak_itpm = 0
    peak_otpm = 0
    total_wait_ms = 0.0

    for idx, inter in enumerate(interactions):
        if burst_interval_ms is not None:
            cur_ts = idx * float(burst_interval_ms)

        cutoff = cur_ts - _WINDOW_MS
        while window and window[0][0] <= cutoff:
            window.popleft()

        in_tok = inter.llm.usage.input_tokens
        out_tok = inter.llm.usage.output_tokens
        tot_tok = inter.llm.usage.total_tokens

        sum_in = sum(e[1] for e in window)
        sum_out = sum(e[2] for e in window)
        sum_tot = sum(e[3] for e in window)

        prosp_rpm = len(window) + 1
        prosp_itpm = sum_in + in_tok
        prosp_otpm = sum_out + out_tok
        prosp_tpm = sum_tot + tot_tok

        peak_rpm = max(peak_rpm, prosp_rpm)
        peak_itpm = max(peak_itpm, prosp_itpm)
        peak_otpm = max(peak_otpm, prosp_otpm)
        peak_tpm = max(peak_tpm, prosp_tpm)

        reasons: list[str] = []
        wait_candidates: list[float] = []

        if resolved.rpm is not None and prosp_rpm > resolved.rpm:
            reasons.append(f"RPM {prosp_rpm}>{resolved.rpm}")
            wait_candidates.append(_required_wait_for_rpm(window, cur_ts, resolved.rpm, _WINDOW_MS))
        if resolved.tpm is not None and prosp_tpm > resolved.tpm:
            reasons.append(f"TPM {prosp_tpm}>{resolved.tpm}")
            wait_candidates.append(
                _required_wait_for_tokens(
                    window, cur_ts, tot_tok, sum_tot, resolved.tpm, 3, _WINDOW_MS
                )
            )
        if resolved.itpm is not None and prosp_itpm > resolved.itpm:
            reasons.append(f"ITPM {prosp_itpm}>{resolved.itpm}")
            wait_candidates.append(
                _required_wait_for_tokens(
                    window, cur_ts, in_tok, sum_in, resolved.itpm, 1, _WINDOW_MS
                )
            )
        if resolved.otpm is not None and prosp_otpm > resolved.otpm:
            reasons.append(f"OTPM {prosp_otpm}>{resolved.otpm}")
            wait_candidates.append(
                _required_wait_for_tokens(
                    window, cur_ts, out_tok, sum_out, resolved.otpm, 2, _WINDOW_MS
                )
            )

        if reasons:
            wait_ms = max(wait_candidates) if wait_candidates else 0.0
            total_wait_ms += wait_ms
            events.append(
                QuotaThrottleEvent(
                    call_index=idx,
                    timestamp_ms=round(cur_ts, 2),
                    reason=", ".join(reasons),
                    wait_ms=round(wait_ms, 2),
                )
            )

        window.append((cur_ts, in_tok, out_tok, tot_tok))
        if burst_interval_ms is None:
            lat = inter.latency_ms if math.isfinite(inter.latency_ms) else 0.0
            cur_ts += max(0.0, lat)

    return QuotaSimulationReport(
        tier=resolved,
        total_calls=len(interactions),
        peak_rpm=peak_rpm,
        peak_tpm=peak_tpm,
        peak_itpm=peak_itpm,
        peak_otpm=peak_otpm,
        throttled_calls=len(events),
        total_wait_ms=round(total_wait_ms, 2),
        events=tuple(events),
        passed=(len(events) == 0),
    )


def enforce_rate_limit(
    tier: QuotaTier | str,
    *,
    retry_after_s: int = 1,
    clock: Callable[[], float] = time.monotonic,
) -> ReplayHook:
    """Return a thread-safe `on_replay` hook that returns HTTP 429 when `tier` is exceeded."""
    resolved = _resolve_quota_tier(tier)
    retry_obj: object = retry_after_s
    if isinstance(retry_obj, bool) or not isinstance(retry_obj, int) or retry_obj < 1:
        raise ValueError(f"retry_after_s must be an integer >= 1, got {retry_after_s!r}")

    lock = threading.Lock()
    window: deque[tuple[float, int, int, int]] = deque()

    def _hook(interaction: Interaction, _call_index: int) -> Interaction | None:
        in_tok = interaction.llm.usage.input_tokens
        out_tok = interaction.llm.usage.output_tokens
        tot_tok = interaction.llm.usage.total_tokens

        with lock:
            now = float(clock())
            cutoff = now - _WINDOW_S
            while window and window[0][0] <= cutoff:
                window.popleft()

            sum_in = sum(e[1] for e in window)
            sum_out = sum(e[2] for e in window)
            sum_tot = sum(e[3] for e in window)

            breached: list[str] = []
            if resolved.rpm is not None and (len(window) + 1) > resolved.rpm:
                breached.append(f"RPM limit {resolved.rpm}")
            if resolved.tpm is not None and (sum_tot + tot_tok) > resolved.tpm:
                breached.append(f"TPM limit {resolved.tpm}")
            if resolved.itpm is not None and (sum_in + in_tok) > resolved.itpm:
                breached.append(f"ITPM limit {resolved.itpm}")
            if resolved.otpm is not None and (sum_out + out_tok) > resolved.otpm:
                breached.append(f"OTPM limit {resolved.otpm}")

            if breached:
                msg = f"Rate limit exceeded for tier {resolved.name!r}: {', '.join(breached)}."
                if interaction.llm.provider == "anthropic":
                    err_body: dict[str, Any] = {
                        "type": "error",
                        "error": {"type": "rate_limit_error", "message": msg},
                    }
                else:
                    err_body = {
                        "error": {
                            "message": msg,
                            "type": "rate_limit_error",
                            "code": "rate_limit_exceeded",
                        }
                    }
                headers = dict(interaction.response.headers)
                headers["content-type"] = "application/json"
                headers["retry-after"] = str(retry_after_s)
                if resolved.rpm is not None:
                    headers["x-ratelimit-remaining-requests"] = str(
                        max(0, resolved.rpm - len(window))
                    )
                if resolved.tpm is not None:
                    headers["x-ratelimit-remaining-tokens"] = str(max(0, resolved.tpm - sum_tot))
                return replace_response(
                    interaction,
                    status_code=429,
                    body=err_body,
                    headers=headers,
                )

            window.append((now, in_tok, out_tok, tot_tok))
            return None

    return _hook


def render_quota_text(report: QuotaSimulationReport) -> str:
    """Render plain-text quota simulation summary."""
    status = "PASS" if report.passed else "THROTTLED"
    lines = [
        f"Quota Simulation [{status}] tier={report.tier.name}",
        (
            f"  Calls: {report.total_calls} | Throttled: {report.throttled_calls} | "
            f"Total wait: {report.total_wait_ms:.1f}ms"
        ),
        (
            f"  Peak RPM: {report.peak_rpm} | Peak TPM: {report.peak_tpm} | "
            f"Peak ITPM: {report.peak_itpm} | Peak OTPM: {report.peak_otpm}"
        ),
    ]
    for ev in report.events[:10]:
        lines.append(
            f"    - call[{ev.call_index}] @{ev.timestamp_ms:.1f}ms: {ev.reason} "
            f"(wait {ev.wait_ms:.1f}ms)"
        )
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_quota_markdown(report: QuotaSimulationReport) -> str:
    """Render GitHub-Flavored Markdown summary of a QuotaSimulationReport."""
    status = "PASS" if report.passed else "THROTTLED"
    lines = [
        f"### Provider Quota Simulation ({status}): `{_md_escape(report.tier.name)}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total calls | {report.total_calls} |",
        f"| Peak RPM | {report.peak_rpm} |",
        f"| Peak TPM | {report.peak_tpm} |",
        f"| Throttled calls | {report.throttled_calls} |",
        f"| Total wait (ms) | {report.total_wait_ms:.1f} |",
    ]
    return "\n".join(lines)


def run_quota_cli(
    target: Path,
    *,
    tier: str = "openai-tier1",
    burst_interval_ms: float | None = None,
    fail_on_throttle: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape quota` CLI subcommand."""
    report = simulate_quota(
        target,
        tier,
        burst_interval_ms=burst_interval_ms,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_quota_markdown(report)
    else:
        rendered = render_quota_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if fail_on_throttle and not report.passed:
        return 1
    return 0
