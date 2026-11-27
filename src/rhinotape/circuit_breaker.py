"""Agent runaway circuit-breaker simulator and prevented-spend analyzer."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "CircuitBreakerPolicy",
    "CircuitBreakerReport",
    "CircuitBreakerTrip",
    "render_circuit_breaker_markdown",
    "render_circuit_breaker_text",
    "simulate_circuit_breaker",
]


def _validate_opt_pos_float(val: float | None, name: str) -> None:
    if val is None:
        return
    obj: object = val
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite float or None, got {val!r}.")
    fval = float(obj)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float or None, got {val!r}.")


def _validate_pos_int(val: int | None, name: str, *, allow_none: bool = False) -> None:
    if val is None and allow_none:
        return
    obj: object = val
    if isinstance(obj, bool) or not isinstance(obj, int) or obj < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}.")


@dataclass(frozen=True)
class CircuitBreakerPolicy:
    """Stop thresholds modeling production agent runaway circuit breakers."""

    max_cumulative_cost_usd: float | None = 1.0
    max_total_turns: int | None = 25
    max_consecutive_http_errors: int = 3
    max_consecutive_tool_errors: int = 3
    max_identical_tool_streak: int = 3
    max_single_turn_tokens: int | None = None

    def __post_init__(self) -> None:
        _validate_opt_pos_float(self.max_cumulative_cost_usd, "max_cumulative_cost_usd")
        _validate_pos_int(self.max_total_turns, "max_total_turns", allow_none=True)
        _validate_pos_int(self.max_consecutive_http_errors, "max_consecutive_http_errors")
        _validate_pos_int(self.max_consecutive_tool_errors, "max_consecutive_tool_errors")
        _validate_pos_int(self.max_identical_tool_streak, "max_identical_tool_streak")
        _validate_pos_int(self.max_single_turn_tokens, "max_single_turn_tokens", allow_none=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy thresholds to a JSON-compatible dict."""
        return {
            "max_cumulative_cost_usd": self.max_cumulative_cost_usd,
            "max_total_turns": self.max_total_turns,
            "max_consecutive_http_errors": self.max_consecutive_http_errors,
            "max_consecutive_tool_errors": self.max_consecutive_tool_errors,
            "max_identical_tool_streak": self.max_identical_tool_streak,
            "max_single_turn_tokens": self.max_single_turn_tokens,
        }


@dataclass(frozen=True)
class CircuitBreakerTrip:
    """Details describing when and why a simulated circuit breaker tripped."""

    turn_index: int
    reason_code: str
    detail: str
    cumulative_cost_at_trip_usd: float
    cumulative_tokens_at_trip: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize trip event to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "cumulative_cost_at_trip_usd": round(self.cumulative_cost_at_trip_usd, 6),
            "cumulative_tokens_at_trip": self.cumulative_tokens_at_trip,
        }


@dataclass(frozen=True)
class CircuitBreakerReport:
    """Result of replaying a cassette against CircuitBreakerPolicy thresholds."""

    total_turns: int
    executed_turns: int
    prevented_turns: int
    state: str
    trip: CircuitBreakerTrip | None
    executed_cost_usd: float
    prevented_cost_usd: float
    prevented_tokens: int
    prevented_latency_ms: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize circuit-breaker simulation report to a JSON-compatible dict."""
        return {
            "total_turns": self.total_turns,
            "executed_turns": self.executed_turns,
            "prevented_turns": self.prevented_turns,
            "state": self.state,
            "trip": self.trip.to_dict() if self.trip is not None else None,
            "executed_cost_usd": round(self.executed_cost_usd, 6),
            "prevented_cost_usd": round(self.prevented_cost_usd, 6),
            "prevented_tokens": self.prevented_tokens,
            "prevented_latency_ms": round(self.prevented_latency_ms, 2),
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Circuit-breaker target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _content_looks_like_error(content: Any) -> bool:
    if isinstance(content, Mapping):
        err = content.get("error")
        return bool(err.strip()) if isinstance(err, str) else bool(err)
    if isinstance(content, str):
        stripped = content.lstrip()
        if stripped.startswith("Error:"):
            return True
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return False
            if isinstance(parsed, Mapping):
                err = parsed.get("error")
                return bool(err.strip()) if isinstance(err, str) else bool(err)
    return False


def _has_tool_error(inter: Interaction) -> bool:
    if any(mc.is_error for mc in extract_mcp_tool_calls([inter])):
        return True
    body = inter.request.body
    if not isinstance(body, Mapping):
        return False
    msgs = body.get("messages")
    if isinstance(msgs, list) and msgs:
        tail = msgs[-1]
        if isinstance(tail, Mapping):
            if tail.get("role") == "tool" and _content_looks_like_error(tail.get("content")):
                return True
            content = tail.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") == "tool_result":
                        if part.get("is_error") is True or _content_looks_like_error(
                            part.get("content")
                        ):
                            return True
    return False


def _tool_signature(inter: Interaction) -> str | None:
    tcs = inter.llm.tool_calls
    if not tcs:
        return None
    parts = [
        f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False, default=str)}"
        for tc in tcs
    ]
    return "|".join(parts)


def simulate_circuit_breaker(
    cassette: Cassette | Path | str,
    policy: CircuitBreakerPolicy | None = None,
    *,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> CircuitBreakerReport:
    """Simulate an agent runaway circuit breaker across recorded cassette turns."""
    cfg = policy if policy is not None else CircuitBreakerPolicy()
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    interactions: list[Interaction] = [i for c in cassettes for i in c.interactions]

    cum_cost = 0.0
    cum_tokens = 0
    http_err_streak = 0
    tool_err_streak = 0
    prev_tool_sig: str | None = None
    identical_tool_streak = 0
    executed_turns = 0
    trip: CircuitBreakerTrip | None = None

    for turn_idx, inter in enumerate(interactions):
        if cfg.max_total_turns is not None and turn_idx >= cfg.max_total_turns:
            trip = CircuitBreakerTrip(
                turn_index=turn_idx,
                reason_code="CB_MAX_TURNS",
                detail=(
                    f"Turn {turn_idx} exceeded max_total_turns={cfg.max_total_turns}; "
                    f"breaker opened before execution."
                ),
                cumulative_cost_at_trip_usd=cum_cost,
                cumulative_tokens_at_trip=cum_tokens,
            )
            break

        executed_turns += 1
        turn_tokens = inter.llm.usage.total_tokens
        cum_cost += inter.llm.estimated_cost_usd
        cum_tokens += turn_tokens

        if cfg.max_single_turn_tokens is not None and turn_tokens > cfg.max_single_turn_tokens:
            trip = CircuitBreakerTrip(
                turn_index=turn_idx,
                reason_code="CB_SINGLE_TURN_TOKENS",
                detail=(
                    f"Turn {turn_idx} used {turn_tokens} tokens "
                    f"(limit: {cfg.max_single_turn_tokens})."
                ),
                cumulative_cost_at_trip_usd=cum_cost,
                cumulative_tokens_at_trip=cum_tokens,
            )
            break

        if cfg.max_cumulative_cost_usd is not None and cum_cost > cfg.max_cumulative_cost_usd:
            trip = CircuitBreakerTrip(
                turn_index=turn_idx,
                reason_code="CB_COST_CAP",
                detail=(
                    f"Cumulative cost ${cum_cost:.6f} exceeded cap "
                    f"${cfg.max_cumulative_cost_usd:.6f} at turn {turn_idx}."
                ),
                cumulative_cost_at_trip_usd=cum_cost,
                cumulative_tokens_at_trip=cum_tokens,
            )
            break

        http_err_streak = http_err_streak + 1 if inter.response.status_code >= 400 else 0
        if http_err_streak >= cfg.max_consecutive_http_errors:
            trip = CircuitBreakerTrip(
                turn_index=turn_idx,
                reason_code="CB_HTTP_ERROR_STREAK",
                detail=(
                    f"Consecutive HTTP error streak reached {http_err_streak} "
                    f"(limit: {cfg.max_consecutive_http_errors}) at turn {turn_idx}."
                ),
                cumulative_cost_at_trip_usd=cum_cost,
                cumulative_tokens_at_trip=cum_tokens,
            )
            break

        tool_err_streak = tool_err_streak + 1 if _has_tool_error(inter) else 0
        if tool_err_streak >= cfg.max_consecutive_tool_errors:
            trip = CircuitBreakerTrip(
                turn_index=turn_idx,
                reason_code="CB_TOOL_ERROR_STREAK",
                detail=(
                    f"Consecutive tool error streak reached {tool_err_streak} "
                    f"(limit: {cfg.max_consecutive_tool_errors}) at turn {turn_idx}."
                ),
                cumulative_cost_at_trip_usd=cum_cost,
                cumulative_tokens_at_trip=cum_tokens,
            )
            break

        sig = _tool_signature(inter)
        if sig is not None:
            if sig == prev_tool_sig:
                identical_tool_streak += 1
            else:
                prev_tool_sig = sig
                identical_tool_streak = 1
            if identical_tool_streak >= cfg.max_identical_tool_streak:
                trip = CircuitBreakerTrip(
                    turn_index=turn_idx,
                    reason_code="CB_TOOL_LOOP_STREAK",
                    detail=(
                        f"Identical tool call streak ({sig}) reached "
                        f"{identical_tool_streak} (limit: {cfg.max_identical_tool_streak})."
                    ),
                    cumulative_cost_at_trip_usd=cum_cost,
                    cumulative_tokens_at_trip=cum_tokens,
                )
                break
        else:
            prev_tool_sig = None
            identical_tool_streak = 0

    executed_slice = interactions[:executed_turns]
    prevented_slice = interactions[executed_turns:]
    executed_cost = sum(i.llm.estimated_cost_usd for i in executed_slice)
    prevented_cost = sum(i.llm.estimated_cost_usd for i in prevented_slice)
    prevented_tokens = sum(i.llm.usage.total_tokens for i in prevented_slice)
    prevented_latency = sum(max(0.0, float(i.latency_ms)) for i in prevented_slice)
    state = "OPEN" if trip is not None else "CLOSED"
    passed = True if warn_only else (trip is None)

    return CircuitBreakerReport(
        total_turns=len(interactions),
        executed_turns=executed_turns,
        prevented_turns=len(prevented_slice),
        state=state,
        trip=trip,
        executed_cost_usd=executed_cost,
        prevented_cost_usd=prevented_cost,
        prevented_tokens=prevented_tokens,
        prevented_latency_ms=prevented_latency,
        passed=passed,
    )


def render_circuit_breaker_text(report: CircuitBreakerReport) -> str:
    """Format CircuitBreakerReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Agent Circuit-Breaker Simulation: {status} (state={report.state})",
        f"  Turns (Executed / Prevented / Total): "
        f"{report.executed_turns} / {report.prevented_turns} / {report.total_turns}",
        f"  Executed Cost  : ${report.executed_cost_usd:.6f}",
        f"  Prevented Spend: ${report.prevented_cost_usd:.6f} "
        f"({report.prevented_tokens} tokens, {report.prevented_latency_ms:.1f}ms)",
    ]
    if report.trip is not None:
        lines.append(
            f"  Trip Reason    : [{report.trip.reason_code}] turn {report.trip.turn_index}: "
            f"{report.trip.detail}"
        )
    return "\n".join(lines)


def render_circuit_breaker_markdown(report: CircuitBreakerReport) -> str:
    """Format CircuitBreakerReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Agent Circuit-Breaker Simulation: `{status}` (`{report.state}`)",
        "",
        f"- **Turns (Executed / Prevented / Total)**: "
        f"{report.executed_turns} / {report.prevented_turns} / {report.total_turns}",
        f"- **Executed Cost**: `${report.executed_cost_usd:.6f}`",
        f"- **Prevented Spend**: `${report.prevented_cost_usd:.6f}` "
        f"({report.prevented_tokens} tokens, {report.prevented_latency_ms:.1f} ms)",
    ]
    if report.trip is not None:
        lines.append(
            f"- **Trip Event**: `{report.trip.reason_code}` at turn `{report.trip.turn_index}` — "
            f"{report.trip.detail}"
        )
    return "\n".join(lines)


def run_circuit_breaker_cli(
    target: Path,
    *,
    max_cost: float | None = 1.0,
    max_turns: int | None = 25,
    max_http_errors: int = 3,
    max_tool_errors: int = 3,
    max_tool_streak: int = 3,
    max_turn_tokens: int | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run agent circuit-breaker simulation via CLI."""
    policy = CircuitBreakerPolicy(
        max_cumulative_cost_usd=max_cost,
        max_total_turns=max_turns,
        max_consecutive_http_errors=max_http_errors,
        max_consecutive_tool_errors=max_tool_errors,
        max_identical_tool_streak=max_tool_streak,
        max_single_turn_tokens=max_turn_tokens,
    )
    report = simulate_circuit_breaker(
        target,
        policy=policy,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_circuit_breaker_markdown(report)
    else:
        rendered = render_circuit_breaker_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
