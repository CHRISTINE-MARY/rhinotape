"""Multi-provider router failover resilience analyzer and selective outage simulator."""

from __future__ import annotations

import json
import math
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette
from rhinotape.chaos import ReplayHook
from rhinotape.models import Interaction
from rhinotape.session import replace_response

__all__ = [
    "FailoverEvent",
    "FailoverReport",
    "analyze_failover_resilience",
    "render_failover_markdown",
    "render_failover_text",
    "simulate_provider_outage",
]


@dataclass(frozen=True)
class FailoverEvent:
    """Single observed provider/endpoint failure turn and its subsequent recovery turn."""

    failed_turn: int
    failed_provider: str
    failed_status: int
    recovered_turn: int | None
    recovered_provider: str | None
    overhead_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "failed_turn": self.failed_turn,
            "failed_provider": self.failed_provider,
            "failed_status": self.failed_status,
            "recovered_turn": self.recovered_turn,
            "recovered_provider": self.recovered_provider,
            "overhead_ms": round(self.overhead_ms, 2),
        }


@dataclass(frozen=True)
class FailoverReport:
    """Aggregate report assessing multi-provider retry/failover recovery resilience."""

    path: str
    total_turns: int
    primary_failures: int
    recovered_failures: int
    unrecovered_failures: int
    total_overhead_ms: float
    events: tuple[FailoverEvent, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_turns": self.total_turns,
            "primary_failures": self.primary_failures,
            "recovered_failures": self.recovered_failures,
            "unrecovered_failures": self.unrecovered_failures,
            "total_overhead_ms": round(self.total_overhead_ms, 2),
            "events": [e.to_dict() for e in self.events],
            "passed": self.passed,
        }


def simulate_provider_outage(
    providers: str | Sequence[str],
    *,
    status_code: int = 503,
    fail_rate: float = 1.0,
    seed: int | None = None,
    after_calls: int = 0,
) -> ReplayHook:
    """Return an `on_replay` hook that injects outage faults ONLY for matching `providers`."""
    raw_list = [providers] if isinstance(providers, str) else list(providers)
    targets = {p.strip().lower() for p in raw_list if isinstance(p, str) and p.strip()}
    if not targets:
        raise ValueError("providers must contain at least one non-empty provider or host.")

    code_obj: object = status_code
    if isinstance(code_obj, bool) or not isinstance(code_obj, int) or not (400 <= code_obj <= 599):
        raise ValueError(f"status_code must be an integer in 400..599, got {status_code!r}")
    rate_obj: object = fail_rate
    if (
        isinstance(rate_obj, bool)
        or not isinstance(rate_obj, (int, float))
        or not math.isfinite(float(rate_obj))
        or not (0.0 <= float(rate_obj) <= 1.0)
    ):
        raise ValueError(f"fail_rate must be a finite float in [0.0, 1.0], got {fail_rate!r}")
    after_obj: object = after_calls
    if isinstance(after_obj, bool) or not isinstance(after_obj, int) or after_obj < 0:
        raise ValueError(f"after_calls must be an integer >= 0, got {after_calls!r}")

    rng = random.Random(seed)
    lock = threading.Lock()

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        if call_index < after_calls:
            return None
        prov = (interaction.llm.provider or "").lower()
        host = (urlsplit(interaction.request.url).hostname or "").lower()
        matched = prov in targets or any(t in host for t in targets)
        if not matched:
            return None
        with lock:
            should_fail = fail_rate >= 1.0 or rng.random() < float(fail_rate)
        if not should_fail:
            return None

        msg = f"Simulated outage HTTP {status_code} for provider {prov or host!r}"
        if prov == "anthropic":
            err_body: dict[str, Any] = {
                "type": "error",
                "error": {"type": "overloaded_error", "message": msg},
            }
        else:
            err_body = {
                "error": {
                    "message": msg,
                    "type": "server_error",
                    "code": status_code,
                }
            }
        headers = dict(interaction.response.headers)
        headers["content-type"] = "application/json"
        headers["retry-after"] = "1"
        return replace_response(
            interaction,
            status_code=status_code,
            body=err_body,
            headers=headers,
        )

    return _hook


def analyze_failover_resilience(
    cassette_or_path: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> FailoverReport:
    """Pair HTTP >=400 provider failures with their subsequent 2xx/3xx recovery turns."""
    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )
    interactions = cas.interactions
    n = len(interactions)
    events: list[FailoverEvent] = []
    total_overhead = 0.0
    recovered = 0
    unrecovered = 0

    for idx, inter in enumerate(interactions):
        if inter.response.status_code < 400:
            continue
        raw_lat = inter.latency_ms
        lat = raw_lat if (math.isfinite(raw_lat) and raw_lat >= 0.0) else 0.0
        total_overhead += lat
        rec_turn: int | None = None
        rec_prov: str | None = None
        for j in range(idx + 1, n):
            if interactions[j].response.status_code < 400:
                rec_turn = j
                rec_prov = interactions[j].llm.provider
                break
        if rec_turn is not None:
            recovered += 1
        else:
            unrecovered += 1
        events.append(
            FailoverEvent(
                failed_turn=idx,
                failed_provider=inter.llm.provider,
                failed_status=inter.response.status_code,
                recovered_turn=rec_turn,
                recovered_provider=rec_prov,
                overhead_ms=round(lat, 2),
            )
        )

    return FailoverReport(
        path=str(cas.path),
        total_turns=n,
        primary_failures=len(events),
        recovered_failures=recovered,
        unrecovered_failures=unrecovered,
        total_overhead_ms=round(total_overhead, 2),
        events=tuple(events),
        passed=(unrecovered == 0),
    )


def render_failover_text(report: FailoverReport) -> str:
    """Render plain-text summary of a FailoverReport."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"Failover Resilience [{badge}]: {report.path}",
        (
            f"  Turns: {report.total_turns} | Failures: {report.primary_failures} "
            f"(recovered={report.recovered_failures}, unrecovered={report.unrecovered_failures}) | "
            f"Overhead: {report.total_overhead_ms:.1f}ms"
        ),
    ]
    for ev in report.events:
        rec_s = (
            f"-> recovered @turn {ev.recovered_turn} ({ev.recovered_provider})"
            if ev.recovered_turn is not None
            else "-> UNRECOVERED"
        )
        lines.append(
            f"    - turn {ev.failed_turn} [{ev.failed_provider} HTTP {ev.failed_status}] "
            f"{rec_s} (+{ev.overhead_ms:.1f}ms)"
        )
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_failover_markdown(report: FailoverReport) -> str:
    """Render GitHub-Flavored Markdown table for a FailoverReport."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"### Failover Resilience Report ({badge}): `{_md_escape(report.path)}`",
        "",
        "| Failed Turn | Failed Provider | Status | Recovered Turn | "
        "Recovered Provider | Overhead (ms) |",
        "| ---: | --- | ---: | ---: | --- | ---: |",
    ]
    for ev in report.events:
        lines.append(
            f"| {ev.failed_turn} | `{_md_escape(ev.failed_provider)}` | {ev.failed_status} | "
            f"{ev.recovered_turn if ev.recovered_turn is not None else '-'} | "
            f"`{_md_escape(ev.recovered_provider or '-')}` | {ev.overhead_ms:.1f} |"
        )
    return "\n".join(lines)


def run_failover_cli(
    target: Path,
    *,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape failover` CLI subcommand."""
    report = analyze_failover_resilience(target, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_failover_markdown(report)
    else:
        rendered = render_failover_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report.passed else 1
