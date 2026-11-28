"""Google SRE multi-window, multi-burn-rate error-budget evaluator."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "BurnWindowAlert",
    "ErrorBudgetBurnReport",
    "evaluate_burn_rates",
    "render_burn_markdown",
    "render_burn_text",
]


@dataclass(frozen=True)
class BurnWindowAlert:
    """Confirmed SRE dual-window error-budget burn alert (`page` or `ticket`)."""

    tier: str
    severity: str
    short_window_size: int
    long_window_size: int
    short_burn_rate: float
    long_burn_rate: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize burn-window alert to a JSON-compatible dict."""
        return {
            "tier": self.tier,
            "severity": self.severity,
            "short_window_size": self.short_window_size,
            "long_window_size": self.long_window_size,
            "short_burn_rate": round(self.short_burn_rate, 4),
            "long_burn_rate": round(self.long_burn_rate, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ErrorBudgetBurnReport:
    """Aggregated error-budget consumption and SRE multi-window burn report."""

    target_slo: float
    error_budget_rate: float
    total_events: int
    bad_events: int
    observed_error_rate: float
    overall_burn_rate: float
    remaining_budget_pct: float
    alerts: list[BurnWindowAlert]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize error-budget burn report to a JSON-compatible dict."""
        return {
            "target_slo": round(self.target_slo, 6),
            "error_budget_rate": round(self.error_budget_rate, 6),
            "total_events": self.total_events,
            "bad_events": self.bad_events,
            "observed_error_rate": round(self.observed_error_rate, 6),
            "overall_burn_rate": round(self.overall_burn_rate, 4),
            "remaining_budget_pct": round(self.remaining_budget_pct, 2),
            "alerts": [a.to_dict() for a in self.alerts],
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
        raise TapeNotFoundError(f"Burn-rate target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _is_bad_event(inter: Interaction, latency_slo_ms: float | None) -> bool:
    if inter.response.status_code >= 500 or inter.response.status_code == 429:
        return True
    if isinstance(inter.response.body, Mapping):
        err = inter.response.body.get("error")
        if err is not None and (not isinstance(err, str) or bool(err.strip())):
            return True
    if latency_slo_ms is not None and inter.latency_ms > latency_slo_ms:
        return True
    return False


def evaluate_burn_rates(
    cassette: Cassette | Path | str,
    *,
    target_slo: float = 0.99,
    latency_slo_ms: float | None = None,
    fast_burn_factor: float = 14.4,
    slow_burn_factor: float = 2.0,
    short_window: int = 5,
    long_window: int = 20,
    fail_on_ticket: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> ErrorBudgetBurnReport:
    """Evaluate Google SRE dual-window fast/slow error-budget burn rates across calls."""
    if (
        isinstance(target_slo, bool)
        or not math.isfinite(target_slo)
        or not (0.5 <= target_slo < 1.0)
    ):
        raise ValueError(f"target_slo must be in [0.5, 1.0), got {target_slo!r}")
    if latency_slo_ms is not None and (
        isinstance(latency_slo_ms, bool)
        or not math.isfinite(latency_slo_ms)
        or latency_slo_ms <= 0.0
    ):
        raise ValueError(f"latency_slo_ms must be a finite positive number, got {latency_slo_ms!r}")
    if (
        isinstance(fast_burn_factor, bool)
        or not math.isfinite(fast_burn_factor)
        or fast_burn_factor <= 0.0
    ):
        raise ValueError(f"fast_burn_factor must be > 0.0, got {fast_burn_factor!r}")
    if (
        isinstance(slow_burn_factor, bool)
        or not math.isfinite(slow_burn_factor)
        or slow_burn_factor <= 0.0
        or slow_burn_factor > fast_burn_factor
    ):
        raise ValueError(
            f"slow_burn_factor must be in (0.0, fast_burn_factor={fast_burn_factor}], "
            f"got {slow_burn_factor!r}"
        )
    if isinstance(short_window, bool) or short_window < 1:
        raise ValueError(f"short_window must be >= 1, got {short_window!r}")
    if isinstance(long_window, bool) or long_window < short_window:
        raise ValueError(f"long_window ({long_window}) must be >= short_window ({short_window}).")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    outcomes: list[bool] = []
    for item in cassettes:
        for inter in item.interactions:
            outcomes.append(_is_bad_event(inter, latency_slo_ms))

    total_events = len(outcomes)
    bad_events = sum(1 for x in outcomes if x)
    error_budget_rate = 1.0 - target_slo
    observed_error_rate = bad_events / total_events if total_events > 0 else 0.0
    overall_burn_rate = observed_error_rate / error_budget_rate
    remaining_budget_pct = max(0.0, 100.0 * (1.0 - overall_burn_rate))

    alerts: list[BurnWindowAlert] = []
    if total_events > 0:
        short_n = min(total_events, short_window)
        long_n = min(total_events, long_window)
        short_slice = outcomes[-short_n:]
        long_slice = outcomes[-long_n:]
        short_burn = (sum(1 for x in short_slice if x) / short_n) / error_budget_rate
        long_burn = (sum(1 for x in long_slice if x) / long_n) / error_budget_rate

        if short_burn >= fast_burn_factor and long_burn >= fast_burn_factor:
            alerts.append(
                BurnWindowAlert(
                    tier="fast_burn",
                    severity="page",
                    short_window_size=short_n,
                    long_window_size=long_n,
                    short_burn_rate=short_burn,
                    long_burn_rate=long_burn,
                    detail=(
                        f"PAGE: dual-window burn {short_burn:.1f}x / {long_burn:.1f}x >= "
                        f"fast threshold {fast_burn_factor:.1f}x."
                    ),
                )
            )
        elif short_burn >= slow_burn_factor and long_burn >= slow_burn_factor:
            alerts.append(
                BurnWindowAlert(
                    tier="slow_burn",
                    severity="ticket",
                    short_window_size=short_n,
                    long_window_size=long_n,
                    short_burn_rate=short_burn,
                    long_burn_rate=long_burn,
                    detail=(
                        f"TICKET: sustained burn {short_burn:.1f}x / {long_burn:.1f}x >= "
                        f"slow threshold {slow_burn_factor:.1f}x."
                    ),
                )
            )

    if warn_only:
        passed = True
    elif fail_on_ticket:
        passed = len(alerts) == 0
    else:
        passed = not any(a.severity == "page" for a in alerts)

    return ErrorBudgetBurnReport(
        target_slo=target_slo,
        error_budget_rate=error_budget_rate,
        total_events=total_events,
        bad_events=bad_events,
        observed_error_rate=observed_error_rate,
        overall_burn_rate=overall_burn_rate,
        remaining_budget_pct=remaining_budget_pct,
        alerts=alerts,
        passed=passed,
    )


def render_burn_text(report: ErrorBudgetBurnReport) -> str:
    """Format ErrorBudgetBurnReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"SRE Multi-Window Error-Budget Burn Audit: {status}",
        f"  Target SLO        : {report.target_slo:.4%}",
        f"  Events (Bad/Total): {report.bad_events} / {report.total_events} "
        f"({report.observed_error_rate:.2%})",
        f"  Overall Burn Rate : {report.overall_burn_rate:.2f}x "
        f"(budget left: {report.remaining_budget_pct:.1f}%)",
    ]
    for alert in report.alerts:
        lines.append(
            f"  - [{alert.severity.upper()}/{alert.tier}] windows={alert.short_window_size}/"
            f"{alert.long_window_size}: {alert.detail}"
        )
    return "\n".join(lines)


def render_burn_markdown(report: ErrorBudgetBurnReport) -> str:
    """Format ErrorBudgetBurnReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## SRE Multi-Window Error-Budget Burn Audit: `{status}`",
        "",
        f"- **Target SLO**: {report.target_slo:.4%} (error budget: {report.error_budget_rate:.4%})",
        f"- **Bad / Total Events**: {report.bad_events} / {report.total_events} "
        f"({report.observed_error_rate:.2%})",
        f"- **Overall Burn Rate**: {report.overall_burn_rate:.2f}x",
        f"- **Remaining Budget**: {report.remaining_budget_pct:.1f}%",
    ]
    if report.alerts:
        lines.extend(
            [
                "",
                "| Tier | Severity | Short/Long Window | Short/Long Burn | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for a in report.alerts:
            lines.append(
                f"| `{a.tier}` | `{a.severity}` | {a.short_window_size}/{a.long_window_size} | "
                f"{a.short_burn_rate:.1f}x / {a.long_burn_rate:.1f}x | {a.detail} |"
            )
    return "\n".join(lines)


def run_burn_rate_cli(
    target: Path,
    *,
    target_slo: float = 0.99,
    latency_slo_ms: float | None = None,
    fast_burn_factor: float = 14.4,
    slow_burn_factor: float = 2.0,
    short_window: int = 5,
    long_window: int = 20,
    fail_on_ticket: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run Google SRE multi-window error-budget burn-rate audit via CLI."""
    try:
        report = evaluate_burn_rates(
            target,
            target_slo=target_slo,
            latency_slo_ms=latency_slo_ms,
            fast_burn_factor=fast_burn_factor,
            slow_burn_factor=slow_burn_factor,
            short_window=short_window,
            long_window=long_window,
            fail_on_ticket=fail_on_ticket,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_burn_markdown(report)
    else:
        rendered = render_burn_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
