"""Client retry-storm amplification, non-retryable 4xx, and idempotency key auditor."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "RetryAnomaly",
    "RetryAuditReport",
    "audit_retry_behavior",
    "render_retry_audit_markdown",
    "render_retry_audit_text",
]

_NON_RETRYABLE_4XX = frozenset({400, 401, 403, 404, 422})


@dataclass(frozen=True)
class RetryAnomaly:
    """Single abnormal retry loop, wasted 4xx retry, or missing idempotency key finding."""

    rule_id: str
    cassette: str
    turn_index: int
    status_code: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "cassette": self.cassette,
            "turn_index": self.turn_index,
            "status_code": self.status_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RetryAuditReport:
    """Aggregate retry amplification factor and retry-hygiene anomaly report."""

    target: str
    total_requests: int
    logical_requests: int
    retry_attempts: int
    amplification_factor: float
    anomalies: tuple[RetryAnomaly, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_requests": self.total_requests,
            "logical_requests": self.logical_requests,
            "retry_attempts": self.retry_attempts,
            "amplification_factor": round(self.amplification_factor, 4),
            "anomaly_count": len(self.anomalies),
            "anomalies": [a.to_dict() for a in self.anomalies],
            "passed": self.passed,
        }


def _has_idempotency_marker(inter: Interaction) -> bool:
    lower_keys = {str(k).strip().lower() for k in inter.request.headers}
    return "idempotency-key" in lower_keys or "x-stainless-retry-count" in lower_keys


def _chain_key(inter: Interaction) -> tuple[str, str, str]:
    return (
        inter.request.method.upper(),
        inter.request.url,
        inter.request.fingerprint,
    )


def _flush_chain(
    cas_name: str,
    chain: list[tuple[int, Interaction]],
    *,
    require_idempotency_key: bool,
    anomalies: list[RetryAnomaly],
) -> tuple[int, int]:
    """Process one logical call chain and return `(logical_increment, retry_increment)`."""
    if not chain:
        return (0, 0)
    k = len(chain)
    retries = k - 1
    first_idx, first_inter = chain[0]
    is_post = first_inter.request.method.upper() == "POST"

    if k > 1:
        for pos in range(k - 1):
            prev_idx, prev_inter = chain[pos]
            prev_code = prev_inter.response.status_code
            if prev_code in _NON_RETRYABLE_4XX:
                next_idx, next_inter = chain[pos + 1]
                anomalies.append(
                    RetryAnomaly(
                        rule_id="RTY001",
                        cassette=cas_name,
                        turn_index=next_idx,
                        status_code=prev_code,
                        detail=(
                            f"Client retried non-retryable deterministic HTTP {prev_code} "
                            f"(origin turn {prev_idx}, retry status "
                            f"{next_inter.response.status_code})."
                        ),
                    )
                )

        if retries > 3:
            last_idx, last_inter = chain[-1]
            anomalies.append(
                RetryAnomaly(
                    rule_id="RTY002",
                    cassette=cas_name,
                    turn_index=last_idx,
                    status_code=last_inter.response.status_code,
                    detail=f"Single logical call suffered {retries} consecutive retries (> 3).",
                )
            )

        if is_post and not any(_has_idempotency_marker(inter) for _, inter in chain):
            second_idx, second_inter = chain[1]
            anomalies.append(
                RetryAnomaly(
                    rule_id="RTY003",
                    cassette=cas_name,
                    turn_index=second_idx,
                    status_code=second_inter.response.status_code,
                    detail="Retried POST request lacks an Idempotency-Key header.",
                )
            )

        last_idx, last_inter = chain[-1]
        if last_inter.response.status_code >= 400:
            anomalies.append(
                RetryAnomaly(
                    rule_id="RTY004",
                    cassette=cas_name,
                    turn_index=last_idx,
                    status_code=last_inter.response.status_code,
                    detail=(
                        f"Retry chain exhausted and ended on HTTP "
                        f"{last_inter.response.status_code}."
                    ),
                )
            )
    elif require_idempotency_key and is_post and not _has_idempotency_marker(first_inter):
        anomalies.append(
            RetryAnomaly(
                rule_id="RTY003",
                cassette=cas_name,
                turn_index=first_idx,
                status_code=first_inter.response.status_code,
                detail="POST request lacks required Idempotency-Key header.",
            )
        )

    return (1, retries)


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Retry audit target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def audit_retry_behavior(
    target: Cassette | Path | str,
    *,
    max_amplification: float = 1.5,
    require_idempotency_key: bool = False,
    encryption_key: str | bytes | None = None,
) -> RetryAuditReport:
    """Audit retry storms, non-retryable 4xx loops, idempotency headers, and unrecovered chains."""
    amp_obj: object = max_amplification
    if isinstance(amp_obj, bool) or not math.isfinite(max_amplification) or max_amplification < 1.0:
        raise ValueError("max_amplification must be finite and >= 1.0.")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    total_requests = 0
    logical_requests = 0
    retry_attempts = 0
    anomalies: list[RetryAnomaly] = []
    worst_retry_cas = ""
    worst_retry_idx = 0
    worst_retry_status = 0
    worst_chain_retries = 0

    for cas in cassettes:
        cas_name = cas.path.name
        chain: list[tuple[int, Interaction]] = []
        for idx, inter in enumerate(cas.interactions):
            total_requests += 1
            if (
                chain
                and _chain_key(chain[-1][1]) == _chain_key(inter)
                and chain[-1][1].response.status_code >= 400
            ):
                chain.append((idx, inter))
            else:
                if len(chain) - 1 > worst_chain_retries:
                    worst_chain_retries = len(chain) - 1
                    worst_retry_cas = cas_name
                    worst_retry_idx = chain[-1][0]
                    worst_retry_status = chain[-1][1].response.status_code
                log_inc, rty_inc = _flush_chain(
                    cas_name,
                    chain,
                    require_idempotency_key=require_idempotency_key,
                    anomalies=anomalies,
                )
                logical_requests += log_inc
                retry_attempts += rty_inc
                chain = [(idx, inter)]
        if chain:
            if len(chain) - 1 > worst_chain_retries:
                worst_chain_retries = len(chain) - 1
                worst_retry_cas = cas_name
                worst_retry_idx = chain[-1][0]
                worst_retry_status = chain[-1][1].response.status_code
            log_inc, rty_inc = _flush_chain(
                cas_name,
                chain,
                require_idempotency_key=require_idempotency_key,
                anomalies=anomalies,
            )
            logical_requests += log_inc
            retry_attempts += rty_inc

    amplification_factor = (total_requests / logical_requests) if logical_requests > 0 else 1.0
    if amplification_factor > max_amplification and not any(
        a.rule_id == "RTY002" for a in anomalies
    ):
        anomalies.append(
            RetryAnomaly(
                rule_id="RTY002",
                cassette=worst_retry_cas,
                turn_index=worst_retry_idx,
                status_code=worst_retry_status,
                detail=(
                    f"Retry amplification factor {amplification_factor:.2f}x exceeds "
                    f"max_amplification={max_amplification:.2f}x."
                ),
            )
        )

    return RetryAuditReport(
        target=target_label,
        total_requests=total_requests,
        logical_requests=logical_requests,
        retry_attempts=retry_attempts,
        amplification_factor=amplification_factor,
        anomalies=tuple(anomalies),
        passed=not anomalies,
    )


def render_retry_audit_text(report: RetryAuditReport) -> str:
    """Format RetryAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Retry & Idempotency Audit: {status}",
        f"  Target        : {report.target}",
        f"  Total Requests: {report.total_requests} ({report.logical_requests} logical)",
        f"  Retries       : {report.retry_attempts} ({report.amplification_factor:.2f}x)",
        f"  Anomalies     : {len(report.anomalies)}",
    ]
    for a in report.anomalies:
        lines.append(
            f"  - [{a.rule_id}] {a.cassette}[{a.turn_index}] (HTTP {a.status_code}): {a.detail}"
        )
    return "\n".join(lines)


def render_retry_audit_markdown(report: RetryAuditReport) -> str:
    """Format RetryAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Retry & Idempotency Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Requests**: {report.total_requests} total / {report.logical_requests} logical",
        f"- **Retry Attempts**: {report.retry_attempts}",
        f"- **Amplification Factor**: `{report.amplification_factor:.2f}x`",
    ]
    if report.anomalies:
        lines.extend(
            [
                "",
                "| Rule | Location | Status | Detail |",
                "| --- | --- | ---: | --- |",
            ]
        )
        for a in report.anomalies:
            lines.append(
                f"| `{a.rule_id}` | `{a.cassette}[{a.turn_index}]` | {a.status_code} | {a.detail} |"
            )
    return "\n".join(lines)


def run_retry_audit_cli(
    target: Path,
    *,
    max_amplification: float = 1.5,
    require_idempotency_key: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute client retry-storm and idempotency audit from CLI."""
    report = audit_retry_behavior(
        target,
        max_amplification=max_amplification,
        require_idempotency_key=require_idempotency_key,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_retry_audit_markdown(report)
    else:
        rendered = render_retry_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
