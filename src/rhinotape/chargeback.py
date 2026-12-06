"""Multi-tenant FinOps cost attribution, cache savings, and CSV/Markdown showback ledger."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import ModelPrice, estimate_cache_savings_usd, estimate_cost_usd

__all__ = [
    "ChargebackReport",
    "TenantChargebackRow",
    "build_chargeback_report",
    "render_chargeback_csv",
    "render_chargeback_markdown",
    "render_chargeback_text",
]

_HEADER_KEYS = (
    "x-tenant-id",
    "x-team",
    "x-cost-center",
    "openai-project",
    "openai-organization",
)
_META_KEYS = ("tenant_id", "tenant", "team", "cost_center")


@dataclass(frozen=True)
class TenantChargebackRow:
    """Spend, token breakdown, cache savings, and budget compliance for a single tenant."""

    tenant: str
    calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    gross_cost_usd: float
    cache_savings_usd: float
    cost_share_pct: float
    budget_usd: float | None
    budget_exceeded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant": self.tenant,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "gross_cost_usd": round(self.gross_cost_usd, 8),
            "cache_savings_usd": round(self.cache_savings_usd, 8),
            "cost_share_pct": round(self.cost_share_pct, 2),
            "budget_usd": None if self.budget_usd is None else round(self.budget_usd, 6),
            "budget_exceeded": self.budget_exceeded,
        }


@dataclass(frozen=True)
class ChargebackReport:
    """Multi-tenant LLM spend showback and budget compliance report."""

    target: str
    total_calls: int
    total_cost_usd: float
    total_cache_savings_usd: float
    unattributed_cost_usd: float
    unattributed_share_pct: float
    tenants: tuple[TenantChargebackRow, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_calls": self.total_calls,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "total_cache_savings_usd": round(self.total_cache_savings_usd, 8),
            "unattributed_cost_usd": round(self.unattributed_cost_usd, 8),
            "unattributed_share_pct": round(self.unattributed_share_pct, 2),
            "tenants": [t.to_dict() for t in self.tenants],
            "passed": self.passed,
        }


@dataclass
class _TenantBucket:
    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    gross_cost_usd: float = 0.0
    cache_savings_usd: float = 0.0


def _valid_label(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s.startswith("[REDACTED") or s == "***":
        return None
    return s


def _resolve_tenant(inter: Interaction, cas_metadata: Mapping[str, Any]) -> str:
    lower_hdrs = {str(k).strip().lower(): v for k, v in inter.request.headers.items()}
    for hk in _HEADER_KEYS:
        lbl = _valid_label(lower_hdrs.get(hk))
        if lbl is not None:
            return lbl

    body = inter.request.body
    if isinstance(body, Mapping):
        body_meta = body.get("metadata")
        if isinstance(body_meta, Mapping):
            for mk in _META_KEYS:
                lbl = _valid_label(body_meta.get(mk))
                if lbl is not None:
                    return lbl
        user_lbl = _valid_label(body.get("user"))
        if user_lbl is not None:
            return user_lbl

    for mk in _META_KEYS:
        lbl = _valid_label(cas_metadata.get(mk))
        if lbl is not None:
            return lbl

    return "unattributed"


def _interaction_cost_and_savings(
    inter: Interaction,
    custom_pricing: dict[str, ModelPrice] | None = None,
) -> tuple[float, float]:
    usage = inter.llm.usage
    rec_cost = inter.llm.estimated_cost_usd
    cost = (
        float(rec_cost)
        if (custom_pricing is None and math.isfinite(rec_cost) and rec_cost > 0.0)
        else 0.0
    )
    savings = 0.0
    if inter.llm.model:
        if cost <= 0.0 and (
            custom_pricing is not None or usage.input_tokens > 0 or usage.output_tokens > 0
        ):
            est = estimate_cost_usd(
                inter.llm.model,
                usage.input_tokens,
                usage.output_tokens,
                custom_pricing=custom_pricing,
                cached_input_tokens=usage.cached_input_tokens,
                cache_creation_tokens=usage.cache_creation_tokens,
            )
            if math.isfinite(est) and est > 0.0:
                cost = est
        if usage.cached_input_tokens > 0 or usage.cache_creation_tokens > 0:
            sav = estimate_cache_savings_usd(
                inter.llm.model,
                usage.input_tokens,
                usage.output_tokens,
                custom_pricing=custom_pricing,
                cached_input_tokens=usage.cached_input_tokens,
                cache_creation_tokens=usage.cache_creation_tokens,
            )
            if math.isfinite(sav):
                savings = sav
    return (cost, savings)


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Chargeback target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def build_chargeback_report(
    target: Cassette | Path | str,
    *,
    budgets: Mapping[str, float] | None = None,
    forbid_unattributed: bool = False,
    custom_pricing: Mapping[str, ModelPrice] | None = None,
    encryption_key: str | bytes | None = None,
) -> ChargebackReport:
    """Aggregate LLM spend and cache savings per attributed tenant and check USD budgets."""
    pricing_dict: dict[str, ModelPrice] | None = (
        dict(custom_pricing) if custom_pricing is not None else None
    )
    norm_budgets: dict[str, float] = {}
    if budgets is not None:
        for k, v in budgets.items():
            v_obj: object = v
            if isinstance(v_obj, bool) or not math.isfinite(v) or v < 0.0:
                raise ValueError(f"Budget for tenant {k!r} must be finite and >= 0.")
            norm_budgets[str(k).strip()] = float(v)

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    buckets: dict[str, _TenantBucket] = defaultdict(_TenantBucket)
    total_calls = 0
    total_cost = 0.0
    total_savings = 0.0
    unattributed_calls = 0
    unattributed_cost = 0.0

    for cas in cassettes:
        for inter in cas.interactions:
            total_calls += 1
            tenant = _resolve_tenant(inter, cas.metadata)
            cost, savings = _interaction_cost_and_savings(inter, pricing_dict)

            b = buckets[tenant]
            b.calls += 1
            b.input_tokens += inter.llm.usage.input_tokens
            b.cached_input_tokens += inter.llm.usage.cached_input_tokens
            b.output_tokens += inter.llm.usage.output_tokens
            b.gross_cost_usd += cost
            b.cache_savings_usd += savings

            total_cost += cost
            total_savings += savings
            if tenant == "unattributed":
                unattributed_calls += 1
                unattributed_cost += cost

    rows: list[TenantChargebackRow] = []
    for tenant, b in sorted(buckets.items(), key=lambda kv: (-kv[1].gross_cost_usd, kv[0])):
        share = ((b.gross_cost_usd / total_cost) * 100.0) if total_cost > 0.0 else 0.0
        cap = norm_budgets.get(tenant)
        exceeded = (cap is not None) and (b.gross_cost_usd > cap)
        rows.append(
            TenantChargebackRow(
                tenant=tenant,
                calls=b.calls,
                input_tokens=b.input_tokens,
                cached_input_tokens=b.cached_input_tokens,
                output_tokens=b.output_tokens,
                gross_cost_usd=b.gross_cost_usd,
                cache_savings_usd=b.cache_savings_usd,
                cost_share_pct=share,
                budget_usd=cap,
                budget_exceeded=exceeded,
            )
        )

    unattr_share = ((unattributed_cost / total_cost) * 100.0) if total_cost > 0.0 else 0.0
    passed = (not any(r.budget_exceeded for r in rows)) and (
        not forbid_unattributed or unattributed_calls == 0
    )

    return ChargebackReport(
        target=target_label,
        total_calls=total_calls,
        total_cost_usd=total_cost,
        total_cache_savings_usd=total_savings,
        unattributed_cost_usd=unattributed_cost,
        unattributed_share_pct=unattr_share,
        tenants=tuple(rows),
        passed=passed,
    )


def render_chargeback_csv(report: ChargebackReport) -> str:
    """Format ChargebackReport as a standard UTF-8 CSV ledger with LF newlines."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "tenant",
            "calls",
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "gross_cost_usd",
            "cache_savings_usd",
            "cost_share_pct",
            "budget_usd",
            "budget_exceeded",
        ]
    )
    for r in report.tenants:
        writer.writerow(
            [
                r.tenant,
                r.calls,
                r.input_tokens,
                r.cached_input_tokens,
                r.output_tokens,
                f"{r.gross_cost_usd:.8f}",
                f"{r.cache_savings_usd:.8f}",
                f"{r.cost_share_pct:.2f}",
                "" if r.budget_usd is None else f"{r.budget_usd:.6f}",
                "true" if r.budget_exceeded else "false",
            ]
        )
    return buf.getvalue()


def render_chargeback_text(report: ChargebackReport) -> str:
    """Format ChargebackReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Multi-Tenant FinOps Chargeback: {status}",
        f"  Target        : {report.target}",
        f"  Total Calls   : {report.total_calls}",
        f"  Total Cost    : ${report.total_cost_usd:.6f}",
        f"  Cache Savings : ${report.total_cache_savings_usd:.6f}",
        (
            f"  Unattributed  : ${report.unattributed_cost_usd:.6f} "
            f"({report.unattributed_share_pct:.1f}%)"
        ),
    ]
    for r in report.tenants:
        b_note = (
            f" / budget ${r.budget_usd:.4f} ({'EXCEEDED' if r.budget_exceeded else 'OK'})"
            if r.budget_usd is not None
            else ""
        )
        lines.append(
            f"  - {r.tenant}: {r.calls} calls | ${r.gross_cost_usd:.6f} "
            f"({r.cost_share_pct:.1f}%) | saved ${r.cache_savings_usd:.6f}{b_note}"
        )
    return "\n".join(lines)


def render_chargeback_markdown(report: ChargebackReport) -> str:
    """Format ChargebackReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Multi-Tenant FinOps Chargeback: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Total Calls**: {report.total_calls}",
        f"- **Total Spend**: `${report.total_cost_usd:.6f}`",
        f"- **Cache Savings**: `${report.total_cache_savings_usd:.6f}`",
        "",
        "| Tenant | Calls | In / Cached | Out | Cost (USD) | Saved | Share | Budget Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in report.tenants:
        b_str = (
            ("EXCEEDED" if r.budget_exceeded else "OK") + f" (${r.budget_usd:.4f})"
            if r.budget_usd is not None
            else "-"
        )
        lines.append(
            f"| `{r.tenant}` | {r.calls} | {r.input_tokens}/{r.cached_input_tokens} | "
            f"{r.output_tokens} | `${r.gross_cost_usd:.6f}` | `${r.cache_savings_usd:.6f}` | "
            f"{r.cost_share_pct:.1f}% | {b_str} |"
        )
    return "\n".join(lines)


def _parse_budget_specs(specs: Sequence[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --budget {spec!r}; expected TENANT=USD.")
        tenant, raw_usd = spec.split("=", 1)
        parsed[tenant.strip()] = float(raw_usd.strip())
    return parsed


def run_chargeback_cli(
    target: Path,
    *,
    budget_specs: Sequence[str] = (),
    forbid_unattributed: bool = False,
    warn_only: bool = False,
    output_format: str = "text",
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute multi-tenant FinOps chargeback analysis via CLI."""
    budgets = _parse_budget_specs(budget_specs) if budget_specs else None
    report = build_chargeback_report(
        target,
        budgets=budgets,
        forbid_unattributed=forbid_unattributed,
        encryption_key=encryption_key,
    )
    if output_format == "json":
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif output_format == "csv":
        rendered = render_chargeback_csv(report)
    elif output_format == "markdown":
        rendered = render_chargeback_markdown(report) + "\n"
    else:
        rendered = render_chargeback_text(report) + "\n"

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered.rstrip("\n"))

    return 0 if (report.passed or warn_only) else 1
