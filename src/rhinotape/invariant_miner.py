"""Corpus invariant miner generating compliance policies and pytest TapeSession assertions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd

__all__ = [
    "MinedSuiteInvariants",
    "export_mined_policy_dict",
    "mine_suite_invariants",
    "render_invariants_markdown",
    "render_invariants_text",
    "render_mined_pytest_assertions",
]


@dataclass(frozen=True)
class MinedSuiteInvariants:
    """Empirical upper bounds, allowed sets, and structural invariants mined from a corpus."""

    target: str
    cassettes_mined: int
    total_calls: int
    allowed_providers: tuple[str, ...]
    observed_models: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    all_http_2xx: bool
    all_non_empty_responses: bool
    all_valid_json_outputs: bool
    max_calls_per_cassette: int
    max_call_tokens: int
    max_cassette_tokens: int
    max_call_cost_usd: float
    max_cassette_cost_usd: float
    max_call_latency_ms: float
    headroom_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "cassettes_mined": self.cassettes_mined,
            "total_calls": self.total_calls,
            "allowed_providers": list(self.allowed_providers),
            "observed_models": list(self.observed_models),
            "allowed_tools": list(self.allowed_tools),
            "all_http_2xx": self.all_http_2xx,
            "all_non_empty_responses": self.all_non_empty_responses,
            "all_valid_json_outputs": self.all_valid_json_outputs,
            "max_calls_per_cassette": self.max_calls_per_cassette,
            "max_call_tokens": self.max_call_tokens,
            "max_cassette_tokens": self.max_cassette_tokens,
            "max_call_cost_usd": round(self.max_call_cost_usd, 6),
            "max_cassette_cost_usd": round(self.max_cassette_cost_usd, 6),
            "max_call_latency_ms": round(self.max_call_latency_ms, 2),
            "headroom_pct": self.headroom_pct,
        }


def _interaction_cost_usd(inter: Interaction) -> float:
    if inter.llm.model:
        est = estimate_cost_usd(
            inter.llm.model,
            inter.llm.usage.input_tokens,
            inter.llm.usage.output_tokens,
            cached_input_tokens=inter.llm.usage.cached_input_tokens,
        )
        if math.isfinite(est) and est > 0.0:
            return est
    fallback = inter.llm.estimated_cost_usd
    if math.isfinite(fallback) and fallback > 0.0:
        return float(fallback)
    return 0.0


def _is_valid_json_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return True


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Invariant mining target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def mine_suite_invariants(
    target: Cassette | Path | str,
    *,
    headroom_pct: float = 20.0,
    encryption_key: str | bytes | None = None,
) -> MinedSuiteInvariants:
    """Mine empirical corpus bounds, providers, tools, and response invariants."""
    hp_obj: object = headroom_pct
    if isinstance(hp_obj, bool) or not math.isfinite(headroom_pct) or headroom_pct < 0.0:
        raise ValueError("headroom_pct must be finite and >= 0.")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    providers: set[str] = set()
    models: set[str] = set()
    tools: set[str] = set()
    total_calls = 0
    all_2xx = True
    all_non_empty = True
    all_json = True

    raw_max_calls = 0
    raw_max_call_tokens = 0
    raw_max_cas_tokens = 0
    raw_max_call_cost = 0.0
    raw_max_cas_cost = 0.0
    raw_max_latency = 0.0

    for cas in cassettes:
        cas_calls = len(cas.interactions)
        raw_max_calls = max(raw_max_calls, cas_calls)
        cas_tokens = 0
        cas_cost = 0.0

        for inter in cas.interactions:
            total_calls += 1
            if inter.llm.provider and inter.llm.provider != "unknown":
                providers.add(inter.llm.provider)
            if inter.llm.model:
                models.add(inter.llm.model)
            for tc in inter.llm.tool_calls:
                tools.add(tc.name)
            for mcp_call in extract_mcp_tool_calls([inter]):
                if mcp_call.name:
                    tools.add(mcp_call.name)

            if not (200 <= inter.response.status_code < 300):
                all_2xx = False

            out_txt = inter.llm.text or ""
            if not out_txt.strip() and not inter.llm.tool_calls:
                all_non_empty = False
            if not _is_valid_json_text(out_txt):
                all_json = False

            call_toks = inter.llm.usage.total_tokens
            call_cost = _interaction_cost_usd(inter)
            call_lat = float(inter.latency_ms) if math.isfinite(inter.latency_ms) else 0.0

            cas_tokens += call_toks
            cas_cost += call_cost
            raw_max_call_tokens = max(raw_max_call_tokens, call_toks)
            raw_max_call_cost = max(raw_max_call_cost, call_cost)
            raw_max_latency = max(raw_max_latency, call_lat)

        raw_max_cas_tokens = max(raw_max_cas_tokens, cas_tokens)
        raw_max_cas_cost = max(raw_max_cas_cost, cas_cost)

    if total_calls == 0:
        all_2xx = False
        all_non_empty = False
        all_json = False

    mult = 1.0 + (headroom_pct / 100.0)
    return MinedSuiteInvariants(
        target=target_label,
        cassettes_mined=len(cassettes),
        total_calls=total_calls,
        allowed_providers=tuple(sorted(providers)),
        observed_models=tuple(sorted(models)),
        allowed_tools=tuple(sorted(tools)),
        all_http_2xx=all_2xx,
        all_non_empty_responses=all_non_empty,
        all_valid_json_outputs=all_json,
        max_calls_per_cassette=max(1, math.ceil(raw_max_calls * mult)),
        max_call_tokens=max(1, math.ceil(raw_max_call_tokens * mult)),
        max_cassette_tokens=max(1, math.ceil(raw_max_cas_tokens * mult)),
        max_call_cost_usd=round(max(0.001, raw_max_call_cost * mult), 6),
        max_cassette_cost_usd=round(max(0.001, raw_max_cas_cost * mult), 6),
        max_call_latency_ms=round(max(10.0, raw_max_latency * mult), 2),
        headroom_pct=headroom_pct,
    )


def export_mined_policy_dict(
    inv: MinedSuiteInvariants,
    *,
    name: str = "mined-regression-policy",
) -> dict[str, Any]:
    """Export mined invariants as a valid `rhinotape.policy` configuration dictionary."""
    policy: dict[str, Any] = {
        "name": name,
        "forbid_deprecated_models": False,
        "max_calls_per_cassette": inv.max_calls_per_cassette,
        "max_call_tokens": inv.max_call_tokens,
        "max_cassette_tokens": inv.max_cassette_tokens,
        "max_call_cost_usd": inv.max_call_cost_usd,
        "max_cassette_cost_usd": inv.max_cassette_cost_usd,
        "max_call_latency_ms": inv.max_call_latency_ms,
        "forbid_secrets": True,
        "forbid_insecure_http": True,
    }
    if inv.allowed_providers:
        policy["allowed_providers"] = list(inv.allowed_providers)
    return policy


def render_mined_pytest_assertions(inv: MinedSuiteInvariants) -> str:
    """Generate a Python pytest helper asserting mined TapeSession invariants."""
    lines = [
        "from __future__ import annotations",
        "",
        "from rhinotape.session import TapeSession",
        "",
        "",
        "def assert_suite_invariants(session: TapeSession) -> None:",
        '    """Auto-mined suite regression assertions."""',
    ]
    if inv.all_http_2xx:
        lines.append("    session.assert_no_errors()")
    if len(inv.allowed_providers) == 1:
        lines.append(f"    session.assert_provider({inv.allowed_providers[0]!r})")
    if inv.all_valid_json_outputs:
        lines.append("    session.assert_json_output()")
    lines.extend(
        [
            f"    session.assert_tokens_under({inv.max_cassette_tokens})",
            f"    session.assert_max_tokens_per_call({inv.max_call_tokens})",
            f"    session.assert_cost_under({inv.max_cassette_cost_usd})",
            f"    session.assert_max_cost_per_call({inv.max_call_cost_usd})",
            f"    session.assert_max_latency_ms({inv.max_call_latency_ms})",
        ]
    )
    return "\n".join(lines) + "\n"


def render_invariants_text(inv: MinedSuiteInvariants) -> str:
    """Format MinedSuiteInvariants as plain text."""
    lines = [
        f"Mined Suite Invariants: {inv.target}",
        f"  Cassettes / Calls : {inv.cassettes_mined} / {inv.total_calls}",
        f"  Headroom          : +{inv.headroom_pct:.1f}%",
        f"  Providers         : {', '.join(inv.allowed_providers) or 'none'}",
        f"  Models            : {', '.join(inv.observed_models) or 'none'}",
        f"  Tools             : {', '.join(inv.allowed_tools) or 'none'}",
        f"  HTTP 2xx Only     : {inv.all_http_2xx}",
        f"  All Valid JSON    : {inv.all_valid_json_outputs}",
        f"  Max Calls / Tape  : {inv.max_calls_per_cassette}",
        f"  Max Call Tokens   : {inv.max_call_tokens}",
        f"  Max Tape Tokens   : {inv.max_cassette_tokens}",
        f"  Max Call Cost     : ${inv.max_call_cost_usd:.6f}",
        f"  Max Tape Cost     : ${inv.max_cassette_cost_usd:.6f}",
        f"  Max Call Latency  : {inv.max_call_latency_ms:.2f} ms",
    ]
    return "\n".join(lines)


def render_invariants_markdown(inv: MinedSuiteInvariants) -> str:
    """Format MinedSuiteInvariants as Markdown."""
    lines = [
        "## Mined Suite Invariants",
        "",
        f"- **Target**: `{inv.target}`",
        f"- **Corpus**: {inv.cassettes_mined} cassette(s), {inv.total_calls} calls",
        f"- **Headroom**: `+{inv.headroom_pct:.1f}%`",
        f"- **Allowed Providers**: {', '.join(inv.allowed_providers) or 'none'}",
        f"- **Allowed Tools**: {', '.join(inv.allowed_tools) or 'none'}",
        "",
        "| Metric Ceiling | Value |",
        "| --- | ---: |",
        f"| Max Calls / Cassette | {inv.max_calls_per_cassette} |",
        f"| Max Tokens / Call | {inv.max_call_tokens} |",
        f"| Max Tokens / Cassette | {inv.max_cassette_tokens} |",
        f"| Max Cost / Call | `${inv.max_call_cost_usd:.6f}` |",
        f"| Max Cost / Cassette | `${inv.max_cassette_cost_usd:.6f}` |",
        f"| Max Call Latency | `{inv.max_call_latency_ms:.2f} ms` |",
    ]
    return "\n".join(lines)


def run_mine_invariants_cli(
    target: Path,
    *,
    headroom_pct: float = 20.0,
    output_format: str = "text",
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute invariant miner CLI and render report, policy JSON, or pytest code."""
    inv = mine_suite_invariants(target, headroom_pct=headroom_pct, encryption_key=encryption_key)
    if output_format == "json":
        rendered = json.dumps(inv.to_dict(), indent=2) + "\n"
    elif output_format == "policy-json":
        rendered = json.dumps(export_mined_policy_dict(inv), indent=2) + "\n"
    elif output_format == "pytest":
        rendered = render_mined_pytest_assertions(inv)
    elif output_format == "markdown":
        rendered = render_invariants_markdown(inv) + "\n"
    else:
        rendered = render_invariants_text(inv) + "\n"

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered.rstrip("\n"))
    return 0
