"""SOC2, NIST AI RMF, and EU AI Act compliance audit dossier & Model BOM generator."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.guardrails import scan_guardrails
from rhinotape.lineage import verify_cassette_lineage
from rhinotape.mcp_audit import audit_mcp_security
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import get_deprecation_notice
from rhinotape.prompt_shield import scan_prompt_shield
from rhinotape.scrubbing import BUILTIN_SECRET_PATTERNS, resolve_pii_patterns

__all__ = [
    "ComplianceControlResult",
    "ComplianceDossier",
    "ModelBOMEntry",
    "generate_compliance_dossier",
    "render_compliance_markdown",
    "render_compliance_text",
]


@dataclass(frozen=True)
class ModelBOMEntry:
    """Recorded AI model inventory item inside a Model Bill of Materials (BOM)."""

    provider: str
    model: str
    calls: int
    total_tokens: int
    cost_usd: float
    deprecated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "calls": self.calls,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "deprecated": self.deprecated,
        }


@dataclass(frozen=True)
class ComplianceControlResult:
    """Outcome of a single governance or security compliance control check."""

    control_id: str
    title: str
    framework_refs: tuple[str, ...]
    status: str  # "pass" | "warn" | "fail"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_id": self.control_id,
            "title": self.title,
            "framework_refs": list(self.framework_refs),
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ComplianceDossier:
    """Comprehensive governance dossier mapping cassette telemetry to audit controls."""

    target: str
    generated_at: str
    cassettes_audited: int
    evidence_sha256: str
    model_bom: tuple[ModelBOMEntry, ...]
    controls: tuple[ComplianceControlResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "generated_at": self.generated_at,
            "cassettes_audited": self.cassettes_audited,
            "evidence_sha256": self.evidence_sha256,
            "model_bom": [m.to_dict() for m in self.model_bom],
            "controls": [c.to_dict() for c in self.controls],
            "passed": self.passed,
        }


def _iter_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node:
            yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _iter_strings(v)
    elif isinstance(node, (list, tuple)):
        for elem in node:
            yield from _iter_strings(elem)


def _scan_interactions_regex(
    interactions: list[Interaction],
    patterns: list[Any],
) -> int:
    hits = 0
    for inter in interactions:
        texts: list[str] = [
            inter.request.url,
            *inter.request.headers.values(),
            *inter.response.headers.values(),
        ]
        texts.extend(_iter_strings(inter.request.body))
        texts.extend(_iter_strings(inter.response.body))
        if inter.response.stream_chunks is not None:
            texts.extend(inter.response.stream_chunks)
        for txt in texts:
            for pat in patterns:
                if pat.search(txt):
                    hits += 1
                    break
    return hits


def generate_compliance_dossier(
    target: Cassette | Path | str,
    *,
    require_signed: bool = False,
    encryption_key: str | None = None,
) -> ComplianceDossier:
    """Audit cassettes across SOC2, NIST AI RMF, and EU AI Act controls with Model BOM."""
    if isinstance(target, Cassette):
        label = str(target.path)
        cassettes = [target]
    else:
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        label = str(path)
        if path.is_file():
            cassettes = [Cassette.load(path, encryption_key=encryption_key)]
        else:
            files = sorted(iter_cassette_files(path))
            if not files:
                raise TapeNotFoundError(f"No cassette files found under {path}")
            cassettes = [Cassette.load(fp, encryption_key=encryption_key) for fp in files]

    evidence_pairs = sorted((str(c.path), c.content_hash()) for c in cassettes)
    evidence_sha = hashlib.sha256(
        json.dumps(evidence_pairs, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    all_inters = [inter for cas in cassettes for inter in cas.interactions]
    bom_acc: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "tokens": 0, "cost": 0.0}
    )
    for inter in all_inters:
        prov = inter.llm.provider or "unknown"
        mod = inter.llm.model or "unknown"
        bucket = bom_acc[(prov, mod)]
        bucket["calls"] += 1
        bucket["tokens"] += inter.llm.usage.total_tokens
        bucket["cost"] += inter.llm.estimated_cost_usd

    model_bom = tuple(
        ModelBOMEntry(
            provider=prov,
            model=mod,
            calls=int(vals["calls"]),
            total_tokens=int(vals["tokens"]),
            cost_usd=round(float(vals["cost"]), 8),
            deprecated=get_deprecation_notice(None if mod == "unknown" else mod) is not None,
        )
        for (prov, mod), vals in sorted(bom_acc.items())
    )

    pii_hits = _scan_interactions_regex(all_inters, list(resolve_pii_patterns("all")))
    ctrl_pii = ComplianceControlResult(
        control_id="CTRL-PII-01",
        title="PII Redaction & Data Minimization",
        framework_refs=("SOC2-CC6.1", "EU-AI-ACT-Art.10", "NIST-AI-RMF-MANAGE-2"),
        status="pass" if pii_hits == 0 else "fail",
        detail=(
            "Zero unredacted PII matches across audited cassettes."
            if pii_hits == 0
            else f"Detected {pii_hits} unredacted PII occurrence(s)."
        ),
    )

    sec_hits = _scan_interactions_regex(all_inters, [p for _, p in BUILTIN_SECRET_PATTERNS])
    ctrl_sec = ComplianceControlResult(
        control_id="CTRL-SEC-02",
        title="Credential & API Secret Hygiene",
        framework_refs=("SOC2-CC6.6", "NIST-AI-RMF-GOVERN-1"),
        status="pass" if sec_hits == 0 else "fail",
        detail=(
            "Zero unredacted credentials detected."
            if sec_hits == 0
            else f"Detected {sec_hits} exposed API secret(s)."
        ),
    )

    inj_hits = sum(
        len(scan_prompt_shield(cas).findings) + len(audit_mcp_security(cas).findings)
        for cas in cassettes
    )
    ctrl_inj = ComplianceControlResult(
        control_id="CTRL-SEC-03",
        title="Prompt-Injection & MCP Tool Shield",
        framework_refs=("EU-AI-ACT-Art.15", "NIST-AI-RMF-MEASURE-2"),
        status="pass" if inj_hits == 0 else "fail",
        detail=(
            "No inbound injection or MCP poisoning findings."
            if inj_hits == 0
            else f"Detected {inj_hits} prompt-injection or MCP security finding(s)."
        ),
    )

    guard_hits = sum(len(scan_guardrails(cas).findings) for cas in cassettes)
    ctrl_safe = ComplianceControlResult(
        control_id="CTRL-SAFE-04",
        title="Output Safety & Content Guardrails",
        framework_refs=("EU-AI-ACT-Art.9", "NIST-AI-RMF-MANAGE-1"),
        status="pass" if guard_hits == 0 else "fail",
        detail=(
            "All model outputs and tool arguments passed guardrail scan."
            if guard_hits == 0
            else f"Detected {guard_hits} output guardrail violation(s)."
        ),
    )

    dep_models = [m.model for m in model_bom if m.deprecated]
    ctrl_gov = ComplianceControlResult(
        control_id="CTRL-GOV-05",
        title="AI Model Inventory & Lifecycle Governance",
        framework_refs=("EU-AI-ACT-Art.11", "NIST-AI-RMF-MAP-1"),
        status="pass" if not dep_models else "warn",
        detail=(
            f"Inventoried {len(model_bom)} active model entry/entries."
            if not dep_models
            else f"Deprecated model(s) referenced: {', '.join(dep_models)}."
        ),
    )

    err_calls = sum(1 for inter in all_inters if inter.response.status_code >= 400)
    err_rate = (err_calls / len(all_inters)) if all_inters else 0.0
    if err_calls == 0:
        rel_status, rel_detail = "pass", "0% HTTP error rate across audited interactions."
    elif err_rate <= 0.10:
        rel_status, rel_detail = "warn", f"Minor HTTP error rate: {err_rate:.1%}."
    else:
        rel_status, rel_detail = "fail", f"Excessive HTTP error rate: {err_rate:.1%} (>10%)."
    ctrl_rel = ComplianceControlResult(
        control_id="CTRL-REL-06",
        title="Operational Robustness & Error Budget",
        framework_refs=("SOC2-CC7.1", "EU-AI-ACT-Art.15"),
        status=rel_status,
        detail=rel_detail,
    )

    unsigned_count = sum(1 for cas in cassettes if not cas.metadata.get("signature"))
    bad_lineage = sum(
        1
        for cas in cassettes
        if not verify_cassette_lineage(cas, require_lineage=False).chain_valid
    )
    if bad_lineage > 0:
        tr_status = "fail"
        tr_detail = f"{bad_lineage} cassette(s) failed provenance chain integrity."
    elif require_signed and unsigned_count > 0:
        tr_status = "fail"
        tr_detail = f"{unsigned_count} cassette(s) lack HMAC-SHA256 signature."
    elif unsigned_count > 0:
        tr_status = "warn"
        tr_detail = f"{unsigned_count} cassette(s) unsigned (lineage integrity valid)."
    else:
        tr_status = "pass"
        tr_detail = "All cassettes signed and provenance chains intact."
    ctrl_trace = ComplianceControlResult(
        control_id="CTRL-TRACE-07",
        title="Audit Trail, Signing & Cryptographic Provenance",
        framework_refs=("SOC2-CC7.2", "EU-AI-ACT-Art.12"),
        status=tr_status,
        detail=tr_detail,
    )

    controls = (
        ctrl_pii,
        ctrl_sec,
        ctrl_inj,
        ctrl_safe,
        ctrl_gov,
        ctrl_rel,
        ctrl_trace,
    )
    passed = all(c.status != "fail" for c in controls)
    gen_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    return ComplianceDossier(
        target=label,
        generated_at=gen_at,
        cassettes_audited=len(cassettes),
        evidence_sha256=evidence_sha,
        model_bom=model_bom,
        controls=controls,
        passed=passed,
    )


def render_compliance_text(dossier: ComplianceDossier) -> str:
    """Render concise plain-text compliance audit dossier and Model BOM."""
    status = "PASS" if dossier.passed else "FAIL"
    lines = [
        f"Compliance Audit Dossier [{status}]: {dossier.target}",
        f"Generated: {dossier.generated_at} | Cassettes: {dossier.cassettes_audited} | "
        f"Evidence SHA-256: {dossier.evidence_sha256[:16]}...",
        "Controls:",
    ]
    for c in dossier.controls:
        refs = ",".join(c.framework_refs)
        lines.append(f"  [{c.status.upper():4s}] {c.control_id} {c.title} ({refs}): {c.detail}")
    lines.append("Model BOM:")
    for m in dossier.model_bom:
        lines.append(
            f"  - {m.provider}/{m.model}: calls={m.calls}, tokens={m.total_tokens}, "
            f"cost=${m.cost_usd:.6f}, deprecated={m.deprecated}"
        )
    return "\n".join(lines) + "\n"


def render_compliance_markdown(dossier: ComplianceDossier) -> str:
    """Render GFM Markdown SOC2 / EU AI Act / NIST AI RMF compliance dossier."""
    status = "PASS" if dossier.passed else "FAIL"
    lines = [
        f"## AI Governance & Compliance Dossier (`{dossier.target}`) — {status}",
        "",
        f"- **Generated At:** `{dossier.generated_at}`",
        f"- **Cassettes Audited:** {dossier.cassettes_audited}",
        f"- **Evidence SHA-256:** `{dossier.evidence_sha256}`",
        "",
        "### Controls",
        "",
        "| Control | Title | Frameworks | Status | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in dossier.controls:
        refs = ", ".join(c.framework_refs)
        lines.append(f"| {c.control_id} | {c.title} | {refs} | {c.status.upper()} | {c.detail} |")
    lines.extend(
        [
            "",
            "### Model Bill of Materials (BOM)",
            "",
            "| Provider | Model | Calls | Total Tokens | Cost (USD) | Deprecated |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for m in dossier.model_bom:
        lines.append(
            f"| {m.provider} | {m.model} | {m.calls} | {m.total_tokens} | "
            f"${m.cost_usd:.6f} | {m.deprecated} |"
        )
    return "\n".join(lines) + "\n"


def run_compliance_cli(
    target: Path,
    *,
    require_signed: bool = False,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape compliance` CLI subcommand."""
    dossier = generate_compliance_dossier(
        target,
        require_signed=require_signed,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(dossier.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_compliance_markdown(dossier)
    else:
        rendered = render_compliance_text(dossier)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not dossier.passed:
        return 1
    return 0
