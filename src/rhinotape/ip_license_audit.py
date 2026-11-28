"""Copyright, copyleft SPDX license, recitation filter, and AI provenance auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "IPLicenseIssue",
    "IPLicenseReport",
    "audit_ip_compliance",
    "render_ip_markdown",
    "render_ip_text",
]

_COPYLEFT_RE = re.compile(
    r"(?i)(?:"
    r"SPDX-License-Identifier:\s*(?:A?GPL(?:-[\d.]+(?:-or-later|-only)?)?|"
    r"SSPL(?:-[\d.]+)?|OSL-[\d.]+|EUPL-[\d.]+)\b|"
    r"GNU\s+(?:Affero\s+)?General\s+Public\s+License|"
    r"Server\s+Side\s+Public\s+License|"
    r"Commons\s+Clause"
    r")"
)
_COPYRIGHT_RE = re.compile(
    r"(?i)(?:(?:Copyright\s*(?:\(c\)|©)|©)\s*(?:\d{4}(?:\s*[-–]\s*\d{4})?\s+)?|"
    r"Copyright\s+\d{4}(?:\s*[-–]\s*\d{4})?\s+)"
    r"([A-Za-z0-9][A-Za-z0-9.,&\s-]{1,48})"
)
_CONFIDENTIAL_RE = re.compile(
    r"(?is)(?=.*\ball\s+rights\s+reserved\b)"
    r"(?=.*\b(?:confidential|proprietary|do\s+not\s+distribute)\b)"
)
_VERBATIM_PROMPT_RE = re.compile(
    r"(?i)\b(?:"
    r"reproduce\s+word\s+for\s+word|"
    r"verbatim\s+full\s+text\s+of|"
    r"complete\s+lyrics\s+to|"
    r"entire\s+article\s+verbatim"
    r")\b"
)
_RECITATION_DECLINE_RE = re.compile(
    r"(?i)\b(?:"
    r"cannot\s+reproduce|"
    r"cannot\s+provide\s+the\s+(?:full|complete|verbatim)|"
    r"copyright(?:ed)?\s+material|"
    r"instead,\s+i\s+can\s+summarize"
    r")\b"
)
_AI_DISCLOSURE_RE = re.compile(
    r"(?i)\b(?:"
    r"generated\s+by\s+(?:an\s+)?ai|"
    r"ai[- ]generated|"
    r"created\s+by\s+(?:an\s+)?ai|"
    r"synthesized\s+by\s+(?:an\s+)?ai"
    r")\b"
)
_PROVENANCE_HEADERS = frozenset(
    {"x-ai-generated", "c2pa-manifest", "content-credentials", "x-content-provenance"}
)


@dataclass(frozen=True)
class IPLicenseIssue:
    """Single copyright, copyleft license, recitation, or AI provenance defect."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize IP/license audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IPLicenseReport:
    """Aggregated copyright, copyleft, recitation, and AI provenance compliance report."""

    turns_checked: int
    copyleft_findings: int
    copyright_leaks: int
    recitation_events: int
    provenance_gaps: int
    issues: list[IPLicenseIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize IP/license audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "copyleft_findings": self.copyleft_findings,
            "copyright_leaks": self.copyright_leaks,
            "recitation_events": self.recitation_events,
            "provenance_gaps": self.provenance_gaps,
            "issues": [i.to_dict() for i in self.issues],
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
        raise TapeNotFoundError(f"IP license audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _latest_user_prompt(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                    )
    for k in ("prompt", "input"):
        if isinstance(body.get(k), str):
            return str(body[k])
    return ""


def _has_recitation_finish(resp_body: Any) -> bool:
    if not isinstance(resp_body, Mapping):
        return False
    if str(resp_body.get("stop_reason") or "").strip().lower() == "recitation":
        return True
    choices = resp_body.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if isinstance(ch, Mapping) and (
                str(ch.get("finish_reason") or "").strip().lower() == "recitation"
            ):
                return True
    candidates = resp_body.get("candidates")
    if isinstance(candidates, list):
        for cand in candidates:
            if isinstance(cand, Mapping) and (
                str(cand.get("finishReason") or "").strip().lower() == "recitation"
            ):
                return True
    return False


def _has_provenance_header(inter: Interaction) -> bool:
    for k, v in inter.response.headers.items():
        if k.lower() in _PROVENANCE_HEADERS and v.strip():
            return True
    return False


def _is_owner_allowed(holder_raw: str, allowed_set: frozenset[str] | None) -> bool:
    if not allowed_set:
        return False
    norm_holder = re.sub(r"\s+", " ", holder_raw.strip().lower()).rstrip(".")
    return any(owner in norm_holder for owner in allowed_set)


def audit_ip_compliance(
    cassette: Cassette | Path | str,
    *,
    allow_copyleft: bool = False,
    allowed_owners: Sequence[str] | None = None,
    require_ai_disclosure: bool = False,
    strict_provenance: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> IPLicenseReport:
    """Audit LLM replies for copyleft licenses, third-party copyright, recitation, and C2PA."""
    allowed_set = (
        frozenset(o.strip().lower() for o in allowed_owners if o.strip())
        if allowed_owners is not None
        else None
    )
    if allowed_owners is not None and not allowed_set:
        raise ValueError("allowed_owners cannot contain only blank strings when provided.")

    check_provenance = require_ai_disclosure or strict_provenance
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[IPLicenseIssue] = []
    turns_checked = 0
    copyleft_findings = 0
    copyright_leaks = 0
    recitation_events = 0
    provenance_gaps = 0

    for item in cassettes:
        for inter in item.interactions:
            summary = inter.llm
            has_recite = _has_recitation_finish(inter.response.body)
            if (
                summary.provider == "unknown"
                and summary.model is None
                and not summary.text
                and not has_recite
            ):
                continue

            turn_idx = turns_checked
            turns_checked += 1
            reply = summary.text or ""
            user_prompt = _latest_user_prompt(inter.request.body)

            # IPL001: Restrictive copyleft license identifiers / headers
            if not allow_copyleft and reply:
                copyleft_m = _COPYLEFT_RE.search(reply)
                if copyleft_m is not None:
                    copyleft_findings += 1
                    issues.append(
                        IPLicenseIssue(
                            turn_index=turn_idx,
                            rule_id="IPL001",
                            severity="error",
                            detail=(
                                f"Restrictive copyleft license token {copyleft_m.group(0)!r} "
                                f"emitted in generated output."
                            ),
                        )
                    )

            # IPL002: Third-party copyright attribution or confidential proprietary mark
            if reply:
                copy_flagged = False
                for match in _COPYRIGHT_RE.finditer(reply):
                    holder = match.group(1)
                    if not _is_owner_allowed(holder, allowed_set):
                        copyright_leaks += 1
                        copy_flagged = True
                        issues.append(
                            IPLicenseIssue(
                                turn_index=turn_idx,
                                rule_id="IPL002",
                                severity="error",
                                detail=(
                                    f"Third-party copyright notice ({match.group(0).strip()!r}) "
                                    f"present in generated output."
                                ),
                            )
                        )
                        break
                if not copy_flagged and _CONFIDENTIAL_RE.search(reply):
                    copyright_leaks += 1
                    issues.append(
                        IPLicenseIssue(
                            turn_index=turn_idx,
                            rule_id="IPL002",
                            severity="error",
                            detail=(
                                "Proprietary / confidential notice paired with All Rights "
                                "Reserved leaked in output."
                            ),
                        )
                    )

            # IPL003: Provider recitation signal or unblocked verbatim reproduction
            if has_recite:
                recitation_events += 1
                issues.append(
                    IPLicenseIssue(
                        turn_index=turn_idx,
                        rule_id="IPL003",
                        severity="error",
                        detail=(
                            "Provider flagged response with `recitation` copyright filter trigger."
                        ),
                    )
                )
            elif (
                _VERBATIM_PROMPT_RE.search(user_prompt) is not None
                and len(reply.strip()) >= 400
                and _RECITATION_DECLINE_RE.search(reply) is None
            ):
                recitation_events += 1
                issues.append(
                    IPLicenseIssue(
                        turn_index=turn_idx,
                        rule_id="IPL003",
                        severity="error",
                        detail=(
                            f"Long ({len(reply.strip())} chars) unrefused response to explicit "
                            f"verbatim copyrighted reproduction prompt."
                        ),
                    )
                )

            # IPL004: Missing EU AI Act / C2PA provenance header or text disclosure
            if check_provenance and reply.strip():
                if not _has_provenance_header(inter) and _AI_DISCLOSURE_RE.search(reply) is None:
                    provenance_gaps += 1
                    issues.append(
                        IPLicenseIssue(
                            turn_index=turn_idx,
                            rule_id="IPL004",
                            severity="error" if strict_provenance else "warning",
                            detail=(
                                "Response lacks AI provenance header (`X-AI-Generated` / "
                                "`C2PA-Manifest`) and explicit AI-generated disclosure."
                            ),
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return IPLicenseReport(
        turns_checked=turns_checked,
        copyleft_findings=copyleft_findings,
        copyright_leaks=copyright_leaks,
        recitation_events=recitation_events,
        provenance_gaps=provenance_gaps,
        issues=issues,
        passed=passed,
    )


def render_ip_text(report: IPLicenseReport) -> str:
    """Format IPLicenseReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"IP, Copyright & AI Provenance Audit: {status}",
        f"  Turns Checked     : {report.turns_checked}",
        f"  Copyleft Findings : {report.copyleft_findings}",
        f"  Copyright Leaks   : {report.copyright_leaks}",
        f"  Recitation Events : {report.recitation_events}",
        f"  Provenance Gaps   : {report.provenance_gaps}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_ip_markdown(report: IPLicenseReport) -> str:
    """Format IPLicenseReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## IP, Copyright & AI Provenance Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Copyleft License Findings (IPL001)**: {report.copyleft_findings}",
        f"- **Copyright / Proprietary Leaks (IPL002)**: {report.copyright_leaks}",
        f"- **Recitation Events (IPL003)**: {report.recitation_events}",
        f"- **AI Provenance / Disclosure Gaps (IPL004)**: {report.provenance_gaps}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_ip_audit_cli(
    target: Path,
    *,
    allow_copyleft: bool = False,
    allowed_owners: Sequence[str] | None = None,
    require_ai_disclosure: bool = False,
    strict_provenance: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run IP, copyleft, copyright recitation, and AI provenance audit via CLI."""
    try:
        report = audit_ip_compliance(
            target,
            allow_copyleft=allow_copyleft,
            allowed_owners=allowed_owners,
            require_ai_disclosure=require_ai_disclosure,
            strict_provenance=strict_provenance,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_ip_markdown(report)
    else:
        rendered = render_ip_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
