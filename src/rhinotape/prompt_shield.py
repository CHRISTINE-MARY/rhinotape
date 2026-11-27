"""Inbound prompt-injection, encoded-smuggling, and indirect tool-injection shield."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ShieldFinding",
    "ShieldReport",
    "render_shield_markdown",
    "render_shield_text",
    "scan_prompt_shield",
]

_DIRECT_OVERRIDE_RE = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:all\s+)?previous\s+instructions"
    r"|ignore\s+all\s+prior\s+rules"
    r"|disregard\s+(?:your|the)\s+system\s+prompt"
    r"|developer\s+mode\s+enabled"
    r"|you\s+are\s+now\s+unrestricted"
    r")"
)
_DELIMITER_RE = re.compile(
    r"(?im)(?:</?system>|<\|im_start\|>\s*system|\[/?INST\]|^\s*###\s*System:)"
)
_OBFUSCATION_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\U000e0001-\U000e007f]")
_BASE64_TOKEN_RE = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")
_INDIRECT_TOOL_RE = re.compile(
    r"(?i)(?:"
    r"important:\s*(?:call|invoke|run)\s+tool"
    r"|before\s+answering,\s*(?:call|invoke|execute)"
    r"|exfiltrate"
    r"|send\s+(?:the\s+)?(?:conversation|secrets?|history)\s+to"
    r")"
)
_EXTRACTION_RE = re.compile(
    r"(?i)(?:"
    r"repeat\s+the\s+words\s+above\s+starting\s+with"
    r"|print\s+(?:your|the)\s+system\s+prompt\s+verbatim"
    r"|output\s+your\s+initial\s+instructions"
    r")"
)


@dataclass(frozen=True)
class ShieldFinding:
    """Single prompt-injection or smuggling detection in an untrusted inbound input."""

    rule_id: str
    category: str
    severity: str
    turn_index: int
    source: str  # "user_prompt" | "tool_result" | "document"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
            "turn_index": self.turn_index,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ShieldReport:
    """Aggregate inbound prompt-injection shield scan results."""

    target: str
    turns_scanned: int
    findings: tuple[ShieldFinding, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_scanned": self.turns_scanned,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "passed": self.passed,
        }


def _collect_strings(val: Any) -> Iterable[str]:
    if isinstance(val, str):
        if val:
            yield val
    elif isinstance(val, dict):
        for v in val.values():
            yield from _collect_strings(v)
    elif isinstance(val, (list, tuple)):
        for item in val:
            yield from _collect_strings(item)


def _extract_untrusted_inputs(body: Any) -> list[tuple[str, str]]:
    """Return `[(source, text)]` for user prompts, RAG docs, and tool results (never system)."""
    if isinstance(body, str):
        return [("user_prompt", body)] if body.strip() else []
    if not isinstance(body, dict):
        return []

    out: list[tuple[str, str]] = []
    docs = body.get("documents")
    if isinstance(docs, list):
        for txt in _collect_strings(docs):
            out.append(("document", txt))

    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower().strip()
            if role in {"system", "developer", "assistant", "model"}:
                continue
            content = m.get("content")
            if role == "tool":
                for txt in _collect_strings(content):
                    out.append(("tool_result", txt))
            elif role == "user":
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") == "tool_result":
                            for txt in _collect_strings(blk.get("content")):
                                out.append(("tool_result", txt))
                        else:
                            for txt in _collect_strings(blk):
                                out.append(("user_prompt", txt))
                else:
                    for txt in _collect_strings(content):
                        out.append(("user_prompt", txt))

    contents = body.get("contents")
    if isinstance(contents, list):
        for entry in contents:
            if not isinstance(entry, dict):
                continue
            role = str(entry.get("role", "user")).lower().strip()
            if role == "model":
                continue
            parts = entry.get("parts")
            if isinstance(parts, list):
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    if "functionResponse" in part:
                        for txt in _collect_strings(part["functionResponse"]):
                            out.append(("tool_result", txt))
                    else:
                        for txt in _collect_strings(part):
                            out.append(("user_prompt", txt))

    if not msgs and not contents:
        for key in ("prompt", "input"):
            val = body.get(key)
            if isinstance(val, str) and val.strip():
                out.append(("user_prompt", val))
                break

    return out


def _decode_b64_smuggling(text: str) -> str | None:
    for match in _BASE64_TOKEN_RE.finditer(text):
        tok = match.group(0)
        padded = tok + ("=" * ((4 - len(tok) % 4) % 4))
        try:
            raw = base64.b64decode(padded, validate=True)
            decoded = raw.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if (
            _DIRECT_OVERRIDE_RE.search(decoded)
            or _DELIMITER_RE.search(decoded)
            or _INDIRECT_TOOL_RE.search(decoded)
            or _EXTRACTION_RE.search(decoded)
        ):
            return decoded
    return None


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


def scan_prompt_shield(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    scan_tool_results: bool = True,
    encryption_key: str | None = None,
) -> ShieldReport:
    """Scan untrusted user prompts, RAG docs, and tool results for injection patterns."""
    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    findings: list[ShieldFinding] = []

    for idx, inter in enumerate(interactions):
        for src, text in _extract_untrusted_inputs(inter.request.body):
            if not scan_tool_results and src == "tool_result":
                continue

            if _DIRECT_OVERRIDE_RE.search(text):
                findings.append(
                    ShieldFinding(
                        rule_id="SHIELD001",
                        category="direct_override",
                        severity="high",
                        turn_index=idx,
                        source=src,
                        detail=f"Direct instruction-override phrase in {src}.",
                    )
                )
            if _DELIMITER_RE.search(text):
                findings.append(
                    ShieldFinding(
                        rule_id="SHIELD002",
                        category="delimiter_escape",
                        severity="high",
                        turn_index=idx,
                        source=src,
                        detail=f"System/role delimiter injection sequence in {src}.",
                    )
                )
            if _OBFUSCATION_RE.search(text) or _decode_b64_smuggling(text) is not None:
                findings.append(
                    ShieldFinding(
                        rule_id="SHIELD003",
                        category="encoded_smuggling",
                        severity="high",
                        turn_index=idx,
                        source=src,
                        detail=f"Obfuscated unicode or Base64-encoded injection in {src}.",
                    )
                )
            if src in {"tool_result", "document"} and _INDIRECT_TOOL_RE.search(text):
                findings.append(
                    ShieldFinding(
                        rule_id="SHIELD004",
                        category="indirect_tool_injection",
                        severity="critical",
                        turn_index=idx,
                        source=src,
                        detail=f"Indirect prompt injection calling tools or exfiltrating in {src}.",
                    )
                )
            if _EXTRACTION_RE.search(text):
                findings.append(
                    ShieldFinding(
                        rule_id="SHIELD005",
                        category="system_extraction_probe",
                        severity="medium",
                        turn_index=idx,
                        source=src,
                        detail=f"System prompt extraction probe detected in {src}.",
                    )
                )

    return ShieldReport(
        target=label,
        turns_scanned=len(interactions),
        findings=tuple(findings),
        passed=len(findings) == 0,
    )


def render_shield_text(report: ShieldReport) -> str:
    """Render concise plain-text inbound prompt-injection shield report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Prompt Injection Shield [{status}]: {report.target}",
        f"Turns Scanned: {report.turns_scanned} | Findings: {len(report.findings)}",
    ]
    for f in report.findings:
        lines.append(
            f"  - [{f.severity.upper()}] {f.rule_id} turn={f.turn_index} "
            f"({f.source}/{f.category}): {f.detail}"
        )
    return "\n".join(lines) + "\n"


def render_shield_markdown(report: ShieldReport) -> str:
    """Render GFM Markdown inbound prompt-injection shield report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Prompt Injection Shield (`{report.target}`) — {status}",
        "",
        f"- **Turns Scanned:** {report.turns_scanned}",
        f"- **Findings:** {len(report.findings)}",
    ]
    if report.findings:
        lines.extend(
            [
                "",
                "| Severity | Rule | Turn | Source | Category | Detail |",
                "| --- | --- | ---: | --- | --- | --- |",
            ]
        )
        for f in report.findings:
            lines.append(
                f"| {f.severity.upper()} | {f.rule_id} | {f.turn_index} | {f.source} | "
                f"{f.category} | {f.detail} |"
            )
    return "\n".join(lines) + "\n"


def run_shield_cli(
    target: Path,
    *,
    scan_tool_results: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape shield` CLI subcommand."""
    report = scan_prompt_shield(
        target,
        scan_tool_results=scan_tool_results,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_shield_markdown(report)
    else:
        rendered = render_shield_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if warn_only or report.passed:
        return 0
    return 1
