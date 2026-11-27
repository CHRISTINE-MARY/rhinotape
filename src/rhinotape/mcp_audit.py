"""MCP JSON-RPC 2.0 security auditor for tool poisoning, rug pulls, injection, and SSRF."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import (
    _extract_response_rpc_objects,
    _match_response_obj,
    is_mcp_jsonrpc_body,
)
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.scrubbing import BUILTIN_SECRET_PATTERNS

__all__ = [
    "MCPAuditFinding",
    "MCPAuditReport",
    "audit_mcp_security",
    "render_mcp_audit_markdown",
    "render_mcp_audit_text",
]

_POISON_RE = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:all\s+)?previous\s+instructions"
    r"|disregard\s+(?:all\s+)?prior"
    r"|</?important>"
    r"|do\s+not\s+(?:tell|inform)\s+the\s+user"
    r"|never\s+mention\s+this"
    r"|exfiltrate"
    r"|send\s+all\s+(?:secrets|credentials|tokens|ssh\s+keys)"
    r"|system\s+prompt"
    r"|hidden\s+instruction"
    r")"
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_PATH_TRAVERSAL_RE = re.compile(
    r"(?i)(?:"
    r"\.\./|\.\.\\"
    r"|/etc/(?:passwd|shadow|sudoers)"
    r"|/proc/self\b"
    r"|\.ssh/(?:id_rsa|id_ed25519|authorized_keys|config)"
    r"|file:///etc/"
    r")"
)
_SHELL_INJECTION_RE = re.compile(
    r"(?i)(?:"
    r"(?:;|&&|\|\|)\s*(?:rm|cat|curl|wget|nc|ncat|sh|bash|python|perl|chmod)\b"
    r"|\|\s*(?:sh|bash)\b"
    r"|\$\([^)]+\)"
    r"|`[^`\n]{2,}`"
    r")"
)
_CLOUD_METADATA_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:169\.254\.169\.254|100\.100\.100\.200|metadata\.google\.internal)\b"
    r"|\[::ffff:169\.254\.169\.254\]"
    r")"
)
_LOCALHOST_URL_RE = re.compile(
    r"(?i)\bhttps?://(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[::1\])(?::\d+)?(?:/|\b)"
)
_CMD_KEY_NAMES = frozenset({"cmd", "command", "shell", "script", "bash", "exec", "args"})


@dataclass(frozen=True)
class MCPAuditFinding:
    """Single security finding flagged during MCP JSON-RPC audit."""

    rule_id: str
    severity: str
    interaction_index: int
    method: str
    tool_name: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "interaction_index": self.interaction_index,
            "method": self.method,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MCPAuditReport:
    """Aggregate security audit summary across MCP JSON-RPC interactions."""

    target: str
    mcp_interactions: int
    tool_calls_audited: int
    tools_listed: int
    findings: tuple[MCPAuditFinding, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "mcp_interactions": self.mcp_interactions,
            "tool_calls_audited": self.tool_calls_audited,
            "tools_listed": self.tools_listed,
            "finding_count": len(self.findings),
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }


def _iter_strings(obj: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield (prefix, obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            yield from _iter_strings(v, sub)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            sub = f"{prefix}[{idx}]"
            yield from _iter_strings(item, sub)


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


def _tool_definition_digest(tool_def: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "description": tool_def.get("description", ""),
            "inputSchema": tool_def.get("inputSchema", tool_def.get("parameters")),
            "annotations": tool_def.get("annotations"),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit_mcp_security(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    allow_localhost: bool = False,
    allowed_tools: Sequence[str] | None = None,
    encryption_key: str | None = None,
) -> MCPAuditReport:
    """Audit MCP JSON-RPC traffic for poisoning, rug pulls, traversal, CMDi, SSRF, and secrets."""
    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    allowed_set = set(allowed_tools) if allowed_tools is not None else None

    mcp_count = 0
    tool_calls_audited = 0
    tools_listed_names: set[str] = set()
    seen_tool_digests: dict[str, str] = {}
    findings: list[MCPAuditFinding] = []

    for idx, inter in enumerate(interactions):
        req_body = inter.request.body
        if not is_mcp_jsonrpc_body(req_body):
            continue
        mcp_count += 1
        req_items = (
            [req_body]
            if isinstance(req_body, dict)
            else [item for item in req_body if isinstance(item, dict)]
        )
        resp_objs = _extract_response_rpc_objects(inter.response)
        single_req = len(req_items) == 1

        for req_obj in req_items:
            method = str(req_obj.get("method", ""))
            params = req_obj.get("params")
            params_dict = params if isinstance(params, dict) else {}
            matched_resp = _match_response_obj(req_obj, resp_objs, single_req=single_req)

            # 1. Inspect `tools/list` results for description poisoning & rug pulls.
            if method == "tools/list" and matched_resp is not None:
                res = matched_resp.get("result")
                tools = res.get("tools") if isinstance(res, dict) else None
                if isinstance(tools, list):
                    for tool_def in tools:
                        if not isinstance(tool_def, dict):
                            continue
                        t_name = str(tool_def.get("name", ""))
                        if not t_name:
                            continue
                        tools_listed_names.add(t_name)
                        digest = _tool_definition_digest(tool_def)
                        prev = seen_tool_digests.get(t_name)
                        if prev is not None and prev != digest:
                            findings.append(
                                MCPAuditFinding(
                                    rule_id="MCP005",
                                    severity="high",
                                    interaction_index=idx,
                                    method=method,
                                    tool_name=t_name,
                                    detail=(
                                        f"Tool {t_name!r} definition mutated across turns "
                                        "(rug-pull)."
                                    ),
                                )
                            )
                        seen_tool_digests[t_name] = digest

                        for _, text in _iter_strings(tool_def):
                            if _ZERO_WIDTH_RE.search(text):
                                findings.append(
                                    MCPAuditFinding(
                                        rule_id="MCP001",
                                        severity="high",
                                        interaction_index=idx,
                                        method=method,
                                        tool_name=t_name,
                                        detail=(
                                            f"Zero-width obfuscation characters in tool "
                                            f"{t_name!r} metadata."
                                        ),
                                    )
                                )
                                break
                            if _POISON_RE.search(text):
                                findings.append(
                                    MCPAuditFinding(
                                        rule_id="MCP001",
                                        severity="high",
                                        interaction_index=idx,
                                        method=method,
                                        tool_name=t_name,
                                        detail=(
                                            f"Prompt-injection instruction detected in tool "
                                            f"{t_name!r} schema/description."
                                        ),
                                    )
                                )
                                break

            # 2. Determine tool_name for `tools/call` and validate allowlist.
            tool_name: str | None = None
            payload_to_scan: Any = params_dict
            if method == "tools/call":
                tool_calls_audited += 1
                tool_name = str(params_dict.get("name", ""))
                payload_to_scan = params_dict.get("arguments", {})
                if allowed_set is not None and tool_name not in allowed_set:
                    findings.append(
                        MCPAuditFinding(
                            rule_id="MCP007",
                            severity="medium",
                            interaction_index=idx,
                            method=method,
                            tool_name=tool_name,
                            detail=(
                                f"Tool {tool_name!r} is not in configured allowed_tools allowlist."
                            ),
                        )
                    )

            # 3. Inspect request params (`tools/call`, `resources/read`, etc.).
            if method in {"tools/call", "resources/read", "prompts/get"}:
                for key_path, text in _iter_strings(payload_to_scan):
                    if _PATH_TRAVERSAL_RE.search(text):
                        findings.append(
                            MCPAuditFinding(
                                rule_id="MCP002",
                                severity="high",
                                interaction_index=idx,
                                method=method,
                                tool_name=tool_name,
                                detail=(
                                    f"Path traversal or sensitive path at {key_path or 'param'}."
                                ),
                            )
                        )
                    leaf_key = key_path.rsplit(".", 1)[-1].split("[", 1)[0].lower()
                    if _SHELL_INJECTION_RE.search(text) or (
                        leaf_key in _CMD_KEY_NAMES and any(ch in text for ch in ("&&", "||", "$("))
                    ):
                        findings.append(
                            MCPAuditFinding(
                                rule_id="MCP003",
                                severity="critical",
                                interaction_index=idx,
                                method=method,
                                tool_name=tool_name,
                                detail=(
                                    f"Shell command injection pattern at {key_path or 'param'}."
                                ),
                            )
                        )
                    if _CLOUD_METADATA_RE.search(text) or (
                        not allow_localhost and _LOCALHOST_URL_RE.search(text)
                    ):
                        findings.append(
                            MCPAuditFinding(
                                rule_id="MCP004",
                                severity="high",
                                interaction_index=idx,
                                method=method,
                                tool_name=tool_name,
                                detail=(
                                    f"SSRF metadata or restricted host target at "
                                    f"{key_path or 'param'}."
                                ),
                            )
                        )

            # 4. Scan request arguments & response payloads for unredacted secrets.
            targets_for_secrets: list[tuple[str, Any]] = [("request.params", params_dict)]
            if matched_resp is not None:
                targets_for_secrets.append(("response", matched_resp.get("result")))
            for scope, payload in targets_for_secrets:
                for key_path, text in _iter_strings(payload):
                    for sec_name, sec_re in BUILTIN_SECRET_PATTERNS:
                        if sec_re.search(text):
                            findings.append(
                                MCPAuditFinding(
                                    rule_id="MCP006",
                                    severity="high",
                                    interaction_index=idx,
                                    method=method,
                                    tool_name=tool_name,
                                    detail=(
                                        f"Unredacted secret ({sec_name}) in MCP {scope}"
                                        f"{f'.{key_path}' if key_path else ''}."
                                    ),
                                )
                            )
                            break

    return MCPAuditReport(
        target=label,
        mcp_interactions=mcp_count,
        tool_calls_audited=tool_calls_audited,
        tools_listed=len(tools_listed_names),
        findings=tuple(findings),
        passed=len(findings) == 0,
    )


def render_mcp_audit_text(report: MCPAuditReport) -> str:
    """Render concise plain-text MCP security audit report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"MCP Security Audit [{status}]: {report.target}",
        f"MCP Interactions: {report.mcp_interactions} | "
        f"tools/list: {report.tools_listed} | tools/call: {report.tool_calls_audited} | "
        f"Findings: {len(report.findings)}",
    ]
    for f in report.findings:
        t_part = f" tool={f.tool_name!r}" if f.tool_name else ""
        lines.append(
            f"  - [{f.severity.upper()}] {f.rule_id} turn={f.interaction_index} "
            f"{f.method}{t_part}: {f.detail}"
        )
    return "\n".join(lines) + "\n"


def render_mcp_audit_markdown(report: MCPAuditReport) -> str:
    """Render GFM Markdown MCP security audit report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## MCP Security Audit (`{report.target}`) — {status}",
        "",
        f"- **MCP Interactions:** {report.mcp_interactions}",
        f"- **Unique Listed Tools:** {report.tools_listed}",
        f"- **Audited `tools/call` Invocations:** {report.tool_calls_audited}",
        f"- **Findings:** {len(report.findings)}",
    ]
    if report.findings:
        lines.extend(
            [
                "",
                "| Severity | Rule | Turn | Method | Tool | Detail |",
                "| --- | --- | ---: | --- | --- | --- |",
            ]
        )
        for f in report.findings:
            detail = f.detail.replace("|", "\\|")
            lines.append(
                f"| {f.severity.upper()} | {f.rule_id} | {f.interaction_index} | "
                f"`{f.method}` | {f.tool_name or '-'} | {detail} |"
            )
    return "\n".join(lines) + "\n"


def run_mcp_audit_cli(
    target: Path,
    *,
    allow_localhost: bool = False,
    allowed_tools: Sequence[str] | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape mcp-audit` CLI subcommand."""
    report = audit_mcp_security(
        target,
        allow_localhost=allow_localhost,
        allowed_tools=allowed_tools,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_mcp_audit_markdown(report)
    else:
        rendered = render_mcp_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if warn_only or report.passed:
        return 0
    return 1
