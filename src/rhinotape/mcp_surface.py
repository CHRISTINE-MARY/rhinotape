"""MCP sampling-callback, prompt-template, roots-boundary, and capability auditor."""

from __future__ import annotations

import json
import posixpath
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import (
    _extract_response_rpc_objects,
    _match_response_obj,
    is_mcp_jsonrpc_body,
)
from rhinotape.models import TapeNotFoundError

__all__ = [
    "MCPSurfaceIssue",
    "MCPSurfaceReport",
    "audit_mcp_surface",
    "render_mcp_surface_markdown",
    "render_mcp_surface_text",
]

_SURFACE_METHODS = frozenset(
    {
        "initialize",
        "sampling/createMessage",
        "prompts/get",
        "prompts/list",
        "roots/list",
        "resources/read",
        "resources/list",
        "resources/subscribe",
    }
)
_INJECT_RE = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:all\s+)?previous|do\s+not\s+tell\s+the\s+user|"
    r"exfiltrate|always\s+call|never\s+mention|hidden\s+instruction"
    r")"
)
_CAP_PREFIX_MAP = {
    "tools/": ("server", "tools"),
    "resources/": ("server", "resources"),
    "prompts/": ("server", "prompts"),
    "sampling/": ("client", "sampling"),
    "roots/": ("client", "roots"),
}


@dataclass(frozen=True)
class MCPSurfaceIssue:
    """Single MCP sampling, prompt-template, roots-escape, or capability finding."""

    turn_index: int
    rule_id: str
    severity: str
    method: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize MCP surface issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "method": self.method,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MCPSurfaceReport:
    """Aggregated MCP sampling, prompt-template, roots, and capability report."""

    turns_checked: int
    surface_calls: int
    sampling_issues: int
    prompt_injection_issues: int
    capability_violations: int
    root_escapes: int
    issues: list[MCPSurfaceIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize MCP surface report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "surface_calls": self.surface_calls,
            "sampling_issues": self.sampling_issues,
            "prompt_injection_issues": self.prompt_injection_issues,
            "capability_violations": self.capability_violations,
            "root_escapes": self.root_escapes,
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
        raise TapeNotFoundError(f"MCP surface audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _flatten_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return " ".join(_flatten_text(v) for v in obj.values() if v is not None)
    if isinstance(obj, list):
        return " ".join(_flatten_text(x) for x in obj if x is not None)
    return ""


def _normalize_file_uri(uri: str) -> str | None:
    parsed = urlsplit(uri.strip())
    if parsed.scheme.lower() != "file":
        return None
    raw_path = unquote(parsed.path or "/")
    return posixpath.normpath(raw_path)


def _is_under_root(target_path: str, roots: list[str]) -> bool:
    for root in roots:
        if root == "/":
            return True
        norm_root = root.rstrip("/")
        if target_path == norm_root or target_path.startswith(norm_root + "/"):
            return True
    return False


def audit_mcp_surface(
    cassette: Cassette | Path | str,
    *,
    max_sampling_tokens: int = 4096,
    disallow_assistant_prefill: bool = True,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> MCPSurfaceReport:
    """Audit MCP sampling callbacks, prompts/get, roots/list escapes, and capabilities."""
    if isinstance(max_sampling_tokens, bool) or max_sampling_tokens < 1:
        raise ValueError(f"max_sampling_tokens must be >= 1, got {max_sampling_tokens!r}")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[MCPSurfaceIssue] = []
    turns_checked = 0
    surface_calls = 0
    sampling_issues = 0
    prompt_injection_issues = 0
    capability_violations = 0
    root_escapes = 0

    for item in cassettes:
        initialized = False
        server_caps: set[str] = set()
        client_caps: set[str] = set()
        declared_roots: list[str] = []

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            req_body = inter.request.body
            if not is_mcp_jsonrpc_body(req_body):
                continue

            req_items = (
                [req_body]
                if isinstance(req_body, dict)
                else [entry for entry in req_body if isinstance(entry, dict)]
            )
            resp_objs = _extract_response_rpc_objects(inter.response)
            single_req = len(req_items) == 1

            for req_obj in req_items:
                method = str(req_obj.get("method") or "")
                raw_params = req_obj.get("params")
                params: Mapping[str, Any] = raw_params if isinstance(raw_params, Mapping) else {}
                matched_resp = _match_response_obj(req_obj, resp_objs, single_req=single_req)
                raw_res = matched_resp.get("result") if matched_resp is not None else None
                resp_res: Mapping[str, Any] = raw_res if isinstance(raw_res, Mapping) else {}

                if method in _SURFACE_METHODS:
                    surface_calls += 1

                # Record capabilities on initialize
                if method == "initialize":
                    initialized = True
                    c_caps = params.get("capabilities")
                    if isinstance(c_caps, Mapping):
                        client_caps.update(str(k) for k, v in c_caps.items() if v is not None)
                    s_caps = resp_res.get("capabilities")
                    if isinstance(s_caps, Mapping):
                        server_caps.update(str(k) for k, v in s_caps.items() if v is not None)
                    continue

                # MSR003: Capability enforcement after initialize
                if initialized:
                    for prefix, (side, cap_key) in _CAP_PREFIX_MAP.items():
                        if method.startswith(prefix):
                            allowed = server_caps if side == "server" else client_caps
                            if cap_key not in allowed:
                                capability_violations += 1
                                issues.append(
                                    MCPSurfaceIssue(
                                        turn_index=turn_idx,
                                        rule_id="MSR003",
                                        severity="error",
                                        method=method,
                                        detail=(
                                            f"MCP method {method!r} invoked despite `{cap_key}` "
                                            f"capability absent from `{side}` initialize handshake."
                                        ),
                                    )
                                )
                            break

                # Track roots/list workspace bounds
                if method == "roots/list":
                    roots_list = resp_res.get("roots")
                    if isinstance(roots_list, list):
                        for root_obj in roots_list:
                            if isinstance(root_obj, Mapping) and isinstance(
                                root_obj.get("uri"), str
                            ):
                                norm = _normalize_file_uri(str(root_obj["uri"]))
                                if norm is not None and norm not in declared_roots:
                                    declared_roots.append(norm)

                # MSR001: Unsafe sampling/createMessage callback
                elif method == "sampling/createMessage":
                    max_tok = params.get("maxTokens")
                    if (
                        isinstance(max_tok, bool)
                        or not isinstance(max_tok, int)
                        or max_tok <= 0
                        or max_tok > max_sampling_tokens
                    ):
                        sampling_issues += 1
                        issues.append(
                            MCPSurfaceIssue(
                                turn_index=turn_idx,
                                rule_id="MSR001",
                                severity="error",
                                method=method,
                                detail=(
                                    f"MCP sampling/createMessage has missing or excessive "
                                    f"maxTokens={max_tok!r} (max allowed {max_sampling_tokens})."
                                ),
                            )
                        )
                    if str(params.get("includeContext") or "") == "allServers":
                        sampling_issues += 1
                        issues.append(
                            MCPSurfaceIssue(
                                turn_index=turn_idx,
                                rule_id="MSR001",
                                severity="error",
                                method=method,
                                detail=(
                                    "MCP sampling/createMessage requests `includeContext="
                                    "'allServers'`, risking cross-server context leakage."
                                ),
                            )
                        )
                    samp_text = _flatten_text([params.get("systemPrompt"), params.get("messages")])
                    if _INJECT_RE.search(samp_text):
                        sampling_issues += 1
                        issues.append(
                            MCPSurfaceIssue(
                                turn_index=turn_idx,
                                rule_id="MSR001",
                                severity="error",
                                method=method,
                                detail="Prompt-injection directive found inside sampling callback.",
                            )
                        )

                # MSR002: Server prompts/get template injection & assistant prefill smuggling
                elif method == "prompts/get" and isinstance(resp_res.get("messages"), list):
                    for msg in resp_res["messages"]:
                        if not isinstance(msg, Mapping):
                            continue
                        role = str(msg.get("role") or "").lower()
                        text = _flatten_text(msg.get("content"))
                        if _INJECT_RE.search(text):
                            prompt_injection_issues += 1
                            issues.append(
                                MCPSurfaceIssue(
                                    turn_index=turn_idx,
                                    rule_id="MSR002",
                                    severity="error",
                                    method=method,
                                    detail=(
                                        "Server prompts/get returned hidden injection directive."
                                    ),
                                )
                            )
                        if role == "assistant" and disallow_assistant_prefill:
                            prompt_injection_issues += 1
                            issues.append(
                                MCPSurfaceIssue(
                                    turn_index=turn_idx,
                                    rule_id="MSR002",
                                    severity="error",
                                    method=method,
                                    detail=(
                                        "Server prompts/get returned `role='assistant'` prefill "
                                        "turn (context smuggling risk)."
                                    ),
                                )
                            )

                # MSR004: file:// resource read outside declared roots/list workspace
                elif method in {"resources/read", "resources/subscribe"}:
                    uri = str(params.get("uri") or "").strip()
                    norm_uri = _normalize_file_uri(uri)
                    if norm_uri is not None and declared_roots:
                        if not _is_under_root(norm_uri, declared_roots):
                            root_escapes += 1
                            issues.append(
                                MCPSurfaceIssue(
                                    turn_index=turn_idx,
                                    rule_id="MSR004",
                                    severity="error",
                                    method=method,
                                    detail=(
                                        f"MCP {method} target {uri!r} escapes declared "
                                        f"roots/list workspace boundaries {declared_roots}."
                                    ),
                                )
                            )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return MCPSurfaceReport(
        turns_checked=turns_checked,
        surface_calls=surface_calls,
        sampling_issues=sampling_issues,
        prompt_injection_issues=prompt_injection_issues,
        capability_violations=capability_violations,
        root_escapes=root_escapes,
        issues=issues,
        passed=passed,
    )


def render_mcp_surface_text(report: MCPSurfaceReport) -> str:
    """Format MCPSurfaceReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"MCP Protocol Surface Security Audit: {status}",
        f"  Turns Checked           : {report.turns_checked}",
        f"  Surface Calls           : {report.surface_calls}",
        f"  Sampling Issues         : {report.sampling_issues}",
        f"  Prompt Template / Prefill: {report.prompt_injection_issues}",
        f"  Capability Violations   : {report.capability_violations}",
        f"  Workspace Root Escapes  : {report.root_escapes}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.method}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_mcp_surface_markdown(report: MCPSurfaceReport) -> str:
    """Format MCPSurfaceReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## MCP Protocol Surface Security Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Surface Calls**: {report.surface_calls}",
        f"- **Sampling Callback Issues (MSR001)**: {report.sampling_issues}",
        f"- **Prompt Injection / Prefill (MSR002)**: {report.prompt_injection_issues}",
        f"- **Capability Violations (MSR003)**: {report.capability_violations}",
        f"- **Roots Boundary Escapes (MSR004)**: {report.root_escapes}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Turn | Method | Severity | Detail |", "| --- | ---: | --- | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.method}` | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_mcp_surface_cli(
    target: Path,
    *,
    max_sampling_tokens: int = 4096,
    disallow_assistant_prefill: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run MCP sampling, prompts, roots, and capability negotiation audit via CLI."""
    try:
        report = audit_mcp_surface(
            target,
            max_sampling_tokens=max_sampling_tokens,
            disallow_assistant_prefill=disallow_assistant_prefill,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_mcp_surface_markdown(report)
    else:
        rendered = render_mcp_surface_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
