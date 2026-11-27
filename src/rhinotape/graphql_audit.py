"""Agentic GraphQL endpoint and tool query depth, alias, mutation, and injection auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "GraphQLAuditIssue",
    "GraphQLAuditReport",
    "audit_graphql_queries",
    "render_graphql_markdown",
    "render_graphql_text",
]

_GQL_TOOL_RE = re.compile(r"(?i)(?:graphql|gql)")
_GQL_DOC_START_RE = re.compile(r"(?is)^\s*(?:query|mutation|subscription|fragment|\{)\b")
_MUTATION_RE = re.compile(r"(?m)(?:^|[\s{;])mutation\b")
_INTROSPECTION_RE = re.compile(r"\b__(?:schema|type)\b")
_ALIAS_RE = re.compile(r"\b([A-Za-z_]\w*)\s*:\s*([A-Za-z_]\w*)\b")
_VAR_DEFAULT_RE = re.compile(r"\$([A-Za-z_]\w*)\s*:[^=),]+=")
_VAR_REF_RE = re.compile(r"\$([A-Za-z_]\w*)")
_SENSITIVE_LITERAL_RE = re.compile(
    r"(?:"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"(?i:Bearer\s+[A-Za-z0-9._\-]{8,})|"
    r"sk-(?:proj-|ant-api\d+-)?[A-Za-z0-9_-]{12,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"\b\d{3}-\d{2}-\d{4}\b|"
    r"\\[\"']|"
    r"(?i:'\s*OR\s+1\s*=\s*1)"
    r")"
)


@dataclass(frozen=True)
class GraphQLAuditIssue:
    """Single GraphQL query complexity, authorization, injection, or masked-error issue."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize GraphQL audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GraphQLAuditReport:
    """Aggregated GraphQL endpoint and tool-call safety audit report."""

    turns_checked: int
    operations_checked: int
    dos_violations: int
    mutation_or_introspection: int
    variable_or_injection_issues: int
    masked_errors: int
    issues: list[GraphQLAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize GraphQL audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "operations_checked": self.operations_checked,
            "dos_violations": self.dos_violations,
            "mutation_or_introspection": self.mutation_or_introspection,
            "variable_or_injection_issues": self.variable_or_injection_issues,
            "masked_errors": self.masked_errors,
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
        raise TapeNotFoundError(f"GraphQL audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _scan_graphql(query: str) -> tuple[str, list[str]]:
    """Strip GraphQL comments and extract string literals replaced with `'\"STR\"'`."""
    out: list[str] = []
    literals: list[str] = []
    i = 0
    n = len(query)
    while i < n:
        ch = query[i]
        if ch == "#":
            while i < n and query[i] != "\n":
                i += 1
            continue
        if query.startswith('"""', i):
            end = query.find('"""', i + 3)
            if end == -1:
                literals.append(query[i + 3 :])
                out.append('"STR"')
                break
            literals.append(query[i + 3 : end])
            out.append('"STR"')
            i = end + 3
            continue
        if ch == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                c = query[j]
                if c == "\\" and j + 1 < n:
                    buf.append(query[j : j + 2])
                    j += 2
                    continue
                if c == '"':
                    j += 1
                    break
                buf.append(c)
                j += 1
            literals.append("".join(buf))
            out.append('"STR"')
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out), literals


def _strip_parens_groups(clean_q: str) -> str:
    """Remove parenthesized argument/variable groups so only selection fields remain."""
    out: list[str] = []
    depth = 0
    for ch in clean_q:
        if ch == "(":
            depth += 1
            continue
        if ch == ")":
            if depth > 0:
                depth -= 1
            continue
        if depth == 0:
            out.append(ch)
    return "".join(out)


def _max_brace_depth(clean_q: str) -> int:
    depth = 0
    peak = 0
    for ch in clean_q:
        if ch == "{":
            depth += 1
            if depth > peak:
                peak = depth
        elif ch == "}":
            depth = max(0, depth - 1)
    return peak


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _extract_operations(
    inter: Interaction,
    custom_tools: frozenset[str] | None,
) -> list[tuple[str, str, dict[str, Any] | None, dict[str, Any] | None]]:
    """Return `[(source, query, variables, response_dict), ...]`."""
    ops: list[tuple[str, str, dict[str, Any] | None, dict[str, Any] | None]] = []

    req_path = urlsplit(inter.request.url).path.rstrip("/").lower()
    content_type = ""
    for k, v in inter.request.headers.items():
        if k.lower() == "content-type":
            content_type = v.lower()
            break

    resp_dict = (
        {str(k): v for k, v in inter.response.body.items()}
        if isinstance(inter.response.body, Mapping)
        else None
    )

    body = inter.request.body
    is_gql_http = req_path.endswith("/graphql") or "application/graphql" in content_type
    if isinstance(body, Mapping) and isinstance(body.get("query"), str):
        query_text = str(body["query"])
        if is_gql_http or _GQL_DOC_START_RE.match(query_text):
            raw_vars = body.get("variables")
            vars_dict = _parse_json_dict(raw_vars) if raw_vars is not None else None
            ops.append(("http", query_text, vars_dict, resp_dict))
    elif is_gql_http and isinstance(body, str) and body.strip():
        ops.append(("http", body, None, resp_dict))

    for tc in inter.llm.tool_calls:
        args = _parse_json_dict(tc.arguments)
        q_val = args.get("query") or args.get("operation") or args.get("document")
        if not isinstance(q_val, str) or not q_val.strip():
            continue
        matches_name = (
            tc.name.lower() in custom_tools
            if custom_tools is not None
            else _GQL_TOOL_RE.search(tc.name) is not None
        )
        if matches_name or _GQL_DOC_START_RE.match(q_val):
            raw_v = args.get("variables")
            vars_parsed = _parse_json_dict(raw_v) if raw_v is not None else None
            ops.append((tc.name, q_val, vars_parsed, None))

    for mcp_tc in extract_mcp_tool_calls([inter]):
        q_val = (
            mcp_tc.arguments.get("query")
            or mcp_tc.arguments.get("operation")
            or mcp_tc.arguments.get("document")
        )
        if not isinstance(q_val, str) or not q_val.strip():
            continue
        matches_name = (
            mcp_tc.name.lower() in custom_tools
            if custom_tools is not None
            else _GQL_TOOL_RE.search(mcp_tc.name) is not None
        )
        if matches_name or _GQL_DOC_START_RE.match(q_val):
            raw_v = mcp_tc.arguments.get("variables")
            mcp_resp = (
                {str(k): v for k, v in mcp_tc.result.items()}
                if isinstance(mcp_tc.result, Mapping)
                else None
            )
            ops.append(
                (
                    mcp_tc.name,
                    q_val,
                    _parse_json_dict(raw_v) if raw_v is not None else None,
                    mcp_resp,
                )
            )

    return ops


def audit_graphql_queries(
    cassette: Cassette | Path | str,
    *,
    graphql_tools: Sequence[str] | None = None,
    max_depth: int = 5,
    max_aliases: int = 10,
    allow_mutations: bool = False,
    allow_introspection: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> GraphQLAuditReport:
    """Audit GraphQL HTTP endpoints and tool calls for DoS, mutations, leaks, and errors."""
    if isinstance(max_depth, bool) or max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth!r}")
    if isinstance(max_aliases, bool) or max_aliases < 1:
        raise ValueError(f"max_aliases must be >= 1, got {max_aliases!r}")

    custom_tools = (
        frozenset(t.strip().lower() for t in graphql_tools if t.strip())
        if graphql_tools is not None
        else None
    )
    if graphql_tools is not None and not custom_tools:
        raise ValueError("graphql_tools cannot be empty when specified.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[GraphQLAuditIssue] = []
    turns_checked = 0
    operations_checked = 0
    dos_violations = 0
    mutation_or_introspection = 0
    variable_or_injection_issues = 0
    masked_errors = 0

    for item in cassettes:
        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            ops = _extract_operations(inter, custom_tools)
            for source, query, variables, resp_payload in ops:
                operations_checked += 1
                clean_q, literals = _scan_graphql(query)
                sel_only = _strip_parens_groups(clean_q)

                # GQL001: Selection nesting depth or alias batching DoS
                depth = _max_brace_depth(sel_only)
                aliases = len(_ALIAS_RE.findall(sel_only))
                if depth > max_depth:
                    dos_violations += 1
                    issues.append(
                        GraphQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="GQL001",
                            severity="error",
                            source=source,
                            detail=(
                                f"GraphQL nesting depth {depth} exceeds max allowed {max_depth}."
                            ),
                        )
                    )
                if aliases > max_aliases:
                    dos_violations += 1
                    issues.append(
                        GraphQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="GQL001",
                            severity="error",
                            source=source,
                            detail=(
                                f"GraphQL alias batch count {aliases} exceeds max allowed "
                                f"{max_aliases}."
                            ),
                        )
                    )

                # GQL002: Unguarded mutation or schema introspection
                if not allow_mutations and _MUTATION_RE.search(sel_only) is not None:
                    mutation_or_introspection += 1
                    issues.append(
                        GraphQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="GQL002",
                            severity="error",
                            source=source,
                            detail="Unguarded GraphQL `mutation` executed with mutations disabled.",
                        )
                    )
                if not allow_introspection and _INTROSPECTION_RE.search(sel_only) is not None:
                    mutation_or_introspection += 1
                    issues.append(
                        GraphQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="GQL002",
                            severity="error",
                            source=source,
                            detail=(
                                "GraphQL schema introspection (`__schema`/`__type`) attempted "
                                "while disabled."
                            ),
                        )
                    )

                # GQL003: Missing declared variables or raw sensitive string interpolation
                defaulted_vars = set(_VAR_DEFAULT_RE.findall(clean_q))
                first_brace = clean_q.find("{")
                body_part = clean_q[first_brace:] if first_brace != -1 else clean_q
                body_vars = set(_VAR_REF_RE.findall(body_part))
                required_vars = sorted(body_vars - defaulted_vars)
                if required_vars:
                    provided = set(variables.keys()) if variables is not None else set()
                    missing = [v for v in required_vars if v not in provided]
                    if missing:
                        variable_or_injection_issues += 1
                        issues.append(
                            GraphQLAuditIssue(
                                turn_index=turn_idx,
                                rule_id="GQL003",
                                severity="error",
                                source=source,
                                detail=(
                                    f"GraphQL query uses variable(s) {missing} missing from "
                                    f"`variables` payload."
                                ),
                            )
                        )

                for lit in literals:
                    if _SENSITIVE_LITERAL_RE.search(lit) is not None:
                        variable_or_injection_issues += 1
                        issues.append(
                            GraphQLAuditIssue(
                                turn_index=turn_idx,
                                rule_id="GQL003",
                                severity="error",
                                source=source,
                                detail=(
                                    "Raw sensitive credential, PII, or escape literal interpolated "
                                    "directly inside GraphQL query instead of `$variables`."
                                ),
                            )
                        )
                        break

                # GQL004: Masked GraphQL `errors` array under HTTP 200
                if (
                    200 <= inter.response.status_code < 300
                    and resp_payload is not None
                    and isinstance(resp_payload.get("errors"), list)
                    and len(resp_payload["errors"]) > 0
                ):
                    masked_errors += 1
                    issues.append(
                        GraphQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="GQL004",
                            severity="error",
                            source=source,
                            detail=(
                                f"Masked GraphQL failure under HTTP {inter.response.status_code} "
                                f"({len(resp_payload['errors'])} error entry/entries)."
                            ),
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return GraphQLAuditReport(
        turns_checked=turns_checked,
        operations_checked=operations_checked,
        dos_violations=dos_violations,
        mutation_or_introspection=mutation_or_introspection,
        variable_or_injection_issues=variable_or_injection_issues,
        masked_errors=masked_errors,
        issues=issues,
        passed=passed,
    )


def render_graphql_text(report: GraphQLAuditReport) -> str:
    """Format GraphQLAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"GraphQL Query Safety & Complexity Audit: {status}",
        f"  Turns Checked          : {report.turns_checked}",
        f"  Operations Checked     : {report.operations_checked}",
        f"  Depth / Alias DoS      : {report.dos_violations}",
        f"  Mutation/Introspection : {report.mutation_or_introspection}",
        f"  Var / Literal Issues   : {report.variable_or_injection_issues}",
        f"  Masked HTTP-200 Errors : {report.masked_errors}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.source}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_graphql_markdown(report: GraphQLAuditReport) -> str:
    """Format GraphQLAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## GraphQL Query Safety & Complexity Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Operations Checked**: {report.operations_checked}",
        f"- **Depth / Alias DoS (GQL001)**: {report.dos_violations}",
        f"- **Mutations / Introspection (GQL002)**: {report.mutation_or_introspection}",
        f"- **Variable / Literal Issues (GQL003)**: {report.variable_or_injection_issues}",
        f"- **Masked HTTP-200 Errors (GQL004)**: {report.masked_errors}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Turn | Source | Severity | Detail |", "| --- | ---: | --- | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.source}` | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_graphql_audit_cli(
    target: Path,
    *,
    graphql_tools: Sequence[str] | None = None,
    max_depth: int = 5,
    max_aliases: int = 10,
    allow_mutations: bool = False,
    allow_introspection: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run GraphQL endpoint and tool safety audit via CLI."""
    try:
        report = audit_graphql_queries(
            target,
            graphql_tools=graphql_tools,
            max_depth=max_depth,
            max_aliases=max_aliases,
            allow_mutations=allow_mutations,
            allow_introspection=allow_introspection,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_graphql_markdown(report)
    else:
        rendered = render_graphql_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
