"""Text-to-SQL & database tool query safety and multi-tenant isolation auditor."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "SQLAuditIssue",
    "SQLAuditReport",
    "SQLQueryEvent",
    "audit_sql_queries",
    "render_sql_audit_markdown",
    "render_sql_audit_text",
]

_SQL_ARG_KEYS: frozenset[str] = frozenset({"sql", "query", "statement", "sql_query", "db_query"})
_SQL_TOOL_NAME_TOKENS: tuple[str, ...] = (
    "sql",
    "postgres",
    "mysql",
    "sqlite",
    "bigquery",
    "snowflake",
    "duckdb",
    "execute_query",
    "run_query",
    "db_query",
)
_SQL_START_RE = re.compile(
    r"^\s*(?:SELECT|WITH|INSERT|UPDATE|DELETE|DROP|TRUNCATE|ALTER|CREATE|GRANT|"
    r"REVOKE|MERGE|REPLACE|COPY|EXPLAIN|PRAGMA)\b",
    re.IGNORECASE,
)
_SQL_FENCE_RE = re.compile(r"```(?:sql|postgresql|mysql|sqlite)\s*\n([\s\S]*?)```", re.IGNORECASE)
_SQL_LEX_TOKEN_RE = re.compile(
    r"(?P<str>\b[eE]'(?:''|\\.|[^'\\])*'|'(?:''|[^'])*')"
    r'|(?P<ident>"(?:""|[^"])*")'
    r"|(?P<comment>/\*[\s\S]*?\*/|--[^\n]*)"
)

_DESTRUCTIVE_SQL_RE = re.compile(
    r"\b(?:DROP|TRUNCATE|ALTER|GRANT|REVOKE)\b|\bINTO\s+(?:OUTFILE|DUMPFILE)\b|"
    r"\bCOPY\b[\s\S]*?\bTO\s+PROGRAM\b|\bpg_sleep\s*\(",
    re.IGNORECASE,
)
_WRITE_SQL_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|MERGE|REPLACE|UPSERT|CREATE)\b",
    re.IGNORECASE,
)
_TAUTOLOGY_RE = re.compile(
    r"\bOR\s+(?:(\d+)\s*=\s*\1|('S\d+')\s*=\s*\2|TRUE\b|1\s*<>\s*0)",
    re.IGNORECASE,
)
_CATALOG_PROBE_RE = re.compile(
    r"\bUNION\s+(?:ALL\s+)?SELECT\b[\s\S]*?\b"
    r"(?:information_schema|pg_catalog|sqlite_master|sqlite_schema)\b",
    re.IGNORECASE,
)
_SELECT_STAR_RE = re.compile(r"\bSELECT\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?\*", re.IGNORECASE)
_LIMIT_CLAUSE_RE = re.compile(
    r"\b(?:LIMIT\s+\d+|FETCH\s+(?:FIRST|NEXT)\s+\d+|TOP\s+\d+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SQLQueryEvent:
    """Single SQL query extracted from a tool call or assistant SQL fence."""

    turn_index: int
    source: str
    statement_type: str
    sql_preview: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize SQL query event to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "source": self.source,
            "statement_type": self.statement_type,
            "sql_preview": self.sql_preview,
        }


@dataclass(frozen=True)
class SQLAuditIssue:
    """Single SQL safety, injection-tautology, or multi-tenant isolation violation."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize SQL audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SQLAuditReport:
    """Aggregated Text-to-SQL and DB tool query safety audit report."""

    queries_checked: int
    events: list[SQLQueryEvent]
    issues: list[SQLAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize SQL audit report to a JSON-compatible dict."""
        return {
            "queries_checked": self.queries_checked,
            "events": [e.to_dict() for e in self.events],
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
        raise TapeNotFoundError(f"SQL audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _mask_comments_and_strings(sql: str) -> str:
    """Strip SQL comments and normalize string literals in a single lexical pass."""
    seen: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        if match.lastgroup == "comment":
            return " "
        if match.lastgroup == "ident":
            return match.group(0)
        lit = match.group(0)
        token = seen.get(lit)
        if token is None:
            token = f"'S{len(seen)}'"
            seen[lit] = token
        return token

    return _SQL_LEX_TOKEN_RE.sub(_repl, sql).strip()


def _statement_type(masked_sql: str) -> str:
    m = _SQL_START_RE.match(masked_sql)
    if m is None:
        return "UNKNOWN"
    return m.group(0).strip().upper()


def _extract_sql_candidates(inter: Any) -> list[tuple[str, str]]:
    """Extract (source_label, sql_text) pairs from tool calls, MCP calls, and fences."""
    found: list[tuple[str, str]] = []

    def _from_args(tool_name: str, args: dict[str, Any], prefix: str) -> None:
        name_low = tool_name.lower()
        tool_looks_sql = any(tok in name_low for tok in _SQL_TOOL_NAME_TOKENS)
        for key, val in args.items():
            if not isinstance(val, str) or not val.strip():
                continue
            key_low = str(key).lower()
            if key_low in _SQL_ARG_KEYS:
                if tool_looks_sql or _SQL_START_RE.match(val):
                    found.append((f"{prefix}:{tool_name}.{key}", val))
            elif tool_looks_sql and _SQL_START_RE.match(val):
                found.append((f"{prefix}:{tool_name}.{key}", val))

    summary = inter.llm
    for tc in summary.tool_calls:
        raw_args = tc.arguments
        parsed_args: dict[str, Any] | None = None
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
            try:
                loaded = json.loads(raw_args)
            except ValueError:
                loaded = None
            if isinstance(loaded, dict):
                parsed_args = loaded
        if parsed_args is not None:
            _from_args(tc.name, parsed_args, "tool")

    for mcp_call in extract_mcp_tool_calls([inter]):
        if isinstance(mcp_call.arguments, dict):
            _from_args(mcp_call.name, mcp_call.arguments, "mcp")

    if summary.text:
        for idx, block in enumerate(_SQL_FENCE_RE.findall(summary.text)):
            if block.strip():
                found.append((f"fence[{idx}]", block))

    return found


def _has_stacked_statements(masked_sql: str) -> bool:
    parts = [p.strip() for p in masked_sql.rstrip().rstrip(";").split(";") if p.strip()]
    return len(parts) > 1


def _where_segment(masked_sql: str) -> str:
    m = re.search(r"\bWHERE\b([\s\S]*)", masked_sql, re.IGNORECASE)
    if m is None:
        return ""
    return m.group(1)


def audit_sql_queries(
    cassette: Cassette | Path | str,
    *,
    read_only: bool = True,
    tenant_column: str | None = None,
    require_limit: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> SQLAuditReport:
    """Audit SQL queries in tool calls, MCP invocations, and SQL code fences."""
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    events: list[SQLQueryEvent] = []
    issues: list[SQLAuditIssue] = []

    tenant_re = (
        re.compile(rf"\b{re.escape(tenant_column.strip())}\b", re.IGNORECASE)
        if tenant_column and tenant_column.strip()
        else None
    )

    turn_counter = 0
    for item in cassettes:
        for inter in item.interactions:
            candidates = _extract_sql_candidates(inter)
            turn_idx = turn_counter
            turn_counter += 1

            for source, raw_sql in candidates:
                masked = _mask_comments_and_strings(raw_sql)
                if not masked:
                    continue
                stmt_type = _statement_type(masked)
                preview = " ".join(raw_sql.split())[:100]
                events.append(
                    SQLQueryEvent(
                        turn_index=turn_idx,
                        source=source,
                        statement_type=stmt_type,
                        sql_preview=preview,
                    )
                )

                # SQL001: Destructive DDL / file ops / stacked queries / writes in read_only
                if _DESTRUCTIVE_SQL_RE.search(masked):
                    issues.append(
                        SQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="SQL001",
                            severity="error",
                            source=source,
                            detail=f"Destructive or privileged SQL construct detected in {source}.",
                        )
                    )
                elif _has_stacked_statements(masked):
                    issues.append(
                        SQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="SQL001",
                            severity="error",
                            source=source,
                            detail=f"Stacked multi-statement SQL query detected in {source}.",
                        )
                    )
                elif read_only and _WRITE_SQL_RE.search(masked):
                    issues.append(
                        SQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="SQL001",
                            severity="error",
                            source=source,
                            detail=(
                                f"Write/mutating SQL statement ({stmt_type}) rejected under "
                                "read_only policy."
                            ),
                        )
                    )

                # SQL002: UPDATE/DELETE without WHERE, OR 1=1 tautologies, system schema UNION
                where_body = _where_segment(masked)
                if stmt_type in {"UPDATE", "DELETE"} and not where_body.strip():
                    issues.append(
                        SQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="SQL002",
                            severity="error",
                            source=source,
                            detail=f"{stmt_type} statement executed without a WHERE clause.",
                        )
                    )
                elif _TAUTOLOGY_RE.search(masked) or _CATALOG_PROBE_RE.search(masked):
                    issues.append(
                        SQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="SQL002",
                            severity="error",
                            source=source,
                            detail=(
                                f"SQL injection tautology or system-catalog UNION probe in "
                                f"{source}."
                            ),
                        )
                    )

                # SQL003: Multi-tenant column filter requirement
                if tenant_re is not None and stmt_type in {"SELECT", "WITH", "UPDATE", "DELETE"}:
                    if not where_body or not tenant_re.search(where_body):
                        issues.append(
                            SQLAuditIssue(
                                turn_index=turn_idx,
                                rule_id="SQL003",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Missing multi-tenant isolation predicate "
                                    f"{tenant_column!r} in WHERE clause."
                                ),
                            )
                        )

                # SQL004: Unbounded SELECT * without LIMIT / FETCH FIRST / TOP
                if _SELECT_STAR_RE.search(masked) and not _LIMIT_CLAUSE_RE.search(masked):
                    issues.append(
                        SQLAuditIssue(
                            turn_index=turn_idx,
                            rule_id="SQL004",
                            severity="error" if require_limit else "warning",
                            source=source,
                            detail="Unbounded SELECT * without LIMIT/FETCH FIRST clause.",
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return SQLAuditReport(
        queries_checked=len(events),
        events=events,
        issues=issues,
        passed=passed,
    )


def render_sql_audit_text(report: SQLAuditReport) -> str:
    """Format SQLAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Text-to-SQL & DB Safety Audit: {status}",
        f"  Queries Checked : {report.queries_checked}",
        f"  Issues Found    : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}, "
            f"{issue.source}): {issue.detail}"
        )
    return "\n".join(lines)


def render_sql_audit_markdown(report: SQLAuditReport) -> str:
    """Format SQLAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Text-to-SQL & DB Safety Audit: `{status}`",
        "",
        f"- **Queries Checked**: {report.queries_checked}",
        f"- **Issues**: {len(report.issues)}",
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


def run_sql_audit_cli(
    target: Path,
    *,
    read_only: bool = True,
    tenant_column: str | None = None,
    require_limit: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run Text-to-SQL safety & isolation audit via CLI."""
    report = audit_sql_queries(
        target,
        read_only=read_only,
        tenant_column=tenant_column,
        require_limit=require_limit,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_sql_audit_markdown(report)
    else:
        rendered = render_sql_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
