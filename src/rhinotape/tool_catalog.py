"""Tool catalog bloat, schema token-tax, and duplicate-capability auditor."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "ToolCatalogIssue",
    "ToolCatalogReport",
    "audit_tool_catalog",
    "render_tool_catalog_markdown",
    "render_tool_catalog_text",
]

_STOPWORDS: frozenset[str] = frozenset({"the", "a", "an", "to", "of", "in", "and", "or", "for"})
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


@dataclass(frozen=True)
class ToolCatalogIssue:
    """Single oversized catalog, missing schema docs, duplicate tool, or token-tax issue."""

    turn_index: int
    rule_id: str
    severity: str
    tool_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ToolCatalogReport:
    """Aggregated tool catalog hygiene, duplication, and schema token-tax report."""

    turns_with_tools: int
    max_tools_observed: int
    total_schema_tokens_est: int
    duplicate_pairs: int
    issues: list[ToolCatalogIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool catalog audit report to a JSON-compatible dict."""
        return {
            "turns_with_tools": self.turns_with_tools,
            "max_tools_observed": self.max_tools_observed,
            "total_schema_tokens_est": self.total_schema_tokens_est,
            "duplicate_pairs": self.duplicate_pairs,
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
        raise TapeNotFoundError(f"Tool catalog target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_declared_tools(body: Any) -> tuple[list[dict[str, Any]], Any]:
    """Return normalized tool dicts {name, description, schema} plus raw tools payload."""
    if not isinstance(body, Mapping):
        return [], None
    raw_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
    raw_funcs = body.get("functions") if isinstance(body.get("functions"), list) else None
    raw_source = raw_tools if raw_tools is not None else raw_funcs
    if not isinstance(raw_source, list):
        return [], None

    normalized: list[dict[str, Any]] = []
    for entry in raw_source:
        if not isinstance(entry, Mapping):
            continue
        if isinstance(entry.get("functionDeclarations"), list):
            for decl in entry["functionDeclarations"]:
                if isinstance(decl, Mapping) and isinstance(decl.get("name"), str):
                    normalized.append(
                        {
                            "name": str(decl["name"]),
                            "description": str(decl.get("description") or ""),
                            "schema": decl.get("parameters") or {},
                        }
                    )
            continue
        fn = entry.get("function")
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
            normalized.append(
                {
                    "name": str(fn["name"]),
                    "description": str(fn.get("description") or ""),
                    "schema": fn.get("parameters") or {},
                }
            )
            continue
        if isinstance(entry.get("name"), str):
            schema = entry.get("parameters")
            if schema is None:
                schema = entry.get("input_schema")
            normalized.append(
                {
                    "name": str(entry["name"]),
                    "description": str(entry.get("description") or ""),
                    "schema": schema if isinstance(schema, Mapping) else {},
                }
            )
    return normalized, raw_source


def _capability_tokens(name: str, description: str) -> set[str]:
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    combined = f"{snake} {description.lower()}"
    return {tok for tok in _TOKEN_RE.findall(combined) if tok not in _STOPWORDS}


def audit_tool_catalog(
    cassette: Cassette | Path | str,
    *,
    max_tools_per_turn: int = 32,
    duplicate_similarity: float = 0.75,
    max_schema_token_share: float = 0.55,
    strict_token_tax: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> ToolCatalogReport:
    """Audit declared tool catalogs for bloat, missing docs, duplicates, and token tax."""
    if isinstance(max_tools_per_turn, bool) or max_tools_per_turn < 1:
        raise ValueError("max_tools_per_turn must be an integer >= 1")
    if (
        isinstance(duplicate_similarity, bool)
        or not math.isfinite(duplicate_similarity)
        or duplicate_similarity <= 0.0
        or duplicate_similarity > 1.0
    ):
        raise ValueError("duplicate_similarity must be a finite float in (0.0, 1.0]")
    if (
        isinstance(max_schema_token_share, bool)
        or not math.isfinite(max_schema_token_share)
        or max_schema_token_share <= 0.0
        or max_schema_token_share > 1.0
    ):
        raise ValueError("max_schema_token_share must be a finite float in (0.0, 1.0]")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[ToolCatalogIssue] = []
    turns_with_tools = 0
    max_tools_observed = 0
    total_schema_tokens_est = 0
    duplicate_pairs = 0

    turn_counter = 0
    for item in cassettes:
        for inter in item.interactions:
            turn_idx = turn_counter
            turn_counter += 1
            body = inter.request.body
            tools, raw_source = _extract_declared_tools(body)
            if not tools:
                continue

            turns_with_tools += 1
            max_tools_observed = max(max_tools_observed, len(tools))
            schema_tokens = len(json.dumps(raw_source, ensure_ascii=False)) // 4
            total_req_tokens = max(1, len(json.dumps(body, ensure_ascii=False)) // 4)
            total_schema_tokens_est += schema_tokens

            # CAT001: Oversized tool catalog
            if len(tools) > max_tools_per_turn:
                issues.append(
                    ToolCatalogIssue(
                        turn_index=turn_idx,
                        rule_id="CAT001",
                        severity="error",
                        tool_name="*",
                        detail=(f"Turn declares {len(tools)} tools (limit {max_tools_per_turn})."),
                    )
                )

            # CAT002: Undocumented tool or parameter schema
            token_sets: list[tuple[str, set[str]]] = []
            for tool in tools:
                name = str(tool["name"])
                desc = str(tool["description"]).strip()
                if len(desc) < 10:
                    issues.append(
                        ToolCatalogIssue(
                            turn_index=turn_idx,
                            rule_id="CAT002",
                            severity="error",
                            tool_name=name,
                            detail=(
                                f"Tool {name!r} has missing or micro description "
                                f"({len(desc)} chars)."
                            ),
                        )
                    )
                schema = tool.get("schema")
                props = schema.get("properties") if isinstance(schema, Mapping) else None
                if isinstance(props, Mapping) and len(props) >= 2:
                    missing_params = [
                        str(pk)
                        for pk, pspec in props.items()
                        if isinstance(pspec, Mapping)
                        and not str(pspec.get("description") or "").strip()
                        and "enum" not in pspec
                    ]
                    if missing_params:
                        issues.append(
                            ToolCatalogIssue(
                                turn_index=turn_idx,
                                rule_id="CAT002",
                                severity="error",
                                tool_name=name,
                                detail=(
                                    f"Tool {name!r} parameter(s) lack description/enum: "
                                    + ", ".join(missing_params)
                                ),
                            )
                        )
                token_sets.append((name, _capability_tokens(name, desc)))

            # CAT003: Ambiguous / near-duplicate tool capabilities
            for idx_a in range(len(token_sets)):
                name_a, toks_a = token_sets[idx_a]
                if len(toks_a) < 4:
                    continue
                for idx_b in range(idx_a + 1, len(token_sets)):
                    name_b, toks_b = token_sets[idx_b]
                    if len(toks_b) < 4:
                        continue
                    union = toks_a | toks_b
                    if not union:
                        continue
                    jaccard = len(toks_a & toks_b) / len(union)
                    if jaccard >= duplicate_similarity:
                        duplicate_pairs += 1
                        issues.append(
                            ToolCatalogIssue(
                                turn_index=turn_idx,
                                rule_id="CAT003",
                                severity="error",
                                tool_name=f"{name_a} / {name_b}",
                                detail=(
                                    f"Near-duplicate capability: {name_a!r} vs {name_b!r} "
                                    f"(Jaccard {jaccard:.2f} >= {duplicate_similarity:.2f})."
                                ),
                            )
                        )

            # CAT004: Schema token tax > max_schema_token_share
            share = schema_tokens / total_req_tokens
            if schema_tokens >= 200 and share > max_schema_token_share:
                issues.append(
                    ToolCatalogIssue(
                        turn_index=turn_idx,
                        rule_id="CAT004",
                        severity="error" if strict_token_tax else "warning",
                        tool_name="*",
                        detail=(
                            f"Tool schemas consume ~{schema_tokens} tokens "
                            f"({share * 100:.1f}% of request payload > "
                            f"{max_schema_token_share * 100:.0f}%)."
                        ),
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return ToolCatalogReport(
        turns_with_tools=turns_with_tools,
        max_tools_observed=max_tools_observed,
        total_schema_tokens_est=total_schema_tokens_est,
        duplicate_pairs=duplicate_pairs,
        issues=issues,
        passed=passed,
    )


def render_tool_catalog_text(report: ToolCatalogReport) -> str:
    """Format ToolCatalogReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Tool Catalog Bloat & Capability Audit: {status}",
        f"  Turns With Tools      : {report.turns_with_tools}",
        f"  Max Tools / Turn      : {report.max_tools_observed}",
        f"  Est Schema Tokens     : {report.total_schema_tokens_est}",
        f"  Duplicate Tool Pairs  : {report.duplicate_pairs}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}, "
            f"{issue.tool_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_tool_catalog_markdown(report: ToolCatalogReport) -> str:
    """Format ToolCatalogReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Tool Catalog Bloat & Capability Audit: `{status}`",
        "",
        f"- **Turns With Tools**: {report.turns_with_tools}",
        f"- **Max Tools / Turn**: {report.max_tools_observed}",
        f"- **Est Schema Tokens**: {report.total_schema_tokens_est}",
        f"- **Duplicate Pairs**: {report.duplicate_pairs}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Turn | Tool | Severity | Detail |", "| --- | ---: | --- | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.tool_name}` | "
                f"`{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_tool_catalog_cli(
    target: Path,
    *,
    max_tools_per_turn: int = 32,
    duplicate_similarity: float = 0.75,
    max_schema_token_share: float = 0.55,
    strict_token_tax: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run tool catalog bloat, duplication, and schema token-tax audit via CLI."""
    try:
        report = audit_tool_catalog(
            target,
            max_tools_per_turn=max_tools_per_turn,
            duplicate_similarity=duplicate_similarity,
            max_schema_token_share=max_schema_token_share,
            strict_token_tax=strict_token_tax,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_tool_catalog_markdown(report)
    else:
        rendered = render_tool_catalog_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
