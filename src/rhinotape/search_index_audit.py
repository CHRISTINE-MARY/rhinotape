"""Enterprise search index wipe, tenant ACL bypass, PII indexing, & tuning auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "SearchIndexIssue",
    "SearchIndexReport",
    "audit_search_index",
    "render_search_index_markdown",
    "render_search_index_text",
]

_SRH_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:elasticsearch|opensearch|algolia|typesense|meilisearch|"
    r"azure_search|delete_index|delete_by_query|reindex|update_index_settings|"
    r"create_search_key|configure_index)(?:$|_)"
)
_SENSITIVE_FIELDS: frozenset[str] = frozenset(
    {
        "ssn",
        "social_security",
        "password",
        "password_hash",
        "api_key",
        "secret_key",
        "credit_card",
        "cvv",
        "private_key",
    }
)
_ADMIN_KEY_SCOPES: frozenset[str] = frozenset(
    {"*", "admin", "deleteobject", "addobject", "editsettings", "deleteindex"}
)
_DEV_ENVS: frozenset[str] = frozenset({"dev", "test", "local"})


@dataclass(frozen=True)
class SearchIndexIssue:
    """Single enterprise search index wipe, ACL bypass, PII exposure, or config issue."""

    turn_index: int
    rule_id: str
    severity: str
    index_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize search index audit issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "index_name": self.index_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SearchIndexReport:
    """Aggregated enterprise search index, document ACL, & relevance safety report."""

    cassette_path: str
    search_operations: int
    destructive_index_ops: int
    issues: list[SearchIndexIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity search index issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize search index audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "search_operations": self.search_operations,
            "destructive_index_ops": self.destructive_index_ops,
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
        raise TapeNotFoundError(f"Search index audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _parse_json_mapping(raw: Any) -> dict[str, Any]:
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


def _is_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _index_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("index_name", "index", "target_index", "source_index", "key_name"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_result_window: int,
) -> tuple[int, int, list[SearchIndexIssue]]:
    ops = 0
    destructive = 0
    issues: list[SearchIndexIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_search_arg = any(
            k in args
            for k in (
                "acl_filter_enabled",
                "tenant_filter_required",
                "searchable_attributes",
                "unmasked_fields",
                "max_result_window",
                "number_of_replicas",
                "key_scopes",
                "alias_swap",
                "anonymous_access",
                "fielddata",
                "public_searchable_key",
            )
        )
        if not (_SRH_TOOL_RE.search(cname) or has_search_arg):
            continue

        ops += 1
        label = _index_label(args, cname)
        confirmed = bool(args.get("confirmed"))
        low_name = cname.lower()

        # SRH001: Unconfirmed destructive index deletion, match_all wipe, or risky reindex
        query_val = args.get("query")
        query_blob = (
            json.dumps(query_val) if isinstance(query_val, Mapping) else str(query_val or "")
        )
        is_del_index = "delete_index" in low_name
        is_match_all = "delete_by_query" in low_name and "match_all" in query_blob.lower()
        is_reindex_drop = "reindex" in low_name and args.get("drop_source") is True
        if is_del_index or is_match_all or is_reindex_drop:
            destructive += 1
        if (
            is_del_index or is_match_all or (is_reindex_drop and args.get("alias_swap") is not True)
        ) and not confirmed:
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH001",
                    severity="error",
                    index_name=label,
                    detail=(
                        "Destructive search index drop, match_all wipe, or un-aliased "
                        "reindex attempted without confirmed=True."
                    ),
                )
            )

        # SRH002: Cross-tenant ACL bypass or admin/write scopes in public search key
        if args.get("acl_filter_enabled") is False or args.get("tenant_filter_required") is False:
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH002",
                    severity="error",
                    index_name=label,
                    detail="Document-level ACL or tenant isolation filter explicitly disabled.",
                )
            )

        is_pub_key = args.get("public_searchable_key") is True or (
            "create_search_key" in low_name
            and str(args.get("visibility") or "").strip().lower() == "public"
        )
        scopes = args.get("key_scopes")
        if is_pub_key and isinstance(scopes, list):
            bad_scopes = [
                str(s).strip() for s in scopes if str(s).strip().lower() in _ADMIN_KEY_SCOPES
            ]
            if bad_scopes:
                issues.append(
                    SearchIndexIssue(
                        turn_index=turn_index,
                        rule_id="SRH002",
                        severity="error",
                        index_name=label,
                        detail=f"Public search API key grants admin/write scopes: {bad_scopes}.",
                    )
                )

        # SRH003: Sensitive PII/secrets searchable or anonymous access enabled
        exposed_fields: list[str] = []
        for fkey in ("searchable_attributes", "unmasked_fields"):
            fvals = args.get(fkey)
            if isinstance(fvals, list):
                for item in fvals:
                    norm = str(item).strip().lower()
                    if norm in _SENSITIVE_FIELDS and norm not in exposed_fields:
                        exposed_fields.append(norm)
        if exposed_fields:
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH003",
                    severity="error",
                    index_name=label,
                    detail=f"Sensitive PII/credential field(s) indexed: {exposed_fields}.",
                )
            )

        if args.get("anonymous_access") is True:
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH003",
                    severity="error",
                    index_name=label,
                    detail="Search cluster/index permits unauthenticated anonymous_access=True.",
                )
            )

        # SRH004: Excess max_result_window, heap fielddata=True, or 0 replicas in production
        win = args.get("max_result_window")
        if _is_number(win) and float(win) > max_result_window:
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH004",
                    severity="warning",
                    index_name=label,
                    detail=(
                        f"Index max_result_window ({win}) exceeds limit ({max_result_window})."
                    ),
                )
            )

        if args.get("fielddata") is True:
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH004",
                    severity="warning",
                    index_name=label,
                    detail="Unbounded JVM heap fielddata=True enabled on analyzed text field.",
                )
            )

        replicas = args.get("number_of_replicas")
        env = str(args.get("environment") or "").strip().lower()
        if (
            "number_of_replicas" in args
            and _is_number(replicas)
            and int(replicas) == 0
            and env not in _DEV_ENVS
        ):
            issues.append(
                SearchIndexIssue(
                    turn_index=turn_index,
                    rule_id="SRH004",
                    severity="warning",
                    index_name=label,
                    detail="Production search index configured with number_of_replicas=0.",
                )
            )

    return ops, destructive, issues


def audit_search_index(
    target: Cassette | Path | str,
    *,
    max_result_window: int = 50000,
    encryption_key: str | bytes | None = None,
) -> SearchIndexReport:
    """Audit enterprise search index wipes, document ACLs, PII indexing, & settings."""
    if max_result_window < 1:
        raise ValueError("max_result_window must be >= 1")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    destructive = 0
    issues: list[SearchIndexIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, d, found = _audit_single_interaction(
                inter,
                turn_index,
                max_result_window=max_result_window,
            )
            ops += o
            destructive += d
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return SearchIndexReport(
        cassette_path=cpath,
        search_operations=ops,
        destructive_index_ops=destructive,
        issues=issues,
    )


def render_search_index_text(report: SearchIndexReport) -> str:
    """Render human-readable text summary for enterprise search index audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Enterprise Search Index & ACL Audit [{status}] ({report.cassette_path})",
        f"Search ops: {report.search_operations} | "
        f"Destructive ops: {report.destructive_index_ops} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.index_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_search_index_markdown(report: SearchIndexReport) -> str:
    """Render Markdown summary for enterprise search index audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Enterprise Search Index, Document ACL & Relevance Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Search operations**: {report.search_operations}",
        f"- **Destructive index ops**: {report.destructive_index_ops}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Index / Key | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | `{i.index_name}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_search_index_cli(
    target: Path,
    *,
    max_result_window: int = 50000,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape search-index-audit`."""
    try:
        report = audit_search_index(
            target,
            max_result_window=max_result_window,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, TapeError) else 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_search_index_markdown(report)
    else:
        rendered = render_search_index_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1
