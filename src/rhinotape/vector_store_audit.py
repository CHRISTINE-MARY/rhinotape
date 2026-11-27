"""Vector database upsert, dimension integrity, delete guard, and multi-tenant auditor."""

from __future__ import annotations

import json
import math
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
    "VectorStoreIssue",
    "VectorStoreReport",
    "audit_vector_store",
    "render_vector_markdown",
    "render_vector_text",
]

_VEC_TOOL_RE = re.compile(r"(?i)(?:vector|pinecone|qdrant|weaviate|milvus|chroma|pgvector)")
_QDRANT_COLLECTION_RE = re.compile(r"/collections/([^/]+)")
_SCOPE_KEYS = ("namespace", "partition", "tenant", "tenant_id", "org_id")


@dataclass(frozen=True)
class VectorStoreIssue:
    """Single vector database multi-tenant, wipe, dimension, or retrieval-bloat defect."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize vector store audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VectorStoreReport:
    """Aggregated vector database operations hygiene and tenant-isolation report."""

    turns_checked: int
    operations_checked: int
    unscoped_queries: int
    unsafe_deletes: int
    dimension_errors: int
    topk_warnings: int
    issues: list[VectorStoreIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize vector store audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "operations_checked": self.operations_checked,
            "unscoped_queries": self.unscoped_queries,
            "unsafe_deletes": self.unsafe_deletes,
            "dimension_errors": self.dimension_errors,
            "topk_warnings": self.topk_warnings,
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
        raise TapeNotFoundError(f"Vector store audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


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


def _infer_op_kind(name_or_path: str, method: str, payload: Mapping[str, Any]) -> str:
    low = name_or_path.lower()
    if "delete" in low or "remove" in low or "purge" in low or method == "DELETE":
        return "delete"
    if (
        "upsert" in low
        or "insert" in low
        or "add_vector" in low
        or isinstance(payload.get("vectors"), list)
        or (
            isinstance(payload.get("points"), list)
            and payload["points"]
            and isinstance(payload["points"][0], Mapping)
            and ("vector" in payload["points"][0] or "values" in payload["points"][0])
            and "search" not in low
            and "query" not in low
        )
    ):
        return "upsert"
    return "query"


def _collection_key(url: str, payload: Mapping[str, Any]) -> str:
    col = payload.get("collection") or payload.get("collection_name") or payload.get("index")
    if isinstance(col, str) and col.strip():
        return col.strip().lower()
    m = _QDRANT_COLLECTION_RE.search(urlsplit(url).path)
    if m is not None:
        return m.group(1).lower()
    host = urlsplit(url).netloc.lower()
    return host or "default"


def _extract_vector_ops(
    inter: Interaction,
    custom_tools: frozenset[str] | None,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Return `[(source, collection_key, op_kind, payload), ...]`."""
    ops: list[tuple[str, str, str, dict[str, Any]]] = []
    parsed_url = urlsplit(inter.request.url)
    req_path = parsed_url.path.lower()
    body = _parse_json_dict(inter.request.body)

    is_vec_http = (
        "/vectors/" in req_path
        or "/points" in req_path
        or (
            req_path.rstrip("/").endswith("/query")
            and ("vector" in body or "topK" in body or "top_k" in body)
        )
    )
    if is_vec_http and body:
        kind = _infer_op_kind(req_path, inter.request.method.upper(), body)
        ops.append(("http", _collection_key(inter.request.url, body), kind, body))

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_dict(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for name, args in all_calls:
        matches = (
            name.lower() in custom_tools
            if custom_tools is not None
            else _VEC_TOOL_RE.search(name) is not None
        )
        if not matches:
            continue
        kind = _infer_op_kind(name, "POST", args)
        col = _collection_key(inter.request.url, args)
        ops.append((name, col, kind, args))

    return ops


def _has_tenant_scope(payload: Mapping[str, Any]) -> bool:
    for key in _SCOPE_KEYS:
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return True
    for fkey in ("filter", "where"):
        flt = payload.get(fkey)
        if isinstance(flt, Mapping) and len(flt) > 0:
            return True
    return False


def _extract_vector_float_error(vec: Any) -> str | None:
    if not isinstance(vec, list):
        return "Vector payload must be a list of floats."
    if len(vec) == 0:
        return "Vector payload is empty (`[]`)."
    for idx, val in enumerate(vec):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            return f"Vector contains non-finite or non-numeric element at index {idx}: {val!r}."
    return None


def audit_vector_store(
    cassette: Cassette | Path | str,
    *,
    vector_tools: Sequence[str] | None = None,
    require_tenant_scope: bool = True,
    max_top_k: int = 50,
    strict_topk: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> VectorStoreReport:
    """Audit vector DB searches, upserts, and deletes for tenant scope, dims, and bloat."""
    if isinstance(max_top_k, bool) or max_top_k < 1:
        raise ValueError(f"max_top_k must be >= 1, got {max_top_k!r}")

    custom_tools = (
        frozenset(t.strip().lower() for t in vector_tools if t.strip())
        if vector_tools is not None
        else None
    )
    if vector_tools is not None and not custom_tools:
        raise ValueError("vector_tools cannot be empty when specified.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[VectorStoreIssue] = []
    turns_checked = 0
    operations_checked = 0
    unscoped_queries = 0
    unsafe_deletes = 0
    dimension_errors = 0
    topk_warnings = 0

    for item in cassettes:
        expected_dims: dict[str, int] = {}

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            for source, col_key, kind, payload in _extract_vector_ops(inter, custom_tools):
                operations_checked += 1

                if kind == "query":
                    # VEC001: Multi-tenant namespace/filter omission
                    if require_tenant_scope and not _has_tenant_scope(payload):
                        unscoped_queries += 1
                        issues.append(
                            VectorStoreIssue(
                                turn_index=turn_idx,
                                rule_id="VEC001",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Unscoped vector query on {col_key!r}: omits both "
                                    f"`namespace`/`tenant` and metadata `filter`."
                                ),
                            )
                        )

                    # VEC003 (query vector integrity + dimension consistency)
                    for qk in ("vector", "query_vector", "values"):
                        if qk in payload and payload[qk] is not None:
                            qvec = payload[qk]
                            err = _extract_vector_float_error(qvec)
                            if err is not None:
                                dimension_errors += 1
                                issues.append(
                                    VectorStoreIssue(
                                        turn_index=turn_idx,
                                        rule_id="VEC003",
                                        severity="error",
                                        source=source,
                                        detail=err,
                                    )
                                )
                            elif isinstance(qvec, list):
                                prev_dim = expected_dims.get(col_key)
                                if prev_dim is None:
                                    expected_dims[col_key] = len(qvec)
                                elif len(qvec) != prev_dim:
                                    dimension_errors += 1
                                    issues.append(
                                        VectorStoreIssue(
                                            turn_index=turn_idx,
                                            rule_id="VEC003",
                                            severity="error",
                                            source=source,
                                            detail=(
                                                f"Query vector dim {len(qvec)} mismatches "
                                                f"{col_key!r} index dim {prev_dim}."
                                            ),
                                        )
                                    )
                            break

                    # VEC004: Overly wide top_k or includeValues payload bloat
                    topk_sev = "error" if strict_topk else "warning"
                    raw_k = payload.get("top_k") or payload.get("topK") or payload.get("limit")
                    if isinstance(raw_k, int) and not isinstance(raw_k, bool) and raw_k > max_top_k:
                        topk_warnings += 1
                        issues.append(
                            VectorStoreIssue(
                                turn_index=turn_idx,
                                rule_id="VEC004",
                                severity=topk_sev,
                                source=source,
                                detail=f"Vector query top_k={raw_k} exceeds max_top_k={max_top_k}.",
                            )
                        )
                    if (
                        payload.get("includeValues") is True
                        or payload.get("include_values") is True
                        or payload.get("with_vector") is True
                    ):
                        topk_warnings += 1
                        issues.append(
                            VectorStoreIssue(
                                turn_index=turn_idx,
                                rule_id="VEC004",
                                severity=topk_sev,
                                source=source,
                                detail=(
                                    "Vector query requested `includeValues`/`with_vector=true`, "
                                    "bloating response payloads."
                                ),
                            )
                        )

                elif kind == "delete":
                    # VEC002: deleteAll=true or completely unfiltered wipe
                    has_ids = (
                        isinstance(payload.get("ids"), list) and len(payload["ids"]) > 0
                    ) or (isinstance(payload.get("points"), list) and len(payload["points"]) > 0)
                    has_filter = any(
                        isinstance(payload.get(fk), Mapping) and len(payload[fk]) > 0
                        for fk in ("filter", "where")
                    )
                    if (
                        payload.get("deleteAll") is True
                        or payload.get("delete_all") is True
                        or (not has_ids and not has_filter)
                    ):
                        unsafe_deletes += 1
                        issues.append(
                            VectorStoreIssue(
                                turn_index=turn_idx,
                                rule_id="VEC002",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Unfiltered vector collection wipe (`deleteAll` or missing "
                                    f"`ids`/`filter`) on {col_key!r}."
                                ),
                            )
                        )

                elif kind == "upsert":
                    # VEC003: Check point IDs, finite floats, non-empty & uniform dimensions
                    records = payload.get("vectors")
                    if not isinstance(records, list):
                        records = payload.get("points")
                    if isinstance(records, list):
                        for rec in records:
                            if not isinstance(rec, Mapping):
                                continue
                            rec_id = rec.get("id")
                            valid_id = (isinstance(rec_id, str) and bool(rec_id.strip())) or (
                                isinstance(rec_id, int) and not isinstance(rec_id, bool)
                            )
                            if not valid_id:
                                dimension_errors += 1
                                issues.append(
                                    VectorStoreIssue(
                                        turn_index=turn_idx,
                                        rule_id="VEC003",
                                        severity="error",
                                        source=source,
                                        detail="Vector upsert item missing valid point `id`.",
                                    )
                                )
                            vec = rec.get("values")
                            if vec is None:
                                vec = rec.get("vector")
                            if vec is None:
                                vec = rec.get("embedding")
                            if vec is not None:
                                err = _extract_vector_float_error(vec)
                                if err is not None:
                                    dimension_errors += 1
                                    issues.append(
                                        VectorStoreIssue(
                                            turn_index=turn_idx,
                                            rule_id="VEC003",
                                            severity="error",
                                            source=source,
                                            detail=err,
                                        )
                                    )
                                elif isinstance(vec, list):
                                    prev_dim = expected_dims.get(col_key)
                                    if prev_dim is None:
                                        expected_dims[col_key] = len(vec)
                                    elif len(vec) != prev_dim:
                                        dimension_errors += 1
                                        issues.append(
                                            VectorStoreIssue(
                                                turn_index=turn_idx,
                                                rule_id="VEC003",
                                                severity="error",
                                                source=source,
                                                detail=(
                                                    f"Upsert vector dim {len(vec)} mismatches "
                                                    f"{col_key!r} dim {prev_dim}."
                                                ),
                                            )
                                        )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return VectorStoreReport(
        turns_checked=turns_checked,
        operations_checked=operations_checked,
        unscoped_queries=unscoped_queries,
        unsafe_deletes=unsafe_deletes,
        dimension_errors=dimension_errors,
        topk_warnings=topk_warnings,
        issues=issues,
        passed=passed,
    )


def render_vector_text(report: VectorStoreReport) -> str:
    """Format VectorStoreReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Vector DB Multi-Tenant & Dimension Audit: {status}",
        f"  Turns Checked       : {report.turns_checked}",
        f"  Operations Checked  : {report.operations_checked}",
        f"  Unscoped Queries    : {report.unscoped_queries}",
        f"  Unsafe Wipes/Deletes: {report.unsafe_deletes}",
        f"  Dimension Errors    : {report.dimension_errors}",
        f"  Top-K/Payload Warns : {report.topk_warnings}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.source}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_vector_markdown(report: VectorStoreReport) -> str:
    """Format VectorStoreReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Vector DB Multi-Tenant & Dimension Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Operations Checked**: {report.operations_checked}",
        f"- **Unscoped Tenant Queries (VEC001)**: {report.unscoped_queries}",
        f"- **Unsafe Collection Wipes (VEC002)**: {report.unsafe_deletes}",
        f"- **Dimension / Float / ID Errors (VEC003)**: {report.dimension_errors}",
        f"- **Excessive `top_k` / Raw Vector Fetches (VEC004)**: {report.topk_warnings}",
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


def run_vector_audit_cli(
    target: Path,
    *,
    vector_tools: Sequence[str] | None = None,
    require_tenant_scope: bool = True,
    max_top_k: int = 50,
    strict_topk: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run vector database multi-tenant & dimension audit via CLI."""
    try:
        report = audit_vector_store(
            target,
            vector_tools=vector_tools,
            require_tenant_scope=require_tenant_scope,
            max_top_k=max_top_k,
            strict_topk=strict_topk,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_vector_markdown(report)
    else:
        rendered = render_vector_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
