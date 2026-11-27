"""Pagination, cursor-loop, invented-cursor, and truncated-collection tool auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "PaginationAuditIssue",
    "PaginationAuditReport",
    "audit_pagination",
    "render_pagination_markdown",
    "render_pagination_text",
]

_CURSOR_OUT_KEYS: tuple[str, ...] = (
    "next_cursor",
    "next_page_token",
    "end_cursor",
    "next_token",
)
_CURSOR_ARG_KEYS: frozenset[str] = frozenset(
    {"cursor", "page_token", "after", "starting_after", "next_cursor"}
)
_PAGE_POS_KEYS: frozenset[str] = _CURSOR_ARG_KEYS | frozenset({"page", "offset"})
_SIZE_ARG_KEYS: frozenset[str] = frozenset(
    {"limit", "page_size", "per_page", "first", "max_results"}
)
_LIST_FIELD_KEYS: tuple[str, ...] = ("items", "results", "data", "records", "issues", "entries")
_TRIVIAL_CURSORS: frozenset[str] = frozenset({"0", "1", "first", "start", "null", "none"})

_EXHAUSTIVE_CLAIM_RE = re.compile(
    r"(?i)\b(?:"
    r"complete list|all \d+ (?:items|records|results|tickets|orders|users|rows|entries)|"
    r"there are only \d+|none of your [\w\s]{1,25} match|checked every|in total across all"
    r")\b"
)
_TRUNCATION_ACK_RE = re.compile(
    r"(?i)\b(?:"
    r"more (?:pages|results|items)|first page|showing \d+ of|next page|"
    r"truncated|partial(?:ly)?|remaining \d+"
    r")\b"
)


@dataclass(frozen=True)
class PaginationAuditIssue:
    """Single unexhausted pagination, cursor-loop, invented-cursor, or page-size violation."""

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
class PaginationAuditReport:
    """Aggregated pagination traversal and completeness audit report."""

    paginated_results: int
    cursor_loops: int
    premature_claims: int
    issues: list[PaginationAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize pagination audit report to a JSON-compatible dict."""
        return {
            "paginated_results": self.paginated_results,
            "cursor_loops": self.cursor_loops,
            "premature_claims": self.premature_claims,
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
        raise TapeNotFoundError(f"Pagination audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _prompt_text(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    parts: list[str] = []
    if isinstance(body.get("system"), str):
        parts.append(str(body["system"]))
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            if role not in {"user", "system", "developer"}:
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                        parts.append(str(item["text"]))
    return "\n".join(parts)


def _extract_result_dicts(
    inter: Any,
    seen_ids: set[str],
) -> list[tuple[str, dict[str, Any]]]:
    """Return list of (source_label, payload_dict) from unseen tool/MCP/HTTP results."""
    found: list[tuple[str, dict[str, Any]]] = []
    body = inter.request.body
    if isinstance(body, Mapping) and isinstance(body.get("messages"), list):
        for msg in body["messages"]:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            msg_type = str(msg.get("type") or "").lower()
            items: list[tuple[str | None, Any]] = []
            if role == "tool":
                tcid = msg.get("tool_call_id")
                items.append((str(tcid) if isinstance(tcid, str) else None, msg.get("content")))
            elif msg_type == "function_call_output":
                cid = msg.get("call_id")
                items.append((str(cid) if isinstance(cid, str) else None, msg.get("output")))
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, Mapping) and str(blk.get("type") or "") == "tool_result":
                        tuid = blk.get("tool_use_id")
                        tid_str = str(tuid) if isinstance(tuid, str) else None
                        items.append((tid_str, blk.get("content")))
            for dedup_id, raw_payload in items:
                if dedup_id is not None:
                    if dedup_id in seen_ids:
                        continue
                    seen_ids.add(dedup_id)
                parsed: dict[str, Any] | None = None
                if isinstance(raw_payload, Mapping):
                    parsed = dict(raw_payload)
                elif isinstance(raw_payload, str) and raw_payload.strip().startswith("{"):
                    try:
                        loaded = json.loads(raw_payload)
                    except ValueError:
                        loaded = None
                    if isinstance(loaded, dict):
                        parsed = loaded
                if parsed is not None:
                    found.append((dedup_id or "tool_result", parsed))

    for mcp_call in extract_mcp_tool_calls([inter]):
        if isinstance(mcp_call.result, Mapping):
            found.append((f"mcp:{mcp_call.name}", dict(mcp_call.result)))

    if isinstance(inter.response.body, Mapping):
        resp_obj = inter.response.body
        if str(resp_obj.get("object") or "").lower() not in {"chat.completion", "message"}:
            found.append(("http_response", dict(resp_obj)))

    return found


def _inspect_pagination_dict(
    payload: Mapping[str, Any],
) -> tuple[bool, bool, str | None, list[str]]:
    """Return (is_paginated, has_more, next_cursor, all_cursor_strings)."""
    cursors_seen: list[str] = []
    next_cursor: str | None = None
    for key in _CURSOR_OUT_KEYS + ("cursor", "current_cursor"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            tok = val.strip()
            cursors_seen.append(tok)
            if key in _CURSOR_OUT_KEYS and next_cursor is None:
                next_cursor = tok

    has_more_flag: bool | None = None
    for flag_k in ("has_more", "has_next_page", "truncated", "is_truncated"):
        if isinstance(payload.get(flag_k), bool):
            has_more_flag = bool(payload[flag_k])
            break

    total_val = payload.get("total_count")
    if total_val is None:
        total_val = payload.get("total")
    partial_total = False
    if isinstance(total_val, int) and not isinstance(total_val, bool):
        for lk in _LIST_FIELD_KEYS:
            lst = payload.get(lk)
            if isinstance(lst, list) and 0 < len(lst) < total_val:
                partial_total = True
                break

    has_more = (
        has_more_flag is True
        or (next_cursor is not None and has_more_flag is not False)
        or partial_total
    )
    is_paginated = (
        has_more_flag is not None
        or next_cursor is not None
        or partial_total
        or isinstance(payload.get("total_pages"), int)
    )
    return is_paginated, has_more, next_cursor, cursors_seen


def _extract_tool_calls(inter: Any) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    for tc in inter.llm.tool_calls:
        raw_args = tc.arguments
        parsed: dict[str, Any] | None = None
        if isinstance(raw_args, dict):
            parsed = dict(raw_args)
        elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
            try:
                loaded = json.loads(raw_args)
            except ValueError:
                loaded = None
            if isinstance(loaded, dict):
                parsed = loaded
        if parsed is not None:
            calls.append((tc.name, parsed))
    for mcp_call in extract_mcp_tool_calls([inter]):
        if isinstance(mcp_call.arguments, dict):
            calls.append((mcp_call.name, dict(mcp_call.arguments)))
    return calls


def audit_pagination(
    cassette: Cassette | Path | str,
    *,
    max_page_size: int = 250,
    strict_page_size: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> PaginationAuditReport:
    """Audit tool/API pagination traversal, cursor loops, and premature claims."""
    if isinstance(max_page_size, bool) or max_page_size < 1:
        raise ValueError("max_page_size must be an integer >= 1")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[PaginationAuditIssue] = []
    paginated_results = 0
    cursor_loops = 0
    premature_claims = 0

    turn_counter = 0
    for item in cassettes:
        seen_result_ids: set[str] = set()
        known_cursors: set[str] = set()
        pending_cursors: dict[str, str] = {}
        seen_call_signatures: dict[tuple[str, str], int] = {}

        for inter in item.interactions:
            turn_idx = turn_counter
            turn_counter += 1
            prompt_txt = _prompt_text(inter.request.body)

            # 1) Inspect newly observed tool/HTTP results
            for src_label, payload in _extract_result_dicts(inter, seen_result_ids):
                is_pag, has_more, next_cur, cur_list = _inspect_pagination_dict(payload)
                known_cursors.update(cur_list)
                if not is_pag:
                    continue
                paginated_results += 1
                if has_more:
                    tok = next_cur or f"__unbounded_{src_label}_{turn_idx}"
                    pending_cursors[tok] = src_label
                else:
                    # Terminal page reached — clear un-named / prior pending cursor
                    pending_cursors.clear()

            # 2) Inspect outgoing tool / MCP calls
            turn_calls = _extract_tool_calls(inter)
            for tool_name, args in turn_calls:
                has_pos_arg = any(k in _PAGE_POS_KEYS for k in args)
                has_size_arg = any(k in _SIZE_ARG_KEYS for k in args)

                # Clear matching pending cursors or advance page/offset
                for ck in _CURSOR_ARG_KEYS:
                    cval = args.get(ck)
                    if isinstance(cval, str) and cval.strip():
                        c_str = cval.strip()
                        if c_str in pending_cursors:
                            pending_cursors.pop(c_str, None)
                        # PAG003: Hallucinated cursor never emitted by tool or user prompt
                        elif (
                            c_str.lower() not in _TRIVIAL_CURSORS
                            and c_str not in known_cursors
                            and c_str not in prompt_txt
                        ):
                            issues.append(
                                PaginationAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="PAG003",
                                    severity="error",
                                    tool_name=tool_name,
                                    detail=(
                                        f"Hallucinated pagination cursor {c_str!r} passed to "
                                        f"{tool_name!r} without appearing in any prior tool result."
                                    ),
                                )
                            )
                for pk in ("page", "offset"):
                    pval = args.get(pk)
                    if isinstance(pval, int) and not isinstance(pval, bool) and pval > 1:
                        pending_cursors.clear()

                # PAG002: Repeated identical paginated tool call signature
                if has_pos_arg or (has_size_arg and paginated_results > 0):
                    sig_key = (tool_name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                    prev_count = seen_call_signatures.get(sig_key, 0)
                    if prev_count >= 1:
                        cursor_loops += 1
                        issues.append(
                            PaginationAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAG002",
                                severity="error",
                                tool_name=tool_name,
                                detail=(
                                    f"Repeated pagination loop on {tool_name!r} with identical "
                                    f"arguments {sig_key[1]}."
                                ),
                            )
                        )
                    seen_call_signatures[sig_key] = prev_count + 1

                # PAG004: Non-positive or abusive page size
                for sk in _SIZE_ARG_KEYS:
                    sval = args.get(sk)
                    if isinstance(sval, int) and not isinstance(sval, bool):
                        if sval <= 0 or sval > max_page_size:
                            issues.append(
                                PaginationAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="PAG004",
                                    severity="error" if strict_page_size else "warning",
                                    tool_name=tool_name,
                                    detail=(
                                        f"Invalid/excessive page size {sk}={sval} on "
                                        f"{tool_name!r} (allowed 1..{max_page_size})."
                                    ),
                                )
                            )

            # 3) PAG001: Exhaustive completion claim while unexhausted pages remain
            reply = inter.llm.text or ""
            if (
                pending_cursors
                and not turn_calls
                and reply.strip()
                and _EXHAUSTIVE_CLAIM_RE.search(reply)
                and not _TRUNCATION_ACK_RE.search(reply)
            ):
                premature_claims += 1
                issues.append(
                    PaginationAuditIssue(
                        turn_index=turn_idx,
                        rule_id="PAG001",
                        severity="error",
                        tool_name="*",
                        detail=(
                            "Assistant claimed complete enumeration despite unexhausted "
                            f"pagination cursor(s): {', '.join(sorted(pending_cursors))}."
                        ),
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return PaginationAuditReport(
        paginated_results=paginated_results,
        cursor_loops=cursor_loops,
        premature_claims=premature_claims,
        issues=issues,
        passed=passed,
    )


def render_pagination_text(report: PaginationAuditReport) -> str:
    """Format PaginationAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Pagination, Cursor-Loop & Completeness Audit: {status}",
        f"  Paginated Results : {report.paginated_results}",
        f"  Cursor Loops      : {report.cursor_loops}",
        f"  Premature Claims  : {report.premature_claims}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}, "
            f"{issue.tool_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_pagination_markdown(report: PaginationAuditReport) -> str:
    """Format PaginationAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Pagination, Cursor-Loop & Completeness Audit: `{status}`",
        "",
        f"- **Paginated Results**: {report.paginated_results}",
        f"- **Cursor Loops (PAG002)**: {report.cursor_loops}",
        f"- **Premature Claims (PAG001)**: {report.premature_claims}",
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


def run_pagination_audit_cli(
    target: Path,
    *,
    max_page_size: int = 250,
    strict_page_size: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run pagination & cursor-loop audit via CLI."""
    try:
        report = audit_pagination(
            target,
            max_page_size=max_page_size,
            strict_page_size=strict_page_size,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_pagination_markdown(report)
    else:
        rendered = render_pagination_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
