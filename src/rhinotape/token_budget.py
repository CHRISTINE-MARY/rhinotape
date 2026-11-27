"""Staged priority-preserving input token budget trimmer for recorded cassettes."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, RecordedRequest, TapeNotFoundError
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "TokenBudgetTrimReport",
    "enforce_input_token_budget",
    "render_token_budget_markdown",
    "render_token_budget_text",
]


@dataclass(frozen=True)
class TokenBudgetTrimReport:
    """Summary of staged priority-preserving trimming across recorded requests."""

    source: str
    output: str
    max_input_tokens: int
    interactions_processed: int
    interactions_trimmed: int
    tool_descriptions_condensed: int
    documents_dropped: int
    messages_dropped: int
    est_tokens_before: int
    est_tokens_after: int
    all_within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "output": self.output,
            "max_input_tokens": self.max_input_tokens,
            "interactions_processed": self.interactions_processed,
            "interactions_trimmed": self.interactions_trimmed,
            "tool_descriptions_condensed": self.tool_descriptions_condensed,
            "documents_dropped": self.documents_dropped,
            "messages_dropped": self.messages_dropped,
            "est_tokens_before": self.est_tokens_before,
            "est_tokens_after": self.est_tokens_after,
            "all_within_budget": self.all_within_budget,
        }


def _estimate_request_tokens(body: Any) -> int:
    if body is None:
        return 0
    raw = json.dumps(body, ensure_ascii=False) if isinstance(body, (dict, list)) else str(body)
    if not raw:
        return 0
    return max(1, (len(raw) + 3) // 4)


def _condense_tool_descriptions(body: dict[str, Any], max_input_tokens: int) -> int:
    condensed = 0

    def _shrink_dict_desc(obj: dict[str, Any]) -> None:
        nonlocal condensed
        desc = obj.get("description")
        if isinstance(desc, str) and len(desc) > 80:
            obj["description"] = desc[:77].rstrip() + "..."
            condensed += 1

    for key in ("tools", "functions"):
        raw = body.get(key)
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("function"), dict):
                _shrink_dict_desc(item["function"])
            else:
                _shrink_dict_desc(item)
            if isinstance(item.get("functionDeclarations"), list):
                for decl in item["functionDeclarations"]:
                    if isinstance(decl, dict):
                        _shrink_dict_desc(decl)
            if _estimate_request_tokens(body) <= max_input_tokens:
                return condensed
    return condensed


def _trim_dict_to_budget(
    body: dict[str, Any],
    max_input_tokens: int,
) -> tuple[dict[str, Any], int, int, int]:
    out = copy.deepcopy(body)
    tool_cond = 0
    docs_dropped = 0
    msgs_dropped = 0

    if _estimate_request_tokens(out) <= max_input_tokens:
        return (out, 0, 0, 0)

    # Stage 1: Condense verbose tool descriptions first (cheapest semantic loss).
    tool_cond += _condense_tool_descriptions(out, max_input_tokens)
    if _estimate_request_tokens(out) <= max_input_tokens:
        return (out, tool_cond, docs_dropped, msgs_dropped)

    # Stage 2: Drop lowest-ranked trailing retrieved documents.
    docs = out.get("documents")
    if isinstance(docs, list):
        while docs and _estimate_request_tokens(out) > max_input_tokens:
            docs.pop()
            docs_dropped += 1
        if _estimate_request_tokens(out) <= max_input_tokens:
            return (out, tool_cond, docs_dropped, msgs_dropped)

    # Stage 3: Drop oldest non-system messages while keeping final user/prompt message.
    msgs = out.get("messages")
    if isinstance(msgs, list):
        while _estimate_request_tokens(out) > max_input_tokens:
            non_sys = [
                i
                for i, m in enumerate(msgs)
                if not isinstance(m, dict)
                or str(m.get("role", "")).lower().strip() not in {"system", "developer"}
            ]
            if len(non_sys) <= 1:
                break
            del msgs[non_sys[0]]
            msgs_dropped += 1

    contents = out.get("contents")
    if isinstance(contents, list):
        while len(contents) > 1 and _estimate_request_tokens(out) > max_input_tokens:
            contents.pop(0)
            msgs_dropped += 1

    # Stage 4: Truncate final user message content as last resort if still above cap.
    if _estimate_request_tokens(out) > max_input_tokens and isinstance(msgs, list) and msgs:
        last = msgs[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            full_tok = _estimate_request_tokens(out)
            excess_chars = max(0, (full_tok - max_input_tokens) * 4 + 24)
            txt = last["content"]
            keep = max(16, len(txt) - excess_chars)
            if keep < len(txt):
                last["content"] = txt[:keep].rstrip() + "... [truncated]"

    return (out, tool_cond, docs_dropped, msgs_dropped)


def enforce_input_token_budget(
    source: Cassette | Path | str,
    *,
    max_input_tokens: int,
    output_path: Path | str | None = None,
    encryption_key: str | None = None,
) -> tuple[Cassette, TokenBudgetTrimReport]:
    """Trim request payloads over `max_input_tokens` using staged priority rules."""
    mit_obj: object = max_input_tokens
    if isinstance(mit_obj, bool) or max_input_tokens < 1:
        raise ValueError("max_input_tokens must be a positive integer >= 1.")

    if isinstance(source, Cassette):
        cas = source
    else:
        src_path = Path(source)
        if not src_path.exists():
            raise TapeNotFoundError(f"Source cassette not found: {src_path}")
        cas = Cassette.load(src_path, encryption_key=encryption_key)

    before_total = 0
    after_total = 0
    trimmed_turns = 0
    tool_cond_total = 0
    docs_drop_total = 0
    msgs_drop_total = 0
    all_ok = True
    new_interactions: list[Interaction] = []

    for inter in cas.interactions:
        req = inter.request
        b_tok = _estimate_request_tokens(req.body)
        before_total += b_tok

        if b_tok <= max_input_tokens or req.body is None:
            after_total += b_tok
            if b_tok > max_input_tokens:
                all_ok = False
            new_interactions.append(inter)
            continue

        trimmed_turns += 1
        new_body: Any
        if isinstance(req.body, dict):
            new_body, tc, dd, md = _trim_dict_to_budget(req.body, max_input_tokens)
            tool_cond_total += tc
            docs_drop_total += dd
            msgs_drop_total += md
        elif isinstance(req.body, str):
            keep = max(8, max_input_tokens * 4 - 16)
            new_body = req.body[:keep].rstrip() + "... [truncated]"
        else:
            new_body = req.body

        a_tok = _estimate_request_tokens(new_body)
        after_total += a_tok
        if a_tok > max_input_tokens:
            all_ok = False

        fp = fingerprint_request(req.method, req.url, new_body, headers=req.headers)
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=new_body,
            fingerprint=fp,
            body_encoding=req.body_encoding,
        )
        new_interactions.append(
            Interaction(
                request=new_req,
                response=inter.response,
                latency_ms=inter.latency_ms,
                llm=inter.llm,
            )
        )

    dest = Path(output_path) if output_path is not None else cas.path
    out_cas = Cassette(
        path=dest,
        interactions=new_interactions,
        recorded_at=cas.recorded_at,
        metadata=copy.deepcopy(cas.metadata),
    )
    if output_path is not None:
        out_cas.save(encryption_key=encryption_key)

    report = TokenBudgetTrimReport(
        source=str(cas.path),
        output=str(dest),
        max_input_tokens=max_input_tokens,
        interactions_processed=len(cas.interactions),
        interactions_trimmed=trimmed_turns,
        tool_descriptions_condensed=tool_cond_total,
        documents_dropped=docs_drop_total,
        messages_dropped=msgs_drop_total,
        est_tokens_before=before_total,
        est_tokens_after=after_total,
        all_within_budget=all_ok,
    )
    return (out_cas, report)


def render_token_budget_text(report: TokenBudgetTrimReport) -> str:
    """Render concise plain-text input token budget trim report."""
    status = "OK" if report.all_within_budget else "OVER_BUDGET"
    return (
        f"Input Token Budget Trimmer [{status}]: {report.source} -> {report.output}\n"
        f"Limit: {report.max_input_tokens} tok/turn | "
        f"Trimmed Turns: {report.interactions_trimmed}/{report.interactions_processed}\n"
        f"Tool Descs Condensed: {report.tool_descriptions_condensed} | "
        f"Docs Dropped: {report.documents_dropped} | Messages Dropped: {report.messages_dropped}\n"
        f"Estimated Input Tokens: {report.est_tokens_before} -> {report.est_tokens_after}\n"
    )


def render_token_budget_markdown(report: TokenBudgetTrimReport) -> str:
    """Render GFM Markdown input token budget trim report."""
    status = "OK" if report.all_within_budget else "OVER_BUDGET"
    return (
        f"## Input Token Budget Trim (`{report.source}`) — {status}\n\n"
        "| Metric | Value |\n"
        "| --- | ---: |\n"
        f"| Max Input Tokens / Turn | {report.max_input_tokens} |\n"
        f"| Interactions Trimmed | "
        f"{report.interactions_trimmed}/{report.interactions_processed} |\n"
        f"| Tool Descriptions Condensed | {report.tool_descriptions_condensed} |\n"
        f"| Documents Dropped | {report.documents_dropped} |\n"
        f"| Messages Dropped | {report.messages_dropped} |\n"
        f"| Est. Tokens (Before -> After) | "
        f"{report.est_tokens_before} -> {report.est_tokens_after} |\n"
    )


def run_trim_budget_cli(
    source: Path,
    *,
    output: Path,
    max_input_tokens: int,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape trim-budget` CLI subcommand."""
    _, report = enforce_input_token_budget(
        source,
        max_input_tokens=max_input_tokens,
        output_path=output,
        encryption_key=encryption_key,
    )
    if as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    elif as_markdown:
        print(render_token_budget_markdown(report), end="")
    else:
        print(render_token_budget_text(report), end="")

    if strict and not report.all_within_budget:
        return 1
    return 0
