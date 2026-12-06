"""Tool result JSON bloat profiler and deterministic projection slimmer."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse, TapeNotFoundError
from rhinotape.parsers import parse_llm_interaction
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "ToolDietReport",
    "ToolDietSlimSummary",
    "ToolOutputBloatFinding",
    "analyze_tool_output_bloat",
    "render_tool_diet_markdown",
    "render_tool_diet_text",
    "slim_cassette_tool_outputs",
]

_DEFAULT_NOISE_KEYS: frozenset[str] = frozenset(
    {
        "avatar_url",
        "gravatar_id",
        "node_id",
        "events_url",
        "received_events_url",
        "followers_url",
        "following_url",
        "gists_url",
        "starred_url",
        "subscriptions_url",
        "organizations_url",
        "repos_url",
        "_links",
        "etag",
    }
)


@dataclass(frozen=True)
class ToolOutputBloatFinding:
    """Single bloated tool result payload detected in an agent trace."""

    turn_index: int
    tool_name: str
    total_chars: int
    wasted_chars: int
    waste_ratio: float
    null_or_empty_count: int
    noise_key_count: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "tool_name": self.tool_name,
            "total_chars": self.total_chars,
            "wasted_chars": self.wasted_chars,
            "waste_ratio": round(self.waste_ratio, 6),
            "null_or_empty_count": self.null_or_empty_count,
            "noise_key_count": self.noise_key_count,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ToolDietReport:
    """Aggregated JSON tool output bloat report across cassette interactions."""

    tool_results_analyzed: int
    total_tool_chars: int
    wasted_tool_chars: int
    overall_waste_ratio: float
    estimated_wasted_tokens: int
    findings: list[ToolOutputBloatFinding]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool diet report to a JSON-compatible dict."""
        return {
            "tool_results_analyzed": self.tool_results_analyzed,
            "total_tool_chars": self.total_tool_chars,
            "wasted_tool_chars": self.wasted_tool_chars,
            "overall_waste_ratio": round(self.overall_waste_ratio, 6),
            "estimated_wasted_tokens": self.estimated_wasted_tokens,
            "findings": [f.to_dict() for f in self.findings],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class ToolDietSlimSummary:
    """Summary of deterministic tool output slimming applied to a Cassette."""

    turns_modified: int
    chars_before: int
    chars_after: int
    estimated_tokens_saved: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize slimming summary to a JSON-compatible dict."""
        return {
            "turns_modified": self.turns_modified,
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
            "estimated_tokens_saved": self.estimated_tokens_saved,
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
        raise TapeNotFoundError(f"Tool diet target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _parse_json_payload(raw: Any) -> Any | None:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, (dict, list)):
                return parsed
    return None


def _slim_value(
    value: Any,
    *,
    drop_nulls: bool,
    drop_empty_containers: bool,
    strip_keys: frozenset[str],
    max_string_chars: int | None,
    stats: dict[str, int],
) -> Any:
    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for k, v in value.items():
            if k in strip_keys:
                stats["noise_keys"] += 1
                continue
            if drop_nulls and (v is None or v == ""):
                stats["null_empty"] += 1
                continue
            slim_child = _slim_value(
                v,
                drop_nulls=drop_nulls,
                drop_empty_containers=drop_empty_containers,
                strip_keys=strip_keys,
                max_string_chars=max_string_chars,
                stats=stats,
            )
            if drop_empty_containers and (slim_child == {} or slim_child == []):
                stats["null_empty"] += 1
                continue
            if drop_nulls and slim_child is None:
                stats["null_empty"] += 1
                continue
            cleaned_dict[k] = slim_child
        return cleaned_dict

    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            if drop_nulls and (item is None or item == ""):
                stats["null_empty"] += 1
                continue
            slim_item = _slim_value(
                item,
                drop_nulls=drop_nulls,
                drop_empty_containers=drop_empty_containers,
                strip_keys=strip_keys,
                max_string_chars=max_string_chars,
                stats=stats,
            )
            if drop_empty_containers and (slim_item == {} or slim_item == []):
                stats["null_empty"] += 1
                continue
            cleaned_list.append(slim_item)
        return cleaned_list

    if isinstance(value, str) and max_string_chars is not None and len(value) > max_string_chars:
        if max_string_chars <= 3:
            return value[:max_string_chars]
        return value[: max_string_chars - 3] + "..."

    return value


def _extract_tool_payloads(inter: Interaction) -> list[tuple[str, str, Any]]:
    """Return list of `(tool_name, raw_serialized, parsed_json)` found on this interaction."""
    results: list[tuple[str, str, Any]] = []
    body = inter.request.body
    if isinstance(body, Mapping):
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "").lower()
                if role == "tool":
                    raw = msg.get("content")
                    parsed = _parse_json_payload(raw)
                    if parsed is not None:
                        raw_str = (
                            raw
                            if isinstance(raw, str)
                            else json.dumps(raw, separators=(",", ":"), ensure_ascii=False)
                        )
                        tname = str(msg.get("name") or msg.get("tool_call_id") or "tool")
                        results.append((tname, raw_str, parsed))
                content = msg.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, Mapping) and part.get("type") == "tool_result":
                            raw = part.get("content")
                            parsed = _parse_json_payload(raw)
                            if parsed is not None:
                                raw_str = (
                                    raw
                                    if isinstance(raw, str)
                                    else json.dumps(raw, separators=(",", ":"), ensure_ascii=False)
                                )
                                tname = str(part.get("tool_use_id") or "tool_result")
                                results.append((tname, raw_str, parsed))

    for mc in extract_mcp_tool_calls([inter]):
        if mc.result is not None:
            parsed = _parse_json_payload(mc.result)
            if parsed is not None:
                raw_str = json.dumps(mc.result, separators=(",", ":"), ensure_ascii=False)
                results.append((f"mcp:{mc.name}", raw_str, parsed))

    return results


def analyze_tool_output_bloat(
    cassette: Cassette | Path | str,
    *,
    max_waste_ratio: float = 0.40,
    extra_strip_keys: Sequence[str] = (),
    min_payload_chars: int = 64,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> ToolDietReport:
    """Measure JSON bloat (nulls, empty containers, URL metadata) in tool result payloads."""
    wr_obj: object = max_waste_ratio
    if isinstance(wr_obj, bool) or not isinstance(wr_obj, (int, float)):
        raise ValueError("max_waste_ratio must be a finite float in [0.0, 1.0].")
    threshold = float(wr_obj)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("max_waste_ratio must be between 0.0 and 1.0.")

    mc_obj: object = min_payload_chars
    if isinstance(mc_obj, bool) or not isinstance(mc_obj, int) or mc_obj < 0:
        raise ValueError("min_payload_chars must be an integer >= 0.")

    strip_set = _DEFAULT_NOISE_KEYS | {k for k in extra_strip_keys if k}
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    findings: list[ToolOutputBloatFinding] = []
    analyzed = 0
    total_chars = 0
    wasted_chars = 0
    turn_idx = 0

    for item in cassettes:
        for inter in item.interactions:
            for tname, raw_str, parsed in _extract_tool_payloads(inter):
                analyzed += 1
                orig_len = len(raw_str)
                stats = {"null_empty": 0, "noise_keys": 0}
                slimmed = _slim_value(
                    copy.deepcopy(parsed),
                    drop_nulls=True,
                    drop_empty_containers=True,
                    strip_keys=strip_set,
                    max_string_chars=None,
                    stats=stats,
                )
                slim_str = json.dumps(slimmed, separators=(",", ":"), ensure_ascii=False)
                saved = max(0, orig_len - len(slim_str))
                total_chars += orig_len
                wasted_chars += saved
                ratio = saved / orig_len if orig_len > 0 else 0.0
                if orig_len >= mc_obj and ratio > threshold:
                    findings.append(
                        ToolOutputBloatFinding(
                            turn_index=turn_idx,
                            tool_name=tname,
                            total_chars=orig_len,
                            wasted_chars=saved,
                            waste_ratio=ratio,
                            null_or_empty_count=stats["null_empty"],
                            noise_key_count=stats["noise_keys"],
                            detail=(
                                f"Tool output {tname!r} has {ratio * 100.0:.1f}% bloat "
                                f"({saved}/{orig_len} chars removable; "
                                f"nulls/empty={stats['null_empty']}, "
                                f"noise_keys={stats['noise_keys']})."
                            ),
                        )
                    )
            turn_idx += 1

    overall_ratio = wasted_chars / total_chars if total_chars > 0 else 0.0
    passed = True if warn_only else (len(findings) == 0 and overall_ratio <= threshold)
    return ToolDietReport(
        tool_results_analyzed=analyzed,
        total_tool_chars=total_chars,
        wasted_tool_chars=wasted_chars,
        overall_waste_ratio=overall_ratio,
        estimated_wasted_tokens=wasted_chars // 4,
        findings=findings,
        passed=passed,
    )


def _slim_payload_field(
    raw: Any,
    *,
    drop_nulls: bool,
    drop_empty_containers: bool,
    strip_set: frozenset[str],
    max_string_chars: int | None,
) -> tuple[Any, int, int, bool]:
    parsed = _parse_json_payload(raw)
    if parsed is None:
        return (raw, 0, 0, False)
    orig_str = (
        raw if isinstance(raw, str) else json.dumps(raw, separators=(",", ":"), ensure_ascii=False)
    )
    stats = {"null_empty": 0, "noise_keys": 0}
    slim_input = parsed if isinstance(raw, str) else copy.deepcopy(parsed)
    slimmed = _slim_value(
        slim_input,
        drop_nulls=drop_nulls,
        drop_empty_containers=drop_empty_containers,
        strip_keys=strip_set,
        max_string_chars=max_string_chars,
        stats=stats,
    )
    slim_str = json.dumps(slimmed, separators=(",", ":"), ensure_ascii=False)
    if isinstance(raw, str):
        changed = slim_str != orig_str
        return (slim_str, len(orig_str), len(slim_str), changed)
    changed = slimmed != parsed or slim_str != orig_str
    return (slimmed, len(orig_str), len(slim_str), changed)


def slim_cassette_tool_outputs(
    cassette: Cassette,
    *,
    drop_nulls: bool = True,
    drop_empty_containers: bool = True,
    strip_keys: Sequence[str] = (),
    max_string_chars: int | None = None,
) -> tuple[Cassette, ToolDietSlimSummary]:
    """Deterministically strip bloated nulls, empty values, and URL noise from tool outputs."""
    if max_string_chars is not None:
        ms_obj: object = max_string_chars
        if isinstance(ms_obj, bool) or not isinstance(ms_obj, int) or ms_obj < 1:
            raise ValueError("max_string_chars must be an int >= 1 or None.")

    strip_set = _DEFAULT_NOISE_KEYS | {k for k in strip_keys if k}
    new_interactions: list[Interaction] = []
    turns_modified = 0
    chars_before = 0
    chars_after = 0

    for inter in cassette.interactions:
        req = inter.request
        resp = inter.response
        new_req_body = req.body
        new_resp_body = resp.body
        req_changed = False
        resp_changed = False

        if isinstance(req.body, dict) and isinstance(req.body.get("messages"), list):
            orig_msgs = req.body["messages"]
            cloned_msgs: list[Any] | None = None
            for m_idx, msg in enumerate(orig_msgs):
                if not isinstance(msg, dict):
                    continue
                cur_msg = msg
                msg_cloned = False
                if str(msg.get("role") or "").lower() == "tool":
                    new_val, cb, ca, chg = _slim_payload_field(
                        msg.get("content"),
                        drop_nulls=drop_nulls,
                        drop_empty_containers=drop_empty_containers,
                        strip_set=strip_set,
                        max_string_chars=max_string_chars,
                    )
                    chars_before += cb
                    chars_after += ca
                    if chg:
                        cur_msg = {**cur_msg, "content": new_val}
                        msg_cloned = True
                        req_changed = True
                if isinstance(cur_msg.get("content"), list):
                    orig_parts = cur_msg["content"]
                    cloned_parts: list[Any] | None = None
                    for p_idx, part in enumerate(orig_parts):
                        if isinstance(part, dict) and part.get("type") == "tool_result":
                            new_val, cb, ca, chg = _slim_payload_field(
                                part.get("content"),
                                drop_nulls=drop_nulls,
                                drop_empty_containers=drop_empty_containers,
                                strip_set=strip_set,
                                max_string_chars=max_string_chars,
                            )
                            chars_before += cb
                            chars_after += ca
                            if chg:
                                if cloned_parts is None:
                                    cloned_parts = list(orig_parts)
                                cloned_parts[p_idx] = {**part, "content": new_val}
                                req_changed = True
                    if cloned_parts is not None:
                        cur_msg = {**cur_msg, "content": cloned_parts}
                        msg_cloned = True
                if msg_cloned:
                    if cloned_msgs is None:
                        cloned_msgs = list(orig_msgs)
                    cloned_msgs[m_idx] = cur_msg
            if cloned_msgs is not None:
                new_req_body = {**req.body, "messages": cloned_msgs}

        # MCP JSON-RPC response result slimming
        if (
            isinstance(resp.body, dict)
            and resp.body.get("jsonrpc") == "2.0"
            and "result" in resp.body
        ):
            new_res, cb, ca, chg = _slim_payload_field(
                resp.body["result"],
                drop_nulls=drop_nulls,
                drop_empty_containers=drop_empty_containers,
                strip_set=strip_set,
                max_string_chars=max_string_chars,
            )
            chars_before += cb
            chars_after += ca
            if chg:
                new_resp_body = {**resp.body, "result": new_res}
                resp_changed = True

        if not req_changed and not resp_changed:
            new_interactions.append(inter)
            continue

        turns_modified += 1
        new_fp = (
            fingerprint_request(req.method, req.url, new_req_body, headers=req.headers)
            if req_changed
            else req.fingerprint
        )
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=new_req_body,
            fingerprint=new_fp,
            body_encoding=req.body_encoding,
        )
        new_resp = RecordedResponse(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            body=new_resp_body,
            body_encoding=resp.body_encoding,
            stream_chunks=resp.stream_chunks,
            chunk_delays_ms=resp.chunk_delays_ms,
        )
        ct = next(
            (v for k, v in new_resp.headers.items() if k.lower() == "content-type"),
            "",
        )
        new_llm = parse_llm_interaction(
            url=req.url,
            request_body=new_req_body,
            response_body=new_resp_body,
            stream_chunks=new_resp.stream_chunks,
            content_type=ct,
        )
        new_interactions.append(
            Interaction(
                request=new_req,
                response=new_resp,
                latency_ms=inter.latency_ms,
                llm=new_llm,
            )
        )

    slimmed_cas = Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=copy.deepcopy(cassette.metadata),
    )
    saved_chars = max(0, chars_before - chars_after)
    summary = ToolDietSlimSummary(
        turns_modified=turns_modified,
        chars_before=chars_before,
        chars_after=chars_after,
        estimated_tokens_saved=saved_chars // 4,
    )
    return (slimmed_cas, summary)


def render_tool_diet_text(report: ToolDietReport) -> str:
    """Format ToolDietReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Tool Output JSON Diet Audit: {status}",
        f"  Tool Payloads Analyzed  : {report.tool_results_analyzed}",
        f"  Total / Wasted Chars    : {report.total_tool_chars} / {report.wasted_tool_chars}",
        f"  Overall Waste Ratio     : {report.overall_waste_ratio * 100.0:.1f}%",
        f"  Est. Wasted Tokens      : {report.estimated_wasted_tokens}",
    ]
    for f in report.findings:
        lines.append(f"  - turn {f.turn_index} [{f.tool_name}]: {f.detail}")
    return "\n".join(lines)


def render_tool_diet_markdown(report: ToolDietReport) -> str:
    """Format ToolDietReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Tool Output JSON Diet Audit: `{status}`",
        "",
        f"- **Tool Payloads Analyzed**: {report.tool_results_analyzed}",
        f"- **Total / Wasted Chars**: {report.total_tool_chars} / {report.wasted_tool_chars}",
        f"- **Overall Waste Ratio**: `{report.overall_waste_ratio * 100.0:.1f}%`",
        f"- **Est. Wasted Tokens**: {report.estimated_wasted_tokens}",
    ]
    if report.findings:
        lines.extend(
            [
                "",
                "| Turn | Tool | Wasted / Total | Waste % | Detail |",
                "| ---: | --- | ---: | ---: | --- |",
            ]
        )
        for f in report.findings:
            lines.append(
                f"| {f.turn_index} | `{f.tool_name}` | "
                f"{f.wasted_chars}/{f.total_chars} | {f.waste_ratio * 100.0:.1f}% | {f.detail} |"
            )
    return "\n".join(lines)


def run_tool_diet_cli(
    target: Path,
    *,
    max_waste_ratio: float = 0.40,
    strip_keys: Sequence[str] = (),
    write_slimmed: Path | None = None,
    max_string_chars: int | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run tool output bloat analysis and optional projection slimming via CLI."""
    slim_summary: ToolDietSlimSummary | None = None
    if write_slimmed is not None:
        if not target.exists() or not target.is_file():
            raise TapeNotFoundError(
                f"--write-slimmed requires a single cassette file, got: {target}"
            )
        src = Cassette.load(target, encryption_key=encryption_key)
        slimmed, slim_summary = slim_cassette_tool_outputs(
            src,
            strip_keys=strip_keys,
            max_string_chars=max_string_chars,
        )
        slimmed.path = write_slimmed
        slimmed.save()
        report = analyze_tool_output_bloat(
            slimmed,
            max_waste_ratio=max_waste_ratio,
            extra_strip_keys=strip_keys,
            warn_only=warn_only,
        )
    else:
        report = analyze_tool_output_bloat(
            target,
            max_waste_ratio=max_waste_ratio,
            extra_strip_keys=strip_keys,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )

    if as_json:
        payload = report.to_dict()
        if slim_summary is not None and write_slimmed is not None:
            payload["slim_summary"] = slim_summary.to_dict()
            payload["slimmed_path"] = str(write_slimmed)
        rendered = json.dumps(payload, indent=2)
    elif as_markdown:
        rendered = render_tool_diet_markdown(report)
    else:
        rendered = render_tool_diet_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
