"""Shadow / canary traffic replay verifier against live or mock LLM endpoints."""

from __future__ import annotations

import base64
import copy
import difflib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from rhinotape.cassette import Cassette
from rhinotape.jsonschema_validator import (
    extract_declared_response_schema,
    validate_json_schema,
)
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeError,
)
from rhinotape.parsers import parse_llm_interaction, split_sse_chunks
from rhinotape.scrubbing import fingerprint_request, scrub_headers

__all__ = [
    "ShadowReplayReport",
    "ShadowTurnResult",
    "render_shadow_markdown",
    "render_shadow_text",
    "run_shadow_replay",
]

_HOP_BY_HOP = frozenset(
    {
        "host",
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
    }
)


@dataclass(frozen=True)
class ShadowTurnResult:
    """Outcome of replaying one recorded interaction against a shadow target endpoint."""

    index: int
    url: str
    baseline_status: int
    shadow_status: int
    baseline_latency_ms: float
    shadow_latency_ms: float
    text_similarity: float
    tools_match: bool
    schema_valid: bool
    passed: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "url": self.url,
            "baseline_status": self.baseline_status,
            "shadow_status": self.shadow_status,
            "baseline_latency_ms": round(self.baseline_latency_ms, 2),
            "shadow_latency_ms": round(self.shadow_latency_ms, 2),
            "text_similarity": round(self.text_similarity, 4),
            "tools_match": self.tools_match,
            "schema_valid": self.schema_valid,
            "passed": self.passed,
            "error": self.error,
        }


@dataclass(frozen=True)
class ShadowReplayReport:
    """Aggregate report comparing recorded cassette interactions vs. live shadow responses."""

    source_path: str
    target_base_url: str
    total_requests: int
    succeeded: int
    failed: int
    p50_latency_ms: float
    p95_latency_ms: float
    avg_text_similarity: float
    tool_parity_rate: float
    results: tuple[ShadowTurnResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "target_base_url": self.target_base_url,
            "total_requests": self.total_requests,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "avg_text_similarity": round(self.avg_text_similarity, 4),
            "tool_parity_rate": round(self.tool_parity_rate, 4),
            "results": [r.to_dict() for r in self.results],
            "passed": self.passed,
        }


def _percentile(values: Sequence[float], q: float) -> float:
    clean = sorted(v for v in values if math.isfinite(v) and v >= 0.0)
    if not clean:
        return 0.0
    if len(clean) == 1:
        return clean[0]
    rank = (q / 100.0) * (len(clean) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return clean[lo]
    frac = rank - lo
    return clean[lo] + (clean[hi] - clean[lo]) * frac


def _rewrite_target_url(recorded_url: str, target_base_url: str) -> str:
    tgt = urlsplit(target_base_url)
    if tgt.scheme not in {"http", "https"} or not tgt.netloc:
        raise ValueError(
            f"target_base_url must be a valid http:// or https:// URL, got {target_base_url!r}"
        )
    rec = urlsplit(recorded_url)
    base_prefix = tgt.path.rstrip("/")
    rec_path = rec.path if rec.path.startswith("/") else f"/{rec.path}"
    if base_prefix and not rec_path.startswith(f"{base_prefix}/") and rec_path != base_prefix:
        joined_path = f"{base_prefix}{rec_path}"
    elif base_prefix and rec_path == "/":
        joined_path = base_prefix or "/"
    else:
        joined_path = rec_path
    return urlunsplit((tgt.scheme, tgt.netloc, joined_path, rec.query, ""))


def _prepare_headers(
    rec_headers: Mapping[str, str],
    extra_headers: Mapping[str, str] | None,
    auth_bearer_env: str | None,
) -> dict[str, str]:
    clean: dict[str, str] = {}
    key_map: dict[str, str] = {}
    for k, v in rec_headers.items():
        low = k.lower()
        if low in _HOP_BY_HOP:
            continue
        if "[REDACTED]" in v:
            continue
        key_map[low] = k
        clean[k] = v

    if extra_headers:
        for k, v in extra_headers.items():
            low = k.lower()
            if low in key_map:
                del clean[key_map[low]]
            key_map[low] = k
            clean[k] = v

    if auth_bearer_env:
        token = os.environ.get(auth_bearer_env, "").strip()
        if not token:
            raise TapeError(
                f"Environment variable {auth_bearer_env!r} is empty or unset for shadow auth."
            )
        if "authorization" in key_map:
            del clean[key_map["authorization"]]
        clean["Authorization"] = f"Bearer {token}"
    return clean


def _encode_request_bytes(body: Any, encoding: str) -> bytes:
    if encoding == "empty" or body is None:
        return b""
    if encoding == "json" or isinstance(body, (dict, list)):
        return json.dumps(body, ensure_ascii=False).encode("utf-8")
    if encoding == "base64" and isinstance(body, str):
        return base64.b64decode(body)
    return str(body).encode("utf-8")


def _strip_json_fence(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def run_shadow_replay(
    cassette_or_path: Cassette | str | Path,
    target_base_url: str,
    *,
    headers: Mapping[str, str] | None = None,
    auth_bearer_env: str | None = None,
    model_override: str | None = None,
    min_similarity: float = 0.0,
    require_tool_parity: bool = False,
    validate_declared_schema: bool = True,
    timeout_s: float = 30.0,
    save_candidate_to: str | Path | None = None,
    transport: httpx.BaseTransport | None = None,
    encryption_key: str | bytes | None = None,
) -> ShadowReplayReport:
    """Replay recorded requests against a canary/shadow endpoint and compare behavior."""
    sim_obj: object = min_similarity
    if (
        isinstance(sim_obj, bool)
        or not isinstance(sim_obj, (int, float))
        or not math.isfinite(float(sim_obj))
        or not (0.0 <= float(sim_obj) <= 1.0)
    ):
        raise ValueError(f"min_similarity must be in [0.0, 1.0], got {min_similarity!r}")
    to_obj: object = timeout_s
    if (
        isinstance(to_obj, bool)
        or not isinstance(to_obj, (int, float))
        or not math.isfinite(float(to_obj))
        or float(to_obj) <= 0.0
    ):
        raise ValueError(f"timeout_s must be finite and > 0.0, got {timeout_s!r}")

    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )

    results: list[ShadowTurnResult] = []
    recorded_interactions: list[Interaction] = []

    with httpx.Client(transport=transport, timeout=float(timeout_s)) as client:
        for idx, inter in enumerate(cas.interactions):
            target_url = _rewrite_target_url(inter.request.url, target_base_url)
            req_headers = _prepare_headers(inter.request.headers, headers, auth_bearer_env)
            req_body = copy.deepcopy(inter.request.body)
            if model_override and isinstance(req_body, dict):
                req_body["model"] = model_override
            req_bytes = _encode_request_bytes(req_body, inter.request.body_encoding)

            t0 = time.monotonic()
            try:
                resp = client.request(
                    method=inter.request.method,
                    url=target_url,
                    headers=req_headers,
                    content=req_bytes,
                )
            except httpx.HTTPError as exc:
                lat_ms = (time.monotonic() - t0) * 1000.0
                results.append(
                    ShadowTurnResult(
                        index=idx,
                        url=target_url,
                        baseline_status=inter.response.status_code,
                        shadow_status=0,
                        baseline_latency_ms=inter.latency_ms,
                        shadow_latency_ms=round(lat_ms, 2),
                        text_similarity=0.0,
                        tools_match=False,
                        schema_valid=False,
                        passed=False,
                        error=str(exc),
                    )
                )
                continue

            lat_ms = (time.monotonic() - t0) * 1000.0
            ct = resp.headers.get("content-type", "")
            ct_low = ct.lower()
            if "text/event-stream" in ct_low or "ndjson" in ct_low:
                raw_txt = resp.text
                if "text/event-stream" in ct_low:
                    chunks = tuple(split_sse_chunks(raw_txt))
                else:
                    chunks = tuple(f"{ln}\n" for ln in raw_txt.splitlines() if ln)
                shadow_llm = parse_llm_interaction(
                    url=target_url,
                    request_body=req_body,
                    response_body=None,
                    stream_chunks=chunks,
                    content_type=ct,
                )
                cand_resp = RecordedResponse(
                    status_code=resp.status_code,
                    headers=scrub_headers(list(resp.headers.items())),
                    body=None,
                    body_encoding="stream",
                    stream_chunks=chunks,
                )
            else:
                raw_txt = resp.text
                parsed_resp: Any
                resp_enc: str
                if not raw_txt:
                    parsed_resp = None
                    resp_enc = "empty"
                else:
                    try:
                        parsed_resp = json.loads(raw_txt)
                        resp_enc = "json"
                    except json.JSONDecodeError:
                        parsed_resp = raw_txt
                        resp_enc = "text"
                shadow_llm = parse_llm_interaction(
                    url=target_url,
                    request_body=req_body,
                    response_body=parsed_resp,
                    content_type=ct,
                )
                cand_resp = RecordedResponse(
                    status_code=resp.status_code,
                    headers=scrub_headers(list(resp.headers.items())),
                    body=parsed_resp,
                    body_encoding=resp_enc,
                )

            if save_candidate_to is not None:
                fp = fingerprint_request(
                    inter.request.method,
                    target_url,
                    req_body,
                )
                cand_req = RecordedRequest(
                    method=inter.request.method,
                    url=target_url,
                    headers=scrub_headers(list(req_headers.items())),
                    body=req_body,
                    fingerprint=fp,
                    body_encoding=inter.request.body_encoding,
                )
                recorded_interactions.append(
                    Interaction(
                        request=cand_req,
                        response=cand_resp,
                        latency_ms=round(lat_ms, 2),
                        llm=shadow_llm,
                    )
                )

            base_text = inter.llm.text or ""
            shad_text = shadow_llm.text or ""
            if not base_text and not shad_text:
                similarity = 1.0
            else:
                similarity = round(
                    difflib.SequenceMatcher(None, base_text, shad_text, autojunk=False).ratio(),
                    4,
                )

            base_tools = [tc.name for tc in inter.llm.tool_calls]
            shad_tools = [tc.name for tc in shadow_llm.tool_calls]
            tools_match = base_tools == shad_tools

            schema_valid = True
            err_msg: str | None = None
            if validate_declared_schema and resp.status_code < 400:
                declared = extract_declared_response_schema(req_body)
                if declared is not None:
                    try:
                        obj = json.loads(_strip_json_fence(shad_text))
                    except json.JSONDecodeError as exc:
                        schema_valid = False
                        err_msg = f"Invalid JSON for declared schema: {exc.msg}"
                    else:
                        s_issues = validate_json_schema(obj, declared)
                        if s_issues:
                            schema_valid = False
                            err_msg = f"{s_issues[0].path}: {s_issues[0].message}"

            status_ok = (
                inter.response.status_code < 400 and resp.status_code < 400
            ) or inter.response.status_code == resp.status_code
            turn_passed = (
                status_ok
                and (similarity >= float(min_similarity))
                and (not require_tool_parity or tools_match)
                and schema_valid
            )
            results.append(
                ShadowTurnResult(
                    index=idx,
                    url=target_url,
                    baseline_status=inter.response.status_code,
                    shadow_status=resp.status_code,
                    baseline_latency_ms=inter.latency_ms,
                    shadow_latency_ms=round(lat_ms, 2),
                    text_similarity=similarity,
                    tools_match=tools_match,
                    schema_valid=schema_valid,
                    passed=turn_passed,
                    error=err_msg,
                )
            )

    if save_candidate_to is not None:
        cand_cas = Cassette(
            path=Path(save_candidate_to),
            interactions=recorded_interactions,
        )
        cand_cas.save(encryption_key=encryption_key)

    total = len(results)
    succeeded = sum(1 for r in results if r.passed)
    failed = total - succeeded
    latencies = [r.shadow_latency_ms for r in results]
    avg_sim = round(sum(r.text_similarity for r in results) / total, 4) if total else 1.0
    parity = round(sum(1 for r in results if r.tools_match) / total, 4) if total else 1.0

    return ShadowReplayReport(
        source_path=str(cas.path),
        target_base_url=target_base_url,
        total_requests=total,
        succeeded=succeeded,
        failed=failed,
        p50_latency_ms=round(_percentile(latencies, 50.0), 2),
        p95_latency_ms=round(_percentile(latencies, 95.0), 2),
        avg_text_similarity=avg_sim,
        tool_parity_rate=parity,
        results=tuple(results),
        passed=(failed == 0),
    )


def render_shadow_text(report: ShadowReplayReport) -> str:
    """Render plain-text shadow replay report."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"Shadow Replay [{badge}]: {report.source_path} -> {report.target_base_url}",
        (
            f"  Requests: {report.succeeded}/{report.total_requests} passed | "
            f"P50={report.p50_latency_ms:.1f}ms P95={report.p95_latency_ms:.1f}ms"
        ),
        (
            f"  Avg similarity: {report.avg_text_similarity:.3f} | "
            f"Tool parity: {report.tool_parity_rate:.2f}"
        ),
    ]
    for r in report.results:
        st = "OK" if r.passed else "FAIL"
        err_s = f" ({r.error})" if r.error else ""
        lines.append(
            f"    [{r.index}] {st} HTTP {r.shadow_status} (base {r.baseline_status}) "
            f"sim={r.text_similarity:.2f} tools_match={r.tools_match} "
            f"schema_ok={r.schema_valid}{err_s}"
        )
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_shadow_markdown(report: ShadowReplayReport) -> str:
    """Render GitHub-Flavored Markdown shadow replay table."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"### Shadow Replay ({badge}): `{_md_escape(report.target_base_url)}`",
        "",
        "| Turn | Status (Base -> Shadow) | Latency (ms) | Similarity | Tools | Schema | Pass |",
        "| ---: | --- | ---: | ---: | --- | --- | --- |",
    ]
    for r in report.results:
        lines.append(
            f"| {r.index} | {r.baseline_status} -> {r.shadow_status} | "
            f"{r.shadow_latency_ms:.1f} | {r.text_similarity:.2f} | "
            f"{'yes' if r.tools_match else 'no'} | {'yes' if r.schema_valid else 'no'} | "
            f"{'PASS' if r.passed else 'FAIL'} |"
        )
    return "\n".join(lines)


def run_shadow_cli(
    cassette: Path,
    *,
    target_url: str,
    raw_headers: Sequence[str] = (),
    auth_env: str | None = None,
    model_override: str | None = None,
    min_similarity: float = 0.0,
    require_tool_parity: bool = False,
    no_validate_schema: bool = False,
    timeout_s: float = 30.0,
    save_candidate: Path | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape shadow` CLI subcommand."""
    extra_headers: dict[str, str] = {}
    for item in raw_headers:
        if "=" in item:
            k, v = item.split("=", 1)
        elif ":" in item:
            k, v = item.split(":", 1)
        else:
            raise ValueError(f"Header must be formatted 'Key: Value' or 'Key=Value', got {item!r}")
        extra_headers[k.strip()] = v.strip()

    report = run_shadow_replay(
        cassette,
        target_url,
        headers=extra_headers or None,
        auth_bearer_env=auth_env,
        model_override=model_override,
        min_similarity=min_similarity,
        require_tool_parity=require_tool_parity,
        validate_declared_schema=not no_validate_schema,
        timeout_s=timeout_s,
        save_candidate_to=save_candidate,
        encryption_key=encryption_key,
    )
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    elif as_markdown:
        print(render_shadow_markdown(report))
    else:
        print(render_shadow_text(report))
    return 0 if report.passed else 1
