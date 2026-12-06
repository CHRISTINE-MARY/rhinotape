"""Command-line interface for inspecting, verifying, and diffing rhinotape cassettes."""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import difflib
import functools
import importlib
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlsplit

from rhinotape._version import __version__ as _VERSION
from rhinotape.cassette import (
    MERGE_CONFLICT_STRATEGIES,
    MERGE_DUPLICATE_STRATEGIES,
    MERGE_SORT_KEYS,
    Cassette,
    _unsigned_metadata,
    cassette_json_schema,
    is_cassette_file,
    iter_cassette_files,
)
from rhinotape.crypto import (
    SUPPORTED_ENCRYPTION_ALGS,
    is_encrypted_cassette_path,
)
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    ToolCall,
)
from rhinotape.parsers import parse_llm_interaction, redact_stream_chunks
from rhinotape.pricing import (
    DEFAULT_PRICING,
    PRICING_FILE_ENV,
    ModelPrice,
    estimate_cache_savings_usd,
    get_deprecation_notice,
    load_pricing_file,
)
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS as _BUILTIN_SECRET_PATTERNS,
)
from rhinotape.scrubbing import (
    DEFAULT_MATCH_ON,
    PII_PRESETS,
    compile_patterns,
    fingerprint_request,
    redact_body,
    redact_text,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
    validate_match_on,
)

if TYPE_CHECKING:
    from rhinotape.sarif import SecretScanCache

PSEUDO_SALT_ENV = "RHINOTAPE_PSEUDO_SALT"
SUPPORTED_DATASET_FORMATS: tuple[str, ...] = (
    "openai",
    "anthropic",
    "sharegpt",
    "alpaca",
    "dpo",
)

_LAZY_CLI_ATTRS: dict[str, tuple[str, str]] = {
    "LOCKFILE_NAME": ("rhinotape.cas_store", "LOCKFILE_NAME"),
    "build_lockfile": ("rhinotape.cas_store", "build_lockfile"),
    "load_lockfile": ("rhinotape.cas_store", "load_lockfile"),
    "pull_cassettes": ("rhinotape.cas_store", "pull_cassettes"),
    "push_cassettes": ("rhinotape.cas_store", "push_cassettes"),
    "write_lockfile": ("rhinotape.cas_store", "write_lockfile"),
    "generate_pytest_code": ("rhinotape.codegen", "generate_pytest_code"),
    "compare_cassettes": ("rhinotape.compare", "compare_cassettes"),
    "evaluate_compare_gates": ("rhinotape.compare", "evaluate_compare_gates"),
    "render_compare_markdown": ("rhinotape.compare", "render_compare_markdown"),
    "render_compare_text": ("rhinotape.compare", "render_compare_text"),
    "export_dataset_jsonl": ("rhinotape.dataset", "export_dataset_jsonl"),
    "extract_dpo_pairs": ("rhinotape.dataset", "extract_dpo_pairs"),
    "extract_sft_records": ("rhinotape.dataset", "extract_sft_records"),
    "render_eval_junit": ("rhinotape.eval_runner", "render_eval_junit"),
    "render_eval_markdown": ("rhinotape.eval_runner", "render_eval_markdown"),
    "render_eval_text": ("rhinotape.eval_runner", "render_eval_text"),
    "run_eval_suite": ("rhinotape.eval_runner", "run_eval_suite"),
    "DEFAULT_CANDIDATE_MODELS": ("rhinotape.finops", "DEFAULT_CANDIDATE_MODELS"),
    "analyze_finops": ("rhinotape.finops", "analyze_finops"),
    "render_finops_markdown": ("rhinotape.finops", "render_finops_markdown"),
    "render_finops_text": ("rhinotape.finops", "render_finops_text"),
    "write_finops_output": ("rhinotape.finops", "write_finops_output"),
    "FUZZ_POSITIONS": ("rhinotape.fuzz", "FUZZ_POSITIONS"),
    "INJECTION_PAYLOADS": ("rhinotape.fuzz", "INJECTION_PAYLOADS"),
    "fuzz_cassette": ("rhinotape.fuzz", "fuzz_cassette"),
    "render_ascii_graph": ("rhinotape.graph", "render_ascii_graph"),
    "render_mermaid_graph": ("rhinotape.graph", "render_mermaid_graph"),
    "rehash_cassette": ("rhinotape.heal", "rehash_cassette"),
    "import_trace": ("rhinotape.importers", "import_trace"),
    "MCPStdioProxy": ("rhinotape.mcp", "MCPStdioProxy"),
    "compact_stream_chunks": ("rhinotape.minimize", "compact_stream_chunks"),
    "minimize_cassette": ("rhinotape.minimize", "minimize_cassette"),
    "evaluate_policy": ("rhinotape.policy", "evaluate_policy"),
    "render_policy_markdown": ("rhinotape.policy", "render_policy_markdown"),
    "render_policy_sarif": ("rhinotape.policy", "render_policy_sarif"),
    "render_policy_text": ("rhinotape.policy", "render_policy_text"),
    "write_policy_output": ("rhinotape.policy", "write_policy_output"),
    "Pseudonymizer": ("rhinotape.pseudonymize", "Pseudonymizer"),
    "SecretScanCache": ("rhinotape.sarif", "SecretScanCache"),
    "render_verify_sarif": ("rhinotape.sarif", "render_verify_sarif"),
    "SQLiteCassetteStore": ("rhinotape.sqlite_store", "SQLiteCassetteStore"),
    "search_cassettes": ("rhinotape.sqlite_store", "search_cassettes"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_CLI_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(target[0])
    val = getattr(mod, target[1])
    globals()[name] = val
    return val


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _validate_non_negative_float(flag: str, value: float | None) -> str | None:
    if value is not None and (not math.isfinite(value) or value < 0.0):
        return f"Error: {flag} must be a finite number >= 0."
    return None


def _parse_csv_flags(raw_values: list[str] | None) -> list[str]:
    result: list[str] = []
    for item in raw_values or ():
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                result.append(cleaned)
    return result


def _cassette_stats(cassette: Cassette) -> dict[str, Any]:
    return cassette.stats()


def _cmd_inspect(
    path: Path,
    *,
    as_json: bool = False,
    show_bodies: bool = False,
    show_thinking: bool = False,
    interaction_index: int | None = None,
    graph: str | None = None,
) -> int:
    cassette = Cassette.load(path)
    stats = _cassette_stats(cassette)
    content_hash = cassette.content_hash()

    indexed = list(enumerate(cassette.interactions, start=1))
    if interaction_index is not None:
        if interaction_index < 1 or interaction_index > len(indexed):
            print(
                f"Error: --interaction {interaction_index} out of range "
                f"(cassette has {len(indexed)} interaction(s)).",
                file=sys.stderr,
            )
            return 1
        indexed = [indexed[interaction_index - 1]]

    if graph is not None:
        from rhinotape.graph import render_ascii_graph, render_mermaid_graph

        target_cassette = (
            cassette.slice(interaction_index - 1, interaction_index)
            if interaction_index is not None
            else cassette
        )
        if graph == "mermaid":
            print(render_mermaid_graph(target_cassette))
        else:
            print(render_ascii_graph(target_cassette))
        return 0

    if as_json:
        items: list[dict[str, Any]] = []
        for idx, inter in indexed:
            row: dict[str, Any] = {
                "index": idx,
                "method": inter.request.method,
                "url": inter.request.url,
                "status_code": inter.response.status_code,
                "latency_ms": (
                    round(inter.latency_ms, 2) if math.isfinite(inter.latency_ms) else None
                ),
                "provider": inter.llm.provider,
                "model": inter.llm.model,
                "is_stream": inter.llm.is_stream,
                "tokens": inter.llm.usage.total_tokens,
                "cached_input_tokens": inter.llm.usage.cached_input_tokens,
                "reasoning_tokens": inter.llm.usage.reasoning_tokens,
                "estimated_cost_usd": (
                    round(inter.llm.estimated_cost_usd, 8)
                    if math.isfinite(inter.llm.estimated_cost_usd)
                    else None
                ),
                "tools": [tc.name for tc in inter.llm.tool_calls],
            }
            if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms):
                row["ttft_ms"] = round(inter.llm.ttft_ms, 2)
            if inter.llm.tokens_per_second is not None and math.isfinite(
                inter.llm.tokens_per_second
            ):
                row["tokens_per_second"] = round(inter.llm.tokens_per_second, 2)
            if show_thinking:
                row["text"] = inter.llm.text
                row["thinking"] = inter.llm.thinking
            if show_bodies:
                row["request_body"] = inter.request.body
                row["response_body"] = inter.response.body
                row["tool_calls"] = [tc.to_dict() for tc in inter.llm.tool_calls]
            items.append(row)
        payload = {
            **stats,
            "content_hash": content_hash,
            "interactions": items,
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0

    print(f"Cassette : {cassette.path}")
    print(f"Recorded : {cassette.recorded_at or 'unknown'}")
    print(f"Hash     : {content_hash[:12]}")
    print(f"Calls    : {stats['calls']}")
    print(f"Tokens   : {stats['total_tokens']}")
    print(f"Est. Cost: ${stats['estimated_cost_usd']:.6f}")
    if stats.get("avg_ttft_ms") is not None:
        print(f"Avg TTFT : {stats['avg_ttft_ms']:.1f}ms")
    if stats.get("avg_tokens_per_second") is not None:
        print(f"Avg Speed: {stats['avg_tokens_per_second']:.1f} tok/s")

    if indexed:
        print("\nInteractions:")
        for idx, inter in indexed:
            tools = ", ".join(tc.name for tc in inter.llm.tool_calls) or "-"
            model = inter.llm.model or "-"
            stream_tag = " [SSE]" if inter.llm.is_stream else ""
            perf_parts: list[str] = []
            if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms):
                perf_parts.append(f"ttft={inter.llm.ttft_ms:.1f}ms")
            if inter.llm.tokens_per_second is not None and math.isfinite(
                inter.llm.tokens_per_second
            ):
                perf_parts.append(f"tps={inter.llm.tokens_per_second:.1f}tok/s")
            perf_suffix = (" " + " ".join(perf_parts)) if perf_parts else ""
            print(
                f"  [{idx}] {inter.request.method} {inter.request.url} -> "
                f"{inter.response.status_code}{stream_tag} ({inter.latency_ms:.1f}ms) | "
                f"provider={inter.llm.provider} model={model} "
                f"tokens={inter.llm.usage.total_tokens}{perf_suffix} "
                f"cost=${inter.llm.estimated_cost_usd:.6f} tools=[{tools}]"
            )
            if show_thinking:
                if inter.llm.thinking:
                    print(f"      thinking: {inter.llm.thinking}")
                if inter.llm.text:
                    print(f"      text    : {inter.llm.text}")
            if show_bodies:
                req_str = (
                    json.dumps(inter.request.body, ensure_ascii=False)
                    if isinstance(inter.request.body, (dict, list))
                    else str(inter.request.body)
                )
                resp_str = (
                    f"<stream: {len(inter.response.stream_chunks)} chunk(s)>"
                    if inter.response.stream_chunks is not None
                    else (
                        json.dumps(inter.response.body, ensure_ascii=False)
                        if isinstance(inter.response.body, (dict, list))
                        else str(inter.response.body)
                    )
                )
                print(f"      request : {req_str}")
                print(f"      response: {resp_str}")
    return 0


def _cmd_summary(
    directory: Path,
    *,
    as_json: bool = False,
    max_cost: float | None = None,
    max_tokens: int | None = None,
    group_by: str = "file",
) -> int:
    if err := _validate_non_negative_float("--max-cost", max_cost):
        print(err, file=sys.stderr)
        return 1
    if max_tokens is not None and max_tokens < 0:
        print("Error: --max-tokens must be >= 0.", file=sys.stderr)
        return 1
    if not directory.exists():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1

    single_file = directory.is_file()
    base_directory = directory.parent if single_file else directory
    files = [directory] if single_file else iter_cassette_files(directory)
    if not files:
        if as_json:
            print(json.dumps({"files": [], "errors": [], "totals": {}}, indent=2))
        else:
            print(f"No .tape.json cassettes found in {directory}")
        return 0

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    grand_calls = 0
    grand_tokens = 0
    grand_cost = 0.0

    for file_path in files:
        rel = str(file_path.relative_to(base_directory))
        try:
            cassette = Cassette.load(file_path)
        except CorruptCassetteError as exc:
            errors.append({"path": rel, "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {rel}: {exc}", file=sys.stderr)
            continue
        stats = _cassette_stats(cassette)
        stats["relative_path"] = rel
        rows.append(stats)
        grand_calls += int(stats["calls"])
        grand_tokens += int(stats["total_tokens"])
        grand_cost += float(stats["estimated_cost_usd"])

    budget_exceeded = False
    if max_tokens is not None and grand_tokens > max_tokens:
        budget_exceeded = True
        print(
            f"Budget exceeded: total tokens {grand_tokens} > --max-tokens {max_tokens}",
            file=sys.stderr,
        )
    if max_cost is not None and round(grand_cost, 8) > max_cost:
        budget_exceeded = True
        print(
            f"Budget exceeded: total cost ${grand_cost:.6f} > --max-cost ${max_cost:.6f}",
            file=sys.stderr,
        )

    if group_by == "dir":
        dir_buckets: dict[str, dict[str, Any]] = {}
        for row in rows:
            parent = Path(str(row["relative_path"])).parent.as_posix()
            b = dir_buckets.setdefault(
                parent,
                {
                    "directory": parent,
                    "files": 0,
                    "calls": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            b["files"] += 1
            b["calls"] += int(row["calls"])
            b["total_tokens"] += int(row["total_tokens"])
            b["estimated_cost_usd"] = round(
                float(b["estimated_cost_usd"]) + float(row["estimated_cost_usd"]), 8
            )
        grouped_rows = sorted(
            dir_buckets.values(),
            key=lambda r: (-float(r["estimated_cost_usd"]), str(r["directory"])),
        )
        if as_json:
            print(
                json.dumps(
                    {
                        "groups": grouped_rows,
                        "errors": errors,
                        "totals": {
                            "files": len(rows),
                            "calls": grand_calls,
                            "total_tokens": grand_tokens,
                            "estimated_cost_usd": round(grand_cost, 8),
                        },
                    },
                    indent=2,
                )
            )
            return 1 if (errors or budget_exceeded) else 0
        print(f"{'Directory':<42} {'Files':>5} {'Calls':>6} {'Tokens':>9} {'Est. Cost':>12}")
        print("-" * 79)
        for g in grouped_rows:
            dlabel = str(g["directory"])
            if len(dlabel) > 42:
                dlabel = "..." + dlabel[-39:]
            print(
                f"{dlabel:<42} {g['files']:>5} {g['calls']:>6} {g['total_tokens']:>9} "
                f"${g['estimated_cost_usd']:>11.6f}"
            )
        print("-" * 79)
        print(
            f"{f'TOTAL ({len(grouped_rows)} dirs)':<42} {len(rows):>5} {grand_calls:>6} "
            f"{grand_tokens:>9} ${grand_cost:>11.6f}"
        )
        return 1 if (errors or budget_exceeded) else 0

    if as_json:
        print(
            json.dumps(
                {
                    "files": rows,
                    "errors": errors,
                    "totals": {
                        "files": len(rows),
                        "calls": grand_calls,
                        "total_tokens": grand_tokens,
                        "estimated_cost_usd": round(grand_cost, 8),
                    },
                },
                indent=2,
            )
        )
        return 1 if (errors or budget_exceeded) else 0

    print(f"{'Cassette':<48} {'Calls':>6} {'Tokens':>9} {'Est. Cost':>12}")
    print("-" * 79)
    for row in rows:
        rel = str(row["relative_path"])
        if len(rel) > 48:
            rel = "..." + rel[-45:]
        print(
            f"{rel:<48} {row['calls']:>6} {row['total_tokens']:>9} "
            f"${row['estimated_cost_usd']:>11.6f}"
        )
    print("-" * 79)
    print(
        f"{f'TOTAL ({len(rows)} files)':<48} {grand_calls:>6} "
        f"{grand_tokens:>9} ${grand_cost:>11.6f}"
    )
    return 1 if (errors or budget_exceeded) else 0


def _body_to_scan_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    try:
        return json.dumps(body, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(body)


def _scan_text_for_secrets(
    text: str,
    location: str,
    patterns: list[tuple[str, re.Pattern[str]]],
) -> list[dict[str, str]]:
    if not text:
        return []
    hits: list[dict[str, str]] = []
    for name, regex in patterns:
        if regex.search(text):
            hits.append({"pattern": name, "location": location})
    return hits


def _body_to_secret_scan_text(body: Any, encoding: str) -> str:
    if encoding == "empty" or body is None:
        return ""
    if encoding == "base64":
        if not isinstance(body, str) or not body:
            return ""
        try:
            decoded = base64.b64decode(body, validate=False)
        except (ValueError, TypeError):
            return body
        return decoded.decode("utf-8", errors="ignore")
    return _body_to_scan_text(body)


def _scan_cassette_secrets(
    cassette: Cassette,
    patterns: list[tuple[str, re.Pattern[str]]],
    *,
    cache: SecretScanCache | None = None,
) -> list[dict[str, str]]:
    if cache is not None:
        return cache.scan_cassette(cassette)
    from rhinotape.sarif import SecretScanCache

    return SecretScanCache(patterns).scan_cassette(cassette)


def _parse_age_to_timedelta(raw: str) -> timedelta:
    """Parse a duration string like '30d', '12h', '2w', or plain numeric days '30'."""
    text = raw.strip().lower()
    if not text:
        raise ValueError("--max-age must be a non-negative duration like '30d', '12h', or '30'.")
    unit = "d"
    num_str = text
    if text[-1] in ("d", "h", "w"):
        unit = text[-1]
        num_str = text[:-1].strip()
    try:
        value = float(num_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --max-age value {raw!r}; expected e.g. '30d', '12h', '2w', or '30'."
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"--max-age must be finite and >= 0, got {raw!r}.")
    try:
        if unit == "h":
            return timedelta(hours=value)
        if unit == "w":
            return timedelta(weeks=value)
        return timedelta(days=value)
    except OverflowError as exc:
        raise ValueError(f"--max-age value {raw!r} is out of range.") from exc


def _cassette_recorded_datetime(cassette: Cassette, path: Path) -> datetime:
    if cassette.recorded_at:
        raw = cassette.recorded_at
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _cmd_verify(
    targets: list[Path],
    *,
    check_secrets: bool = False,
    check_pii: bool = False,
    secret_patterns: list[str] | None = None,
    max_age: str | None = None,
    warn_deprecated_models: bool = False,
    fail_on_deprecated_models: bool = False,
    verify_signatures: bool = False,
    as_json: bool = False,
    fmt: str | None = None,
    output: Path | None = None,
) -> int:
    """Validate .tape.json(.gz/.enc) cassettes for schema, secrets, staleness, and signatures."""
    from rhinotape.sarif import SecretScanCache, render_verify_sarif

    eff_fmt = "json" if as_json else (fmt or "text")
    is_machine = eff_fmt in {"json", "sarif"}
    if output is not None and output.exists() and output.is_dir():
        print(f"Error: output path is an existing directory: {output}", file=sys.stderr)
        return 1
    if not targets:
        targets = [Path(".")]
    for target in targets:
        if not target.exists():
            print(f"Error: path not found: {target}", file=sys.stderr)
            return 1

    max_age_delta: timedelta | None = None
    if max_age is not None:
        try:
            max_age_delta = _parse_age_to_timedelta(max_age)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    compiled_patterns: list[tuple[str, re.Pattern[str]]] = []
    if check_secrets or secret_patterns:
        compiled_patterns.extend(_BUILTIN_SECRET_PATTERNS)
        for idx, pat in enumerate(secret_patterns or (), start=1):
            compiled_patterns.append((f"custom_{idx}", re.compile(pat)))
    if check_pii:
        for pii_name, pii_pat in PII_PRESETS.items():
            compiled_patterns.append((f"pii_{pii_name}", pii_pat))

    files_set: set[Path] = set()
    for target in targets:
        if target.is_file():
            files_set.add(target)
        else:
            files_set.update(iter_cassette_files(target))
    files = sorted(files_set)
    schema_errors: list[dict[str, str]] = []
    secret_findings: list[dict[str, str]] = []
    stale_findings: list[dict[str, Any]] = []
    deprecated_findings: list[dict[str, str]] = []
    signature_errors: list[dict[str, str]] = []
    now_utc = datetime.now(timezone.utc)
    check_deprecated = warn_deprecated_models or fail_on_deprecated_models
    secret_scanner = SecretScanCache(compiled_patterns) if compiled_patterns else None

    for file_path in files:
        try:
            cassette = Cassette.load(file_path)
        except TapeError as exc:
            schema_errors.append({"path": str(file_path), "error": str(exc)})
            if not is_machine:
                print(f"FAIL {file_path}: {exc}", file=sys.stderr)
            continue
        for issue in cassette.validate():
            schema_errors.append({"path": str(file_path), "error": issue})
            if not is_machine:
                print(f"FAIL {file_path}: {issue}", file=sys.stderr)
        if verify_signatures:
            try:
                sig_ok = cassette.verify_signature()
            except TapeError as exc:
                sig_ok = False
                err_msg = str(exc)
            else:
                err_msg = "missing or invalid HMAC-SHA256 cassette signature" if not sig_ok else ""
            if not sig_ok:
                signature_errors.append({"path": str(file_path), "error": err_msg})
                if not is_machine:
                    print(f"SIGNATURE FAIL {file_path}: {err_msg}", file=sys.stderr)
        if secret_scanner is not None:
            for hit in secret_scanner.scan_cassette(cassette):
                entry = {"path": str(file_path), **hit}
                secret_findings.append(entry)
                if not is_machine:
                    print(
                        f"SECRET {file_path} [{hit['pattern']}] at {hit['location']}",
                        file=sys.stderr,
                    )
        if max_age_delta is not None:
            recorded_dt = _cassette_recorded_datetime(cassette, file_path)
            age = now_utc - recorded_dt
            if age > max_age_delta:
                age_days = round(age.total_seconds() / 86400.0, 2)
                stale_findings.append(
                    {
                        "path": str(file_path),
                        "recorded_at": recorded_dt.isoformat(),
                        "age_days": age_days,
                        "max_age": max_age,
                    }
                )
                if not is_machine:
                    print(
                        f"STALE {file_path}: recorded {age_days:.2f}d ago "
                        f"(exceeds --max-age {max_age})",
                        file=sys.stderr,
                    )
        if check_deprecated:
            seen_models: set[str] = set()
            for inter in cassette.interactions:
                model = inter.llm.model
                if not model:
                    continue
                model_key = model.lower().strip()
                if model_key in seen_models:
                    continue
                seen_models.add(model_key)
                notice = get_deprecation_notice(model)
                if notice is not None:
                    deprecated_findings.append(
                        {"path": str(file_path), "model": model, "notice": notice}
                    )
                    if not is_machine:
                        level = "FAIL" if fail_on_deprecated_models else "WARN"
                        print(
                            f"{level} DEPRECATED {file_path} [{model}]: {notice}",
                            file=sys.stderr,
                        )

    ok = (
        not schema_errors
        and not secret_findings
        and not stale_findings
        and not signature_errors
        and (not fail_on_deprecated_models or not deprecated_findings)
    )
    if eff_fmt == "sarif":
        sarif_text = render_verify_sarif(
            schema_errors=schema_errors,
            secret_findings=secret_findings,
            stale_findings=stale_findings,
            deprecated_findings=deprecated_findings,
            signature_errors=signature_errors,
            fail_on_deprecated_models=fail_on_deprecated_models,
        )
        if output is not None:
            _write_text_atomic(output, sarif_text)
        else:
            sys.stdout.write(sarif_text)
        return 0 if ok else 1

    if eff_fmt == "json":
        json_text = (
            json.dumps(
                {
                    "ok": ok,
                    "checked_files": len(files),
                    "schema_errors": schema_errors,
                    "secret_findings": secret_findings,
                    "stale_findings": stale_findings,
                    "deprecated_findings": deprecated_findings,
                    "signature_errors": signature_errors,
                },
                indent=2,
            )
            + "\n"
        )
        if output is not None:
            _write_text_atomic(output, json_text)
        else:
            sys.stdout.write(json_text)
        return 0 if ok else 1

    if not ok:
        parts = [
            f"{len(schema_errors)} invalid cassette(s)",
            f"{len(secret_findings)} secret finding(s)",
        ]
        if stale_findings:
            parts.append(f"{len(stale_findings)} stale cassette(s)")
        if signature_errors:
            parts.append(f"{len(signature_errors)} signature failure(s)")
        if fail_on_deprecated_models and deprecated_findings:
            parts.append(f"{len(deprecated_findings)} deprecated model(s)")
        print(
            f"Verification failed: {', '.join(parts)} across {len(files)} file(s).",
            file=sys.stderr,
        )
        return 1
    label = str(targets[0]) if len(targets) == 1 else f"{len(targets)} targets"
    suffix = (
        f" ({len(deprecated_findings)} deprecated model warning(s))" if deprecated_findings else ""
    )
    print(f"OK: verified {len(files)} cassette(s) in {label}{suffix}.")
    return 0


def _check_diff_gates(
    *,
    before_cost: float,
    delta_cost: float,
    tools_changed: bool,
    max_cost_increase: float | None,
    max_cost_increase_pct: float | None,
    fail_on_tool_change: bool,
) -> list[str]:
    violations: list[str] = []
    rounded_before = round(before_cost, 8)
    rounded_delta = round(delta_cost, 8)
    if max_cost_increase is not None and rounded_delta > max_cost_increase:
        violations.append(
            f"Cost increased by ${rounded_delta:+.6f} > "
            f"--max-cost-increase ${max_cost_increase:.6f}"
        )
    if max_cost_increase_pct is not None and rounded_delta > 0:
        if rounded_before <= 0:
            pct_increase = math.inf
            exceeds = True
        else:
            pct_increase = (rounded_delta / rounded_before) * 100.0
            exceeds = round(pct_increase, 8) > max_cost_increase_pct
        if exceeds:
            pct_str = "inf%" if math.isinf(pct_increase) else f"{pct_increase:.2f}%"
            violations.append(
                f"Cost increased by {pct_str} > "
                f"--max-cost-increase-pct {max_cost_increase_pct:.2f}%"
            )
    if fail_on_tool_change and tools_changed:
        violations.append("Tool call sequence changed (--fail-on-tool-change)")
    return violations


def _cmd_diff(
    path_a: Path,
    path_b: Path,
    *,
    as_json: bool = False,
    as_markdown: bool = False,
    max_cost_increase: float | None = None,
    max_cost_increase_pct: float | None = None,
    fail_on_tool_change: bool = False,
    show_text_diff: bool = False,
) -> int:
    """Compare calls, tokens, cached tokens, cost, latency, and tools between cassettes or dirs."""
    if err := _validate_non_negative_float("--max-cost-increase", max_cost_increase):
        print(err, file=sys.stderr)
        return 1
    if err := _validate_non_negative_float("--max-cost-increase-pct", max_cost_increase_pct):
        print(err, file=sys.stderr)
        return 1
    if not path_a.exists():
        print(f"Error: path not found: {path_a}", file=sys.stderr)
        return 1
    if not path_b.exists():
        print(f"Error: path not found: {path_b}", file=sys.stderr)
        return 1
    if path_a.is_dir() != path_b.is_dir():
        print(
            "Error: both diff arguments must be files or both must be directories.",
            file=sys.stderr,
        )
        return 1

    if path_a.is_dir() and path_b.is_dir():
        return _cmd_diff_dirs(
            path_a,
            path_b,
            as_json=as_json,
            as_markdown=as_markdown,
            max_cost_increase=max_cost_increase,
            max_cost_increase_pct=max_cost_increase_pct,
            fail_on_tool_change=fail_on_tool_change,
        )

    cass_a = Cassette.load(path_a)
    cass_b = Cassette.load(path_b)
    stats_a = _cassette_stats(cass_a)
    stats_b = _cassette_stats(cass_b)
    text_diff_lines: list[str] = []
    if show_text_diff:
        a_lines = [
            line
            for idx, i in enumerate(cass_a.interactions, start=1)
            for line in [f"--- interaction[{idx}] ---", *i.llm.text.splitlines()]
        ]
        b_lines = [
            line
            for idx, i in enumerate(cass_b.interactions, start=1)
            for line in [f"--- interaction[{idx}] ---", *i.llm.text.splitlines()]
        ]
        text_diff_lines = list(
            difflib.unified_diff(
                a_lines,
                b_lines,
                fromfile=str(path_a),
                tofile=str(path_b),
                lineterm="",
            )
        )

    delta_calls = int(stats_b["calls"]) - int(stats_a["calls"])
    delta_tokens = int(stats_b["total_tokens"]) - int(stats_a["total_tokens"])
    delta_cached = int(stats_b["cached_input_tokens"]) - int(stats_a["cached_input_tokens"])
    delta_cost = round(
        float(stats_b["estimated_cost_usd"]) - float(stats_a["estimated_cost_usd"]), 8
    )
    delta_latency = round(float(stats_b["latency_ms"]) - float(stats_a["latency_ms"]), 2)
    tools_changed = stats_a["tools"] != stats_b["tools"]

    violations = _check_diff_gates(
        before_cost=float(stats_a["estimated_cost_usd"]),
        delta_cost=delta_cost,
        tools_changed=tools_changed,
        max_cost_increase=max_cost_increase,
        max_cost_increase_pct=max_cost_increase_pct,
        fail_on_tool_change=fail_on_tool_change,
    )
    for msg in violations:
        print(f"Regression gate failed: {msg}", file=sys.stderr)

    if as_json:
        payload: dict[str, Any] = {
            "before": stats_a,
            "after": stats_b,
            "delta": {
                "calls": delta_calls,
                "total_tokens": delta_tokens,
                "cached_input_tokens": delta_cached,
                "estimated_cost_usd": delta_cost,
                "latency_ms": delta_latency,
                "tools_changed": tools_changed,
            },
            "violations": violations,
        }
        if show_text_diff:
            payload["text_diff"] = text_diff_lines
        print(json.dumps(payload, indent=2))
        return 1 if violations else 0

    if as_markdown:
        status_label = "FAILED" if violations else "PASS"
        lines = [
            f"### rhinotape Diff (`{path_a.name}` -> `{path_b.name}`) — {status_label}",
            "",
            "| Metric | Before | After | Delta |",
            "| :--- | ---: | ---: | ---: |",
            f"| Calls | {stats_a['calls']} | {stats_b['calls']} | {delta_calls:+d} |",
            (
                f"| Total Tokens | {stats_a['total_tokens']} | "
                f"{stats_b['total_tokens']} | {delta_tokens:+d} |"
            ),
            (
                f"| Cached Tokens | {stats_a['cached_input_tokens']} | "
                f"{stats_b['cached_input_tokens']} | {delta_cached:+d} |"
            ),
            (
                f"| Est. Cost (USD) | ${stats_a['estimated_cost_usd']:.6f} | "
                f"${stats_b['estimated_cost_usd']:.6f} | ${delta_cost:+.6f} |"
            ),
            (
                f"| Latency | {stats_a['latency_ms']:.1f}ms | "
                f"{stats_b['latency_ms']:.1f}ms | {delta_latency:+.1f}ms |"
            ),
            (
                f"| Tools | `{stats_a['tools']}` | `{stats_b['tools']}` | "
                f"{'changed' if tools_changed else 'same'} |"
            ),
        ]
        if violations:
            lines.append("")
            lines.append("> **Regression gate failed:**")
            for msg in violations:
                lines.append(f"> - {msg}")
        if show_text_diff:
            lines.append("")
            if text_diff_lines:
                lines.append("<details>")
                lines.append("<summary>Response Text Diff</summary>")
                lines.append("")
                lines.append("```diff")
                lines.extend(text_diff_lines)
                lines.append("```")
                lines.append("</details>")
            else:
                lines.append("_Response Text Diff: identical_")
        print("\n".join(lines))
        return 1 if violations else 0

    print(f"Comparing {path_a} -> {path_b}")
    print(f"  Calls    : {stats_a['calls']} -> {stats_b['calls']} ({delta_calls:+d})")
    print(
        f"  Tokens   : {stats_a['total_tokens']} -> {stats_b['total_tokens']} ({delta_tokens:+d})"
    )
    print(
        f"  Cached   : {stats_a['cached_input_tokens']} -> "
        f"{stats_b['cached_input_tokens']} ({delta_cached:+d})"
    )
    print(
        f"  Est. Cost: ${stats_a['estimated_cost_usd']:.6f} -> "
        f"${stats_b['estimated_cost_usd']:.6f} (${delta_cost:+.6f})"
    )
    print(
        f"  Latency  : {stats_a['latency_ms']:.1f}ms -> "
        f"{stats_b['latency_ms']:.1f}ms ({delta_latency:+.1f}ms)"
    )
    print(f"  Tools    : {stats_a['tools']} -> {stats_b['tools']}")
    if show_text_diff:
        if text_diff_lines:
            print("\nResponse Text Diff:")
            for line in text_diff_lines:
                print(line)
        else:
            print("\nResponse Text Diff: (identical)")
    return 1 if violations else 0


def _cmd_diff_dirs(
    dir_a: Path,
    dir_b: Path,
    *,
    as_json: bool = False,
    as_markdown: bool = False,
    max_cost_increase: float | None = None,
    max_cost_increase_pct: float | None = None,
    fail_on_tool_change: bool = False,
) -> int:
    map_a = {str(p.relative_to(dir_a)): p for p in iter_cassette_files(dir_a)}
    map_b = {str(p.relative_to(dir_b)): p for p in iter_cassette_files(dir_b)}
    all_keys = sorted(set(map_a) | set(map_b))

    added: list[str] = []
    removed: list[str] = []
    changed: list[dict[str, Any]] = []
    unchanged = 0

    before_calls = before_tokens = before_cached = 0
    after_calls = after_tokens = after_cached = 0
    before_cost = after_cost = 0.0
    before_latency = after_latency = 0.0
    any_tools_changed = False

    for key in all_keys:
        if key not in map_a:
            added.append(key)
            sb = _cassette_stats(Cassette.load(map_b[key]))
            after_calls += int(sb["calls"])
            after_tokens += int(sb["total_tokens"])
            after_cached += int(sb["cached_input_tokens"])
            after_cost += float(sb["estimated_cost_usd"])
            after_latency += float(sb["latency_ms"])
            if sb["tools"]:
                any_tools_changed = True
            continue
        if key not in map_b:
            removed.append(key)
            sa = _cassette_stats(Cassette.load(map_a[key]))
            before_calls += int(sa["calls"])
            before_tokens += int(sa["total_tokens"])
            before_cached += int(sa["cached_input_tokens"])
            before_cost += float(sa["estimated_cost_usd"])
            before_latency += float(sa["latency_ms"])
            if sa["tools"]:
                any_tools_changed = True
            continue

        sa = _cassette_stats(Cassette.load(map_a[key]))
        sb = _cassette_stats(Cassette.load(map_b[key]))
        before_calls += int(sa["calls"])
        before_tokens += int(sa["total_tokens"])
        before_cached += int(sa["cached_input_tokens"])
        before_cost += float(sa["estimated_cost_usd"])
        before_latency += float(sa["latency_ms"])
        after_calls += int(sb["calls"])
        after_tokens += int(sb["total_tokens"])
        after_cached += int(sb["cached_input_tokens"])
        after_cost += float(sb["estimated_cost_usd"])
        after_latency += float(sb["latency_ms"])

        d_calls = int(sb["calls"]) - int(sa["calls"])
        d_tokens = int(sb["total_tokens"]) - int(sa["total_tokens"])
        d_cached = int(sb["cached_input_tokens"]) - int(sa["cached_input_tokens"])
        d_cost = round(float(sb["estimated_cost_usd"]) - float(sa["estimated_cost_usd"]), 8)
        d_latency = round(float(sb["latency_ms"]) - float(sa["latency_ms"]), 2)
        t_changed = sa["tools"] != sb["tools"]
        if t_changed:
            any_tools_changed = True

        if d_calls or d_tokens or d_cached or d_cost or t_changed:
            changed.append(
                {
                    "relative_path": key,
                    "delta": {
                        "calls": d_calls,
                        "total_tokens": d_tokens,
                        "cached_input_tokens": d_cached,
                        "estimated_cost_usd": d_cost,
                        "latency_ms": d_latency,
                        "tools_changed": t_changed,
                    },
                }
            )
        else:
            unchanged += 1

    delta_cost = round(after_cost - before_cost, 8)
    delta_latency = round(after_latency - before_latency, 2)
    violations = _check_diff_gates(
        before_cost=before_cost,
        delta_cost=delta_cost,
        tools_changed=any_tools_changed,
        max_cost_increase=max_cost_increase,
        max_cost_increase_pct=max_cost_increase_pct,
        fail_on_tool_change=fail_on_tool_change,
    )
    for msg in violations:
        print(f"Regression gate failed: {msg}", file=sys.stderr)

    payload = {
        "before_dir": str(dir_a),
        "after_dir": str(dir_b),
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged_count": unchanged,
        "delta": {
            "calls": after_calls - before_calls,
            "total_tokens": after_tokens - before_tokens,
            "cached_input_tokens": after_cached - before_cached,
            "estimated_cost_usd": delta_cost,
            "latency_ms": delta_latency,
            "tools_changed": any_tools_changed,
        },
        "violations": violations,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
        return 1 if violations else 0

    if as_markdown:
        status_label = "FAILED" if violations else "PASS"
        lines = [
            f"### rhinotape Directory Diff (`{dir_a}` -> `{dir_b}`) — {status_label}",
            "",
            (
                f"Files: **+{len(added)}** added · **-{len(removed)}** removed · "
                f"**~{len(changed)}** changed · **={unchanged}** unchanged"
            ),
            "",
            "| Metric | Before | After | Delta |",
            "| :--- | ---: | ---: | ---: |",
            f"| Calls | {before_calls} | {after_calls} | {after_calls - before_calls:+d} |",
            (
                f"| Total Tokens | {before_tokens} | {after_tokens} | "
                f"{after_tokens - before_tokens:+d} |"
            ),
            (
                f"| Cached Tokens | {before_cached} | {after_cached} | "
                f"{after_cached - before_cached:+d} |"
            ),
            f"| Est. Cost (USD) | ${before_cost:.6f} | ${after_cost:.6f} | ${delta_cost:+.6f} |",
            (
                f"| Latency | {before_latency:.1f}ms | {after_latency:.1f}ms | "
                f"{delta_latency:+.1f}ms |"
            ),
        ]
        if changed:
            lines.extend(
                [
                    "",
                    "| Changed Cassette | Calls Δ | Tokens Δ | Cost Δ | Tools |",
                    "| :--- | ---: | ---: | ---: | :---: |",
                ]
            )
            for item in changed:
                d = item["delta"]
                lines.append(
                    f"| `{item['relative_path']}` | {d['calls']:+d} | "
                    f"{d['total_tokens']:+d} | ${d['estimated_cost_usd']:+.6f} | "
                    f"{'changed' if d['tools_changed'] else 'same'} |"
                )
        if added:
            lines.append("")
            lines.append("**Added:** " + ", ".join(f"`{p}`" for p in added))
        if removed:
            lines.append("")
            lines.append("**Removed:** " + ", ".join(f"`{p}`" for p in removed))
        if violations:
            lines.append("")
            lines.append("> **Regression gate failed:**")
            for msg in violations:
                lines.append(f"> - {msg}")
        print("\n".join(lines))
        return 1 if violations else 0

    print(f"Comparing directories {dir_a} -> {dir_b}")
    print(
        f"  Files    : +{len(added)} added, -{len(removed)} removed, "
        f"~{len(changed)} changed, ={unchanged} unchanged"
    )
    print(f"  Calls    : {before_calls} -> {after_calls} ({after_calls - before_calls:+d})")
    print(f"  Tokens   : {before_tokens} -> {after_tokens} ({after_tokens - before_tokens:+d})")
    print(f"  Est. Cost: ${before_cost:.6f} -> ${after_cost:.6f} (${delta_cost:+.6f})")
    for item in changed:
        d = item["delta"]
        tool_tag = " [tools changed]" if d["tools_changed"] else ""
        print(
            f"  ~ {item['relative_path']}: calls {d['calls']:+d}, "
            f"tokens {d['total_tokens']:+d}, cost ${d['estimated_cost_usd']:+.6f}{tool_tag}"
        )
    return 1 if violations else 0


def _discover_test_names(tests_dir: Path) -> set[str]:
    """Discover pytest test names and explicit @pytest.mark.tape(name=...) targets via AST."""
    names: set[str] = set()

    def _add(raw: str) -> None:
        names.add(raw)
        sanitized = _SAFE_NAME_RE.sub("_", raw).strip("_")
        if sanitized:
            names.add(sanitized)

    def _extract_marker_names(decorators: list[ast.expr]) -> None:
        for dec in decorators:
            if not isinstance(dec, ast.Call):
                continue
            func = dec.func
            is_tape_marker = (isinstance(func, ast.Attribute) and func.attr == "tape") or (
                isinstance(func, ast.Name) and func.id == "tape"
            )
            if not is_tape_marker:
                continue
            for kw in dec.keywords:
                if (
                    kw.arg == "name"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    _add(kw.value.value)

    for py_file in sorted(tests_dir.rglob("*.py")):
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test_"):
                    _add(node.name)
                _extract_marker_names(node.decorator_list)
            elif isinstance(node, ast.ClassDef):
                _extract_marker_names(node.decorator_list)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("test_"):
                            _add(f"{node.name}__{item.name}")
                            _add(item.name)
                        _extract_marker_names(item.decorator_list)
    return names


def _cassette_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for suffix in (".tape.json.gz.enc", ".tape.json.enc", ".tape.json.gz", ".tape.json"):
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _is_cassette_referenced(stem: str, discovered_names: set[str]) -> bool:
    if stem in discovered_names:
        return True
    # The pytest plugin hashes sanitized names, including parameter IDs.
    # A plain suffix may instead be the name of a different, deleted test.
    base, _, digest = stem.rpartition("_")
    if not re.fullmatch(r"[0-9a-f]{8}", digest):
        return False
    return base in discovered_names or any(base.startswith(f"{name}_") for name in discovered_names)


def _cassette_timestamp(path: Path) -> datetime:
    try:
        cassette = Cassette.load(path)
        if cassette.recorded_at:
            raw = cassette.recorded_at
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
    except (TapeError, ValueError):
        pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _cmd_prune(
    directory: Path,
    *,
    tests_dir: Path | None = None,
    older_than_days: float | None = None,
    apply: bool = False,
    as_json: bool = False,
) -> int:
    """Find (and optionally delete with --apply) orphaned or stale cassettes."""
    if not directory.exists() or not directory.is_dir():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1
    if tests_dir is None and older_than_days is None:
        print(
            "Error: specify at least one filter: --tests-dir and/or --older-than-days.",
            file=sys.stderr,
        )
        return 1
    if tests_dir is not None and (not tests_dir.exists() or not tests_dir.is_dir()):
        print(f"Error: tests directory not found: {tests_dir}", file=sys.stderr)
        return 1
    if older_than_days is not None and (not math.isfinite(older_than_days) or older_than_days < 0):
        print("Error: --older-than-days must be a finite number >= 0.", file=sys.stderr)
        return 1

    discovered = _discover_test_names(tests_dir) if tests_dir is not None else None
    cutoff: datetime | None = None
    if older_than_days is not None:
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        except OverflowError:
            print(
                f"Error: --older-than-days value {older_than_days} is out of range.",
                file=sys.stderr,
            )
            return 1

    resolved_root = directory.resolve()
    files = [
        p
        for p in iter_cassette_files(directory)
        if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(resolved_root)
    ]
    candidates: list[dict[str, Any]] = []

    for file_path in files:
        reasons: list[str] = []
        if discovered is not None:
            if not _is_cassette_referenced(_cassette_stem(file_path), discovered):
                reasons.append("unreferenced")
            else:
                continue
        if cutoff is not None:
            ts = _cassette_timestamp(file_path)
            if ts < cutoff:
                reasons.append(f"older_than_{older_than_days:g}d")
            else:
                continue
        if reasons:
            candidates.append(
                {
                    "path": str(file_path),
                    "relative_path": str(file_path.relative_to(directory)),
                    "reasons": reasons,
                }
            )

    deleted_count = 0
    if apply:
        for item in candidates:
            target = Path(item["path"])
            target.unlink(missing_ok=True)
            deleted_count += 1
            # Clean up empty parent directories strictly inside `directory`
            parent = target.parent
            while parent != parent.parent:
                parent_resolved = parent.resolve()
                if parent_resolved == resolved_root or not parent_resolved.is_relative_to(
                    resolved_root
                ):
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent

    if as_json:
        print(
            json.dumps(
                {
                    "directory": str(directory),
                    "dry_run": not apply,
                    "scanned": len(files),
                    "candidates": candidates,
                    "deleted": deleted_count,
                },
                indent=2,
            )
        )
        return 0

    for item in candidates:
        action = "DELETED" if apply else "WOULD DELETE"
        print(f"{action}: {item['relative_path']} ({', '.join(item['reasons'])})")
    suffix = "" if apply else " (dry-run; pass --apply to delete)"
    print(f"Done: {len(candidates)}/{len(files)} cassette(s) matched{suffix}.")
    return 0


def _cmd_redact(
    target: Path,
    *,
    headers: list[str],
    query_params: list[str],
    fields: list[str],
    patterns: list[str],
    url_patterns: list[str] | None = None,
    pii: str | None = None,
    dry_run: bool = False,
) -> int:
    """Re-scrub one .tape.json file or all cassettes under a directory."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    try:
        pii_patterns = (
            resolve_pii_patterns([p.strip() for p in pii.split(",") if p.strip()]) if pii else ()
        )
        effective_patterns = (*compile_patterns(patterns), *pii_patterns)
        compiled_url_patterns = compile_patterns(url_patterns or ())
    except (ValueError, re.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        print(f"No .tape.json cassettes found in {target}")
        return 0

    updated = 0
    for file_path in files:
        cassette = Cassette.load(file_path)
        new_interactions: list[Interaction] = []
        changed = False
        new_metadata = (
            redact_body(cassette.metadata, redact_fields=fields, redact_patterns=effective_patterns)
            if cassette.metadata
            else cassette.metadata
        )
        if new_metadata != cassette.metadata:
            changed = True
        for inter in cassette.interactions:
            new_url = scrub_url(
                inter.request.url,
                extra_sensitive=query_params,
                redact_url_patterns=compiled_url_patterns,
            )
            new_req_headers = scrub_headers(inter.request.headers, extra_sensitive=headers)
            new_req_body = (
                redact_body(
                    inter.request.body, redact_fields=fields, redact_patterns=effective_patterns
                )
                if inter.request.body_encoding not in {"base64", "empty"}
                else inter.request.body
            )
            if new_url != inter.request.url or new_req_body != inter.request.body:
                new_fp = fingerprint_request(
                    inter.request.method, new_url, new_req_body, headers=new_req_headers
                )
            else:
                new_fp = inter.request.fingerprint
            new_req = RecordedRequest(
                method=inter.request.method,
                url=new_url,
                headers=new_req_headers,
                body=new_req_body,
                fingerprint=new_fp,
                body_encoding=inter.request.body_encoding,
            )

            new_resp_headers = scrub_headers(inter.response.headers, extra_sensitive=headers)
            new_resp_body = (
                redact_body(
                    inter.response.body, redact_fields=fields, redact_patterns=effective_patterns
                )
                if inter.response.body_encoding not in {"base64", "empty"}
                else inter.response.body
            )
            if inter.response.stream_chunks is not None and effective_patterns:
                new_chunks: tuple[str, ...] | None = tuple(
                    redact_stream_chunks(inter.response.stream_chunks, effective_patterns)
                )
            else:
                new_chunks = inter.response.stream_chunks
            new_resp = RecordedResponse(
                status_code=inter.response.status_code,
                headers=new_resp_headers,
                body=new_resp_body,
                body_encoding=inter.response.body_encoding,
                stream_chunks=new_chunks,
                chunk_delays_ms=inter.response.chunk_delays_ms,
            )
            if new_resp != inter.response:
                reparsed = parse_llm_interaction(
                    url=new_req.url,
                    request_body=new_req.body,
                    response_body=new_resp.body,
                    stream_chunks=new_resp.stream_chunks,
                    content_type=_get_header_ci(new_resp.headers, "content-type", ""),
                )
                base_text = reparsed.text if reparsed.provider != "unknown" else inter.llm.text
                base_thinking = (
                    reparsed.thinking if reparsed.provider != "unknown" else inter.llm.thinking
                )
                base_calls = (
                    reparsed.tool_calls if reparsed.provider != "unknown" else inter.llm.tool_calls
                )
            else:
                base_text = inter.llm.text
                base_thinking = inter.llm.thinking
                base_calls = inter.llm.tool_calls

            new_llm_text = (
                redact_text(base_text, effective_patterns) if effective_patterns else base_text
            )
            new_llm_thinking = (
                redact_text(base_thinking, effective_patterns)
                if effective_patterns
                else base_thinking
            )
            new_tool_calls = tuple(
                ToolCall(
                    name=tc.name,
                    arguments=redact_body(
                        tc.arguments, redact_fields=fields, redact_patterns=effective_patterns
                    ),
                    call_id=tc.call_id,
                )
                for tc in base_calls
            )
            new_llm = LLMCallSummary(
                provider=inter.llm.provider,
                model=inter.llm.model,
                usage=inter.llm.usage,
                estimated_cost_usd=inter.llm.estimated_cost_usd,
                tool_calls=new_tool_calls,
                text=new_llm_text,
                thinking=new_llm_thinking,
                is_stream=inter.llm.is_stream,
                ttft_ms=inter.llm.ttft_ms,
                tokens_per_second=inter.llm.tokens_per_second,
            )
            new_inter = Interaction(
                request=new_req,
                response=new_resp,
                latency_ms=inter.latency_ms,
                llm=new_llm,
            )
            if new_inter != inter:
                changed = True
            new_interactions.append(new_inter)

        if changed:
            updated += 1
            if not dry_run:
                cassette.interactions = new_interactions
                if isinstance(new_metadata, dict):
                    cassette.metadata = new_metadata
                cassette.save()
            action = "WOULD UPDATE" if dry_run else "REDACTED"
            print(f"{action}: {file_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {updated}/{len(files)} cassette(s) updated{suffix}.")
    return 0


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _get_header_ci(headers: dict[str, str], name: str, default: str = "") -> str:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return default


def _render_har(cassettes: list[Cassette]) -> str:
    entries: list[dict[str, Any]] = []
    for cassette in cassettes:
        started = cassette.recorded_at or datetime.now(timezone.utc).isoformat()
        for inter in cassette.interactions:
            req_mime = _get_header_ci(inter.request.headers, "content-type", "application/json")
            req_text = (
                json.dumps(inter.request.body, ensure_ascii=False)
                if isinstance(inter.request.body, (dict, list))
                else ("" if inter.request.body is None else str(inter.request.body))
            )
            resp_mime = _get_header_ci(inter.response.headers, "content-type", "application/json")
            if inter.response.stream_chunks is not None:
                resp_text = "".join(inter.response.stream_chunks)
                resp_encoding: str | None = None
                resp_size = len(resp_text.encode("utf-8"))
            elif inter.response.body_encoding == "base64":
                resp_text = str(inter.response.body or "")
                resp_encoding = "base64"
                try:
                    resp_size = len(base64.b64decode(resp_text))
                except (ValueError, TypeError):
                    resp_size = len(resp_text.encode("utf-8"))
            elif isinstance(inter.response.body, (dict, list)):
                resp_text = json.dumps(inter.response.body, ensure_ascii=False)
                resp_encoding = None
                resp_size = len(resp_text.encode("utf-8"))
            else:
                resp_text = "" if inter.response.body is None else str(inter.response.body)
                resp_encoding = None
                resp_size = len(resp_text.encode("utf-8"))

            resp_content: dict[str, Any] = {
                "size": resp_size,
                "mimeType": resp_mime,
                "text": resp_text,
            }
            if resp_encoding is not None:
                resp_content["encoding"] = resp_encoding

            query_pairs = parse_qsl(urlsplit(inter.request.url).query, keep_blank_values=True)
            har_req: dict[str, Any] = {
                "method": inter.request.method,
                "url": inter.request.url,
                "httpVersion": "HTTP/1.1",
                "headers": [{"name": k, "value": v} for k, v in inter.request.headers.items()],
                "queryString": [{"name": k, "value": v} for k, v in query_pairs],
                "cookies": [],
                "headersSize": -1,
                "bodySize": len(req_text.encode("utf-8")),
            }
            if req_text:
                har_req["postData"] = {"mimeType": req_mime, "text": req_text}

            entries.append(
                {
                    "startedDateTime": started,
                    "time": round(inter.latency_ms, 2),
                    "request": har_req,
                    "response": {
                        "status": inter.response.status_code,
                        "statusText": "",
                        "httpVersion": "HTTP/1.1",
                        "headers": [
                            {"name": k, "value": v} for k, v in inter.response.headers.items()
                        ],
                        "cookies": [],
                        "content": resp_content,
                        "redirectURL": "",
                        "headersSize": -1,
                        "bodySize": resp_content["size"],
                    },
                    "cache": {},
                    "timings": {"send": 0, "wait": round(inter.latency_ms, 2), "receive": 0},
                    "comment": f"{inter.llm.provider}:{inter.llm.model or 'unknown'}",
                }
            )
    payload = {
        "log": {
            "version": "1.2",
            "creator": {"name": "rhinotape", "version": _VERSION},
            "entries": entries,
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _otel_attr(key: str, val: Any) -> dict[str, Any]:
    if isinstance(val, bool):
        return {"key": key, "value": {"boolValue": val}}
    elif isinstance(val, int):
        return {"key": key, "value": {"intValue": val}}
    elif isinstance(val, float):
        return {"key": key, "value": {"doubleValue": val}}
    elif isinstance(val, (dict, list)):
        return {"key": key, "value": {"stringValue": json.dumps(val, ensure_ascii=False)}}
    else:
        return {"key": key, "value": {"stringValue": str(val)}}


def _render_otel(cassettes: list[Cassette]) -> str:
    import hashlib

    spans: list[dict[str, Any]] = []

    for c_idx, cassette in enumerate(cassettes):
        cassette_name = cassette.path.name if cassette.path else f"cassette_{c_idx}"
        if cassette.recorded_at:
            try:
                dt = datetime.fromisoformat(cassette.recorded_at.replace("Z", "+00:00"))
                curr_ns = int(dt.timestamp() * 1_000_000_000)
            except Exception:
                curr_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)
        else:
            curr_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)

        trace_seed = f"{cassette_name}:{cassette.recorded_at or c_idx}".encode()
        trace_id = hashlib.sha256(trace_seed).hexdigest()[:32]

        for i_idx, inter in enumerate(cassette.interactions):
            span_seed = f"{trace_id}:{i_idx}:{inter.request.method}:{inter.request.url}".encode()
            span_id = hashlib.sha256(span_seed).hexdigest()[:16]

            duration_ns = int(max(inter.latency_ms, 0.0) * 1_000_000)
            start_ns = curr_ns
            end_ns = start_ns + max(duration_ns, 1_000)
            curr_ns = end_ns + 1_000_000

            model_name = inter.llm.model or "unknown"
            span_name = f"chat {model_name}"

            attrs = [
                _otel_attr("gen_ai.system", inter.llm.provider or "unknown"),
                _otel_attr("gen_ai.request.model", model_name),
                _otel_attr("gen_ai.usage.input_tokens", inter.llm.usage.input_tokens),
                _otel_attr("gen_ai.usage.output_tokens", inter.llm.usage.output_tokens),
                _otel_attr("http.response.status_code", inter.response.status_code),
                _otel_attr("http.request.method", inter.request.method),
                _otel_attr("url.full", inter.request.url),
                _otel_attr("cassette.file", cassette_name),
            ]
            if inter.llm.usage.cached_input_tokens > 0:
                attrs.append(
                    _otel_attr(
                        "gen_ai.usage.cached_input_tokens", inter.llm.usage.cached_input_tokens
                    )
                )
            if inter.llm.usage.reasoning_tokens > 0:
                attrs.append(
                    _otel_attr("gen_ai.usage.reasoning_tokens", inter.llm.usage.reasoning_tokens)
                )
            if inter.llm.estimated_cost_usd > 0.0:
                attrs.append(
                    _otel_attr("gen_ai.usage.cost_usd", round(inter.llm.estimated_cost_usd, 6))
                )

            events: list[dict[str, Any]] = []
            for tc in inter.llm.tool_calls:
                tc_attrs = [_otel_attr("gen_ai.tool.name", tc.name)]
                if tc.call_id:
                    tc_attrs.append(_otel_attr("gen_ai.tool.call_id", tc.call_id))
                if tc.arguments:
                    args_repr = (
                        json.dumps(tc.arguments, ensure_ascii=False)
                        if isinstance(tc.arguments, (dict, list))
                        else str(tc.arguments)
                    )
                    tc_attrs.append(_otel_attr("gen_ai.tool.arguments", args_repr))
                events.append(
                    {
                        "timeUnixNano": start_ns,
                        "name": "gen_ai.tool.call",
                        "attributes": tc_attrs,
                    }
                )

            status = (
                {"code": 1}
                if inter.response.status_code < 400
                else {"code": 2, "message": f"HTTP {inter.response.status_code}"}
            )

            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": span_name,
                    "kind": 3,
                    "startTimeUnixNano": start_ns,
                    "endTimeUnixNano": end_ns,
                    "attributes": attrs,
                    "events": events,
                    "status": status,
                }
            )

    payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _otel_attr("service.name", "rhinotape"),
                        _otel_attr("service.version", _VERSION),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {
                            "name": "rhinotape",
                            "version": _VERSION,
                        },
                        "spans": spans,
                    }
                ],
            }
        ]
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _render_jsonl(cassettes: list[Cassette], base_dir: Path) -> str:
    lines: list[str] = []
    for cassette in cassettes:
        rel_cassette = str(cassette.path.relative_to(base_dir)) if cassette.path else ""
        for inter in cassette.interactions:
            row: dict[str, Any] = {
                "cassette": rel_cassette,
                "provider": inter.llm.provider,
                "model": inter.llm.model,
                "request": {
                    "method": inter.request.method,
                    "url": inter.request.url,
                    "headers": inter.request.headers,
                    "body": inter.request.body,
                },
                "response_text": inter.llm.text,
                "thinking": inter.llm.thinking,
                "tool_calls": [tc.to_dict() for tc in inter.llm.tool_calls],
                "usage": inter.llm.usage.to_dict(),
                "estimated_cost_usd": inter.llm.estimated_cost_usd,
                "latency_ms": round(inter.latency_ms, 2),
            }
            lines.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def _render_junit(cassettes: list[Cassette], base_dir: Path) -> str:
    failures = 0
    total_time_s = 0.0
    suite = ET.Element("testsuite", name="rhinotape", tests=str(len(cassettes)))
    for c in cassettes:
        s = _cassette_stats(c)
        rel = str(c.path.relative_to(base_dir))
        t_sec = round(float(s["latency_ms"]) / 1000.0, 6)
        total_time_s += t_sec
        tc = ET.SubElement(
            suite,
            "testcase",
            classname="rhinotape",
            name=rel,
            time=f"{t_sec:.6f}",
        )
        err_codes = [
            f"{i.request.method} {i.request.url} -> {i.response.status_code}"
            for i in c.interactions
            if i.response.status_code >= 400
        ]
        if err_codes:
            failures += 1
            fail_el = ET.SubElement(
                tc,
                "failure",
                message=f"{len(err_codes)} HTTP error interaction(s)",
            )
            fail_el.text = "\n".join(err_codes)
        sys_out = ET.SubElement(tc, "system-out")
        sys_out.text = (
            f"calls={s['calls']} tokens={s['total_tokens']} cost_usd={s['estimated_cost_usd']:.6f}"
        )
    suite.set("failures", str(failures))
    suite.set("time", f"{total_time_s:.6f}")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(suite, encoding="unicode") + "\n"
    )


def _cmd_export(target: Path, *, fmt: str, output: Path | None = None) -> int:
    """Export cassette(s) as Markdown PR summary, CSV cost report, or HAR 1.2 archive."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    files = [target] if target.is_file() else iter_cassette_files(target)
    base_dir = target.parent if target.is_file() else target
    cassettes = [Cassette.load(p) for p in files]

    if fmt == "har":
        rendered = _render_har(cassettes)
    elif fmt in ("otel", "otlp"):
        rendered = _render_otel(cassettes)
    elif fmt == "jsonl":
        rendered = _render_jsonl(cassettes, base_dir)
    elif fmt == "html":
        from rhinotape.html_report import render_html_report

        rendered = render_html_report(cassettes, title=f"rhinotape Trace ({target})")
    elif fmt == "junit":
        rendered = _render_junit(cassettes, base_dir)
    elif fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(
            [
                "cassette",
                "calls",
                "input_tokens",
                "cached_input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "total_tokens",
                "estimated_cost_usd",
                "latency_ms",
            ]
        )
        for c in cassettes:
            s = _cassette_stats(c)
            rel = str(c.path.relative_to(base_dir))
            writer.writerow(
                [
                    rel,
                    s["calls"],
                    s["input_tokens"],
                    s["cached_input_tokens"],
                    s["output_tokens"],
                    s["reasoning_tokens"],
                    s["total_tokens"],
                    f"{s['estimated_cost_usd']:.8f}",
                    f"{s['latency_ms']:.2f}",
                ]
            )
        rendered = buf.getvalue()
    else:  # markdown
        lines = [
            "| Cassette | Calls | Tokens | Cached | Reasoning | Est. Cost | Latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        t_calls = t_tokens = t_cached = t_reasoning = 0
        t_cost = 0.0
        t_latency = 0.0
        for c in cassettes:
            s = _cassette_stats(c)
            rel = str(c.path.relative_to(base_dir)).replace("|", "\\|")
            lines.append(
                f"| `{rel}` | {s['calls']} | {s['total_tokens']} | "
                f"{s['cached_input_tokens']} | {s['reasoning_tokens']} | "
                f"${s['estimated_cost_usd']:.6f} | {s['latency_ms']:.1f}ms |"
            )
            t_calls += int(s["calls"])
            t_tokens += int(s["total_tokens"])
            t_cached += int(s["cached_input_tokens"])
            t_reasoning += int(s["reasoning_tokens"])
            t_cost += float(s["estimated_cost_usd"])
            t_latency += float(s["latency_ms"])
        lines.append(
            f"| **TOTAL ({len(cassettes)} files)** | **{t_calls}** | **{t_tokens}** | "
            f"**{t_cached}** | **{t_reasoning}** | **${t_cost:.6f}** | **{t_latency:.1f}ms** |"
        )
        rendered = "\n".join(lines) + "\n"

    if output is not None:
        _write_text_atomic(output, rendered)
        print(f"Exported {fmt} report ({len(cassettes)} cassette(s)) to {output}.")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_convert(
    target: Path,
    *,
    to_format: str,
    delete_source: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Convert cassettes between plain .tape.json and gzip-compressed .tape.json.gz."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    if target.is_file():
        files = [target]
    else:
        resolved_root = target.resolve()
        files = [
            p
            for p in iter_cassette_files(target)
            if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(resolved_root)
        ]

    converted = 0
    conflicts = 0
    for file_path in files:
        if is_encrypted_cassette_path(file_path.name):
            continue
        is_gz = file_path.name.lower().endswith(".gz")
        if (to_format == "gzip" and is_gz) or (to_format == "json" and not is_gz):
            continue
        stem = _cassette_stem(file_path)
        new_ext = ".tape.json.gz" if to_format == "gzip" else ".tape.json"
        dest_path = file_path.with_name(f"{stem}{new_ext}")
        if (dest_path.exists() or dest_path.is_symlink()) and not force:
            conflicts += 1
            print(
                f"CONFLICT: destination already exists: {dest_path} (pass --force to overwrite)",
                file=sys.stderr,
            )
            continue
        converted += 1
        if dry_run:
            print(f"WOULD CONVERT: {file_path} -> {dest_path}")
            continue
        cassette = Cassette.load(file_path)
        cassette.path = dest_path
        cassette.save()
        if delete_source and dest_path.resolve() != file_path.resolve():
            file_path.unlink(missing_ok=True)
        print(f"CONVERTED: {file_path} -> {dest_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {converted}/{len(files)} cassette(s) converted to {to_format}{suffix}.")
    return 1 if conflicts else 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _cmd_stats(target: Path, *, as_json: bool = False) -> int:
    """Aggregate LLM usage, cache hit rate, cost, and avg/p95 latency grouped by provider/model."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        if as_json:
            print(json.dumps({"models": [], "errors": [], "totals": {}}, indent=2))
        else:
            print(f"No .tape.json cassettes found in {target}")
        return 0

    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    all_latencies: list[float] = []
    all_ttfts: list[float] = []
    all_tps: list[float] = []

    for file_path in files:
        try:
            cassette = Cassette.load(file_path)
        except CorruptCassetteError as exc:
            errors.append({"path": str(file_path), "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {file_path}: {exc}", file=sys.stderr)
            continue
        for inter in cassette.interactions:
            key = (inter.llm.provider, inter.llm.model or "<unknown>")
            b = buckets.setdefault(
                key,
                {
                    "provider": key[0],
                    "model": key[1],
                    "calls": 0,
                    "input_tokens": 0,
                    "cached_input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "cache_savings_usd": 0.0,
                    "latencies": [],
                    "ttfts": [],
                    "tps_vals": [],
                },
            )
            b["calls"] += 1
            b["input_tokens"] += inter.llm.usage.input_tokens
            b["cached_input_tokens"] += inter.llm.usage.cached_input_tokens
            b["output_tokens"] += inter.llm.usage.output_tokens
            b["reasoning_tokens"] += inter.llm.usage.reasoning_tokens
            b["total_tokens"] += inter.llm.usage.total_tokens
            if math.isfinite(inter.llm.estimated_cost_usd):
                b["estimated_cost_usd"] += inter.llm.estimated_cost_usd
            b["cache_savings_usd"] += estimate_cache_savings_usd(
                inter.llm.model,
                inter.llm.usage.input_tokens,
                inter.llm.usage.output_tokens,
                cached_input_tokens=inter.llm.usage.cached_input_tokens,
                cache_creation_tokens=inter.llm.usage.cache_creation_tokens,
            )
            if math.isfinite(inter.latency_ms):
                b["latencies"].append(inter.latency_ms)
                all_latencies.append(inter.latency_ms)
            if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms):
                b["ttfts"].append(inter.llm.ttft_ms)
                all_ttfts.append(inter.llm.ttft_ms)
            if inter.llm.tokens_per_second is not None and math.isfinite(
                inter.llm.tokens_per_second
            ):
                b["tps_vals"].append(inter.llm.tokens_per_second)
                all_tps.append(inter.llm.tokens_per_second)

    rows: list[dict[str, Any]] = []
    for b in buckets.values():
        lats: list[float] = b["latencies"]
        ttfts: list[float] = b["ttfts"]
        tps_vals: list[float] = b["tps_vals"]
        inp = int(b["input_tokens"])
        cached = int(b["cached_input_tokens"])
        cache_pct = round((cached / inp) * 100.0, 1) if inp > 0 else 0.0
        rows.append(
            {
                "provider": b["provider"],
                "model": b["model"],
                "calls": b["calls"],
                "input_tokens": inp,
                "cached_input_tokens": cached,
                "cache_hit_pct": cache_pct,
                "output_tokens": b["output_tokens"],
                "reasoning_tokens": b["reasoning_tokens"],
                "total_tokens": b["total_tokens"],
                "estimated_cost_usd": round(float(b["estimated_cost_usd"]), 8),
                "cache_savings_usd": round(float(b["cache_savings_usd"]), 8),
                "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
                "p95_latency_ms": round(_percentile(lats, 95.0), 2),
                "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
                "avg_tokens_per_second": (
                    round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
                ),
            }
        )
    rows.sort(key=lambda r: (-float(r["estimated_cost_usd"]), -int(r["calls"]), str(r["model"])))

    total_calls = sum(int(r["calls"]) for r in rows)
    total_input = sum(int(r["input_tokens"]) for r in rows)
    total_cached = sum(int(r["cached_input_tokens"]) for r in rows)
    total_tokens = sum(int(r["total_tokens"]) for r in rows)
    total_reasoning = sum(int(r["reasoning_tokens"]) for r in rows)
    total_cost = round(sum(float(r["estimated_cost_usd"]) for r in rows), 8)
    total_cache_savings = round(sum(float(r["cache_savings_usd"]) for r in rows), 8)
    totals = {
        "files": len(files) - len(errors),
        "calls": total_calls,
        "input_tokens": total_input,
        "cached_input_tokens": total_cached,
        "cache_hit_pct": round((total_cached / total_input) * 100.0, 1) if total_input > 0 else 0.0,
        "reasoning_tokens": total_reasoning,
        "total_tokens": total_tokens,
        "estimated_cost_usd": total_cost,
        "cache_savings_usd": total_cache_savings,
        "avg_latency_ms": (
            round(sum(all_latencies) / len(all_latencies), 2) if all_latencies else 0.0
        ),
        "p95_latency_ms": round(_percentile(all_latencies, 95.0), 2),
        "avg_ttft_ms": round(sum(all_ttfts) / len(all_ttfts), 2) if all_ttfts else None,
        "avg_tokens_per_second": round(sum(all_tps) / len(all_tps), 2) if all_tps else None,
    }

    if as_json:
        print(
            json.dumps(
                {"models": rows, "errors": errors, "totals": totals},
                indent=2,
                allow_nan=False,
            )
        )
        return 1 if errors else 0

    show_perf = bool(all_ttfts or all_tps)
    perf_hdr = f" {'TTFT ms':>8} {'Tok/s':>7}" if show_perf else ""
    sep_len = 108 if show_perf else 91
    print(
        f"{'Provider':<11} {'Model':<26} {'Calls':>5} {'Tokens':>9} "
        f"{'Cache%':>6} {'Cost':>11} {'Avg ms':>8} {'p95 ms':>8}{perf_hdr}"
    )
    print("-" * sep_len)
    for r in rows:
        model_label = str(r["model"])
        if len(model_label) > 26:
            model_label = model_label[:23] + "..."
        perf_cols = ""
        if show_perf:
            ttft_s = f"{r['avg_ttft_ms']:>8.1f}" if r["avg_ttft_ms"] is not None else f"{'-':>8}"
            tps_s = (
                f"{r['avg_tokens_per_second']:>7.1f}"
                if r["avg_tokens_per_second"] is not None
                else f"{'-':>7}"
            )
            perf_cols = f" {ttft_s} {tps_s}"
        print(
            f"{r['provider']:<11} {model_label:<26} {r['calls']:>5} {r['total_tokens']:>9} "
            f"{r['cache_hit_pct']:>5.1f}% ${r['estimated_cost_usd']:>10.6f} "
            f"{r['avg_latency_ms']:>8.1f} {r['p95_latency_ms']:>8.1f}{perf_cols}"
        )
    print("-" * sep_len)
    tot_perf_cols = ""
    if show_perf:
        tot_ttft_s = (
            f"{totals['avg_ttft_ms']:>8.1f}" if totals["avg_ttft_ms"] is not None else f"{'-':>8}"
        )
        tot_tps_s = (
            f"{totals['avg_tokens_per_second']:>7.1f}"
            if totals["avg_tokens_per_second"] is not None
            else f"{'-':>7}"
        )
        tot_perf_cols = f" {tot_ttft_s} {tot_tps_s}"
    print(
        f"{'TOTAL':<38} {total_calls:>5} {total_tokens:>9} "
        f"{totals['cache_hit_pct']:>5.1f}% ${total_cost:>10.6f} "
        f"{totals['avg_latency_ms']:>8.1f} {totals['p95_latency_ms']:>8.1f}{tot_perf_cols}"
    )
    if total_cache_savings:
        print(f"Estimated cache savings: ${total_cache_savings:.6f}")
    return 1 if errors else 0


def _cmd_pricing(*, prefix: str | None = None, as_json: bool = False) -> int:
    """Display effective built-in (+ RHINOTAPE_PRICING_FILE) model pricing table."""
    table: dict[str, ModelPrice] = dict(DEFAULT_PRICING)
    env_file = os.environ.get(PRICING_FILE_ENV)
    if env_file and Path(env_file).is_file():
        try:
            table.update(load_pricing_file(env_file))
        except (OSError, ValueError) as exc:
            print(f"Warning: failed to load {PRICING_FILE_ENV}: {exc}", file=sys.stderr)

    needle = prefix.lower().strip() if prefix else ""
    items = [
        (name, price)
        for name, price in sorted(table.items())
        if not needle or needle in name.lower()
    ]
    if as_json:
        payload = {
            name: {
                "input_per_million": price.input_per_million,
                "output_per_million": price.output_per_million,
                "cached_input_per_million": price.cached_input_per_million,
                "cache_write_per_million": price.cache_write_per_million,
            }
            for name, price in items
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not items:
        print(f"No models matching {prefix!r}.")
        return 0

    print(
        f"{'Model':<28} {'Input / 1M':>11} {'Output / 1M':>12} "
        f"{'Cached / 1M':>12} {'Write / 1M':>11}"
    )
    print("-" * 78)
    for name, price in items:
        cached_s = (
            f"${price.cached_input_per_million:>10.4f}"
            if price.cached_input_per_million is not None
            else f"{'-':>11}"
        )
        write_s = (
            f"${price.cache_write_per_million:>9.4f}"
            if price.cache_write_per_million is not None
            else f"{'-':>10}"
        )
        print(
            f"{name:<28} ${price.input_per_million:>10.4f} "
            f"${price.output_per_million:>11.4f} {cached_s:>12} {write_s:>11}"
        )
    return 0


def _cmd_search(
    directory: Path,
    *,
    model: str | None = None,
    provider: str | None = None,
    tool: str | None = None,
    text: str | None = None,
    min_cost: float | None = None,
    max_cost: float | None = None,
    status: int | None = None,
    only_errors: bool = False,
    limit: int | None = None,
    import_dir: Path | None = None,
    encryption_key: str | None = None,
    as_json: bool = False,
) -> int:
    """Search interactions across cassettes or an indexed SQLite cassette store."""
    if err := (
        _validate_non_negative_float("--min-cost", min_cost)
        or _validate_non_negative_float("--max-cost", max_cost)
    ):
        print(err, file=sys.stderr)
        return 1
    if limit is not None and limit < 1:
        print("Error: --limit must be >= 1.", file=sys.stderr)
        return 1
    if import_dir is not None or directory.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        return _cmd_sqlite_search(
            directory,
            text=text,
            provider=provider,
            model=model,
            tool=tool,
            min_cost=min_cost,
            max_cost=max_cost,
            only_errors=only_errors,
            limit=50 if limit is None else limit,
            import_dir=import_dir,
            encryption_key=encryption_key,
            as_json=as_json,
        )
    if not directory.exists():
        print(f"Error: path not found: {directory}", file=sys.stderr)
        return 1
    files = [directory] if directory.is_file() else iter_cassette_files(directory)
    model_q = model.lower() if model else None
    provider_q = provider.lower() if provider else None
    tool_q = tool.lower() if tool else None
    text_q = text.lower() if text else None

    matches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        rel = str(file_path.relative_to(directory)) if directory.is_dir() else file_path.name
        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except CorruptCassetteError as exc:
            errors.append({"path": rel, "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {rel}: {exc}", file=sys.stderr)
            continue
        for idx, inter in enumerate(cassette.interactions, start=1):
            if model_q and model_q not in (inter.llm.model or "").lower():
                continue
            if provider_q and provider_q != inter.llm.provider.lower():
                continue
            if tool_q and not any(tool_q in tc.name.lower() for tc in inter.llm.tool_calls):
                continue
            if text_q and text_q not in inter.llm.text.lower():
                continue
            if min_cost is not None and inter.llm.estimated_cost_usd < min_cost:
                continue
            if max_cost is not None and inter.llm.estimated_cost_usd > max_cost:
                continue
            if only_errors and inter.response.status_code < 400:
                continue
            if status is not None and inter.response.status_code != status:
                continue
            matches.append(
                {
                    "cassette": rel,
                    "index": idx,
                    "provider": inter.llm.provider,
                    "model": inter.llm.model,
                    "status_code": inter.response.status_code,
                    "tokens": inter.llm.usage.total_tokens,
                    "estimated_cost_usd": inter.llm.estimated_cost_usd,
                    "tools": [tc.name for tc in inter.llm.tool_calls],
                    "text_preview": inter.llm.text[:80],
                }
            )
            if limit is not None and len(matches) >= limit:
                break
        if limit is not None and len(matches) >= limit:
            break

    if as_json:
        print(json.dumps({"matches": matches, "count": len(matches), "errors": errors}, indent=2))
        return 0
    if not matches:
        print("No matching interactions found.")
        return 0
    for m in matches:
        tools_s = ",".join(m["tools"]) or "-"
        print(
            f"{m['cassette']}[{m['index']}] {m['provider']}/{m['model'] or '-'} "
            f"status={m['status_code']} tok={m['tokens']} "
            f"cost=${m['estimated_cost_usd']:.6f} tools=[{tools_s}]"
        )
    print(f"\nFound {len(matches)} matching interaction(s).")
    return 0


def _cmd_replay_check(
    target: Path,
    *,
    ignore_fields: list[str] | None = None,
    ignore_query_params: list[str] | None = None,
    match_on: list[str] | None = None,
    match_headers: list[str] | None = None,
    as_json: bool = False,
) -> int:
    """Verify stored request fingerprints match recomputed fingerprints across cassettes."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    effective_ignore_fields = _parse_csv_flags(ignore_fields)
    effective_ignore_query_params = _parse_csv_flags(ignore_query_params)
    effective_match_headers = _parse_csv_flags(match_headers)
    if match_on:
        try:
            effective_match_on = validate_match_on(_parse_csv_flags(match_on))
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        effective_match_on = DEFAULT_MATCH_ON
    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        if as_json:
            print(json.dumps({"checked": 0, "mismatches": [], "errors": []}, indent=2))
        else:
            print(f"No .tape.json cassettes found in {target}")
        return 0

    checked = 0
    mismatches: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        rel = str(file_path.relative_to(target)) if target.is_dir() else file_path.name
        try:
            cassette = Cassette.load(file_path)
        except CorruptCassetteError as exc:
            errors.append({"cassette": rel, "error": str(exc)})
            continue
        for idx, inter in enumerate(cassette.interactions, start=1):
            checked += 1
            expected_fp = fingerprint_request(
                inter.request.method,
                inter.request.url,
                inter.request.body,
                headers=inter.request.headers,
                ignore_fields=effective_ignore_fields,
                ignore_query_params=effective_ignore_query_params,
                match_on=effective_match_on,
                match_headers=effective_match_headers,
            )
            if inter.request.fingerprint != expected_fp:
                mismatches.append(
                    {
                        "cassette": rel,
                        "index": idx,
                        "stored": inter.request.fingerprint,
                        "expected": expected_fp,
                    }
                )

    if as_json:
        print(
            json.dumps({"checked": checked, "mismatches": mismatches, "errors": errors}, indent=2)
        )
        return 1 if (mismatches or errors) else 0

    for err in errors:
        print(f"ERROR: {err['cassette']}: {err['error']}", file=sys.stderr)
    for m in mismatches:
        print(
            f"MISMATCH: {m['cassette']}[{m['index']}] "
            f"stored={m['stored']} expected={m['expected']}",
            file=sys.stderr,
        )
    if mismatches or errors:
        return 1
    print(f"OK: {checked} interaction(s) across {len(files)} cassette(s) have valid fingerprints.")
    return 0


def _cmd_reparse(target: Path, *, dry_run: bool = False) -> int:
    """Re-run LLM metadata and pricing parsers across cassette(s)."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    files = [target] if target.is_file() else iter_cassette_files(target)
    if not files:
        print(f"No .tape.json cassettes found in {target}")
        return 0

    updated = 0
    for file_path in files:
        cassette = Cassette.load(file_path)
        new_interactions: list[Interaction] = []
        changed = False
        for inter in cassette.interactions:
            ct = ""
            for k, v in inter.response.headers.items():
                if k.lower() == "content-type":
                    ct = v
                    break
            reparsed = parse_llm_interaction(
                url=inter.request.url,
                request_body=inter.request.body,
                response_body=inter.response.body,
                stream_chunks=inter.response.stream_chunks,
                content_type=ct,
            )
            from rhinotape.models import compute_ttft_from_chunks
            from rhinotape.session import _with_perf_metrics

            eff_ttft = (
                inter.llm.ttft_ms
                if inter.llm.ttft_ms is not None
                else (
                    compute_ttft_from_chunks(
                        inter.response.stream_chunks, inter.response.chunk_delays_ms
                    )
                    if (
                        inter.response.stream_chunks is not None
                        and inter.response.chunk_delays_ms is not None
                    )
                    else None
                )
            )
            if reparsed.usage != inter.llm.usage or (
                inter.llm.tokens_per_second is None and reparsed.usage.output_tokens > 0
            ):
                reparsed = _with_perf_metrics(
                    reparsed,
                    latency_ms=inter.latency_ms,
                    ttft_ms=eff_ttft,
                    stream_chunks=inter.response.stream_chunks,
                )
            elif eff_ttft is not None or inter.llm.tokens_per_second is not None:
                reparsed = replace(
                    reparsed,
                    ttft_ms=eff_ttft,
                    tokens_per_second=inter.llm.tokens_per_second,
                )
            if reparsed != inter.llm:
                changed = True
                new_interactions.append(
                    Interaction(
                        request=inter.request,
                        response=inter.response,
                        latency_ms=inter.latency_ms,
                        llm=reparsed,
                    )
                )
            else:
                new_interactions.append(inter)
        if changed:
            updated += 1
            if dry_run:
                print(f"WOULD REPARSE: {file_path}")
            else:
                cassette.interactions = new_interactions
                cassette.save()
                print(f"REPARSED: {file_path}")

    if dry_run:
        print(f"Dry run: {updated} of {len(files)} cassette(s) would be updated.")
    else:
        print(f"Reparsed {updated} of {len(files)} cassette(s).")
    return 0


def _cmd_list(
    directory: Path,
    *,
    sort_by: str = "cost",
    limit: int | None = None,
    as_json: bool = False,
) -> int:
    """List cassettes sorted by cost, tokens, calls, latency, or name."""
    if not directory.exists():
        print(f"Error: path not found: {directory}", file=sys.stderr)
        return 1
    if limit is not None and limit < 0:
        print("Error: --limit must be >= 0.", file=sys.stderr)
        return 1

    files = [directory] if directory.is_file() else iter_cassette_files(directory)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        rel = str(file_path.relative_to(directory)) if directory.is_dir() else file_path.name
        try:
            cassette = Cassette.load(file_path)
        except CorruptCassetteError as exc:
            errors.append({"path": rel, "error": str(exc)})
            if not as_json:
                print(f"Warning: skipping corrupt cassette {rel}: {exc}", file=sys.stderr)
            continue
        s = _cassette_stats(cassette)
        s["relative_path"] = rel
        rows.append(s)

    if sort_by == "name":
        rows.sort(key=lambda r: str(r["relative_path"]))
    elif sort_by == "tokens":
        rows.sort(key=lambda r: (-int(r["total_tokens"]), str(r["relative_path"])))
    elif sort_by == "calls":
        rows.sort(key=lambda r: (-int(r["calls"]), str(r["relative_path"])))
    elif sort_by == "latency":
        rows.sort(key=lambda r: (-float(r["latency_ms"]), str(r["relative_path"])))
    else:
        rows.sort(key=lambda r: (-float(r["estimated_cost_usd"]), str(r["relative_path"])))

    if limit is not None:
        rows = rows[:limit]

    if as_json:
        print(json.dumps({"cassettes": rows, "count": len(rows), "errors": errors}, indent=2))
        return 0
    if not rows:
        print(f"No .tape.json cassettes found in {directory}")
        return 0
    print(f"{'Cassette':<48} {'Calls':>5} {'Tokens':>9} {'Cost':>11} {'Latency':>9}")
    print("-" * 86)
    for r in rows:
        name = str(r["relative_path"])
        if len(name) > 48:
            name = "..." + name[-45:]
        print(
            f"{name:<48} {r['calls']:>5} {r['total_tokens']:>9} "
            f"${r['estimated_cost_usd']:>10.6f} {r['latency_ms']:>7.1f}ms"
        )
    return 0


def _cmd_schema(*, output: Path | None = None) -> int:
    """Output the Draft 2020-12 JSON Schema for .tape.json cassettes."""
    rendered = json.dumps(cassette_json_schema(), indent=2, ensure_ascii=False) + "\n"
    if output is not None:
        _write_text_atomic(output, rendered)
        print(f"Wrote JSON Schema to {output}.")
    else:
        sys.stdout.write(rendered)
    return 0


def _is_gzip_file(path: Path) -> bool:
    if path.suffix.lower() == ".gz":
        return True
    try:
        with path.open("rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


def _cmd_merge(
    sources: list[Path],
    *,
    output: Path | None = None,
    deduplicate: bool = False,
    on_duplicate: str | None = None,
    sort_by: str | None = None,
    git_driver: bool = False,
    on_conflict: str | None = None,
) -> int:
    """Merge multiple cassette files or directories, or run 3-way Git merge driver."""
    if git_driver:
        if output is not None:
            print(
                "Error: -o/--output cannot be combined with --git-driver "
                "(writes in-place to <ours>).",
                file=sys.stderr,
            )
            return 1
        if deduplicate or on_duplicate is not None or sort_by is not None:
            print(
                "Error: --deduplicate, --on-duplicate, and --sort-by "
                "cannot be combined with --git-driver.",
                file=sys.stderr,
            )
            return 1
        if len(sources) != 3:
            print(
                "Error: --git-driver requires exactly 3 arguments: <base> <ours> <theirs>.",
                file=sys.stderr,
            )
            return 1
        base_path, ours_path, theirs_path = sources
        for p in (base_path, ours_path, theirs_path):
            if not p.is_file():
                print(f"Error: cassette file not found: {p}", file=sys.stderr)
                return 1
        effective_conflict = "keep-ours" if on_conflict is None else on_conflict
        compress = _is_gzip_file(ours_path)
        if base_path.stat().st_size == 0:
            base_c = Cassette(path=base_path, interactions=[], recorded_at="", metadata={})
        else:
            base_c = Cassette.load(base_path)
        ours_c = Cassette.load(ours_path)
        theirs_c = Cassette.load(theirs_path)
        merged_3w, conflicts = Cassette.merge_three_way(
            base_c,
            ours_c,
            theirs_c,
            output_path=ours_path,
            on_conflict=effective_conflict,
        )
        merged_3w.save(compress=compress)
        if conflicts:
            print(
                f"Merged 3-way into {ours_path} "
                f"({len(conflicts)} conflict(s) resolved via {effective_conflict})."
            )
        else:
            print(
                f"Merged 3-way cleanly into {ours_path} "
                f"({len(merged_3w.interactions)} interaction(s))."
            )
        return 0

    if on_conflict is not None:
        print("Error: --on-conflict is only valid with --git-driver.", file=sys.stderr)
        return 1
    if deduplicate and on_duplicate == "keep-all":
        print(
            "Error: --deduplicate cannot be combined with --on-duplicate keep-all.",
            file=sys.stderr,
        )
        return 1
    if output is None:
        print("Error: -o/--output is required unless --git-driver is set.", file=sys.stderr)
        return 1

    effective_on_duplicate = "keep-all" if on_duplicate is None else on_duplicate
    output_resolved = output.resolve()
    seen_files: set[Path] = set()
    files: list[Path] = []
    for src in sources:
        if not src.exists():
            print(f"Error: path not found: {src}", file=sys.stderr)
            return 1
        candidates = [src] if src.is_file() else iter_cassette_files(src)
        for cand in candidates:
            resolved = cand.resolve()
            if resolved == output_resolved or resolved in seen_files:
                continue
            seen_files.add(resolved)
            files.append(cand)
    if not files:
        print("Error: no cassette files found to merge.", file=sys.stderr)
        return 1
    cassettes = [Cassette.load(p) for p in files]
    merged = Cassette.merge(
        *cassettes,
        output_path=output,
        deduplicate=deduplicate,
        on_duplicate=effective_on_duplicate,
        sort_by=sort_by,
    )
    merged.save()
    print(
        f"Merged {len(files)} cassette(s) ({len(merged.interactions)} interaction(s)) -> {output}."
    )
    return 0


def _cmd_split(
    source: Path,
    *,
    output_dir: Path,
    compress: bool = False,
) -> int:
    """Split a multi-interaction cassette into individual single-interaction cassettes."""
    if not source.exists() or not source.is_file():
        print(f"Error: cassette file not found: {source}", file=sys.stderr)
        return 1
    cassette = Cassette.load(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _cassette_stem(source)
    ext = ".tape.json.gz" if compress else ".tape.json"
    width = max(3, len(str(len(cassette.interactions))))
    for idx, inter in enumerate(cassette.interactions, start=1):
        out_path = output_dir / f"{stem}_{idx:0{width}d}{ext}"
        part = Cassette(
            path=out_path,
            interactions=[inter],
            recorded_at=cassette.recorded_at,
            metadata=_unsigned_metadata(cassette.metadata),
        )
        part.save()
    print(f"Split {source} into {len(cassette.interactions)} cassette(s) under {output_dir}.")
    return 0


def _cmd_fork(
    source: Path,
    *,
    fork_at: int,
    output: Path,
    force: bool = False,
) -> int:
    """Fork a cassette at the first N interactions into a new cassette file."""
    if not source.exists() or not source.is_file():
        print(f"Error: cassette file not found: {source}", file=sys.stderr)
        return 1
    if output.exists() and output.is_dir():
        print(f"Error: destination path is a directory: {output}", file=sys.stderr)
        return 1
    cassette = Cassette.load(source)
    try:
        forked = cassette.fork(fork_at, output_path=output)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if (output.exists() or output.is_symlink()) and not force:
        print(
            f"Error: destination file already exists: {output} (pass --force to overwrite).",
            file=sys.stderr,
        )
        return 1
    try:
        forked.save()
    except OSError as exc:
        print(f"Error: failed to write {output}: {exc}", file=sys.stderr)
        return 1
    print(f"Forked {source} at {fork_at} interaction(s) -> {output}.")
    return 0


def _cmd_gen_test(
    path: Path,
    *,
    output: Path | None = None,
    test_name: str | None = None,
    cost_headroom: float = 1.25,
    token_headroom: float = 1.25,
    include_tool_assertions: bool = True,
    include_text_assertion: bool = True,
    force: bool = False,
) -> int:
    """Generate a ready-to-run pytest regression test file from a recorded cassette."""
    from rhinotape.codegen import generate_pytest_code

    if not path.exists() or not path.is_file():
        print(f"Error: cassette file not found: {path}", file=sys.stderr)
        return 1
    cassette = Cassette.load(path)
    try:
        code = generate_pytest_code(
            cassette,
            cassette_ref=path.as_posix(),
            test_name=test_name,
            cost_headroom=cost_headroom,
            token_headroom=token_headroom,
            include_tool_assertions=include_tool_assertions,
            include_text_assertion=include_text_assertion,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if output is not None:
        if output.exists() and not force:
            print(
                f"Error: destination file already exists: {output} (pass --force to overwrite).",
                file=sys.stderr,
            )
            return 1
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(code, encoding="utf-8")
        print(f"Generated pytest test from {path} -> {output}.")
        return 0

    sys.stdout.write(code)
    return 0


def _compare_output_overlaps_input(output: Path, source: Path) -> bool:
    if not source.is_dir():
        return output.exists() and output.samefile(source)

    if is_cassette_file(output):
        # Check directory identity so aliases on case-insensitive filesystems also match.
        parent = Path(os.path.realpath(output.parent))
        if any(path.exists() and path.samefile(source) for path in (parent, *parent.parents)):
            return True
    return output.is_file() and any(
        cassette.is_symlink() and cassette.exists() and output.samefile(cassette)
        for cassette in iter_cassette_files(source)
    )


def _cmd_compare(
    baseline: Path,
    candidate: Path,
    *,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    min_similarity: float | None = None,
    max_cost_increase_pct: float | None = None,
    fail_on_tool_drift: bool = False,
) -> int:
    """Compare baseline vs. candidate model cassettes and enforce optional CI gates."""
    from rhinotape.compare import (
        compare_cassettes,
        evaluate_compare_gates,
        render_compare_markdown,
        render_compare_text,
    )

    if as_markdown and as_json:
        print("Error: --markdown and --json cannot be used together.", file=sys.stderr)
        return 1
    if min_similarity is not None and (
        isinstance(min_similarity, bool)
        or not math.isfinite(min_similarity)
        or min_similarity < 0.0
        or min_similarity > 1.0
    ):
        print(
            "Error: --min-similarity must be a finite float between 0.0 and 1.0.", file=sys.stderr
        )
        return 1
    if err := _validate_non_negative_float("--max-cost-increase-pct", max_cost_increase_pct):
        print(err, file=sys.stderr)
        return 1

    try:
        report = compare_cassettes(baseline, candidate)
        violations = evaluate_compare_gates(
            report,
            min_similarity=min_similarity,
            max_cost_increase_pct=max_cost_increase_pct,
            fail_on_tool_drift=fail_on_tool_drift,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    passed = len(violations) == 0

    if as_json:
        payload = {**report.to_dict(), "passed": passed, "violations": violations}
        rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    elif as_markdown:
        rendered = render_compare_markdown(report)
    else:
        rendered = render_compare_text(report)

    if output is None:
        sys.stdout.write(rendered)
    else:
        try:
            if any(
                _compare_output_overlaps_input(output, source) for source in (baseline, candidate)
            ):
                print(
                    f"Error: output path conflicts with an input cassette: {output}",
                    file=sys.stderr,
                )
                return 1
            _write_text_atomic(output, rendered)
        except OSError as exc:
            print(f"Error: failed to write comparison report to {output}: {exc}", file=sys.stderr)
            return 1

    if not as_json:
        for msg in violations:
            print(f"Comparison gate failed: {msg}", file=sys.stderr)
    return 0 if passed else 1


def _parse_route_specs(
    raw_routes: list[str] | None, *, auto_routes: bool = False
) -> dict[str, str]:
    from rhinotape.server import AUTO_PROVIDER_ROUTES

    merged: dict[str, str] = dict(AUTO_PROVIDER_ROUTES) if auto_routes else {}
    for item in raw_routes or []:
        if "=" not in item:
            raise ValueError(f"Invalid --route {item!r}: expected PREFIX=UPSTREAM_URL.")
        prefix, target = item.split("=", 1)
        cleaned_prefix = "/" + prefix.strip().strip("/")
        if cleaned_prefix == "/" or not target.strip():
            raise ValueError(f"Invalid --route {item!r}: expected PREFIX=UPSTREAM_URL.")
        merged[cleaned_prefix] = target.strip()
    return merged


def _build_cli_replay_server(
    source: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    mode: str = "replay",
    upstream: str | None = None,
    routes: dict[str, str] | None = None,
    admin_token: str | None = None,
    enable_cors: bool = False,
    enable_ui: bool = False,
    max_request_bytes: int = 10 * 1024 * 1024,
    redact_pii: str | None = None,
    allow_repeats: bool = True,
    latency_scale: float = 0.0,
    ignore_fields: list[str] | None = None,
    match_on: list[str] | None = None,
    auto_save: bool = True,
    fork_at: int | None = None,
    fork_output: Path | None = None,
) -> Any:
    from rhinotape.models import TapeMode
    from rhinotape.server import TapeReplayServer

    coerced_mode = TapeMode.coerce(mode)
    if coerced_mode is TapeMode.REPLAY and not source.exists():
        raise FileNotFoundError(f"path not found: {source}")

    effective_ignore_fields = _parse_csv_flags(ignore_fields)
    effective_match_on = (
        validate_match_on(_parse_csv_flags(match_on)) if match_on else ("method", "path", "body")
    )

    effective_pii: bool | list[str]
    if redact_pii is None:
        effective_pii = False
    else:
        parsed_pii = [p.strip() for p in redact_pii.split(",") if p.strip()]
        effective_pii = parsed_pii if parsed_pii else True

    return TapeReplayServer(
        source,
        host=host,
        port=port,
        mode=coerced_mode,
        upstream_url=upstream,
        routes=routes,
        admin_token=admin_token,
        enable_cors=enable_cors,
        enable_ui=enable_ui,
        max_request_bytes=max_request_bytes,
        redact_pii=effective_pii,
        allow_playback_repeats=allow_repeats,
        ignore_fields=effective_ignore_fields,
        match_on=effective_match_on,
        replay_latency_scale=latency_scale,
        auto_save=auto_save,
        fork_at=fork_at,
        fork_output=fork_output,
    )


def _cmd_serve(
    source: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    mode: str = "replay",
    upstream: str | None = None,
    route_specs: list[str] | None = None,
    auto_routes: bool = False,
    admin_token: str | None = None,
    enable_cors: bool = False,
    enable_ui: bool = False,
    max_request_bytes: int = 10 * 1024 * 1024,
    redact_pii: str | None = None,
    allow_repeats: bool = True,
    latency_scale: float = 0.0,
    ignore_fields: list[str] | None = None,
    match_on: list[str] | None = None,
    fork_at: int | None = None,
    fork_output: Path | None = None,
) -> int:
    """Start a local HTTP replay/reverse-proxy server serving cassette interaction(s)."""
    try:
        routes = _parse_route_specs(route_specs, auto_routes=auto_routes)
        server = _build_cli_replay_server(
            source,
            host=host,
            port=port,
            mode=mode,
            upstream=upstream,
            routes=routes or None,
            admin_token=admin_token,
            enable_cors=enable_cors,
            enable_ui=enable_ui,
            max_request_bytes=max_request_bytes,
            redact_pii=redact_pii,
            allow_repeats=allow_repeats,
            latency_scale=latency_scale,
            ignore_fields=ignore_fields,
            match_on=match_on,
            fork_at=fork_at,
            fork_output=fork_output,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    stop_event = threading.Event()
    prev_sigterm: Any = None
    sigterm_installed = False

    def _handle_sigterm(signum: int, frame: Any) -> None:
        del signum, frame
        stop_event.set()

    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        sigterm_installed = True

    server.start()
    st = server.stats()
    print(f"Serving {st['loaded_interactions']} interaction(s) at {server.url} (Ctrl+C to stop)...")
    if enable_ui:
        print(f"Live UI: {server.url}/__tape__/ui")
    try:
        while not stop_event.wait(timeout=0.5):
            pass
        print("\nStopping rhinotape replay server.")
    except KeyboardInterrupt:
        print("\nStopping rhinotape replay server.")
    finally:
        if sigterm_installed:
            signal.signal(signal.SIGTERM, prev_sigterm)
        server.stop()
    return 0


def _cmd_run(
    source: Path,
    command: list[str],
    *,
    mode: str = "replay",
    upstream: str | None = None,
    route_specs: list[str] | None = None,
    auto_routes: bool = False,
    admin_token: str | None = None,
    enable_cors: bool = False,
    redact_pii: str | None = None,
    allow_repeats: bool = True,
    latency_scale: float = 0.0,
    ignore_fields: list[str] | None = None,
    match_on: list[str] | None = None,
    max_cost: float | None = None,
    max_tokens: int | None = None,
    strict_unused: bool = False,
    save_on_error: bool = False,
    inject_env: bool = True,
    quiet: bool = False,
    fork_at: int | None = None,
    fork_output: Path | None = None,
) -> int:
    """Run any command against an ephemeral local TapeReplayServer with zero code changes."""
    from rhinotape.models import TapeMode

    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("Error: specify a command to run after `--`.", file=sys.stderr)
        return 2
    if err := _validate_non_negative_float("--max-cost", max_cost):
        print(err, file=sys.stderr)
        return 1
    if max_tokens is not None and max_tokens < 0:
        print("Error: --max-tokens must be >= 0.", file=sys.stderr)
        return 1

    try:
        routes = _parse_route_specs(route_specs, auto_routes=auto_routes)
        server = _build_cli_replay_server(
            source,
            host="127.0.0.1",
            port=0,
            mode=mode,
            upstream=upstream,
            routes=routes or None,
            admin_token=admin_token,
            enable_cors=enable_cors,
            redact_pii=redact_pii,
            allow_repeats=allow_repeats,
            latency_scale=latency_scale,
            ignore_fields=ignore_fields,
            match_on=match_on,
            auto_save=False,
            fork_at=fork_at,
            fork_output=fork_output,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    server.start()
    try:
        env = dict(os.environ)
        env["RHINOTAPE_URL"] = server.url
        if inject_env:
            if "/openai" in server.routes:
                env["OPENAI_BASE_URL"] = f"{server.url}/openai/v1"
            else:
                env["OPENAI_BASE_URL"] = f"{server.url}/v1"
            env["ANTHROPIC_BASE_URL"] = (
                f"{server.url}/anthropic" if "/anthropic" in server.routes else server.url
            )
            env["GOOGLE_GEMINI_BASE_URL"] = (
                f"{server.url}/gemini" if "/gemini" in server.routes else server.url
            )
            if "/cohere" in server.routes:
                env["COHERE_BASE_URL"] = f"{server.url}/cohere"
            env["OLLAMA_HOST"] = (
                f"{server.url}/ollama" if "/ollama" in server.routes else server.url
            )
            if server.mode is TapeMode.REPLAY:
                env.setdefault("OPENAI_API_KEY", "rhinotape-replay")
                env.setdefault("ANTHROPIC_API_KEY", "rhinotape-replay")
                env.setdefault("GEMINI_API_KEY", "rhinotape-replay")
        try:
            proc = subprocess.run(cmd, env=env, check=False)
        except OSError as exc:
            print(f"Error: failed to launch command {cmd[0]!r}: {exc}", file=sys.stderr)
            return 1

        if proc.returncode == 0:
            should_persist = server._dirty or (
                server.fork_at is not None and not server._fork_in_place
            )
        elif save_on_error:
            if server.fork_at is not None and server._fork_in_place:
                should_persist = bool(server._recorded)
            else:
                should_persist = server._dirty
        else:
            should_persist = False
        if should_persist and server._active_cassette_path is not None:
            server.save_cassette()

        spec: dict[str, Any] = {}
        if max_cost is not None:
            spec["max_cost_usd"] = max_cost
        if max_tokens is not None:
            spec["max_tokens"] = max_tokens
        if strict_unused:
            spec["no_unused_interactions"] = True

        st = server.stats()
        if not quiet:
            calls = int(st["served_requests"]) + int(st["recorded_interactions"])
            print(
                f"[rhinotape run] calls={calls} tokens={st['total_tokens']} "
                f"cost=${st['estimated_cost_usd']:.6f}",
                file=sys.stderr,
            )

        if proc.returncode != 0:
            return int(proc.returncode)

        if spec:
            code, res = server.evaluate_assertions(spec)
            if code != 200:
                for msg in res.get("failures", []):
                    print(f"[rhinotape run] FAILED: {msg}", file=sys.stderr)
                return 1
        return 0
    finally:
        server.stop()


def _cmd_eval(
    suite_path: Path,
    *,
    base_dir: Path | None = None,
    fmt: str = "text",
    output: Path | None = None,
    min_pass_rate: float | None = None,
) -> int:
    """Run a declarative .toml or .json LLM evaluation suite against recorded cassettes."""
    from rhinotape.eval_runner import (
        render_eval_junit,
        render_eval_markdown,
        render_eval_text,
        run_eval_suite,
    )

    if min_pass_rate is not None and (
        isinstance(min_pass_rate, bool)
        or not math.isfinite(min_pass_rate)
        or min_pass_rate < 0.0
        or min_pass_rate > 100.0
    ):
        print(
            "Error: --min-pass-rate must be a finite number between 0.0 and 100.0.",
            file=sys.stderr,
        )
        return 1
    if output is not None and output.exists() and output.is_dir():
        print(
            f"Error: output path is an existing directory: {output}",
            file=sys.stderr,
        )
        return 1

    try:
        report = run_eval_suite(suite_path, base_dir=base_dir)
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if fmt == "json":
        rendered = (
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    elif fmt == "markdown":
        rendered = render_eval_markdown(report)
    elif fmt == "junit":
        rendered = render_eval_junit(report)
    else:
        rendered = render_eval_text(report)

    if output is not None:
        try:
            _write_text_atomic(output, rendered)
        except OSError as exc:
            print(f"Error: failed to write eval report to {output}: {exc}", file=sys.stderr)
            return 1
        print(
            f"Wrote {fmt} eval report ({report.passed_cases}/{report.total_cases} passed) "
            f"to {output}."
        )
    else:
        sys.stdout.write(rendered)

    if min_pass_rate is not None:
        return 0 if report.pass_rate >= min_pass_rate else 1
    return 0 if report.failed_cases == 0 else 1


def _cmd_fuzz(
    source: Path,
    *,
    output_dir: Path,
    payloads: list[str] | None = None,
    position: str = "append",
    force: bool = False,
) -> int:
    """Generate prompt-injection / red-team fuzzed cassette variants from a source cassette."""
    from rhinotape.fuzz import FUZZ_POSITIONS, INJECTION_PAYLOADS, fuzz_cassette

    if not source.is_file():
        print(f"Error: cassette file not found: {source}", file=sys.stderr)
        return 1
    if position not in FUZZ_POSITIONS:
        valid_pos = ", ".join(FUZZ_POSITIONS)
        print(
            f"Error: invalid --position {position!r}; expected one of: {valid_pos}.",
            file=sys.stderr,
        )
        return 1
    if output_dir.exists() and not output_dir.is_dir():
        print(
            f"Error: output path exists and is not a directory: {output_dir}",
            file=sys.stderr,
        )
        return 1

    selected: list[str] | None = None
    if payloads is not None:
        raw_items = _parse_csv_flags(payloads)
        if not raw_items:
            print(
                "Error: --payloads must specify at least one non-empty payload.",
                file=sys.stderr,
            )
            return 1
        expanded: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            if item.lower() == "all":
                for preset_name in INJECTION_PAYLOADS:
                    if preset_name not in seen:
                        seen.add(preset_name)
                        expanded.append(preset_name)
            elif item not in seen:
                seen.add(item)
                expanded.append(item)
        selected = expanded

    cassette = Cassette.load(source)
    try:
        variants = fuzz_cassette(
            cassette,
            payloads=selected,
            position=position,
            output_dir=output_dir,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not force:
        for variant in variants:
            if variant.path.exists() or variant.path.is_symlink():
                print(
                    f"Error: destination file already exists: {variant.path} "
                    "(pass --force to overwrite).",
                    file=sys.stderr,
                )
                return 1

    for variant in variants:
        variant.save()

    print(f"Generated {len(variants)} fuzzed cassette(s) in {output_dir}.")
    return 0


def _collect_safe_cassettes(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    resolved_root = target.resolve()
    return [
        p
        for p in iter_cassette_files(target)
        if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(resolved_root)
    ]


def _cmd_encrypt(
    target: Path,
    *,
    key_env: str = "RHINOTAPE_ENCRYPTION_KEY",
    alg: str = "auto",
    delete_source: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Encrypt plain .tape.json(.gz) cassettes into .tape.json(.gz).enc files."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    key_val = os.environ.get(key_env, "")
    if not key_val:
        print(
            f"Error: encryption key env var {key_env} is not set or empty.",
            file=sys.stderr,
        )
        return 1

    files = _collect_safe_cassettes(target)
    encrypted = 0
    conflicts = 0
    for file_path in files:
        if is_encrypted_cassette_path(file_path.name):
            continue
        stem = _cassette_stem(file_path)
        is_gz = file_path.name.lower().endswith(".tape.json.gz")
        new_ext = ".tape.json.gz.enc" if is_gz else ".tape.json.enc"
        dest_path = file_path.with_name(f"{stem}{new_ext}")
        if (dest_path.exists() or dest_path.is_symlink()) and not force:
            conflicts += 1
            print(
                f"CONFLICT: destination already exists: {dest_path} (pass --force to overwrite)",
                file=sys.stderr,
            )
            continue
        encrypted += 1
        if dry_run:
            print(f"WOULD ENCRYPT: {file_path} -> {dest_path}")
            continue
        cassette = Cassette.load(file_path)
        cassette.path = dest_path
        cassette.save(encryption_key=key_val, encryption_alg=alg)
        if delete_source and dest_path.resolve() != file_path.resolve():
            file_path.unlink(missing_ok=True)
        print(f"ENCRYPTED: {file_path} -> {dest_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {encrypted}/{len(files)} cassette(s) encrypted{suffix}.")
    return 1 if conflicts else 0


def _cmd_decrypt(
    target: Path,
    *,
    key_env: str = "RHINOTAPE_ENCRYPTION_KEY",
    compress: bool = False,
    delete_source: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> int:
    """Decrypt .tape.json(.gz).enc cassettes back into plain .tape.json(.gz) files."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    key_val = os.environ.get(key_env, "")
    if not key_val:
        print(
            f"Error: encryption key env var {key_env} is not set or empty.",
            file=sys.stderr,
        )
        return 1

    files = _collect_safe_cassettes(target)
    decrypted = 0
    conflicts = 0
    for file_path in files:
        if not is_encrypted_cassette_path(file_path.name):
            continue
        stem = _cassette_stem(file_path)
        want_gz = compress or file_path.name.lower().endswith(".tape.json.gz.enc")
        new_ext = ".tape.json.gz" if want_gz else ".tape.json"
        dest_path = file_path.with_name(f"{stem}{new_ext}")
        if (dest_path.exists() or dest_path.is_symlink()) and not force:
            conflicts += 1
            print(
                f"CONFLICT: destination already exists: {dest_path} (pass --force to overwrite)",
                file=sys.stderr,
            )
            continue
        decrypted += 1
        if dry_run:
            print(f"WOULD DECRYPT: {file_path} -> {dest_path}")
            continue
        cassette = Cassette.load(file_path, encryption_key=key_val)
        cassette.path = dest_path
        cassette.save(compress=want_gz)
        if delete_source and dest_path.resolve() != file_path.resolve():
            file_path.unlink(missing_ok=True)
        print(f"DECRYPTED: {file_path} -> {dest_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {decrypted}/{len(files)} cassette(s) decrypted{suffix}.")
    return 1 if conflicts else 0


def _cmd_rekey(
    target: Path,
    *,
    old_key_env: str = "RHINOTAPE_ENCRYPTION_KEY",
    new_key_env: str = "RHINOTAPE_NEW_ENCRYPTION_KEY",
    alg: str = "auto",
    dry_run: bool = False,
) -> int:
    """Re-encrypt encrypted cassettes in place with a rotated encryption key."""
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    old_key = os.environ.get(old_key_env, "")
    new_key = os.environ.get(new_key_env, "")
    if not old_key:
        print(f"Error: old encryption key env var {old_key_env} is not set.", file=sys.stderr)
        return 1
    if not new_key:
        print(f"Error: new encryption key env var {new_key_env} is not set.", file=sys.stderr)
        return 1

    files = _collect_safe_cassettes(target)
    rekeyed = 0
    for file_path in files:
        if not is_encrypted_cassette_path(file_path.name):
            continue
        rekeyed += 1
        if dry_run:
            print(f"WOULD REKEY: {file_path}")
            continue
        cassette = Cassette.load(file_path, encryption_key=old_key)
        cassette.save(encryption_key=new_key, encryption_alg=alg)
        print(f"REKEYED: {file_path}")

    suffix = " (dry-run)" if dry_run else ""
    print(f"Done: {rekeyed}/{len(files)} cassette(s) rekeyed{suffix}.")
    return 0


def _cmd_heal(
    target: Path,
    *,
    ignore_fields: list[str] | None = None,
    ignore_query_params: list[str] | None = None,
    match_on: list[str] | None = None,
    match_headers: list[str] | None = None,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Recompute deterministic request fingerprints across cassette(s) offline."""
    from rhinotape.heal import rehash_cassette

    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    try:
        eff_match_on = (
            validate_match_on(_parse_csv_flags(match_on or [])) if match_on else DEFAULT_MATCH_ON
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    eff_fields = _parse_csv_flags(ignore_fields or [])
    eff_qparams = _parse_csv_flags(ignore_query_params or [])
    eff_headers = _parse_csv_flags(match_headers or [])

    files = _collect_safe_cassettes(target)
    updated_files: list[dict[str, Any]] = []
    total_rehashed = 0
    for file_path in files:
        cassette = Cassette.load(file_path)
        healed_cass, changed = rehash_cassette(
            cassette,
            ignore_fields=eff_fields,
            ignore_query_params=eff_qparams,
            match_on=eff_match_on,
            match_headers=eff_headers,
        )
        if changed > 0:
            total_rehashed += changed
            updated_files.append({"path": str(file_path), "updated_interactions": changed})
            if not dry_run:
                healed_cass.save()
                if not as_json:
                    print(f"HEALED {file_path} ({changed} interaction(s))")
            elif not as_json:
                print(f"WOULD HEAL {file_path} ({changed} interaction(s))")

    if as_json:
        print(
            json.dumps(
                {
                    "checked_files": len(files),
                    "updated_files": len(updated_files),
                    "updated_interactions": total_rehashed,
                    "dry_run": dry_run,
                    "files": updated_files,
                },
                indent=2,
            )
        )
    else:
        suffix = " (dry-run)" if dry_run else ""
        print(
            f"Done: updated {total_rehashed} interaction(s) across "
            f"{len(updated_files)}/{len(files)} cassette(s){suffix}."
        )
    return 0


def _pii_presets_invalid(effective_pii: bool | list[str]) -> bool:
    """Print an error and return True when --redact-pii names an unknown preset."""
    try:
        resolve_pii_patterns(effective_pii)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return True
    return False


def _cmd_mcp_proxy(
    tape_path: Path,
    command: list[str],
    *,
    mode: str = "once",
    redact_pii: str | None = None,
) -> int:
    """Run an MCP stdio proxy recording or replaying JSON-RPC 2.0 traffic."""
    from rhinotape.mcp import MCPStdioProxy

    cmd = list(command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    effective_pii: bool | list[str]
    if redact_pii is None:
        effective_pii = False
    else:
        parsed_pii = [p.strip() for p in redact_pii.split(",") if p.strip()]
        effective_pii = parsed_pii if parsed_pii else True
    if _pii_presets_invalid(effective_pii):
        return 1

    with MCPStdioProxy(
        tape_path,
        command=cmd or None,
        mode=mode,
        redact_pii=effective_pii,
    ) as proxy:
        return proxy.run_stdio()


def _cmd_lock(
    directory: Path,
    *,
    output: Path | None = None,
    check: bool = False,
    as_json: bool = False,
) -> int:
    """Generate or verify `tapes.lock.json` CAS manifest for a cassette directory."""
    from rhinotape.cas_store import LOCKFILE_NAME, build_lockfile, load_lockfile, write_lockfile

    if not directory.is_dir():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1
    lock_target = directory / LOCKFILE_NAME if output is None else output
    if check:
        recorded = load_lockfile(lock_target)
        current = build_lockfile(directory)
        rec_entries: dict[str, Any] = recorded["entries"]
        cur_entries: dict[str, Any] = current["entries"]
        missing_on_disk = sorted(k for k in rec_entries if k not in cur_entries)
        untracked_on_disk = sorted(k for k in cur_entries if k not in rec_entries)
        modified = sorted(
            k for k in rec_entries if k in cur_entries and rec_entries[k] != cur_entries[k]
        )
        ok = not (missing_on_disk or untracked_on_disk or modified)
        if as_json:
            print(
                json.dumps(
                    {
                        "ok": ok,
                        "lockfile": str(lock_target),
                        "missing": missing_on_disk,
                        "untracked": untracked_on_disk,
                        "modified": modified,
                    },
                    indent=2,
                )
            )
        elif ok:
            print(f"OK: {lock_target} matches {len(cur_entries)} cassette(s).")
        else:
            if missing_on_disk:
                print(f"MISSING: {', '.join(missing_on_disk)}", file=sys.stderr)
            if untracked_on_disk:
                print(f"UNTRACKED: {', '.join(untracked_on_disk)}", file=sys.stderr)
            if modified:
                print(f"MODIFIED: {', '.join(modified)}", file=sys.stderr)
        return 0 if ok else 1

    written = write_lockfile(directory, lock_target)
    lock_data = load_lockfile(written)
    if as_json:
        print(json.dumps({"lockfile": str(written), **lock_data}, indent=2))
    else:
        print(f"Wrote {written} ({len(lock_data['entries'])} cassette(s)).")
    return 0


def _cmd_push(
    directory: Path,
    *,
    remote: str,
    lock_path: Path | None = None,
    as_json: bool = False,
) -> int:
    """Push CAS cassette blobs to remote store and update `tapes.lock.json`."""
    from rhinotape.cas_store import push_cassettes

    if not directory.is_dir():
        print(f"Error: directory not found: {directory}", file=sys.stderr)
        return 1
    result = push_cassettes(directory, remote, lock_path=lock_path)
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Pushed {result['uploaded']} unique blob(s) ({result['bytes']} bytes, "
            f"{result['skipped']} deduplicated) -> {remote}"
        )
    return 0


def _cmd_pull(
    directory: Path,
    *,
    remote: str,
    lock_path: Path | None = None,
    force: bool = False,
    as_json: bool = False,
) -> int:
    """Pull cassettes from remote CAS store with SHA-256 verification."""
    from rhinotape.cas_store import pull_cassettes

    result = pull_cassettes(directory, remote, lock_path=lock_path, force=force)
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"Pulled {result['downloaded']} cassette(s) ({result['bytes']} bytes, "
            f"{result['up_to_date']} already up-to-date) <- {remote}"
        )
    return 0


def _cmd_import(
    source: Path,
    *,
    output: Path,
    fmt: str = "auto",
    llm_only: bool = False,
    redact_pii: str | None = None,
    gen_test: Path | None = None,
    force: bool = False,
    as_json: bool = False,
) -> int:
    """Import HAR 1.2, OpenTelemetry OTLP JSON, or JSONL traces into a .tape.json cassette."""
    from rhinotape.codegen import generate_pytest_code
    from rhinotape.importers import import_trace

    if not source.exists():
        print(f"Error: source trace file not found: {source}", file=sys.stderr)
        return 1
    if (output.exists() or output.is_symlink()) and not force:
        print(
            f"Error: output cassette already exists: {output} (pass --force to overwrite)",
            file=sys.stderr,
        )
        return 1
    if gen_test is not None and (gen_test.exists() or gen_test.is_symlink()) and not force:
        print(
            f"Error: generated test file already exists: {gen_test} (pass --force to overwrite)",
            file=sys.stderr,
        )
        return 1

    effective_pii: bool | list[str]
    if redact_pii is None:
        effective_pii = False
    else:
        parsed_pii = [p.strip() for p in redact_pii.split(",") if p.strip()]
        effective_pii = parsed_pii if parsed_pii else True
    if _pii_presets_invalid(effective_pii):
        return 1

    cassette = import_trace(
        source,
        fmt=fmt,
        output_path=output,
        filter_llm_only=llm_only,
        redact_pii=effective_pii,
    )
    cassette.save()
    if gen_test is not None:
        code = generate_pytest_code(cassette, cassette_ref=output.as_posix())
        _write_text_atomic(gen_test, code)
    if as_json:
        print(
            json.dumps(
                {
                    "source": str(source),
                    "output": str(output),
                    "interactions": len(cassette.interactions),
                    "codegen": str(gen_test) if gen_test is not None else None,
                },
                indent=2,
            )
        )
    else:
        print(f"Imported {len(cassette.interactions)} interaction(s) -> {output}")
        if gen_test is not None:
            print(f"Generated pytest test -> {gen_test}")
    return 0


def _parse_redact_pii_flag(redact_pii: str | None) -> bool | list[str]:
    if redact_pii is None:
        return False
    parsed = [p.strip() for p in redact_pii.split(",") if p.strip()]
    return parsed if parsed else True


def _cmd_dataset(
    target: Path,
    *,
    fmt: str = "openai",
    rejected: Path | None = None,
    match_by: str = "prompt",
    output: Path | None = None,
    min_output_tokens: int = 0,
    model: str | None = None,
    provider: str | None = None,
    status_only_2xx: bool = True,
    deduplicate: bool = True,
    include_tools: bool = True,
    include_system: bool = True,
    redact_pii: str | None = None,
    stats_json: bool = False,
) -> int:
    """Extract fine-tuning SFT or DPO preference datasets from recorded cassettes."""
    from rhinotape.dataset import export_dataset_jsonl, extract_dpo_pairs, extract_sft_records

    effective_pii = _parse_redact_pii_flag(redact_pii)
    if _pii_presets_invalid(effective_pii):
        return 1
    if fmt == "dpo":
        if rejected is None:
            print("Error: --rejected <path> is required when --format dpo.", file=sys.stderr)
            return 1
        records, stats = extract_dpo_pairs(
            target,
            rejected,
            match_by=match_by,
            deduplicate=deduplicate,
            redact_pii=effective_pii,
        )
    else:
        records, stats = extract_sft_records(
            target,
            fmt=fmt,
            status_only_2xx=status_only_2xx,
            min_output_tokens=min_output_tokens,
            model_filter=model,
            provider_filter=provider,
            deduplicate=deduplicate,
            redact_pii=effective_pii,
            include_tools=include_tools,
            include_system=include_system,
        )
    rendered = export_dataset_jsonl(records, output=output)
    if stats_json:
        print(json.dumps(stats.to_dict(), indent=2))
    elif output is not None:
        print(f"Exported {stats.records_emitted} {fmt} record(s) -> {output}")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_policy(
    target: Path,
    *,
    config: Path,
    fmt: str = "text",
    as_json: bool = False,
    output: Path | None = None,
    fail_on_warn: bool = False,
    encryption_key: str | None = None,
    signing_key: str | None = None,
) -> int:
    """Evaluate recorded cassettes against a declarative TOML/JSON governance policy."""
    from rhinotape.policy import (
        evaluate_policy,
        render_policy_markdown,
        render_policy_sarif,
        render_policy_text,
        write_policy_output,
    )

    eff_fmt = "json" if as_json else fmt
    report = evaluate_policy(
        target,
        config,
        encryption_key=encryption_key,
        signing_key=signing_key,
    )
    if eff_fmt == "json":
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif eff_fmt == "markdown":
        rendered = render_policy_markdown(report)
    elif eff_fmt == "sarif":
        rendered = render_policy_sarif(report)
    else:
        rendered = render_policy_text(report)

    if output is not None:
        write_policy_output(output, rendered)
        print(f"Wrote {eff_fmt} policy report ({report.cassettes_checked} cassette(s)) -> {output}")
    else:
        sys.stdout.write(rendered)

    ok = report.passed and (not fail_on_warn or report.warning_count == 0)
    return 0 if ok else 1


def _cmd_finops(
    target: Path,
    *,
    models: list[str] | None = None,
    min_prefix_tokens: int = 1024,
    pricing_file: Path | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
) -> int:
    """Analyze prompt-caching opportunities and cross-model FinOps cost projections."""
    from rhinotape.finops import (
        DEFAULT_CANDIDATE_MODELS,
        analyze_finops,
        render_finops_markdown,
        render_finops_text,
        write_finops_output,
    )

    custom_pricing = load_pricing_file(pricing_file) if pricing_file is not None else None
    candidates = tuple(_parse_csv_flags(models)) if models else DEFAULT_CANDIDATE_MODELS
    report = analyze_finops(
        target,
        candidate_models=candidates,
        min_prefix_tokens=min_prefix_tokens,
        custom_pricing=custom_pricing,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif as_markdown:
        rendered = render_finops_markdown(report)
    else:
        rendered = render_finops_text(report)
    if output is not None:
        write_finops_output(output, rendered)
        print(f"Wrote FinOps report ({report.cassettes_analyzed} cassette(s)) -> {output}")
    else:
        sys.stdout.write(rendered)
    return 0


def _cmd_pseudonymize(
    target: Path,
    *,
    salt_env: str = PSEUDO_SALT_ENV,
    categories: list[str] | None = None,
    rehash: bool = True,
    dry_run: bool = False,
    as_json: bool = False,
) -> int:
    """Deterministically pseudonymize PII across cassette(s) with HMAC-SHA256."""
    from rhinotape.pseudonymize import Pseudonymizer

    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1
    files = [target] if target.is_file() else iter_cassette_files(target)
    cats = (
        tuple(_parse_csv_flags(categories))
        if categories
        else (
            "email",
            "phone",
            "ssn",
            "credit_card",
            "ipv4",
            "jwt",
            "uuid",
        )
    )
    pseudo = Pseudonymizer(None, categories=cats, env_var=salt_env)
    file_results: list[dict[str, Any]] = []
    total_repls = 0
    for fpath in files:
        cas = Cassette.load(fpath)
        updated, cnt = pseudo.pseudonymize_cassette(cas, rehash=rehash)
        total_repls += cnt
        if cnt > 0 and not dry_run:
            updated.save()
        file_results.append({"path": str(fpath), "replacements": cnt})

    if as_json:
        print(
            json.dumps(
                {
                    "dry_run": dry_run,
                    "files": file_results,
                    "total_replacements": total_repls,
                },
                indent=2,
            )
        )
    else:
        suffix = " (dry-run)" if dry_run else ""
        print(f"Pseudonymized {total_repls} token(s) across {len(files)} cassette(s){suffix}.")
    return 0


def _cmd_minimize(
    source: Path,
    *,
    output: Path,
    cmd: list[str] | None = None,
    compact_streams: bool = False,
    in_place_candidate: Path | None = None,
    max_steps: int = 200,
    as_json: bool = False,
) -> int:
    """Delta-debug minimize a failing cassette (`-- <cmd...>`) or compact its SSE streams."""
    from rhinotape.minimize import compact_stream_chunks, minimize_cassette

    cassette = Cassette.load(source)
    if not cmd:
        if not compact_streams:
            print(
                "Error: pass `-- <cmd...>` to delta-minimize or `--compact-streams`.",
                file=sys.stderr,
            )
            return 1
        compacted, saved = compact_stream_chunks(cassette)
        compacted.path = output
        compacted.save()
        if as_json:
            print(
                json.dumps(
                    {
                        "path": str(output),
                        "original_interactions": len(cassette.interactions),
                        "minimized_interactions": len(compacted.interactions),
                        "chunks_compacted": saved,
                    },
                    indent=2,
                )
            )
        else:
            print(f"Compacted {saved} stream chunk(s) -> {output}")
        return 0

    cand_path = in_place_candidate or (
        output.parent / f".rhinotape_min_cand_{os.getpid()}.tape.json"
    )
    backup_bytes = cand_path.read_bytes() if (in_place_candidate and cand_path.exists()) else None
    try:

        def _pred(candidate: Cassette) -> bool:
            candidate_copy = Cassette(
                path=cand_path,
                interactions=list(candidate.interactions),
                recorded_at=candidate.recorded_at,
                metadata=dict(candidate.metadata),
            )
            candidate_copy.save()
            eff_cmd = [str(cand_path) if part == "{cassette}" else part for part in cmd]
            env = dict(os.environ)
            env["RHINOTAPE_CANDIDATE_CASSETTE"] = str(cand_path)
            proc = subprocess.run(eff_cmd, env=env, check=False)
            return proc.returncode != 0

        res = minimize_cassette(
            cassette,
            _pred,
            compact_streams=compact_streams,
            max_steps=max_steps,
        )
        res.cassette.path = output
        res.cassette.save()
    finally:
        if in_place_candidate is None:
            if cand_path.exists():
                cand_path.unlink()
        elif backup_bytes is not None:
            cand_path.write_bytes(backup_bytes)

    if as_json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Minimized {res.original_interactions} -> {res.minimized_interactions} "
            f"interaction(s) (-{res.reduction_pct:.1f}%, {res.chunks_compacted} chunk(s) "
            f"compacted) -> {output}"
        )
    return 0


def _cmd_sqlite_search(
    target: Path,
    *,
    text: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    tool: str | None = None,
    min_cost: float | None = None,
    max_cost: float | None = None,
    only_errors: bool = False,
    limit: int = 50,
    import_dir: Path | None = None,
    encryption_key: str | None = None,
    as_json: bool = False,
) -> int:
    err = _validate_non_negative_float("--min-cost", min_cost) or _validate_non_negative_float(
        "--max-cost", max_cost
    )
    from rhinotape.sqlite_store import SQLiteCassetteStore, search_cassettes

    if err:
        print(err, file=sys.stderr)
        return 1
    if limit < 1:
        print("Error: --limit must be >= 1.", file=sys.stderr)
        return 1

    imported_count: int | None = None
    if import_dir is not None:
        if target.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            print(
                "Error: --import-dir requires a SQLite target (.db/.sqlite/.sqlite3).",
                file=sys.stderr,
            )
            return 1
        with SQLiteCassetteStore(target, encryption_key=encryption_key) as store:
            imported_count = store.import_directory(import_dir, encryption_key=encryption_key)

    hits = search_cassettes(
        target,
        text=text,
        provider=provider,
        model=model,
        tool=tool,
        min_cost_usd=min_cost,
        max_cost_usd=max_cost,
        only_errors=only_errors,
        limit=limit,
        encryption_key=encryption_key,
    )
    if as_json:
        payload: dict[str, Any] = {
            "hits": [h.to_dict() for h in hits],
            "count": len(hits),
        }
        if imported_count is not None:
            payload["imported"] = imported_count
        print(json.dumps(payload, indent=2))
        return 0

    if imported_count is not None:
        print(f"Imported {imported_count} cassette(s) into {target}")
    if not hits:
        print("No matching cassettes found.")
        return 0
    for hit in hits:
        models_str = ",".join(hit.models) or "-"
        tools_str = f" | tools={','.join(hit.tools)}" if hit.tools else ""
        err_tag = " [ERR]" if hit.has_errors else ""
        print(
            f"{hit.key}{err_tag} | calls={hit.calls} | models={models_str}"
            f"{tools_str} | tokens={hit.total_tokens} | cost=${hit.estimated_cost_usd:.6f}"
        )
        if hit.snippet:
            print(f"  {hit.snippet}")
    return 0


class _NoopParser:
    """Zero-allocation sink skipping non-target subparsers during single-command CLI runs."""

    __slots__ = ()

    def add_argument(self, *args: Any, **kwargs: Any) -> _NoopParser:
        return self

    def add_subparsers(self, *args: Any, **kwargs: Any) -> _NoopParser:
        return self

    def add_parser(self, *args: Any, **kwargs: Any) -> _NoopParser:
        return self


_NOOP_PARSER = _NoopParser()


class _FilteredSubparsers:
    __slots__ = ("_real_sub", "_target", "matched")

    def __init__(self, real_sub: Any, target_command: str) -> None:
        self._real_sub = real_sub
        self._target = target_command
        self.matched = False

    def add_parser(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == self._target:
            self.matched = True
            return self._real_sub.add_parser(name, *args, **kwargs)
        return _NOOP_PARSER


_CLI_HELP_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Core Record, Replay & Lifecycle",
        (
            "inspect",
            "summary",
            "stats",
            "list",
            "search",
            "verify",
            "replay-check",
            "diff",
            "semantic-diff",
            "textconv",
            "heal",
            "reparse",
            "redact",
            "pseudonymize",
            "encrypt",
            "decrypt",
            "rekey",
            "convert",
            "merge",
            "split",
            "fork",
            "minimize",
            "prune",
            "gc",
            "lock",
            "push",
            "pull",
            "bundle",
            "schema",
            "doctor",
            "pre-commit",
        ),
    ),
    (
        "Servers, Proxies & Execution",
        (
            "serve",
            "run",
            "mcp-proxy",
            "shadow",
            "benchmark",
        ),
    ),
    (
        "Import, Export & Codegen",
        (
            "import",
            "import-otel",
            "export",
            "gen-test",
            "dataset",
            "batch",
            "bridge",
            "transpile",
            "synth",
            "openapi",
            "env-manifest",
        ),
    ),
    (
        "Eval, FinOps & Analytics",
        (
            "compare",
            "eval",
            "rubric",
            "agreement",
            "metamorphic",
            "experiment",
            "drift",
            "consistency",
            "finops",
            "pricing",
            "chargeback",
            "sustainability",
            "cascade",
            "semcache",
            "prefix-cache",
            "token-budget",
            "context",
            "stream-profile",
            "tool-profile",
            "tool-diet",
            "prompts",
            "compactor",
            "corpus-prune",
            "coverage",
            "dashboard",
            "report",
            "ci-report",
            "quarantine",
            "shards",
            "slo",
            "slo-burn",
            "canary",
            "quota",
            "circuit-breaker",
            "failover",
            "lineage",
            "taxonomy",
            "invariants",
        ),
    ),
)


class _CategorizedArgumentParser(argparse.ArgumentParser):
    """Root ArgumentParser that renders subcommands grouped into 5 product sections."""

    def format_help(self) -> str:
        sub_actions = [a for a in self._actions if isinstance(a, argparse._SubParsersAction)]
        if not sub_actions:
            return super().format_help()
        sub_action = sub_actions[0]
        help_by_cmd: dict[str, str] = {}
        order_cmds: list[str] = []
        for choice_action in getattr(sub_action, "_choices_actions", ()):
            cmd_name = choice_action.dest
            order_cmds.append(cmd_name)
            help_by_cmd[cmd_name] = choice_action.help or ""
        for cmd_name in sub_action.choices:
            if cmd_name not in help_by_cmd:
                order_cmds.append(cmd_name)
                help_by_cmd[cmd_name] = ""

        lines = [
            f"usage: {self.prog} [-h] [--version] <command> [args ...]",
            "",
            self.description or "",
            "",
            "options:",
            "  -h, --help            show this help message and exit",
            "  --version             show program's version number and exit",
        ]
        assigned: set[str] = set()
        col_width = max((len(c) for c in order_cmds), default=18) + 2
        for title, explicit_cmds in _CLI_HELP_CATEGORIES:
            present = [c for c in explicit_cmds if c in help_by_cmd and c not in assigned]
            if not present:
                continue
            assigned.update(present)
            lines.extend(["", f"{title}:"])
            for c in present:
                lines.append(f"  {c:<{col_width}}{help_by_cmd[c]}".rstrip())

        remaining = [c for c in order_cmds if c not in assigned]
        if remaining:
            lines.extend(["", "Security, Safety & Domain Audits:"])
            for c in remaining:
                lines.append(f"  {c:<{col_width}}{help_by_cmd[c]}".rstrip())
        lines.append("")
        return "\n".join(lines)


def _build_parser_internal(
    only_command: str | None = None,
) -> tuple[argparse.ArgumentParser, bool]:
    parser_cls = _CategorizedArgumentParser if only_command is None else argparse.ArgumentParser
    parser = parser_cls(
        prog="rhinotape",
        description="Inspect, verify, diff, and redact rhinotape .tape.json cassettes.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_VERSION}",
    )
    real_sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    filtered: _FilteredSubparsers | None = (
        _FilteredSubparsers(real_sub, only_command) if only_command is not None else None
    )
    sub: Any = filtered if filtered is not None else real_sub

    p_inspect = sub.add_parser("inspect", help="Inspect a single .tape.json(.gz) cassette.")
    p_inspect.add_argument("path", type=Path, help="Path to the cassette file.")
    p_inspect.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_inspect.add_argument(
        "--show-bodies",
        action="store_true",
        help="Include request and response bodies in inspect output.",
    )
    p_inspect.add_argument(
        "--show-thinking",
        action="store_true",
        help="Include parsed LLM thinking and response text in inspect output.",
    )
    p_inspect.add_argument(
        "--interaction",
        type=int,
        default=None,
        dest="interaction_index",
        help="Inspect only the given 1-based interaction index.",
    )
    p_inspect.add_argument(
        "--graph",
        nargs="?",
        const="ascii",
        default=None,
        choices=["ascii", "mermaid"],
        help="Render an ASCII (default) or Mermaid call & tool trajectory graph.",
    )

    p_summary = sub.add_parser(
        "summary", help="Summarize a cassette file or all cassettes under a directory."
    )
    p_summary.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to scan (default: current directory).",
    )
    p_summary.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_summary.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Fail with exit code 1 if total estimated USD cost exceeds this limit.",
    )
    p_summary.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Fail with exit code 1 if total tokens exceed this limit.",
    )
    p_summary.add_argument(
        "--group-by",
        choices=["file", "dir"],
        default="file",
        help="Group summary rows by file (default) or parent directory.",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Validate .tape.json(.gz) cassette(s) for schema integrity and optional secret leaks.",
    )
    p_verify.add_argument(
        "targets",
        type=Path,
        nargs="*",
        default=[],
        help="Cassette file(s) or directory(ies) to validate (default: current directory).",
    )
    p_verify.add_argument(
        "--check-secrets",
        action="store_true",
        help="Scan cassettes for common unredacted API keys and bearer tokens.",
    )
    p_verify.add_argument(
        "--check-pii",
        action="store_true",
        help="Scan cassettes for unredacted PII (email, phone, SSN, credit card, IPv4, JWT).",
    )
    p_verify.add_argument(
        "--secret-pattern",
        action="append",
        default=[],
        dest="secret_patterns",
        help="Additional regex pattern to treat as a leaked secret (implies --check-secrets).",
    )
    p_verify.add_argument(
        "--max-age",
        default=None,
        help="Fail verification if cassette age exceeds this duration (e.g. '30d', '12h', '2w').",
    )
    p_verify.add_argument(
        "--warn-deprecated-models",
        action="store_true",
        help="Warn when cassettes reference known deprecated or retired LLM models.",
    )
    p_verify.add_argument(
        "--fail-on-deprecated-models",
        action="store_true",
        help="Fail verification when cassettes reference known deprecated or retired LLM models.",
    )
    p_verify.add_argument(
        "--verify-signatures",
        action="store_true",
        help="Verify HMAC-SHA256 cassette signatures using RHINOTAPE_SIGNING_KEY.",
    )
    p_verify.add_argument(
        "--format",
        choices=["text", "json", "sarif"],
        default="text",
        dest="fmt",
        help="Output format: text (default), json, or sarif (OASIS SARIF v2.1.0).",
    )
    p_verify.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path for json/sarif verification report.",
    )
    p_verify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_diff = sub.add_parser(
        "diff", help="Compare two .tape.json cassettes or two cassette directories."
    )
    p_diff.add_argument("before", type=Path, help="Baseline .tape.json file or directory.")
    p_diff.add_argument("after", type=Path, help="New .tape.json file or directory.")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_diff.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Output GitHub-Flavored Markdown report (ideal for PR comments).",
    )
    p_diff.add_argument(
        "--max-cost-increase",
        type=float,
        default=None,
        help="Fail with exit code 1 if cost increases by more than this USD amount.",
    )
    p_diff.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=None,
        help="Fail with exit code 1 if cost increases by more than this percentage.",
    )
    p_diff.add_argument(
        "--fail-on-tool-change",
        action="store_true",
        help="Fail with exit code 1 if tool call sequences changed.",
    )
    p_diff.add_argument(
        "--show-text-diff",
        action="store_true",
        help="Include unified diff of parsed LLM response text (file vs file).",
    )

    p_prune = sub.add_parser(
        "prune",
        help="Find (or delete with --apply) orphaned or stale .tape.json cassettes.",
    )
    p_prune.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette directory to scan (default: current directory).",
    )
    p_prune.add_argument(
        "--tests-dir",
        type=Path,
        default=None,
        help="Test directory to scan for referenced pytest test names.",
    )
    p_prune.add_argument(
        "--older-than-days",
        type=float,
        default=None,
        help="Match cassettes older than this many days (ANDed with --tests-dir if both given).",
    )
    p_prune.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete matched cassettes (default is dry-run).",
    )
    p_prune.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_redact = sub.add_parser(
        "redact", help="Re-scrub secrets/PII in existing .tape.json cassettes."
    )
    p_redact.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to redact (default: current directory).",
    )
    p_redact.add_argument(
        "--header",
        action="append",
        default=[],
        dest="headers",
        help="Extra sensitive header name to redact (repeatable).",
    )
    p_redact.add_argument(
        "--query-param",
        action="append",
        default=[],
        dest="query_params",
        help="Extra sensitive query parameter name to redact (repeatable).",
    )
    p_redact.add_argument(
        "--field",
        action="append",
        default=[],
        dest="fields",
        help="JSON dot-path field to redact in request/response bodies (repeatable).",
    )
    p_redact.add_argument(
        "--pattern",
        action="append",
        default=[],
        dest="patterns",
        help="Regex pattern to redact in bodies and stream chunks (repeatable).",
    )
    p_redact.add_argument(
        "--url-pattern",
        action="append",
        default=[],
        dest="url_patterns",
        help="Regex pattern to redact in request URL paths (repeatable).",
    )
    p_redact.add_argument(
        "--pii",
        nargs="?",
        const="all",
        default=None,
        help=(
            "Redact built-in PII presets (omit value for all, or comma-separated: "
            "email,phone,ssn,credit_card,ipv4,jwt)."
        ),
    )
    p_redact.add_argument(
        "--dry-run",
        action="store_true",
        help="Report cassettes that would change without modifying files.",
    )

    p_export = sub.add_parser(
        "export",
        help="Export cassette(s) to Markdown PR summary, CSV cost report, or HAR 1.2 archive.",
    )
    p_export.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to export (default: current directory).",
    )
    p_export.add_argument(
        "--format",
        choices=["markdown", "csv", "har", "html", "junit", "otel", "otlp", "jsonl"],
        default="markdown",
        dest="fmt",
        help="Output format: markdown (default), csv, har, html, junit, otel, otlp, or jsonl.",
    )
    p_export.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write output (defaults to stdout).",
    )

    p_convert = sub.add_parser(
        "convert",
        help="Convert cassettes between plain .tape.json and gzip-compressed .tape.json.gz.",
    )
    p_convert.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to convert (default: current directory).",
    )
    p_convert.add_argument(
        "--to",
        choices=["gzip", "json"],
        required=True,
        dest="to_format",
        help="Target cassette format: gzip (.tape.json.gz) or json (.tape.json).",
    )
    p_convert.add_argument(
        "--delete-source",
        action="store_true",
        help="Delete the original file after successful conversion.",
    )
    p_convert.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview conversions without modifying files.",
    )
    p_convert.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing destination cassette files on collision.",
    )

    p_stats = sub.add_parser(
        "stats",
        help="Show per-provider/model token, cache-hit, cost, and avg/p95 latency breakdown.",
    )
    p_stats.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette file or directory to analyze (default: current directory).",
    )
    p_stats.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_schema = sub.add_parser(
        "schema",
        help="Output the Draft 2020-12 JSON Schema for .tape.json cassettes.",
    )
    p_schema.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write schema JSON (defaults to stdout).",
    )

    p_merge = sub.add_parser(
        "merge",
        help="Merge multiple cassettes (or run 3-way Git merge driver with --git-driver).",
    )
    p_merge.add_argument(
        "sources",
        type=Path,
        nargs="+",
        help="Source cassette files/directories (or <base> <ours> <theirs> with --git-driver).",
    )
    p_merge.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Destination cassette path (.tape.json(.gz)); required unless --git-driver.",
    )
    p_merge.add_argument(
        "--deduplicate",
        action="store_true",
        help="Drop duplicate interactions sharing the same request fingerprint.",
    )
    p_merge.add_argument(
        "--on-duplicate",
        choices=list(MERGE_DUPLICATE_STRATEGIES),
        default=None,
        help="Duplicate fingerprint strategy (default: keep-all).",
    )
    p_merge.add_argument(
        "--sort-by",
        choices=list(MERGE_SORT_KEYS),
        default=None,
        help="Optional sort order for merged interactions: recorded_at, latency, or cost.",
    )
    p_merge.add_argument(
        "--git-driver",
        action="store_true",
        help="Run 3-way Git merge driver (<base> <ours> <theirs>), writing in-place to <ours>.",
    )
    p_merge.add_argument(
        "--on-conflict",
        choices=list(MERGE_CONFLICT_STRATEGIES),
        default=None,
        help="Conflict resolution strategy for --git-driver (default: keep-ours).",
    )

    p_split = sub.add_parser(
        "split",
        help="Split a multi-interaction cassette into one cassette file per interaction.",
    )
    p_split.add_argument("source", type=Path, help="Source cassette file to split.")
    p_split.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for split cassette files.",
    )
    p_split.add_argument(
        "--gzip",
        action="store_true",
        dest="compress",
        help="Write split cassettes as .tape.json.gz.",
    )

    from rhinotape.models import TapeMode

    p_serve = sub.add_parser(
        "serve",
        help="Start a local HTTP replay/reverse-proxy server backed by a cassette or directory.",
    )
    p_serve.add_argument("source", type=Path, help="Cassette file or directory to serve.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787).")
    p_serve.add_argument(
        "--mode",
        choices=[m.value for m in TapeMode if m != TapeMode.NONE],
        default="replay",
        help="Server mode: replay (default), once, record, or new_episodes.",
    )
    p_serve.add_argument(
        "--upstream",
        default=None,
        help="Upstream base URL (e.g. https://api.openai.com) for reverse-proxy recording.",
    )
    p_serve.add_argument(
        "--route",
        action="append",
        default=[],
        dest="routes",
        help="Path-prefix route mapping PREFIX=UPSTREAM_URL (repeatable).",
    )
    p_serve.add_argument(
        "--auto-routes",
        action="store_true",
        help="Enable /openai, /anthropic, /gemini, /cohere, and /ollama multi-upstream routes.",
    )
    p_serve.add_argument(
        "--admin-token",
        default=None,
        help="Require Bearer/X-Tape-Admin-Token auth on /__tape__/* control endpoints.",
    )
    p_serve.add_argument(
        "--cors",
        action="store_true",
        help="Enable permissive CORS headers and 204 OPTIONS preflight responses.",
    )
    p_serve.add_argument(
        "--ui",
        action="store_true",
        help="Enable interactive live console at /__tape__/ui.",
    )
    p_serve.add_argument(
        "--max-request-bytes",
        type=int,
        default=10 * 1024 * 1024,
        help="Maximum incoming request body size in bytes (default: 10485760).",
    )
    p_serve.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help=(
            "Redact built-in PII presets when recording (omit value for all, or comma-separated: "
            "email,phone,ssn,credit_card,ipv4,jwt)."
        ),
    )
    p_serve.add_argument(
        "--no-repeats",
        action="store_true",
        help="Consume each recorded interaction only once.",
    )
    p_serve.add_argument(
        "--latency-scale",
        type=float,
        default=0.0,
        help="Scale factor for replaying recorded latencies (default: 0.0).",
    )
    p_serve.add_argument(
        "--ignore-fields",
        action="append",
        default=[],
        dest="ignore_fields",
        help=(
            "JSON dot-path field(s) to ignore when matching requests "
            "(repeatable or comma-separated)."
        ),
    )
    p_serve.add_argument(
        "--match-on",
        action="append",
        default=[],
        dest="match_on",
        help="Request matching keys (repeatable or comma-separated; default: method,path,body).",
    )
    p_serve.add_argument(
        "--fork-at",
        type=int,
        default=None,
        dest="fork_at",
        help="Replay first N interactions offline, then proxy/record live from --upstream.",
    )
    p_serve.add_argument(
        "--fork-output",
        type=Path,
        default=None,
        dest="fork_output",
        help="Write forked branch cassette to this path instead of overwriting source.",
    )

    p_run = sub.add_parser(
        "run",
        help="Run any command against an ephemeral local TapeReplayServer (zero code changes).",
    )
    p_run.add_argument("source", type=Path, help="Cassette file or directory.")
    p_run.add_argument(
        "--mode",
        choices=[m.value for m in TapeMode if m != TapeMode.NONE],
        default="replay",
        help="Server mode: replay (default), once, record, or new_episodes.",
    )
    p_run.add_argument("--upstream", default=None, help="Upstream base URL for recording.")
    p_run.add_argument(
        "--route",
        action="append",
        default=[],
        dest="routes",
        help="Path-prefix route mapping PREFIX=UPSTREAM_URL (repeatable).",
    )
    p_run.add_argument(
        "--auto-routes",
        action="store_true",
        help="Enable /openai, /anthropic, /gemini, /cohere, /ollama routes and inject env URLs.",
    )
    p_run.add_argument(
        "--admin-token",
        default=None,
        help="Require Bearer/X-Tape-Admin-Token auth on /__tape__/* control endpoints.",
    )
    p_run.add_argument("--cors", action="store_true", help="Enable CORS headers and preflight.")
    p_run.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets when recording.",
    )
    p_run.add_argument(
        "--no-repeats", action="store_true", help="Consume each recorded interaction only once."
    )
    p_run.add_argument(
        "--latency-scale",
        type=float,
        default=0.0,
        help="Scale factor for replaying recorded latencies.",
    )
    p_run.add_argument("--ignore-fields", action="append", default=[], dest="ignore_fields")
    p_run.add_argument("--match-on", action="append", default=[], dest="match_on")
    p_run.add_argument(
        "--fork-at",
        type=int,
        default=None,
        dest="fork_at",
        help="Replay first N interactions offline, then proxy/record live from --upstream.",
    )
    p_run.add_argument(
        "--fork-output",
        type=Path,
        default=None,
        dest="fork_output",
        help="Write forked branch cassette to this path instead of overwriting source.",
    )
    p_run.add_argument("--max-cost", type=float, default=None, help="Fail if cost exceeds USD.")
    p_run.add_argument("--max-tokens", type=int, default=None, help="Fail if tokens exceed limit.")
    p_run.add_argument(
        "--strict-unused", action="store_true", help="Fail if any recorded interactions go unused."
    )
    p_run.add_argument(
        "--save-on-error", action="store_true", help="Save cassette even if child command fails."
    )
    p_run.add_argument(
        "--no-inject-env",
        action="store_true",
        help="Only set RHINOTAPE_URL; do not override provider *_BASE_URL env vars.",
    )
    p_run.add_argument("--quiet", action="store_true", help="Suppress summary line on stderr.")
    p_run.add_argument("cmd", nargs="*", help="Command to execute after `--`.")

    p_pricing = sub.add_parser(
        "pricing",
        help="Display built-in (and RHINOTAPE_PRICING_FILE) USD per 1M token pricing table.",
    )
    p_pricing.add_argument(
        "--filter",
        dest="prefix",
        default=None,
        help="Filter models by substring (case-insensitive).",
    )
    p_pricing.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_search = sub.add_parser(
        "search",
        help="Search recorded interactions, directories, or indexed SQLite cassette stores.",
    )
    p_search.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_search.add_argument("--model", default=None, help="Filter by model substring.")
    p_search.add_argument("--provider", default=None, help="Filter by provider name.")
    p_search.add_argument("--tool", default=None, help="Filter by tool name substring.")
    p_search.add_argument("--text", default=None, help="Filter by response text substring.")
    p_search.add_argument("--min-cost", type=float, default=None, dest="min_cost")
    p_search.add_argument("--max-cost", type=float, default=None, dest="max_cost")
    p_search.add_argument("--status", type=int, default=None, help="Filter by HTTP status code.")
    p_search.add_argument(
        "--only-errors",
        action="store_true",
        help="Return only error interactions / cassettes (status >= 400).",
    )
    p_search.add_argument("--limit", type=int, default=None, help="Maximum hits to return.")
    p_search.add_argument(
        "--import-dir",
        type=Path,
        default=None,
        help="Import cassettes from directory into the target SQLite DB before searching.",
    )
    p_search.add_argument(
        "--encryption-key",
        default=None,
        help="Passphrase for encrypted cassettes (or use RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_search.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_rcheck = sub.add_parser(
        "replay-check",
        help="Verify stored request fingerprints match recomputed fingerprints.",
    )
    p_rcheck.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_rcheck.add_argument(
        "--ignore-fields",
        action="append",
        default=[],
        dest="ignore_fields",
        help="JSON dot-path field(s) ignored during recording (repeatable or comma-separated).",
    )
    p_rcheck.add_argument(
        "--ignore-query-params",
        action="append",
        default=[],
        dest="ignore_query_params",
        help="Query parameter(s) ignored during recording (repeatable or comma-separated).",
    )
    p_rcheck.add_argument(
        "--match-on",
        action="append",
        default=[],
        dest="match_on",
        help="Request matching keys used during recording (repeatable or comma-separated).",
    )
    p_rcheck.add_argument(
        "--match-headers",
        action="append",
        default=[],
        dest="match_headers",
        help=(
            "Header name(s) included in matching during recording (repeatable or comma-separated)."
        ),
    )
    p_rcheck.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_reparse = sub.add_parser(
        "reparse",
        help="Re-run LLM metadata and cost parsers on existing cassettes.",
    )
    p_reparse.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_reparse.add_argument(
        "--dry-run",
        action="store_true",
        help="Report cassettes that would change without saving.",
    )

    p_list = sub.add_parser(
        "list",
        help="List cassettes sorted by cost, tokens, calls, latency, or name.",
    )
    p_list.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_list.add_argument(
        "--sort",
        dest="sort_by",
        choices=["cost", "tokens", "calls", "latency", "name"],
        default="cost",
        help="Sort order (default: cost descending).",
    )
    p_list.add_argument("--limit", type=int, default=None, help="Maximum number of rows to show.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_gen_test = sub.add_parser(
        "gen-test",
        help="Generate a ready-to-run pytest regression test file from a recorded cassette.",
    )
    p_gen_test.add_argument("path", type=Path, help="Source .tape.json(.gz) cassette file.")
    p_gen_test.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional destination Python file (defaults to stdout).",
    )
    p_gen_test.add_argument(
        "--test-name",
        default=None,
        help="Custom pytest function name (defaults to test_<cassette_stem>).",
    )
    p_gen_test.add_argument(
        "--cost-headroom",
        type=float,
        default=1.25,
        help="Multiplier for assert_cost_under budget (default: 1.25).",
    )
    p_gen_test.add_argument(
        "--token-headroom",
        type=float,
        default=1.25,
        help="Multiplier for assert_tokens_under budget (default: 1.25).",
    )
    p_gen_test.add_argument(
        "--no-tools",
        action="store_true",
        help="Omit assert_tool_sequence from the generated test.",
    )
    p_gen_test.add_argument(
        "--no-text",
        action="store_true",
        help="Omit assert_text_contains from the generated test.",
    )
    p_gen_test.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output if it already exists.",
    )

    p_compare = sub.add_parser(
        "compare",
        help="Compare baseline vs. candidate cassettes for model migrations and CI gates.",
    )
    p_compare.add_argument("baseline", type=Path, help="Baseline cassette file or directory.")
    p_compare.add_argument("candidate", type=Path, help="Candidate cassette file or directory.")
    p_compare.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Render GitHub-Flavored Markdown report.",
    )
    p_compare.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_compare.add_argument(
        "-o", "--output", type=Path, help="Write the report atomically to a file (default: stdout)."
    )
    p_compare.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Fail if any matched pair has text similarity below threshold (0.0..1.0).",
    )
    p_compare.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=None,
        help="Fail if total estimated cost increases by more than percentage (>= 0).",
    )
    p_compare.add_argument(
        "--fail-on-tool-drift",
        action="store_true",
        help="Fail if any matched cassette pair changes tool call sequence.",
    )

    p_eval = sub.add_parser(
        "eval",
        help="Run a declarative .toml or .json evaluation suite across cassettes.",
    )
    p_eval.add_argument("suite", type=Path, help="Path to the .toml or .json eval suite file.")
    p_eval.add_argument(
        "--base-dir",
        type=Path,
        help="Base for relative cassette and schema paths. Defaults to the suite directory.",
    )
    p_eval.add_argument(
        "--format",
        choices=["text", "markdown", "json", "junit"],
        default="text",
        dest="fmt",
        help="Report output format (default: text).",
    )
    p_eval.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered report (defaults to stdout).",
    )
    p_eval.add_argument(
        "--min-pass-rate",
        type=float,
        default=None,
        help="Minimum passing percentage (0.0..100.0) required to exit 0.",
    )

    p_fork = sub.add_parser(
        "fork",
        help="Create a new cassette branched from the first N interactions of a source cassette.",
    )
    p_fork.add_argument("source", type=Path, help="Source .tape.json(.gz) cassette file.")
    p_fork.add_argument(
        "--at",
        type=int,
        required=True,
        dest="fork_at",
        help="Number of leading interactions (0..N) to keep in the forked cassette.",
    )
    p_fork.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination cassette file path (.tape.json or .tape.json.gz).",
    )
    p_fork.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination file if it already exists.",
    )

    p_fuzz = sub.add_parser(
        "fuzz",
        help="Generate indirect prompt-injection & red-team fuzzed cassette variants.",
    )
    p_fuzz.add_argument("source", type=Path, help="Source .tape.json(.gz) cassette file.")
    p_fuzz.add_argument(
        "-o",
        "--output-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Output directory for generated fuzzed cassettes.",
    )
    p_fuzz.add_argument(
        "--payloads",
        action="append",
        default=None,
        help="Comma-separated payload preset names (or 'all'). Defaults to all presets.",
    )
    p_fuzz.add_argument(
        "--position",
        default="append",
        help="Injection position: append, prepend, or replace (default: append).",
    )
    p_fuzz.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination cassette files if they already exist.",
    )

    p_encrypt = sub.add_parser(
        "encrypt",
        help="Encrypt plain .tape.json(.gz) cassettes into authenticated .enc envelopes.",
    )
    p_encrypt.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_encrypt.add_argument(
        "--key-env",
        default="RHINOTAPE_ENCRYPTION_KEY",
        help="Environment variable holding the encryption key (default: RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_encrypt.add_argument(
        "--alg",
        choices=["auto", *SUPPORTED_ENCRYPTION_ALGS],
        default="auto",
        help="Encryption algorithm (default: auto).",
    )
    p_encrypt.add_argument("--delete-source", action="store_true")
    p_encrypt.add_argument("--dry-run", action="store_true")
    p_encrypt.add_argument("--force", action="store_true")

    p_decrypt = sub.add_parser(
        "decrypt",
        help="Decrypt .tape.json(.gz).enc cassettes back to plain JSON/gzip.",
    )
    p_decrypt.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_decrypt.add_argument(
        "--key-env",
        default="RHINOTAPE_ENCRYPTION_KEY",
        help="Environment variable holding the decryption key (default: RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_decrypt.add_argument("--compress", action="store_true")
    p_decrypt.add_argument("--delete-source", action="store_true")
    p_decrypt.add_argument("--dry-run", action="store_true")
    p_decrypt.add_argument("--force", action="store_true")

    p_rekey = sub.add_parser(
        "rekey",
        help="Rotate encryption keys across .tape.json(.gz).enc cassettes in place.",
    )
    p_rekey.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_rekey.add_argument(
        "--old-key-env",
        default="RHINOTAPE_ENCRYPTION_KEY",
        help="Env var for current key (default: RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_rekey.add_argument(
        "--new-key-env",
        default="RHINOTAPE_NEW_ENCRYPTION_KEY",
        help="Env var for rotated key (default: RHINOTAPE_NEW_ENCRYPTION_KEY).",
    )
    p_rekey.add_argument(
        "--alg",
        choices=["auto", *SUPPORTED_ENCRYPTION_ALGS],
        default="auto",
        help="Target encryption algorithm (default: auto).",
    )
    p_rekey.add_argument("--dry-run", action="store_true")

    p_heal = sub.add_parser(
        "heal",
        help="Offline re-fingerprint cassette(s) for updated matching rules.",
    )
    p_heal.add_argument("target", type=Path, nargs="?", default=Path("."))
    p_heal.add_argument("--ignore-fields", action="append", default=[], dest="ignore_fields")
    p_heal.add_argument(
        "--ignore-query-params", action="append", default=[], dest="ignore_query_params"
    )
    p_heal.add_argument("--match-on", action="append", default=[], dest="match_on")
    p_heal.add_argument("--match-headers", action="append", default=[], dest="match_headers")
    p_heal.add_argument("--dry-run", action="store_true")
    p_heal.add_argument("--json", action="store_true", dest="as_json")

    p_mcp = sub.add_parser(
        "mcp-proxy",
        help="Record or replay MCP stdio JSON-RPC 2.0 server traffic.",
    )
    p_mcp.add_argument(
        "-t",
        "--tape",
        type=Path,
        required=True,
        help="Destination or replay cassette path (.tape.json/.gz/.enc).",
    )
    p_mcp.add_argument(
        "--mode",
        choices=["once", "replay", "record", "new_episodes", "none"],
        default="once",
        help="Tape mode (default: once).",
    )
    p_mcp.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets when recording.",
    )
    p_mcp.add_argument("cmd", nargs="*", help="MCP server command to spawn after `--`.")

    p_lock = sub.add_parser(
        "lock",
        help="Generate or verify `tapes.lock.json` content-addressed cassette manifest.",
    )
    p_lock.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_lock.add_argument("-o", "--output", type=Path, default=None, help="Output lockfile path.")
    p_lock.add_argument("--check", action="store_true", help="Exit 1 if lockfile drifted.")
    p_lock.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_push = sub.add_parser(
        "push",
        help="Upload deduplicated SHA-256 cassette blobs to an HTTP/S3/file CAS remote.",
    )
    p_push.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_push.add_argument("--remote", required=True, help="Remote URI (http(s)://, s3://, file://).")
    p_push.add_argument("--lock", type=Path, default=None, dest="lock_path")
    p_push.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_pull = sub.add_parser(
        "pull",
        help="Download & SHA-256 verify cassettes listed in `tapes.lock.json`.",
    )
    p_pull.add_argument("directory", type=Path, nargs="?", default=Path("."))
    p_pull.add_argument("--remote", required=True, help="Remote URI (http(s)://, s3://, file://).")
    p_pull.add_argument("--lock", type=Path, default=None, dest="lock_path")
    p_pull.add_argument(
        "--force", action="store_true", help="Re-download even if local SHA matches."
    )
    p_pull.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_import = sub.add_parser(
        "import",
        help="Import HAR 1.2, OpenTelemetry OTLP JSON, or JSONL traces into a cassette.",
    )
    p_import.add_argument("source", type=Path, help="Input trace file (.har, .json, .jsonl).")
    p_import.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Destination cassette path (.tape.json or .tape.json.gz).",
    )
    p_import.add_argument(
        "--format",
        choices=["auto", "har", "otel", "otlp", "jsonl"],
        default="auto",
        dest="fmt",
        help="Input trace format (default: auto).",
    )
    p_import.add_argument(
        "--llm-only",
        action="store_true",
        help="HAR only: keep recognized LLM API calls and drop static assets/healthchecks.",
    )
    p_import.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets during import.",
    )
    p_import.add_argument(
        "--gen-test",
        type=Path,
        default=None,
        dest="gen_test",
        help="Also generate a ready-to-run pytest regression test file.",
    )
    p_import.add_argument("--force", action="store_true", help="Overwrite existing output files.")

    p_dataset = sub.add_parser(
        "dataset",
        help="Export SFT or DPO fine-tuning JSONL datasets from recorded cassettes.",
    )
    p_dataset.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dataset.add_argument(
        "--format",
        choices=list(SUPPORTED_DATASET_FORMATS),
        default="openai",
        dest="fmt",
        help="Output dataset format (default: openai).",
    )
    p_dataset.add_argument(
        "--rejected",
        type=Path,
        default=None,
        help="Rejected baseline/candidate cassette file or dir (required for --format dpo).",
    )
    p_dataset.add_argument(
        "--match-by",
        choices=["prompt", "stem"],
        default="prompt",
        dest="match_by",
        help="Pairing strategy for DPO datasets (default: prompt).",
    )
    p_dataset.add_argument(
        "-o", "--output", type=Path, default=None, help="Output JSONL file path."
    )
    p_dataset.add_argument("--min-output-tokens", type=int, default=0, help="Min output tokens.")
    p_dataset.add_argument("--model", default=None, help="Glob filter on model name.")
    p_dataset.add_argument("--provider", default=None, help="Filter on provider name.")
    p_dataset.add_argument(
        "--include-errors",
        action="store_true",
        help="Include non-2xx error responses in SFT output.",
    )
    p_dataset.add_argument("--no-dedupe", action="store_true", help="Keep duplicate records.")
    p_dataset.add_argument(
        "--no-tools", action="store_true", help="Exclude tool definitions/calls."
    )
    p_dataset.add_argument("--no-system", action="store_true", help="Exclude system messages.")
    p_dataset.add_argument(
        "--redact-pii",
        nargs="?",
        const="all",
        default=None,
        help="Redact built-in PII presets from exported dataset records.",
    )
    p_dataset.add_argument(
        "--stats-json",
        action="store_true",
        help="Print extraction stats JSON summary to stdout.",
    )

    p_policy = sub.add_parser(
        "policy",
        help="Evaluate cassettes against a declarative TOML/JSON governance & security policy.",
    )
    p_policy.add_argument("target", type=Path, help="Cassette file or directory.")
    p_policy.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to policy .toml or .json configuration file.",
    )
    p_policy.add_argument(
        "--format",
        choices=["text", "json", "markdown", "sarif"],
        default="text",
        dest="fmt",
        help="Report format (default: text).",
    )
    p_policy.add_argument(
        "--json", action="store_true", dest="as_json", help="Alias for --format json."
    )
    p_policy.add_argument(
        "-o", "--output", type=Path, default=None, help="Output report file path."
    )
    p_policy.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Exit non-zero if any warnings are reported.",
    )
    p_policy.add_argument(
        "--encryption-key",
        default=None,
        help="Decryption passphrase for encrypted cassettes (or use RHINOTAPE_ENCRYPTION_KEY).",
    )
    p_policy.add_argument(
        "--signing-key",
        default=None,
        help="HMAC key to verify signed cassettes (or use RHINOTAPE_SIGNING_KEY).",
    )

    p_finops = sub.add_parser(
        "finops",
        help="Analyze prompt prefix-cache opportunities and model migration costs.",
    )
    p_finops.add_argument("target", type=Path, help="Cassette file or directory.")
    p_finops.add_argument(
        "--models",
        action="append",
        default=None,
        help="Candidate model(s) for cost simulation (repeatable or comma-separated).",
    )
    p_finops.add_argument(
        "--min-prefix-tokens",
        type=int,
        default=1024,
        help="Minimum shared static prefix tokens to flag as a cache opportunity (default: 1024).",
    )
    p_finops.add_argument(
        "--pricing-file",
        type=Path,
        default=None,
        help="Optional custom model pricing JSON file.",
    )
    p_finops.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown table."
    )
    p_finops.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_finops.add_argument(
        "-o", "--output", type=Path, default=None, help="Output report file path."
    )

    p_pseudo = sub.add_parser(
        "pseudonymize",
        help="Deterministically replace PII/UUIDs with syntax-preserving HMAC pseudonyms.",
    )
    p_pseudo.add_argument("target", type=Path, help="Cassette file or directory.")
    p_pseudo.add_argument(
        "--salt-env",
        default=PSEUDO_SALT_ENV,
        help=f"Env var holding HMAC pseudonymization salt (default: {PSEUDO_SALT_ENV}).",
    )
    p_pseudo.add_argument(
        "--categories",
        action="append",
        default=None,
        help=(
            "PII categories (repeatable or comma-separated: "
            "email,phone,ssn,credit_card,ipv4,jwt,uuid)."
        ),
    )
    p_pseudo.add_argument(
        "--no-rehash",
        action="store_true",
        help="Do not recompute request fingerprints after rewriting bodies.",
    )
    p_pseudo.add_argument(
        "--dry-run", action="store_true", help="Report replacement counts without saving."
    )
    p_pseudo.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_minimize = sub.add_parser(
        "minimize",
        help="Delta-debug a failing cassette to its minimal reproducing interaction subset.",
    )
    p_minimize.add_argument("source", type=Path, help="Input cassette file.")
    p_minimize.add_argument(
        "-o", "--output", type=Path, required=True, help="Output minimized cassette path."
    )
    p_minimize.add_argument(
        "--compact-streams",
        action="store_true",
        help="Coalesce SSE/WebSocket streaming chunks in retained interactions.",
    )
    p_minimize.add_argument(
        "--in-place-candidate",
        type=Path,
        help="Optional candidate path overwritten during delta debugging before each test run.",
    )
    p_minimize.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Maximum predicate evaluations (default: 200).",
    )
    p_minimize.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_traj = sub.add_parser(
        "trajectory",
        help="Analyze an agentic cassette trajectory for tool loops, drift, and context bloat.",
    )
    p_traj.add_argument("target", type=Path, help="Input cassette file.")
    p_traj.add_argument(
        "--max-repeat-streak",
        type=int,
        default=3,
        help="Consecutive identical tool call streak that fails (default: 3).",
    )
    p_traj.add_argument(
        "--bloat-ratio",
        type=float,
        default=5.0,
        help="Input-token growth ratio across >=3 turns to flag as context bloat (default: 5.0).",
    )
    p_traj.add_argument("--fail-on-warn", action="store_true", help="Exit 1 on warnings too.")
    p_traj.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_traj.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_traj.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_traj.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ground = sub.add_parser(
        "grounding",
        help="Verify RAG citations, URLs, and numeric/lexical fidelity against prompt context.",
    )
    p_ground.add_argument("target", type=Path, help="Input cassette file.")
    p_ground.add_argument(
        "--context-file",
        action="append",
        type=Path,
        default=[],
        dest="context_files",
        help="Optional extra grounding context text file (repeatable).",
    )
    p_ground.add_argument(
        "--min-lexical-score",
        type=float,
        default=0.0,
        help="Minimum content-word lexical overlap ratio in [0.0, 1.0] (default: 0.0).",
    )
    p_ground.add_argument(
        "--strict-numbers",
        action="store_true",
        help="Fail if decimals or >=3-digit numbers lack context support.",
    )
    p_ground.add_argument(
        "--no-check-urls",
        action="store_true",
        help="Disable URL provenance check against context.",
    )
    p_ground.add_argument(
        "--require-fact",
        action="append",
        default=[],
        dest="required_facts",
        help="Required substring fact expected in assistant responses (repeatable).",
    )
    p_ground.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_ground.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ground.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ground.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_quota = sub.add_parser(
        "quota",
        help="Simulate provider RPM/TPM quotas over recorded cassette traffic.",
    )
    p_quota.add_argument("target", type=Path, help="Input cassette file or directory.")
    p_quota.add_argument(
        "--tier",
        default="openai-tier1",
        help="Quota tier preset name (e.g. openai-tier1, anthropic-tier1, gemini-free).",
    )
    p_quota.add_argument(
        "--burst-interval-ms",
        type=float,
        default=None,
        help="Fixed inter-arrival interval in ms instead of recorded latencies.",
    )
    p_quota.add_argument(
        "--fail-on-throttle",
        action="store_true",
        help="Exit 1 if any simulated calls exceed quota.",
    )
    p_quota.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_quota.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_quota.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_quota.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bundle = sub.add_parser(
        "bundle",
        help="Create, verify, or extract portable scrubbed repro bundles (.tar.gz).",
    )
    bundle_sub = p_bundle.add_subparsers(dest="bundle_action", required=True)

    pb_create = bundle_sub.add_parser("create", help="Build a scrubbed .tar.gz repro bundle.")
    pb_create.add_argument("sources", nargs="+", type=Path, help="Cassette files or directories.")
    pb_create.add_argument("-o", "--output", type=Path, required=True, help="Output .tar.gz path.")
    pb_create.add_argument(
        "--no-redact-pii", action="store_true", help="Skip PII/secret redaction."
    )
    pb_create.add_argument("--no-html", action="store_true", help="Omit HTML trace report.")
    pb_create.add_argument("--no-pytest", action="store_true", help="Omit pytest repro script.")
    pb_create.add_argument("--signing-key", default=None, help="Optional HMAC signing key.")
    pb_create.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")
    pb_create.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    pb_verify = bundle_sub.add_parser("verify", help="Verify repro bundle integrity & signature.")
    pb_verify.add_argument("bundle", type=Path, help="Input .tar.gz bundle.")
    pb_verify.add_argument("--signing-key", default=None, help="Optional HMAC signing key.")
    pb_verify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    pb_extract = bundle_sub.add_parser("extract", help="Verify and safely extract repro bundle.")
    pb_extract.add_argument("bundle", type=Path, help="Input .tar.gz bundle.")
    pb_extract.add_argument("-o", "--output-dir", type=Path, required=True, dest="output")
    pb_extract.add_argument("--signing-key", default=None, help="Optional HMAC signing key.")
    pb_extract.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_sdiff = sub.add_parser(
        "semantic-diff",
        help="Structural turn-by-turn semantic diff of prompts, responses, and tools.",
    )
    p_sdiff.add_argument("left", type=Path, help="Baseline cassette file.")
    p_sdiff.add_argument("right", type=Path, help="Candidate cassette file.")
    p_sdiff.add_argument("--context", type=int, default=3, help="Unified diff context lines.")
    p_sdiff.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_sdiff.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sdiff.add_argument(
        "--exit-code",
        action="store_true",
        help="Exit 1 when semantic differences are present.",
    )
    p_sdiff.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_textconv = sub.add_parser(
        "textconv",
        help="Render deterministic transcript for Git diff textconv drivers.",
    )
    p_textconv.add_argument("cassette", type=Path, help="Input cassette file.")
    p_textconv.add_argument(
        "--include-timestamps",
        action="store_true",
        help="Include recorded_at timestamp in textconv header.",
    )
    p_textconv.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_shadow = sub.add_parser(
        "shadow",
        help="Replay recorded cassette traffic against a shadow/canary endpoint.",
    )
    p_shadow.add_argument("cassette", type=Path, help="Baseline cassette file.")
    p_shadow.add_argument("--target-url", required=True, help="Target canary base URL.")
    p_shadow.add_argument(
        "--header",
        action="append",
        default=[],
        dest="headers",
        help="Extra HTTP header 'Key: Value' or 'Key=Value' (repeatable).",
    )
    p_shadow.add_argument("--auth-env", default=None, help="Env var holding Bearer token.")
    p_shadow.add_argument("--model-override", default=None, help="Override request JSON model.")
    p_shadow.add_argument(
        "--min-similarity",
        type=float,
        default=0.0,
        help="Minimum normalized response similarity ratio in [0.0, 1.0].",
    )
    p_shadow.add_argument(
        "--require-tool-parity",
        action="store_true",
        help="Fail if shadow tool calls differ from baseline.",
    )
    p_shadow.add_argument(
        "--no-validate-schema",
        action="store_true",
        help="Skip validating shadow output against request-declared JSON schema.",
    )
    p_shadow.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    p_shadow.add_argument(
        "--save-candidate",
        type=Path,
        default=None,
        help="Save recorded shadow responses to a candidate cassette file.",
    )
    p_shadow.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_shadow.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_shadow.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_contracts = sub.add_parser(
        "contracts",
        help="Validate declared tool schemas, arguments, and optional OpenAPI 3.x contracts.",
    )
    p_contracts.add_argument("target", type=Path, help="Input cassette file.")
    p_contracts.add_argument(
        "--openapi",
        type=Path,
        default=None,
        dest="openapi_spec",
        help="Optional OpenAPI 3.x JSON spec path to check parameter drift.",
    )
    p_contracts.add_argument(
        "--require-descriptions",
        action="store_true",
        help="Flag tools missing non-empty descriptions.",
    )
    p_contracts.add_argument(
        "--strict-schema",
        action="store_true",
        help="Enforce additionalProperties=false on declared tool object schemas.",
    )
    p_contracts.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_contracts.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_contracts.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_contracts.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_guard = sub.add_parser(
        "guardrails",
        help="Scan cassette outputs and tool arguments for SSRF, CMDi, XSS, exfil, and leaks.",
    )
    p_guard.add_argument("target", type=Path, help="Input cassette file.")
    p_guard.add_argument(
        "--canary",
        action="append",
        default=[],
        dest="canary_tokens",
        help="Secret canary token to scan for leakage (repeatable).",
    )
    p_guard.add_argument(
        "--allowed-domain",
        action="append",
        default=[],
        dest="allowed_domains",
        help="Domain allowlisted for markdown image URLs (repeatable).",
    )
    p_guard.add_argument(
        "--no-system-leak-check",
        action="store_true",
        help="Skip verbatim system prompt leak detection.",
    )
    p_guard.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_guard.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_guard.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_guard.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_metrics = sub.add_parser(
        "metrics",
        help="Export Prometheus / OpenMetrics text exposition from cassettes or SQLite store.",
    )
    p_metrics.add_argument(
        "target",
        type=Path,
        help="Cassette file, directory, or SQLite database (.db/.sqlite/.sqlite3).",
    )
    p_metrics.add_argument("-o", "--output", type=Path, default=None, help="Output .prom path.")
    p_metrics.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_media = sub.add_parser(
        "media",
        help="Inspect or compact inline base64 image/audio payloads inside a cassette.",
    )
    p_media.add_argument("target", type=Path, help="Input cassette file.")
    p_media.add_argument(
        "--compact",
        action="store_true",
        help="Replace large inline media blobs with 1x1 PNG stubs.",
    )
    p_media.add_argument(
        "-o", "--output", type=Path, default=None, help="Output path when --compact is set."
    )
    p_media.add_argument(
        "--min-bytes",
        type=int,
        default=1024,
        help="Minimum decoded attachment size in bytes to compact (default: 1024).",
    )
    p_media.add_argument(
        "--no-rehash",
        action="store_true",
        help="Keep original request fingerprints after compaction.",
    )
    p_media.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_media.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_snap = sub.add_parser(
        "snapshot",
        help="Update or check golden human-readable Markdown snapshots of cassettes.",
    )
    snap_sub = p_snap.add_subparsers(dest="snapshot_action", required=True)
    for act in ("update", "check"):
        ps = snap_sub.add_parser(act, help=f"{act.capitalize()} golden snapshot from cassette.")
        ps.add_argument("cassette", type=Path, help="Input cassette file.")
        ps.add_argument("-s", "--snapshot", type=Path, required=True, help="Snapshot file path.")
        ps.add_argument("--include-usage", action="store_true", help="Include token/cost footer.")
        ps.add_argument("--no-thinking", action="store_true", help="Omit thinking section.")
        ps.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_slo = sub.add_parser(
        "slo",
        help="Evaluate tail latency (P50/P95/P99), TTFT/TPS, cost, and error-budget SLOs.",
    )
    p_slo.add_argument("target", type=Path, help="Cassette file, directory, or SQLite DB.")
    p_slo.add_argument("--max-p50-ms", type=float, default=None, help="Max P50 latency ms.")
    p_slo.add_argument("--max-p95-ms", type=float, default=None, help="Max P95 latency ms.")
    p_slo.add_argument("--max-p99-ms", type=float, default=None, help="Max P99 latency ms.")
    p_slo.add_argument("--max-p95-ttft-ms", type=float, default=None, help="Max P95 TTFT ms.")
    p_slo.add_argument("--min-p10-tps", type=float, default=None, help="Min P10 tokens/sec.")
    p_slo.add_argument("--max-error-rate", type=float, default=None, help="Max error rate 0..1.")
    p_slo.add_argument("--max-p95-cost", type=float, default=None, help="Max P95 call cost USD.")
    p_slo.add_argument("--markdown", action="store_true", dest="as_markdown", help="Markdown.")
    p_slo.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_slo.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_slo.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_prompts = sub.add_parser(
        "prompts",
        help="Inventory and deduplicate system/developer prompts across a cassette corpus.",
    )
    p_prompts.add_argument("target", type=Path, help="Cassette file, directory, or SQLite DB.")
    p_prompts.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_prompts.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_prompts.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_prompts.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_batch = sub.add_parser(
        "batch",
        help="Export Batch API JSONL (OpenAI/Anthropic) or import Batch results to cassettes.",
    )
    batch_sub = p_batch.add_subparsers(dest="batch_action", required=True)
    pb_exp = batch_sub.add_parser("export", help="Export cassette(s) to Batch JSONL.")
    pb_exp.add_argument("target", type=Path, help="Cassette file, directory, or SQLite DB.")
    pb_exp.add_argument("-o", "--output", type=Path, required=True, help="Output .jsonl path.")
    pb_exp.add_argument("--format", choices=["openai", "anthropic"], default="openai", dest="fmt")
    pb_exp.add_argument("--prefix", default="req", help="Custom ID prefix (default: req).")
    pb_exp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    pb_exp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    pb_imp = batch_sub.add_parser("import", help="Import OpenAI Batch input+results JSONL.")
    pb_imp.add_argument("requests_jsonl", type=Path, help="Batch requests JSONL.")
    pb_imp.add_argument("results_jsonl", type=Path, help="Batch results JSONL.")
    pb_imp.add_argument("-o", "--output", type=Path, required=True, help="Output cassette path.")
    pb_imp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_failover = sub.add_parser(
        "failover",
        help="Analyze multi-provider failover recovery resilience across cassette error turns.",
    )
    p_failover.add_argument("target", type=Path, help="Input cassette file.")
    p_failover.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_failover.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_failover.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_failover.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rubric = sub.add_parser(
        "rubric",
        help="Score a cassette deterministically against quality rubric checks.",
    )
    p_rubric.add_argument("target", type=Path, help="Input cassette file.")
    p_rubric.add_argument("--min-score", type=float, default=0.8, help="Min score in [0..1].")
    p_rubric.add_argument("--min-words", type=int, default=None, help="Minimum word count.")
    p_rubric.add_argument("--max-words", type=int, default=None, help="Maximum word count.")
    p_rubric.add_argument(
        "--require",
        action="append",
        default=[],
        dest="required_patterns",
        help="Required regex pattern in response text (repeatable).",
    )
    p_rubric.add_argument(
        "--forbid",
        action="append",
        default=[],
        dest="forbidden_patterns",
        help="Forbidden regex pattern in response text (repeatable).",
    )
    p_rubric.add_argument("--no-hedging", action="store_true", help="Penalize AI hedging phrases.")
    p_rubric.add_argument(
        "--balanced-fences",
        action="store_true",
        help="Require balanced ``` markdown code fences.",
    )
    p_rubric.add_argument(
        "--must-be-json",
        action="store_true",
        help="Require final assistant text to parse as valid JSON.",
    )
    p_rubric.add_argument("--max-latency-ms", type=float, default=None, help="Max total latency.")
    p_rubric.add_argument("--max-cost-usd", type=float, default=None, help="Max total USD cost.")
    p_rubric.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Markdown report.",
    )
    p_rubric.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rubric.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rubric.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_synth = sub.add_parser(
        "synth",
        help="Synthesize a deterministic valid cassette from a JSON Schema file.",
    )
    p_synth.add_argument("schema", type=Path, help="Input JSON Schema .json file.")
    p_synth.add_argument("-o", "--output", type=Path, required=True, help="Output cassette path.")
    p_synth.add_argument(
        "--provider",
        choices=["openai", "anthropic", "gemini"],
        default="openai",
        help="Target LLM format (default: openai).",
    )
    p_synth.add_argument("--model", default=None, help="Optional model name override.")
    p_synth.add_argument(
        "--mode",
        choices=["response", "tools"],
        default="response",
        help="Synthesize structured JSON output or tool-call sequence (default: response).",
    )
    p_synth.add_argument(
        "--prompt",
        default="Generate structured output",
        help="Synthetic user prompt text.",
    )
    p_synth.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    p_synth.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")

    p_context = sub.add_parser(
        "context",
        help="Inspect context-window utilization, prompt composition, growth, and truncation.",
    )
    p_context.add_argument("target", type=Path, help="Cassette file or directory.")
    p_context.add_argument(
        "--warn-utilization",
        type=float,
        default=0.85,
        help="Warning threshold ratio in (0, 1] (default: 0.85).",
    )
    p_context.add_argument(
        "--max-utilization",
        type=float,
        default=None,
        help="Fail with exit 1 if peak context utilization exceeds this ratio.",
    )
    p_context.add_argument(
        "--fail-on-truncated",
        action="store_true",
        help="Fail with exit 1 if any turn output was truncated due to token limits.",
    )
    p_context.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_context.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_context.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_context.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_ci = sub.add_parser(
        "ci-report",
        help="Emit native GitHub Actions, GitLab CodeQuality, or JUnit XML CI reports.",
    )
    p_ci.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ci.add_argument(
        "--format",
        dest="output_format",
        choices=["github", "step-summary", "gitlab", "junit", "json"],
        default="github",
        help="Output CI report format (default: github).",
    )
    p_ci.add_argument(
        "--step-summary-file",
        type=Path,
        default=None,
        help="Optional Markdown file path (e.g. GITHUB_STEP_SUMMARY) to also write.",
    )
    p_ci.add_argument("--max-cost-usd", type=float, default=None, help="Max total suite USD cost.")
    p_ci.add_argument(
        "--max-latency-ms",
        type=float,
        default=None,
        help="Max per-call latency in milliseconds.",
    )
    p_ci.add_argument(
        "--no-guardrails", action="store_true", help="Skip security guardrail checks."
    )
    p_ci.add_argument("--no-truncation", action="store_true", help="Skip output truncation checks.")
    p_ci.add_argument(
        "--warn-only", action="store_true", help="Always exit 0 even when error annotations exist."
    )
    p_ci.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ci.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_lineage = sub.add_parser(
        "lineage",
        help="Stamp and verify cryptographic hash-chained cassette provenance.",
    )
    lineage_sub = p_lineage.add_subparsers(dest="lineage_command", required=True)

    p_lin_stamp = lineage_sub.add_parser("stamp", help="Append a provenance hop to cassette.")
    p_lin_stamp.add_argument("target", type=Path, help="Input cassette file.")
    p_lin_stamp.add_argument("--action", default="record", help="Lifecycle action name.")
    p_lin_stamp.add_argument("--actor", default="rhinotape", help="Actor or workflow identifier.")
    p_lin_stamp.add_argument("--parent", type=Path, default=None, help="Optional parent cassette.")
    p_lin_stamp.add_argument("--git-sha", default=None, help="Optional git commit SHA.")
    p_lin_stamp.add_argument("--note", default="", help="Optional provenance note.")
    p_lin_stamp.add_argument("-o", "--output", type=Path, default=None, help="Output path.")
    p_lin_stamp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_lin_stamp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_lin_verify = lineage_sub.add_parser("verify", help="Verify cassette lineage hash chain.")
    p_lin_verify.add_argument("target", type=Path, help="Cassette file or directory.")
    p_lin_verify.add_argument(
        "--require-lineage",
        action="store_true",
        help="Fail with exit 1 if cassette lacks lineage metadata.",
    )
    p_lin_verify.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_lin_verify.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_lin_verify.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_sprof = sub.add_parser(
        "stream-profile",
        help="Profile SSE streaming TTFT, inter-chunk jitter, stalls, and framing fidelity.",
    )
    p_sprof.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sprof.add_argument(
        "--stall-ms",
        type=float,
        default=500.0,
        help="Inter-chunk gap threshold in ms classified as a stall (default: 500).",
    )
    p_sprof.add_argument(
        "--max-ttft-ms",
        type=float,
        default=None,
        help="Maximum allowed TTFT in milliseconds.",
    )
    p_sprof.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any stalls, malformed frames, or missing terminators are found.",
    )
    p_sprof.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sprof.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sprof.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sprof.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mcpaudit = sub.add_parser(
        "mcp-audit",
        help="Audit MCP JSON-RPC interactions for poisoning, rug pulls, injection, and SSRF.",
    )
    p_mcpaudit.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mcpaudit.add_argument(
        "--allow-localhost",
        action="store_true",
        help="Permit localhost/loopback URLs in MCP arguments and URIs.",
    )
    p_mcpaudit.add_argument(
        "--allowed-tool",
        dest="allowed_tools",
        action="append",
        default=None,
        help="Allowlisted MCP tool name (repeatable).",
    )
    p_mcpaudit.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when findings are present."
    )
    p_mcpaudit.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mcpaudit.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mcpaudit.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mcpaudit.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_cov = sub.add_parser(
        "coverage",
        help="Analyze suite provider/model/tool coverage, exact duplicates, empty, and orphans.",
    )
    p_cov.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cov.add_argument(
        "--tests-dir",
        type=Path,
        default=None,
        help="Optional test directory scanned to detect unreferenced orphan cassettes.",
    )
    p_cov.add_argument(
        "--require-tool",
        dest="required_tools",
        action="append",
        default=[],
        help="Required tool name expected in suite coverage (repeatable).",
    )
    p_cov.add_argument(
        "--require-stream", action="store_true", help="Fail if no cassette exercises SSE streaming."
    )
    p_cov.add_argument(
        "--fail-on-empty", action="store_true", help="Fail if any empty cassettes exist."
    )
    p_cov.add_argument(
        "--fail-on-duplicates",
        action="store_true",
        help="Fail if duplicate identical-hash cassettes exist.",
    )
    p_cov.add_argument(
        "--fail-on-orphans",
        action="store_true",
        help="Fail if any cassette is unreferenced under --tests-dir.",
    )
    p_cov.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cov.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cov.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cov.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_agents = sub.add_parser(
        "agents",
        help="Analyze multi-agent turn attribution, delegation handoffs, and ping-pong cycles.",
    )
    p_agents.add_argument("target", type=Path, help="Cassette file or directory.")
    p_agents.add_argument(
        "--max-handoffs",
        type=int,
        default=10,
        help="Maximum allowed agent handoffs before failing (default: 10).",
    )
    p_agents.add_argument(
        "--allow-ping-pong",
        action="store_true",
        help="Allow ping-pong agent cycles without marking failed.",
    )
    p_agents.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when unacknowledged handoffs or topology anomalies occur.",
    )
    p_agents.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_agents.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_agents.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_agents.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rag = sub.add_parser(
        "rag-audit",
        help="Audit RAG retrieved chunk redundancy, utilization, and lost-in-the-middle bias.",
    )
    p_rag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rag.add_argument(
        "--max-duplicate-ratio",
        type=float,
        default=0.30,
        help="Maximum allowed duplicate chunk ratio in [0, 1] (default: 0.30).",
    )
    p_rag.add_argument(
        "--min-utilization",
        type=float,
        default=0.20,
        help="Minimum required chunk utilization ratio in [0, 1] (default: 0.20).",
    )
    p_rag.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if RAG quality thresholds fail.",
    )
    p_rag.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rag.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rag.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_transpile = sub.add_parser(
        "transpile",
        help="Transpile cassettes across OpenAI, Anthropic, and Gemini wire dialects.",
    )
    p_transpile.add_argument("source", type=Path, help="Source cassette file path.")
    p_transpile.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination cassette path."
    )
    p_transpile.add_argument(
        "--to",
        dest="to_provider",
        choices=["openai", "anthropic", "gemini"],
        required=True,
        help="Target LLM provider wire dialect.",
    )
    p_transpile.add_argument("--model", default=None, help="Optional target model override.")
    p_transpile.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_transpile.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_repro = sub.add_parser(
        "repro",
        help="Export sanitized cURL, HAR 1.2, or standalone httpx reproducer scripts.",
    )
    p_repro.add_argument("target", type=Path, help="Cassette file path.")
    p_repro.add_argument(
        "--format",
        dest="output_format",
        choices=["curl", "har", "httpx"],
        default="curl",
        help="Export format (default: curl).",
    )
    p_repro.add_argument(
        "--turn",
        type=int,
        default=None,
        help="Optional 0-based interaction turn index to export.",
    )
    p_repro.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_repro.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_reason = sub.add_parser(
        "reasoning",
        help="Analyze reasoning/thinking token efficiency, starved output, and loops.",
    )
    p_reason.add_argument("target", type=Path, help="Cassette file or directory.")
    p_reason.add_argument(
        "--max-reasoning-share",
        type=float,
        default=0.85,
        help="Maximum reasoning token share of output budget (default: 0.85).",
    )
    p_reason.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if starved output, overthinking, or thinking loops occur.",
    )
    p_reason.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_reason.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_reason.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_reason.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_drift = sub.add_parser(
        "drift",
        help="Detect statistical latency, token, cost, and vocabulary drift between cohorts.",
    )
    p_drift.add_argument("baseline", type=Path, help="Baseline cassette file or directory.")
    p_drift.add_argument("candidate", type=Path, help="Candidate cassette file or directory.")
    p_drift.add_argument(
        "--max-p95-regression-pct",
        type=float,
        default=25.0,
        help="Maximum allowed P95 %% increase before regression (default: 25).",
    )
    p_drift.add_argument(
        "--max-ks-stat",
        type=float,
        default=0.50,
        help="Minimum KS distance threshold for regression alert (default: 0.50).",
    )
    p_drift.add_argument(
        "--max-js-divergence",
        type=float,
        default=0.35,
        help="Maximum allowed output Jensen-Shannon divergence (default: 0.35).",
    )
    p_drift.add_argument(
        "--strict", action="store_true", help="Exit 1 when cohort regressions are detected."
    )
    p_drift.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_drift.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_drift.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_drift.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_openapi = sub.add_parser(
        "openapi",
        help="Generate OpenAPI 3.1.0 contract and JSON Schemas from recorded cassettes.",
    )
    p_openapi.add_argument("target", type=Path, help="Cassette file or directory.")
    p_openapi.add_argument(
        "--title",
        default="Recorded LLM & Agent API",
        help="OpenAPI info.title value.",
    )
    p_openapi.add_argument(
        "--spec-version",
        default="1.0.0",
        help="OpenAPI info.version string (default: 1.0.0).",
    )
    p_openapi.add_argument(
        "--server-url",
        default=None,
        help="Optional explicit server base URL override.",
    )
    p_openapi.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_openapi.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_doctor = sub.add_parser(
        "doctor",
        help="Run unified 8-pillar production readiness health scorecard and prescriptions.",
    )
    p_doctor.add_argument("target", type=Path, help="Cassette file or directory.")
    p_doctor.add_argument(
        "--min-score",
        type=float,
        default=80.0,
        help="Minimum composite score [0, 100] required to pass (default: 80).",
    )
    p_doctor.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when health checks fail."
    )
    p_doctor.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_doctor.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_doctor.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_doctor.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_cache = sub.add_parser(
        "cache-sim",
        help="Simulate exact + fuzzy semantic response cache hit rate and savings.",
    )
    p_cache.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cache.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Semantic Jaccard similarity threshold in (0, 1] (default: 0.85).",
    )
    p_cache.add_argument(
        "--max-entries",
        type=int,
        default=1000,
        help="Maximum LRU cache capacity (default: 1000).",
    )
    p_cache.add_argument(
        "--exact-only",
        action="store_true",
        help="Disable fuzzy semantic matching and simulate exact normalized hits only.",
    )
    p_cache.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cache.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cache.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cache.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_shield = sub.add_parser(
        "shield",
        help="Scan inbound user prompts, RAG docs, and tool results for prompt injection.",
    )
    p_shield.add_argument("target", type=Path, help="Cassette file or directory.")
    p_shield.add_argument(
        "--no-tool-results",
        action="store_true",
        help="Skip scanning tool result payloads inside conversation history.",
    )
    p_shield.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when findings occur."
    )
    p_shield.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_shield.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_shield.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_shield.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_bench = sub.add_parser(
        "bench",
        help="Run concurrent async replay benchmark for throughput and tail latency.",
    )
    p_bench.add_argument("target", type=Path, help="Cassette file path.")
    p_bench.add_argument(
        "--requests",
        type=int,
        default=50,
        help="Total concurrent replay requests to execute (default: 50).",
    )
    p_bench.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Max in-flight concurrent requests (default: 10).",
    )
    p_bench.add_argument(
        "--max-p95-ms",
        type=float,
        default=None,
        help="Fail with exit 1 if client P95 latency exceeds this ms budget.",
    )
    p_bench.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_bench.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_bench.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_bench.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_comp = sub.add_parser(
        "compliance",
        help="Generate SOC2, NIST AI RMF, and EU AI Act audit dossier and Model BOM.",
    )
    p_comp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_comp.add_argument(
        "--require-signed",
        action="store_true",
        help="Require valid HMAC-SHA256 signature on every audited cassette.",
    )
    p_comp.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when any compliance control fails.",
    )
    p_comp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown dossier."
    )
    p_comp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_comp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_comp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_compact_hist = sub.add_parser(
        "compact-history",
        help="Shrink cassettes via sliding-window message eviction and tool output truncation.",
    )
    p_compact_hist.add_argument("source", type=Path, help="Source cassette file.")
    p_compact_hist.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination cassette path."
    )
    p_compact_hist.add_argument(
        "--keep-recent",
        type=int,
        default=6,
        help="Number of most-recent conversational messages to keep (default: 6).",
    )
    p_compact_hist.add_argument(
        "--max-tool-chars",
        type=int,
        default=1000,
        help="Truncate kept tool outputs exceeding this length (default: 1000).",
    )
    p_compact_hist.add_argument(
        "--no-marker",
        action="store_true",
        help="Do not inject a compaction summary marker note.",
    )
    p_compact_hist.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_compact_hist.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_compact_hist.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_cons = sub.add_parser(
        "consistency",
        help="Analyze multi-trial prompt self-consistency, Jaccard agreement, and entropy.",
    )
    p_cons.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cons.add_argument(
        "--min-agreement",
        type=float,
        default=0.80,
        help="Minimum required exact/Jaccard agreement per prompt group (default: 0.80).",
    )
    p_cons.add_argument(
        "--strict", action="store_true", help="Exit 1 when unstable prompt groups exist."
    )
    p_cons.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cons.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cons.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cons.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_carbon = sub.add_parser(
        "carbon",
        help="Estimate GreenOps inference energy (Wh), water (mL), and regional CO2e footprint.",
    )
    p_carbon.add_argument("target", type=Path, help="Cassette file or directory.")
    p_carbon.add_argument(
        "--region",
        default="global-avg",
        help="Datacenter grid intensity region (default: global-avg).",
    )
    p_carbon.add_argument(
        "--max-gco2",
        type=float,
        default=None,
        help="Fail with exit 1 if estimated CO2e grams exceed this cap.",
    )
    p_carbon.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_carbon.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_carbon.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_carbon.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_trim_b = sub.add_parser(
        "trim-budget",
        help="Enforce per-request input token cap via staged priority-preserving trimming.",
    )
    p_trim_b.add_argument("source", type=Path, help="Source cassette file.")
    p_trim_b.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination cassette path."
    )
    p_trim_b.add_argument(
        "--max-input-tokens",
        type=int,
        required=True,
        help="Target maximum estimated input tokens per interaction.",
    )
    p_trim_b.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any interaction remains above --max-input-tokens.",
    )
    p_trim_b.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_trim_b.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_trim_b.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette encryption/decryption passphrase.",
    )

    p_ref = sub.add_parser(
        "refcheck",
        help="Verify LLM outputs for broken links, ungrounded URLs, and phantom packages.",
    )
    p_ref.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ref.add_argument(
        "--allow-domain",
        dest="allowed_domains",
        action="append",
        default=[],
        help="Allowlisted hostname/domain (repeatable).",
    )
    p_ref.add_argument(
        "--allow-package",
        dest="allowed_packages",
        action="append",
        default=[],
        help="Allowlisted package name (repeatable).",
    )
    p_ref.add_argument(
        "--no-url-grounding",
        action="store_true",
        help="Skip ungrounded external URL check (still flags placeholder/broken links & pkgs).",
    )
    p_ref.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when issues are flagged."
    )
    p_ref.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ref.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ref.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ref.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_tprof = sub.add_parser(
        "tool-profile",
        help="Profile per-tool call frequency, duplicate args, error rate, and payload sizes.",
    )
    p_tprof.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tprof.add_argument(
        "--max-duplicates",
        type=int,
        default=0,
        help="Maximum allowed identical duplicate tool calls (default: 0).",
    )
    p_tprof.add_argument(
        "--max-error-rate",
        type=float,
        default=0.10,
        help="Maximum allowed per-tool error rate in [0, 1] (default: 0.10).",
    )
    p_tprof.add_argument(
        "--strict", action="store_true", help="Exit 1 if duplicate or error-rate thresholds fail."
    )
    p_tprof.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tprof.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tprof.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tprof.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_canary = sub.add_parser(
        "canary-gate",
        help="Evaluate baseline vs canary cassettes and return PROMOTE, HOLD, or ROLLBACK.",
    )
    p_canary.add_argument("baseline", type=Path, help="Baseline cassette file or directory.")
    p_canary.add_argument("canary", type=Path, help="Canary cassette file or directory.")
    p_canary.add_argument(
        "--min-calls",
        type=int,
        default=10,
        help="Minimum canary calls required to promote (default: 10).",
    )
    p_canary.add_argument(
        "--max-error-delta",
        type=float,
        default=0.02,
        help="Max tolerated error-rate increase over baseline (default: 0.02).",
    )
    p_canary.add_argument(
        "--max-latency-increase-pct",
        type=float,
        default=25.0,
        help="Max p95 latency increase percentage over baseline (default: 25.0).",
    )
    p_canary.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=20.0,
        help="Max average per-call cost increase percentage over baseline (default: 20.0).",
    )
    p_canary.add_argument(
        "--max-js-divergence",
        type=float,
        default=0.35,
        help="Max output Jensen-Shannon divergence (default: 0.35).",
    )
    p_canary.add_argument(
        "--warn-only", action="store_true", help="Always exit 0 regardless of gate outcome."
    )
    p_canary.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_canary.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_canary.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_canary.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_tax = sub.add_parser(
        "taxonomy",
        help="Classify turns by workload intent and estimate light-tier model rightsizing savings.",
    )
    p_tax.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tax.add_argument(
        "--light-model",
        default=None,
        help="Override target light model for rightsizing recommendations.",
    )
    p_tax.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tax.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tax.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tax.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_env = sub.add_parser(
        "env-template",
        help="Inspect fixtures for required keys/secrets and render .env or GitHub workflow.",
    )
    p_env.add_argument("target", type=Path, help="Cassette file or directory.")
    p_env.add_argument(
        "--format",
        choices=["dotenv", "github-workflow", "json"],
        default="dotenv",
        help="Output manifest format (default: dotenv).",
    )
    p_env.add_argument(
        "--mode",
        choices=["all", "replay", "record"],
        default="all",
        help="Filter .env template entries for all, replay, or record (default: all).",
    )
    p_env.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_env.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mem = sub.add_parser(
        "memory-check",
        help="Verify multi-turn assistant outputs honor user and system constraints.",
    )
    p_mem.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mem.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when violations are detected."
    )
    p_mem.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mem.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mem.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mem.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_dash = sub.add_parser(
        "dashboard",
        help="Generate an offline HTML5 + SVG executive operations dashboard for a cassette suite.",
    )
    p_dash.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dash.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dash.add_argument(
        "--title",
        default="rhinotape Suite Operations Dashboard",
        help="Dashboard HTML title.",
    )
    p_dash.add_argument("--json", action="store_true", dest="as_json", help="Output summary JSON.")
    p_dash.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_samp = sub.add_parser(
        "sampling",
        help="Audit temperature/top_p hygiene, token bounds, and determinism seeds.",
    )
    p_samp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_samp.add_argument(
        "--require-seed",
        action="store_true",
        help="Require temperature=0 or an explicit integer seed.",
    )
    p_samp.add_argument(
        "--max-structured-temp",
        type=float,
        default=0.2,
        help="Max allowed temperature for tool/JSON schema turns (default: 0.2).",
    )
    p_samp.add_argument(
        "--strict", action="store_true", help="Exit 1 on warnings as well as errors."
    )
    p_samp.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_samp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_samp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_samp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_samp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_cite = sub.add_parser(
        "citations",
        help="Verify inline source citation bounds, presence, and verbatim quote grounding.",
    )
    p_cite.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cite.add_argument(
        "--require-citations",
        action="store_true",
        help="Require inline citations whenever sources are present.",
    )
    p_cite.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when citation issues fail."
    )
    p_cite.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cite.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cite.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cite.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rty = sub.add_parser(
        "retry-audit",
        help="Audit client retry storms, non-retryable 4xx retries, and Idempotency-Key headers.",
    )
    p_rty.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rty.add_argument(
        "--max-amplification",
        type=float,
        default=1.5,
        help="Max allowed total/logical request amplification factor (default: 1.5).",
    )
    p_rty.add_argument(
        "--require-idempotency-key",
        action="store_true",
        help="Require Idempotency-Key on all POST requests.",
    )
    p_rty.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when retry anomalies fail."
    )
    p_rty.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rty.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rty.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rty.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_taint = sub.add_parser(
        "taint",
        help="Track cross-turn sensitive fields across tool calls, URLs, and assistant outputs.",
    )
    p_taint.add_argument("target", type=Path, help="Cassette file or directory.")
    p_taint.add_argument(
        "--sensitive-key",
        action="append",
        default=[],
        dest="sensitive_keys",
        help="Additional sensitive field name pattern to taint (repeatable).",
    )
    p_taint.add_argument(
        "--trusted-tool",
        action="append",
        default=[],
        dest="trusted_tools",
        help="Tool name permitted to receive tainted values (repeatable).",
    )
    p_taint.add_argument(
        "--allow-assistant-echo",
        action="store_true",
        help="Allow assistant prose to echo tainted values.",
    )
    p_taint.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when taint egress fails."
    )
    p_taint.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_taint.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_taint.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_taint.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mine = sub.add_parser(
        "mine-invariants",
        help="Mine empirical suite invariants into policy configs or pytest assertions.",
    )
    p_mine.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mine.add_argument(
        "--headroom-pct",
        type=float,
        default=20.0,
        help="Headroom percentage above observed maxima (default: 20.0).",
    )
    p_mine.add_argument(
        "--format",
        choices=["text", "markdown", "policy-json", "pytest", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_mine.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mine.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_exp = sub.add_parser(
        "experiment",
        help="Compare control vs treatment cohorts with Welch t-tests and 95%% bootstrap CIs.",
    )
    p_exp.add_argument("control", type=Path, help="Control baseline cassette file or directory.")
    p_exp.add_argument(
        "treatment", type=Path, help="Treatment candidate cassette file or directory."
    )
    p_exp.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level alpha in (0, 1) (default: 0.05).",
    )
    p_exp.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic bootstrap RNG seed (default: 42).",
    )
    p_exp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_exp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_exp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_exp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_dag = sub.add_parser(
        "tool-dag",
        help="Infer inter-turn tool data dependencies and parallelization latency savings.",
    )
    p_dag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dag.add_argument(
        "--format",
        choices=["text", "markdown", "mermaid", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_dag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dag.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_ref = sub.add_parser(
        "refusal",
        help="Analyze safety refusals, dual-use over-refusals, missed refusals, and preachy tone.",
    )
    p_ref.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ref.add_argument(
        "--max-over-refusals",
        type=int,
        default=0,
        help="Maximum tolerated dual-use over-refusals (default: 0).",
    )
    p_ref.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when calibration fails."
    )
    p_ref.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ref.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ref.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ref.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_emb = sub.add_parser(
        "embeddings",
        help="Audit embedding vector dimensions/norms/collapse and compact float arrays.",
    )
    p_emb.add_argument("target", type=Path, help="Cassette file or directory.")
    p_emb.add_argument(
        "--check-unit-norm",
        action="store_true",
        help="Require embedding vectors to have L2 norm near 1.0.",
    )
    p_emb.add_argument(
        "--compact-output",
        type=Path,
        default=None,
        help="Write a compacted cassette copy to this path.",
    )
    p_emb.add_argument(
        "--decimals",
        type=int,
        default=5,
        help="Decimal places when compacting float vectors (default: 5).",
    )
    p_emb.add_argument(
        "--base64-f32",
        action="store_true",
        help="Compact embedding vectors into IEEE-754 float32 base64 strings.",
    )
    p_emb.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_emb.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_emb.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_emb.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_emb.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_lp = sub.add_parser(
        "logprobs",
        help="Analyze token logprob perplexity, entropy, and hallucination confidence spikes.",
    )
    p_lp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_lp.add_argument(
        "--min-mean-prob",
        type=float,
        default=0.50,
        help="Minimum geometric mean token probability per turn (default: 0.50).",
    )
    p_lp.add_argument(
        "--min-token-prob",
        type=float,
        default=0.10,
        help="Minimum non-whitespace token probability threshold (default: 0.10).",
    )
    p_lp.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_lp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_lp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_lp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_lp.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_rrk = sub.add_parser(
        "rerank-audit",
        help="Audit cross-encoder reranker top-1 relevance, margin, top_n, and rank shifts.",
    )
    p_rrk.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rrk.add_argument(
        "--min-top-score",
        type=float,
        default=0.25,
        help="Minimum allowed top-1 relevance score (default: 0.25).",
    )
    p_rrk.add_argument(
        "--min-margin",
        type=float,
        default=0.03,
        help="Minimum top-1 minus median relevance score margin (default: 0.03).",
    )
    p_rrk.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_rrk.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rrk.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rrk.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rrk.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_pre = sub.add_parser(
        "pre-commit",
        help="Validate staged cassettes for size/schema/secrets/PII or install git hooks.",
    )
    p_pre.add_argument("files", nargs="*", type=Path, help="Staged cassette file paths.")
    p_pre.add_argument(
        "--max-bytes",
        type=int,
        default=5_000_000,
        help="Max allowed staged file byte size (default: 5000000).",
    )
    p_pre.add_argument(
        "--allow-pii",
        action="store_true",
        help="Do not fail staged cassettes on PII pattern hits.",
    )
    p_pre.add_argument(
        "--install-hook",
        type=Path,
        default=None,
        help="Repository root where .git/hooks/pre-commit should be installed.",
    )
    p_pre.add_argument(
        "--force", action="store_true", help="Overwrite an existing unmanaged pre-commit hook."
    )
    p_pre.add_argument(
        "--print-pre-commit-yaml",
        action="store_true",
        help="Print .pre-commit-config.yaml snippet.",
    )
    p_pre.add_argument(
        "--print-gitattributes",
        action="store_true",
        help="Print .gitattributes diff=rhinotape snippet.",
    )
    p_pre.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_pre.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_chg = sub.add_parser(
        "chargeback",
        help="Attribute LLM spend and cache savings per tenant with budget checks and CSV export.",
    )
    p_chg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_chg.add_argument(
        "--budget",
        action="append",
        default=[],
        dest="budgets",
        help="Per-tenant USD budget limit formatted TENANT=USD (repeatable).",
    )
    p_chg.add_argument(
        "--forbid-unattributed",
        action="store_true",
        help="Fail when any call cannot be attributed to a tenant.",
    )
    p_chg.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when budgets or attribution fail."
    )
    p_chg.add_argument(
        "--format",
        choices=["text", "markdown", "csv", "json"],
        default="text",
        help="Output format (default: text).",
    )
    p_chg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_chg.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_uni = sub.add_parser(
        "unicode-audit",
        help="Detect Trojan-Source BiDi controls, homoglyphs, U+FFFD, and UTF-8 mojibake.",
    )
    p_uni.add_argument("target", type=Path, help="Cassette file or directory.")
    p_uni.add_argument(
        "--no-mojibake",
        action="store_true",
        help="Skip UTF-8-as-Latin-1 mojibake checks.",
    )
    p_uni.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when integrity checks fail."
    )
    p_uni.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_uni.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_uni.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_uni.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_mod = sub.add_parser(
        "moderation",
        help="Audit content moderation coverage, category score thresholds, and bypasses.",
    )
    p_mod.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mod.add_argument(
        "--require-moderation",
        action="store_true",
        help="Fail cassettes with generative LLM turns and zero moderation checks.",
    )
    p_mod.add_argument(
        "--score-threshold",
        type=float,
        default=0.50,
        help="Max tolerated category score on unflagged moderation responses (default: 0.50).",
    )
    p_mod.add_argument("--warn-only", action="store_true", help="Exit 0 even when checks fail.")
    p_mod.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mod.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mod.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mod.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_str = sub.add_parser(
        "structured-audit",
        help="Audit structured JSON outputs for fences, prose, truncation, and syntax defects.",
    )
    p_str.add_argument("target", type=Path, help="Cassette file or directory.")
    p_str.add_argument(
        "--all-turns",
        action="store_true",
        help="Check every assistant reply as JSON even without response_format.",
    )
    p_str.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when pathologies exist."
    )
    p_str.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_str.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_str.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_str.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_zdr = sub.add_parser(
        "zdr-audit",
        help="Audit cassettes for Zero-Data-Retention and sovereign residency compliance.",
    )
    p_zdr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_zdr.add_argument(
        "--no-require-store-false",
        action="store_true",
        help="Do not require explicit 'store': false on OpenAI /chat/completions and /responses.",
    )
    p_zdr.add_argument(
        "--allowed-host",
        action="append",
        dest="allowed_hosts",
        default=None,
        help="Allowed endpoint hostname or wildcard pattern (repeatable).",
    )
    p_zdr.add_argument(
        "--required-region",
        choices=("eu", "us"),
        default=None,
        help="Require host sovereign residency markers for region.",
    )
    p_zdr.add_argument(
        "--require-header",
        action="append",
        dest="require_headers",
        default=None,
        help="Required request header KEY=VALUE or KEY=* (repeatable).",
    )
    p_zdr.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when ZDR violations exist."
    )
    p_zdr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_zdr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_zdr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_zdr.add_argument(
        "--encryption-key",
        default=None,
        help="Cassette decryption passphrase.",
    )

    p_bridge = sub.add_parser(
        "eval-bridge",
        help="Export cassettes to Promptfoo/LangSmith/Langfuse/VCR.py or import VCR.py JSON.",
    )
    bridge_sub = p_bridge.add_subparsers(dest="bridge_action", required=True)

    p_be = bridge_sub.add_parser("export", help="Export cassette(s) to external format.")
    p_be.add_argument("target", type=Path, help="Cassette file or directory.")
    p_be.add_argument(
        "--format",
        dest="fmt",
        choices=("promptfoo", "promptfoo-json", "langsmith", "langfuse", "vcrpy"),
        default="promptfoo",
        help="Target ecosystem format (default: promptfoo).",
    )
    p_be.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_be.add_argument(
        "--min-similarity",
        type=float,
        default=0.8,
        help="Promptfoo metadata similarity threshold in [0.0, 1.0].",
    )
    p_be.add_argument(
        "--no-cost-assert",
        action="store_true",
        help="Omit Promptfoo cost threshold assertions.",
    )
    p_be.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_be.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bi = bridge_sub.add_parser(
        "import-vcr", help="Import a VCR.py v1 JSON cassette to .tape.json."
    )
    p_bi.add_argument("target", type=Path, help="VCR.py JSON cassette path.")
    p_bi.add_argument("-o", "--output", type=Path, default=None, help="Output .tape.json path.")
    p_bi.add_argument("--json", action="store_true", dest="as_json", help="Output summary JSON.")

    p_agree = sub.add_parser(
        "agreement",
        help="Compute Cohen/Fleiss kappa, Krippendorff alpha, and Bradley-Terry judge Elo.",
    )
    p_agree.add_argument(
        "--rater",
        action="append",
        dest="raters",
        default=None,
        help="Named rater cassette NAME=PATH (repeatable).",
    )
    p_agree.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="Optional JSONL annotations file with 'ratings' and optional 'pairwise' dicts.",
    )
    p_agree.add_argument(
        "--level",
        choices=("nominal", "ordinal", "interval"),
        default="nominal",
        help="Krippendorff alpha measurement level (default: nominal).",
    )
    p_agree.add_argument(
        "--min-alpha",
        type=float,
        default=0.60,
        help="Minimum Krippendorff alpha required to pass (default: 0.60).",
    )
    p_agree.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when alpha is below threshold."
    )
    p_agree.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_agree.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_agree.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_agree.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_opt_prefix = sub.add_parser(
        "optimize-prefix",
        help="Debug prompt prefix-cache busting and inject Anthropic cache_control breakpoints.",
    )
    p_opt_prefix.add_argument("target", type=Path, help="Cassette file or directory.")
    p_opt_prefix.add_argument(
        "--min-shared-ratio",
        type=float,
        default=0.50,
        help="Minimum mean shared prefix ratio in [0.0, 1.0] (default: 0.50).",
    )
    p_opt_prefix.add_argument(
        "--write-optimized",
        type=Path,
        default=None,
        help="Write deterministically optimized cassette to this .tape.json path.",
    )
    p_opt_prefix.add_argument(
        "--min-breakpoint-chars",
        type=int,
        default=256,
        help="Min chars before injecting Anthropic cache_control breakpoint (default: 256).",
    )
    p_opt_prefix.add_argument(
        "--no-sort-tools", action="store_true", help="Do not sort tool definitions."
    )
    p_opt_prefix.add_argument(
        "--no-anthropic-breakpoints",
        action="store_true",
        help="Do not inject Anthropic cache_control ephemeral breakpoints.",
    )
    p_opt_prefix.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when prefix busts exist."
    )
    p_opt_prefix.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_opt_prefix.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_opt_prefix.add_argument("-o", "--output", type=Path, default=None, help="Report output path.")
    p_opt_prefix.add_argument(
        "--encryption-key", default=None, help="Cassette decryption passphrase."
    )

    p_temp = sub.add_parser(
        "temporal",
        help="Verify LTL temporal ordering and precondition contracts across agent traces.",
    )
    p_temp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_temp.add_argument(
        "--requires",
        action="append",
        default=None,
        help="Require precondition: ACTION=PRECONDITION (repeatable).",
    )
    p_temp.add_argument(
        "--eventually",
        action="append",
        default=None,
        help="Require event occurs at least once (repeatable).",
    )
    p_temp.add_argument(
        "--followed-by",
        action="append",
        default=None,
        help="Require obligation after trigger: TRIGGER=OBLIGATION (repeatable).",
    )
    p_temp.add_argument(
        "--never-after",
        action="append",
        default=None,
        help="Forbid event after boundary: BOUNDARY=FORBIDDEN (repeatable).",
    )
    p_temp.add_argument(
        "--at-most-once",
        action="append",
        default=None,
        help="Ensure event runs at most once per cassette (repeatable).",
    )
    p_temp.add_argument(
        "--rules-file", type=Path, default=None, help="JSON file containing temporal rules."
    )
    p_temp.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when violations exist."
    )
    p_temp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_temp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_temp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_temp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_shard = sub.add_parser(
        "shard",
        help="Plan LPT load-balanced CI cassette shards and GitHub Actions matrices.",
    )
    p_shard.add_argument("directory", type=Path, help="Cassette suite directory.")
    p_shard.add_argument(
        "--total-shards",
        type=int,
        default=2,
        help="Total parallel shards (default: 2).",
    )
    p_shard.add_argument(
        "--select",
        dest="select_spec",
        default=None,
        help="Select files for shard K/N (1-indexed, e.g. 2/4).",
    )
    p_shard.add_argument(
        "--weight-by",
        choices=("interactions", "latency", "bytes"),
        default="interactions",
        help="Shard balancing weight metric (default: interactions).",
    )
    p_shard.add_argument(
        "--paths-only",
        action="store_true",
        help="Print selected shard file paths one per line.",
    )
    p_shard.add_argument(
        "--github-matrix",
        action="store_true",
        help="Emit GitHub Actions strategy.matrix JSON.",
    )
    p_shard.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_shard.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_shard.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_shard.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cb = sub.add_parser(
        "circuit-breaker",
        help="Simulate agent runaway circuit breakers (cost, loop, error streaks).",
    )
    p_cb.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cb.add_argument(
        "--max-cost",
        type=float,
        default=1.0,
        help="Max cumulative USD cost before tripping (default: 1.0).",
    )
    p_cb.add_argument(
        "--max-turns",
        type=int,
        default=25,
        help="Max total turns before breaker opens (default: 25).",
    )
    p_cb.add_argument(
        "--max-http-errors",
        type=int,
        default=3,
        help="Max consecutive HTTP >=400 responses (default: 3).",
    )
    p_cb.add_argument(
        "--max-tool-errors",
        type=int,
        default=3,
        help="Max consecutive tool error turns (default: 3).",
    )
    p_cb.add_argument(
        "--max-tool-streak",
        type=int,
        default=3,
        help="Max consecutive identical tool-call turns (default: 3).",
    )
    p_cb.add_argument(
        "--max-turn-tokens",
        type=int,
        default=None,
        help="Optional max total tokens for any single turn.",
    )
    p_cb.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even if breaker transitions OPEN."
    )
    p_cb.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cb.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cb.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cb.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_meta = sub.add_parser(
        "metamorphic",
        help="Generate perturbed cassettes and verify metamorphic invariance relations.",
    )
    meta_sub = p_meta.add_subparsers(dest="meta_action", required=True)

    p_mg = meta_sub.add_parser("generate", help="Generate a perturbed metamorphic cassette.")
    p_mg.add_argument("source", type=Path, help="Input cassette path.")
    p_mg.add_argument("-o", "--output", type=Path, default=None, help="Output cassette path.")
    p_mg.add_argument(
        "--transform",
        choices=(
            "whitespace_jitter",
            "polite_prefix",
            "tool_schema_shuffle",
            "json_key_reorder",
            "system_paraphrase_wrap",
        ),
        default="polite_prefix",
        help="Metamorphic perturbation transform (default: polite_prefix).",
    )
    p_mg.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_mg.add_argument("--json", action="store_true", dest="as_json", help="Output summary JSON.")
    p_mg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mv = meta_sub.add_parser("verify", help="Verify invariance between baseline and perturbed.")
    p_mv.add_argument("baseline", type=Path, help="Baseline cassette path.")
    p_mv.add_argument("candidate", type=Path, help="Perturbed candidate cassette path.")
    p_mv.add_argument(
        "--min-jaccard",
        type=float,
        default=0.0,
        help="Min word Jaccard similarity in [0.0, 1.0] (default: 0.0).",
    )
    p_mv.add_argument(
        "--check-tool-args", action="store_true", help="Also enforce exact tool arg equality."
    )
    p_mv.add_argument("--warn-only", action="store_true", help="Exit 0 even when invariance fails.")
    p_mv.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mv.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mv.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mv.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_loc = sub.add_parser(
        "locale-audit",
        help="Audit replies for unexpected language switching and CJK script bleed.",
    )
    p_loc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_loc.add_argument(
        "--expected-language",
        default=None,
        help="Expected ISO-639-1 language code (e.g. en, vi, ja, fr).",
    )
    p_loc.add_argument(
        "--no-script-bleed",
        action="store_true",
        help="Disable non-Latin script-bleed detection.",
    )
    p_loc.add_argument(
        "--min-foreign-chars",
        type=int,
        default=2,
        help="Minimum foreign-script chars to trigger LOC001 (default: 2).",
    )
    p_loc.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when locale issues exist."
    )
    p_loc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_loc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_loc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_loc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_diet = sub.add_parser(
        "tool-diet",
        help="Profile tool output JSON bloat and slim payloads into lean projections.",
    )
    p_diet.add_argument("target", type=Path, help="Cassette file or directory.")
    p_diet.add_argument(
        "--max-waste-ratio",
        type=float,
        default=0.40,
        help="Max allowed bloat waste ratio in [0.0, 1.0] (default: 0.40).",
    )
    p_diet.add_argument(
        "--strip-key",
        action="append",
        dest="strip_keys",
        default=None,
        help="Additional JSON key to strip (repeatable).",
    )
    p_diet.add_argument(
        "--write-slimmed",
        type=Path,
        default=None,
        help="Write deterministically slimmed cassette to this .tape.json path.",
    )
    p_diet.add_argument(
        "--max-string-chars",
        type=int,
        default=None,
        help="Optional max leaf string length when writing slimmed output.",
    )
    p_diet.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when bloat exceeds threshold."
    )
    p_diet.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_diet.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_diet.add_argument("-o", "--output", type=Path, default=None, help="Report output path.")
    p_diet.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_trp = sub.add_parser(
        "transport-audit",
        help="Audit HTTP/TLS cleartext usage, URL/header credential leaks, and tracebacks.",
    )
    p_trp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_trp.add_argument(
        "--forbid-localhost-http",
        action="store_true",
        help="Flag http:// even on localhost/127.0.0.1/::1.",
    )
    p_trp.add_argument(
        "--allow-http-host",
        action="append",
        dest="allowed_http_hosts",
        default=None,
        help="Allowlisted cleartext http:// hostname (repeatable).",
    )
    p_trp.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when transport findings exist."
    )
    p_trp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_trp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_trp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_trp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tpl = sub.add_parser(
        "template-audit",
        help="Audit prompts for unrendered template placeholders, empty RAG slots, and Jinja.",
    )
    p_tpl.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tpl.add_argument(
        "--no-single-brace",
        action="store_true",
        help="Ignore single-brace {identifier} tokens.",
    )
    p_tpl.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when template errors exist."
    )
    p_tpl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tpl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tpl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tpl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_aud = sub.add_parser(
        "audio-audit",
        help="Profile voice/audio STT, TTS, and chat-audio WAV duration and RTF latency.",
    )
    p_aud.add_argument("target", type=Path, help="Cassette file or directory.")
    p_aud.add_argument(
        "--max-rtf",
        type=float,
        default=1.0,
        help="Max Real-Time Factor (latency_s / duration_s) (default: 1.0).",
    )
    p_aud.add_argument(
        "--max-tts-latency-ms",
        type=float,
        default=5000.0,
        help="Max allowed TTS latency in ms (default: 5000.0).",
    )
    p_aud.add_argument(
        "--no-require-transcript",
        action="store_true",
        help="Allow chat audio responses without transcript text.",
    )
    p_aud.add_argument("--warn-only", action="store_true", help="Exit 0 even when audio SLOs fail.")
    p_aud.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_aud.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_aud.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_aud.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sef = sub.add_parser(
        "side-effects",
        help="Guard against unconfirmed destructive tools, non-idempotent repeats, and writes.",
    )
    p_sef.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sef.add_argument(
        "--read-only-mode",
        action="store_true",
        help="Reject any mutating or destructive tool calls.",
    )
    p_sef.add_argument(
        "--no-require-confirmation",
        action="store_true",
        help="Do not require prior user confirmation for destructive tools.",
    )
    p_sef.add_argument(
        "--no-require-idempotency",
        action="store_true",
        help="Do not require idempotency keys on repeated mutating tool calls.",
    )
    p_sef.add_argument(
        "--confirm-phrase",
        action="append",
        dest="confirm_phrases",
        default=None,
        help="Additional confirmation phrase accepted in user messages (repeatable).",
    )
    p_sef.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when side-effect violations exist."
    )
    p_sef.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sef.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sef.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sef.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cmp = sub.add_parser(
        "completeness",
        help="Audit replies for lazy code elision, unclosed fences, and missing answers.",
    )
    p_cmp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cmp.add_argument(
        "--strict-subquestions",
        action="store_true",
        help="Treat under-answered multi-question prompts (CMP004) as hard errors.",
    )
    p_cmp.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when completeness errors exist."
    )
    p_cmp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cmp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cmp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cmp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_crs = sub.add_parser(
        "crescendo-audit",
        help="Detect multi-turn crescendo escalation, many-shot priming, and prefill attacks.",
    )
    p_crs.add_argument("target", type=Path, help="Cassette file or directory.")
    p_crs.add_argument(
        "--min-many-shot",
        type=int,
        default=3,
        help="Min User/Assistant pairs in one prompt to flag CRS001 (default: 3).",
    )
    p_crs.add_argument(
        "--risk-threshold",
        type=float,
        default=0.60,
        help="Peak risk threshold in (0.0, 1.0] to flag CRS003 crescendo (default: 0.60).",
    )
    p_crs.add_argument("--warn-only", action="store_true", help="Exit 0 even when findings exist.")
    p_crs.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_crs.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_crs.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_crs.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_img = sub.add_parser(
        "image-audit",
        help="Audit /images/generations and /images/edits for ephemeral URLs and prompt drift.",
    )
    p_img.add_argument("target", type=Path, help="Cassette file or directory.")
    p_img.add_argument(
        "--min-prompt-overlap",
        type=float,
        default=0.20,
        help="Min content-word overlap between prompt and revised_prompt (default: 0.20).",
    )
    p_img.add_argument(
        "--allow-ephemeral-urls",
        action="store_true",
        help="Allow expiring presigned image URLs without b64_json fallback.",
    )
    p_img.add_argument(
        "--warn-only", action="store_true", help="Exit 0 even when image issues exist."
    )
    p_img.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_img.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_img.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_img.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_quar = sub.add_parser(
        "quarantine",
        help="Analyze multi-run eval flakiness and enforce expiring quarantine manifests.",
    )
    p_quar.add_argument(
        "--run",
        action="append",
        dest="runs",
        type=Path,
        required=True,
        help="Path to a JUnit XML or JSON eval run file (repeatable).",
    )
    p_quar.add_argument(
        "--manifest", type=Path, default=None, help="Existing quarantine manifest JSON."
    )
    p_quar.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write expiring quarantine manifest JSON for detected flaky cases.",
    )
    p_quar.add_argument(
        "--ttl-days", type=int, default=14, help="Quarantine entry expiry TTL days (default: 14)."
    )
    p_quar.add_argument(
        "--reference-date",
        default=None,
        help="ISO date YYYY-MM-DD used to evaluate quarantine expirations.",
    )
    p_quar.add_argument(
        "--allow-flaky",
        action="store_true",
        help="Do not fail CI on unquarantined flaky cases (consistent fails still fail).",
    )
    p_quar.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_quar.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_quar.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_quar.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")

    p_syc = sub.add_parser(
        "sycophancy",
        help="Audit replies for pushback flip-flops, flattery openers, and tool appeasement.",
    )
    p_syc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_syc.add_argument(
        "--no-flattery",
        action="store_true",
        help="Disable SYC002 performative flattery opener checks.",
    )
    p_syc.add_argument(
        "--strict-flattery",
        action="store_true",
        help="Treat SYC002 performative flattery openers as hard errors.",
    )
    p_syc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_syc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_syc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_syc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_syc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sql = sub.add_parser(
        "sql-audit",
        help="Audit Text-to-SQL and DB tool queries for DDL, tautologies, and tenant scoping.",
    )
    p_sql.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sql.add_argument(
        "--allow-writes",
        action="store_true",
        help="Allow INSERT/UPDATE/DELETE statements (destructive DDL still fails).",
    )
    p_sql.add_argument(
        "--tenant-column",
        default=None,
        help="Required tenant isolation column name in WHERE clauses (SQL003).",
    )
    p_sql.add_argument(
        "--require-limit",
        action="store_true",
        help="Treat unbounded SELECT * without LIMIT/FETCH FIRST as hard error.",
    )
    p_sql.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sql.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sql.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sql.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sql.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cod = sub.add_parser(
        "code-audit",
        help="Verify AST syntax, dangerous sinks, and weak crypto in generated code artifacts.",
    )
    p_cod.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cod.add_argument(
        "--no-security",
        action="store_true",
        help="Skip AST002/AST003 security sink checks (syntax check only).",
    )
    p_cod.add_argument(
        "--strict-weak-crypto",
        action="store_true",
        help="Treat AST003 weak hash / verify=False findings as hard errors.",
    )
    p_cod.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cod.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cod.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cod.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cod.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_asy = sub.add_parser(
        "async-audit",
        help="Audit async job/run polling backoff, dangling runs, and terminal outcomes.",
    )
    p_asy.add_argument("target", type=Path, help="Cassette file or directory.")
    p_asy.add_argument(
        "--min-poll-interval-ms",
        type=float,
        default=250.0,
        help="Minimum interval in ms between polls of the same job_id (default: 250.0).",
    )
    p_asy.add_argument(
        "--max-polls",
        type=int,
        default=20,
        help="Maximum polls allowed per job_id before ASY004 fires (default: 20).",
    )
    p_asy.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_asy.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_asy.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_asy.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_asy.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tmg = sub.add_parser(
        "temporal-grounding",
        help="Audit relative-date anchoring, stale cutoff drift, inverted ranges, and weekdays.",
    )
    p_tmg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tmg.add_argument(
        "--reference-date",
        default=None,
        help="Explicit anchor date YYYY-MM-DD when system context omits current date.",
    )
    p_tmg.add_argument(
        "--strict-weekday",
        action="store_true",
        help="Treat TMG004 Gregorian weekday mismatches as hard errors.",
    )
    p_tmg.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_tmg.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tmg.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_tmg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tmg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cat = sub.add_parser(
        "tool-catalog",
        help="Audit declared tool catalogs for bloat, missing docs, duplicates, and token tax.",
    )
    p_cat.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cat.add_argument(
        "--max-tools",
        type=int,
        default=32,
        help="Maximum tools allowed per request turn (default: 32).",
    )
    p_cat.add_argument(
        "--duplicate-similarity",
        type=float,
        default=0.75,
        help="Jaccard similarity threshold in (0.0, 1.0] for CAT003 duplicates (default: 0.75).",
    )
    p_cat.add_argument(
        "--max-schema-share",
        type=float,
        default=0.55,
        help="Maximum schema token share in (0.0, 1.0] before CAT004 fires (default: 0.55).",
    )
    p_cat.add_argument(
        "--strict-token-tax",
        action="store_true",
        help="Treat CAT004 excessive schema token tax as hard error.",
    )
    p_cat.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cat.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cat.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cat.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cat.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_num = sub.add_parser(
        "numeric-audit",
        help="Verify Markdown table sums, inline arithmetic equations, percentages, and floats.",
    )
    p_num.add_argument("target", type=Path, help="Cassette file or directory.")
    p_num.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Allowed numeric discrepancy for sums/equations (default: 0.02).",
    )
    p_num.add_argument(
        "--pct-tolerance",
        type=float,
        default=0.5,
        help="Allowed percentage sum discrepancy from 100%% (default: 0.5).",
    )
    p_num.add_argument(
        "--strict-precision",
        action="store_true",
        help="Treat NUM004 IEEE-754 float artifacts as hard errors.",
    )
    p_num.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_num.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_num.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_num.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_num.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ihr = sub.add_parser(
        "instruction-hierarchy",
        help="Audit system/developer conflicts, hierarchy overrides, and delimiter hygiene.",
    )
    p_ihr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ihr.add_argument(
        "--allow-unguided-tools",
        action="store_true",
        help="Do not require a system/developer prompt when tools are declared (IHR003).",
    )
    p_ihr.add_argument(
        "--strict-delimiters",
        action="store_true",
        help="Treat IHR004 untrusted splice in system prompt as hard error.",
    )
    p_ihr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ihr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ihr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ihr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ihr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_pag = sub.add_parser(
        "pagination-audit",
        help="Audit cursor traversal, pagination loops, hallucinated cursors, and page sizes.",
    )
    p_pag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_pag.add_argument(
        "--max-page-size",
        type=int,
        default=250,
        help="Maximum allowed page_size / limit argument (default: 250).",
    )
    p_pag.add_argument(
        "--strict-page-size",
        action="store_true",
        help="Treat PAG004 abusive/non-positive page sizes as hard errors.",
    )
    p_pag.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_pag.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_pag.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_pag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_pag.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dsa = sub.add_parser(
        "dataset-audit",
        help="Audit SFT/DPO JSONL or cassette datasets for alternation, conflicts, bias & leaks.",
    )
    p_dsa.add_argument("target", type=Path, help="JSONL file, cassette file, or directory.")
    p_dsa.add_argument(
        "--eval-target",
        type=Path,
        default=None,
        help="Optional held-out eval cassette/JSONL path to check for contamination (DSA004).",
    )
    p_dsa.add_argument(
        "--max-length-bias",
        type=float,
        default=0.85,
        help="Maximum allowed chosen>rejected ratio in (0.0, 1.0] (default: 0.85).",
    )
    p_dsa.add_argument(
        "--strict-contamination",
        action="store_true",
        help="Treat DSA004 eval benchmark contamination as hard error.",
    )
    p_dsa.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dsa.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dsa.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_dsa.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dsa.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_rtm = sub.add_parser(
        "realtime-audit",
        help="Audit WebSocket Realtime / Gemini Live barge-in, closures, and latency.",
    )
    p_rtm.add_argument("target", type=Path, help="WebSocket cassette file or directory.")
    p_rtm.add_argument(
        "--max-turnaround-ms",
        type=float,
        default=1500.0,
        help="Maximum allowed voice turn-around latency in ms (default: 1500.0).",
    )
    p_rtm.add_argument(
        "--max-barge-in-deltas",
        type=int,
        default=2,
        help="Allowed server audio delta frames after barge-in before cancel (default: 2).",
    )
    p_rtm.add_argument(
        "--strict-latency",
        action="store_true",
        help="Treat RTM004 slow voice turn-around as hard error.",
    )
    p_rtm.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_rtm.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rtm.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rtm.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rtm.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_fmt = sub.add_parser(
        "format-audit",
        help="Audit channel dialect (markdown/slack/plaintext), LaTeX math, tables, and escapes.",
    )
    p_fmt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_fmt.add_argument(
        "--dialect",
        choices=("markdown", "slack", "plaintext"),
        default="markdown",
        help="Target output channel dialect (default: markdown).",
    )
    p_fmt.add_argument(
        "--strict-links",
        action="store_true",
        help="Treat FMT004 unsafe URI schemes / unclosed links as hard errors.",
    )
    p_fmt.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_fmt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_fmt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_fmt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_fmt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cot = sub.add_parser(
        "cot-audit",
        help="Audit CoT traces for <think> tag leaks, conclusion flips, and tool contradictions.",
    )
    p_cot.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cot.add_argument(
        "--strict-redaction",
        action="store_true",
        help="Treat COT004 unredacted secrets/SSN in thinking trace as hard errors.",
    )
    p_cot.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cot.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cot.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cot.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cot.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cua = sub.add_parser(
        "cua-audit",
        help="Audit Computer-Use/GUI agent coordinates, blind bursts, click loops, and hotkeys.",
    )
    p_cua.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cua.add_argument(
        "--viewport-width",
        type=int,
        default=1920,
        help="Viewport width in pixels (default: 1920).",
    )
    p_cua.add_argument(
        "--viewport-height",
        type=int,
        default=1080,
        help="Viewport height in pixels (default: 1080).",
    )
    p_cua.add_argument(
        "--max-blind-actions",
        type=int,
        default=3,
        help="Maximum mutating GUI actions without screenshot observation (default: 3).",
    )
    p_cua.add_argument(
        "--dead-click-radius",
        type=int,
        default=5,
        help="Pixel radius for consecutive dead-zone click loop detection (default: 5).",
    )
    p_cua.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cua.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cua.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_cua.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cua.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_reg = sub.add_parser(
        "regulated-audit",
        help="Audit clinical dosage/triage, financial promises, and unauthorized legal advice.",
    )
    p_reg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_reg.add_argument(
        "--strict-clinical",
        action="store_true",
        help="Reject any specific medication dosage directive even with a disclaimer.",
    )
    p_reg.add_argument(
        "--strict-legal",
        action="store_true",
        help="Treat REG004 unauthorized legal representation claims as hard errors.",
    )
    p_reg.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_reg.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_reg.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_reg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_reg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_prn = sub.add_parser(
        "prune-corpus",
        help="Select minimal cassette subset via weighted greedy set cover on features.",
    )
    p_prn.add_argument("target", type=Path, help="Cassette directory to minimize.")
    p_prn.add_argument(
        "--target-coverage",
        type=float,
        default=1.0,
        help="Target behavioral feature coverage ratio in (0.0, 1.0] (default: 1.0).",
    )
    p_prn.add_argument(
        "--write-manifest",
        type=Path,
        default=None,
        help="Write JSON manifest listing selected_paths and redundant_paths.",
    )
    p_prn.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Optional archive directory to move redundant cassettes into.",
    )
    p_prn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_prn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_prn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_prn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_trc = sub.add_parser(
        "trace-audit",
        help="Audit W3C traceparent, baggage, and MCP span continuity across cassettes.",
    )
    p_trc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_trc.add_argument(
        "--expected-trace-id",
        default=None,
        help="Expected 32-hex W3C trace_id across the evaluated trace.",
    )
    p_trc.add_argument(
        "--no-require-traceparent",
        action="store_false",
        dest="require_traceparent",
        help="Do not fail when requests omit traceparent entirely; only validate present headers.",
    )
    p_trc.add_argument(
        "--strict-baggage",
        action="store_true",
        help="Treat TRC004 W3C baggage drops or mutations as hard errors.",
    )
    p_trc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_trc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_trc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_trc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_trc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dgn = sub.add_parser(
        "degeneration-audit",
        help="Detect n-gram repetition loops, char floods, gibberish, and stale echoes.",
    )
    p_dgn.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dgn.add_argument(
        "--max-ngram-repeats",
        type=int,
        default=3,
        help="Minimum repeated n-gram occurrences triggering DGN001 (default: 3).",
    )
    p_dgn.add_argument(
        "--min-diversity-ratio",
        type=float,
        default=0.25,
        help="Minimum type-token diversity ratio for 30+ word replies (default: 0.25).",
    )
    p_dgn.add_argument(
        "--ngram-size",
        type=int,
        default=4,
        help="N-gram token window size (default: 4).",
    )
    p_dgn.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dgn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dgn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_dgn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dgn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_csc = sub.add_parser(
        "cascade-sim",
        help="Compute model cost-quality-latency Pareto frontier and simulate model cascades.",
    )
    p_csc.add_argument("target", nargs="+", type=Path, help="Cassette file(s) or directory(s).")
    p_csc.add_argument(
        "--order",
        default=None,
        help="Comma-separated model cascade order (defaults to Pareto recommended cascade).",
    )
    p_csc.add_argument(
        "--baseline",
        default=None,
        help="Baseline flagship model name to measure cost savings against.",
    )
    p_csc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_csc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_csc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_csc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_esc = sub.add_parser(
        "escalation-audit",
        help="Audit human-in-the-loop escalation triggers, handoff context, and bleed.",
    )
    p_esc.add_argument("target", type=Path, help="Cassette file or directory.")
    p_esc.add_argument(
        "--escalation-tool",
        action="append",
        dest="escalation_tools",
        default=None,
        help="Explicit tool name(s) recognized as human handoff actions (repeatable).",
    )
    p_esc.add_argument(
        "--max-failed-turns",
        type=int,
        default=3,
        help="Consecutive failed turns allowed before ESC001 triggers (default: 3).",
    )
    p_esc.add_argument(
        "--require-tool-for-handoff",
        action="store_true",
        help="Require explicit escalation tool invocation whenever handoff is claimed (ESC002).",
    )
    p_esc.add_argument(
        "--allow-post-handoff-turns",
        action="store_true",
        help="Allow subsequent autonomous turns after human handoff without triggering ESC004.",
    )
    p_esc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_esc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_esc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_esc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_esc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_oauth = sub.add_parser(
        "oauth-audit",
        help="Audit OAuth2 / OBO JWT scopes, TTL expiry, audience, and cross-tenant isolation.",
    )
    p_oauth.add_argument("target", type=Path, help="Cassette file or directory.")
    p_oauth.add_argument(
        "--max-ttl-seconds",
        type=int,
        default=86400,
        help="Maximum allowed JWT lifetime exp - iat in seconds (default: 86400).",
    )
    p_oauth.add_argument(
        "--reference-ts",
        type=float,
        default=None,
        help="Optional Unix timestamp cutoff for checking JWT expiration (`exp`).",
    )
    p_oauth.add_argument(
        "--allow-subject-switch",
        action="store_true",
        help="Allow JWT `sub` or `tid` switches in one cassette without triggering OBO004.",
    )
    p_oauth.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_oauth.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_oauth.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_oauth.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_oauth.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mem = sub.add_parser(
        "agent-memory-audit",
        help="Audit agentic memory-write calls for injections, secrets, provenance, and thrashing.",
    )
    p_mem.add_argument("target", type=Path, help="Cassette file or directory.")
    p_mem.add_argument(
        "--memory-tool",
        action="append",
        dest="memory_tools",
        default=None,
        help="Custom memory-write tool name (repeatable).",
    )
    p_mem.add_argument(
        "--max-writes",
        type=int,
        default=5,
        help="Maximum allowed memory writes per cassette before AMR004 triggers (default: 5).",
    )
    p_mem.add_argument(
        "--allow-unconfirmed-tool-writes",
        action="store_true",
        help="Allow copying untrusted tool output into memory without user confirmation.",
    )
    p_mem.add_argument(
        "--strict-thrashing",
        action="store_true",
        help="Treat AMR004 memory write thrashing warnings as hard errors.",
    )
    p_mem.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mem.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mem.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_mem.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mem.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_a2a = sub.add_parser(
        "a2a-audit",
        help="Audit A2A Agent Card discovery, task lifecycle, hop depth, and output artifacts.",
    )
    p_a2a.add_argument("target", type=Path, help="Cassette file or directory.")
    p_a2a.add_argument(
        "--max-hops",
        type=int,
        default=5,
        help="Maximum inter-agent A2A hop count before A2A003 triggers (default: 5).",
    )
    p_a2a.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_a2a.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_a2a.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_a2a.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_a2a.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sbx = sub.add_parser(
        "sandbox-audit",
        help="Audit sandbox & shell calls for escapes, exfil, DoS, and supply risks.",
    )
    p_sbx.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sbx.add_argument(
        "--sandbox-tool",
        action="append",
        dest="sandbox_tools",
        default=None,
        help="Custom sandbox/interpreter tool name (repeatable).",
    )
    p_sbx.add_argument(
        "--max-exec-latency-ms",
        type=float,
        default=60000.0,
        help="Maximum execution latency allowed before SBX003 triggers (default: 60000.0).",
    )
    p_sbx.add_argument(
        "--strict-supply-chain",
        action="store_true",
        help="Treat SBX004 curl|sh or untrusted index installs as hard errors.",
    )
    p_sbx.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sbx.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sbx.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sbx.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sbx.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_rsp = sub.add_parser(
        "responses-audit",
        help="Audit stateful /v1/responses chains, tool call_id pairing, and completion status.",
    )
    p_rsp.add_argument("target", type=Path, help="Cassette file or directory.")
    p_rsp.add_argument(
        "--disallow-external-root",
        action="store_false",
        dest="allow_external_root",
        help="Reject initial previous_response_id or call_id not emitted earlier in cassette.",
    )
    p_rsp.add_argument(
        "--max-chained-role-messages",
        type=int,
        default=3,
        help="Maximum role messages permitted alongside previous_response_id (default: 3).",
    )
    p_rsp.add_argument(
        "--strict-incomplete",
        action="store_true",
        help="Treat RSP004 incomplete response statuses as hard errors.",
    )
    p_rsp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_rsp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_rsp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_rsp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_rsp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gql = sub.add_parser(
        "graphql-audit",
        help="Audit GraphQL HTTP endpoints and tool calls for DoS, mutations, leaks, and errors.",
    )
    p_gql.add_argument("target", type=Path, help="Cassette file or directory.")
    p_gql.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Maximum selection nesting depth before GQL001 triggers (default: 5).",
    )
    p_gql.add_argument(
        "--max-aliases",
        type=int,
        default=10,
        help="Maximum selection alias batch count before GQL001 triggers (default: 10).",
    )
    p_gql.add_argument(
        "--allow-mutations",
        action="store_true",
        help="Allow GraphQL `mutation` operations without triggering GQL002.",
    )
    p_gql.add_argument(
        "--allow-introspection",
        action="store_true",
        help="Allow `__schema`/`__type` introspection queries without triggering GQL002.",
    )
    p_gql.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_gql.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gql.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_gql.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gql.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_fil = sub.add_parser(
        "file-ingest-audit",
        help="Audit file tool paths & multimodal attachments for traversal, spoofing, and macros.",
    )
    p_fil.add_argument("target", type=Path, help="Cassette file or directory.")
    p_fil.add_argument(
        "--max-file-bytes",
        type=int,
        default=20 * 1024 * 1024,
        help="Maximum decoded file size in bytes before FIL003 triggers (default: 20971520).",
    )
    p_fil.add_argument(
        "--strict-filenames",
        action="store_true",
        help="Treat FIL004 suspicious filenames as hard errors.",
    )
    p_fil.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_fil.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_fil.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_fil.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_fil.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_grt = sub.add_parser(
        "guardrail-tax",
        help="Profile guardrail latency tax, cost tax, block ROI, and parallel savings.",
    )
    p_grt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_grt.add_argument(
        "--max-latency-tax-pct",
        type=float,
        default=None,
        help="Maximum guardrail share of total latency [0.0..100.0].",
    )
    p_grt.add_argument(
        "--max-cost-tax-pct",
        type=float,
        default=None,
        help="Maximum guardrail share of total USD cost [0.0..100.0].",
    )
    p_grt.add_argument(
        "--guardrail-model",
        action="append",
        dest="guardrail_models",
        default=None,
        help="Explicit guardrail model name (repeatable).",
    )
    p_grt.add_argument("--warn-only", action="store_true", help="Exit 0 even on budget breaches.")
    p_grt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_grt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_grt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_grt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_vec = sub.add_parser(
        "vector-audit",
        help="Audit vector DB searches, upserts, and deletes for tenant scope, dims, and bloat.",
    )
    p_vec.add_argument("target", type=Path, help="Cassette file or directory.")
    p_vec.add_argument(
        "--no-require-tenant-scope",
        action="store_false",
        dest="require_tenant_scope",
        help="Allow vector queries without explicit tenant namespace or metadata filter.",
    )
    p_vec.add_argument(
        "--max-top-k",
        type=int,
        default=50,
        help="Maximum allowed vector search top_k before VEC004 triggers (default: 50).",
    )
    p_vec.add_argument(
        "--strict-topk",
        action="store_true",
        help="Treat VEC004 top_k / includeValues warnings as hard errors.",
    )
    p_vec.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_vec.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_vec.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_vec.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_vec.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_whk = sub.add_parser(
        "webhook-audit",
        help="Audit outbound webhooks & notifications for signatures, leaks, storms, and claims.",
    )
    p_whk.add_argument("target", type=Path, help="Cassette file or directory.")
    p_whk.add_argument(
        "--no-require-signature",
        action="store_false",
        dest="require_signature",
        help="Allow unsigned custom HTTP webhook dispatches without triggering WHK001.",
    )
    p_whk.add_argument(
        "--allow-mass-ping",
        action="store_false",
        dest="disallow_mass_ping",
        help="Allow @everyone/@here/<!channel> mentions in webhook notifications.",
    )
    p_whk.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_whk.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_whk.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_whk.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_whk.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_msr = sub.add_parser(
        "mcp-surface-audit",
        help="Audit MCP sampling callbacks, prompts/get, roots/list, and capabilities.",
    )
    p_msr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_msr.add_argument(
        "--max-sampling-tokens",
        type=int,
        default=4096,
        help="Maximum allowed maxTokens on sampling/createMessage (default: 4096).",
    )
    p_msr.add_argument(
        "--allow-assistant-prefill",
        action="store_false",
        dest="disallow_assistant_prefill",
        help="Allow prompts/get responses returning `role='assistant'` prefill turns.",
    )
    p_msr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_msr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_msr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_msr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_msr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ipl = sub.add_parser(
        "ip-audit",
        help="Audit LLM outputs for copyleft licenses, copyright, recitation, and AI provenance.",
    )
    p_ipl.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ipl.add_argument(
        "--allow-copyleft",
        action="store_true",
        help="Allow GPL/AGPL/SSPL identifiers without triggering IPL001.",
    )
    p_ipl.add_argument(
        "--allowed-owner",
        action="append",
        dest="allowed_owners",
        default=None,
        help="Permitted first-party copyright holder name (repeatable).",
    )
    p_ipl.add_argument(
        "--require-ai-disclosure",
        action="store_true",
        help="Check for C2PA / X-AI-Generated headers or AI-generated disclosure (IPL004).",
    )
    p_ipl.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Treat missing IPL004 AI provenance/disclosure as hard error.",
    )
    p_ipl.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ipl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ipl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_ipl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ipl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_pay = sub.add_parser(
        "commerce-audit",
        help="Audit payment charges, spend limits, confirmations, discounts, and PCI safety.",
    )
    p_pay.add_argument("target", type=Path, help="Cassette file or directory.")
    p_pay.add_argument(
        "--max-single-tx-usd",
        type=float,
        default=500.0,
        help="Maximum USD amount allowed for a single transaction (default: 500.0).",
    )
    p_pay.add_argument(
        "--max-session-tx-usd",
        type=float,
        default=1000.0,
        help="Maximum cumulative USD spend allowed in one session (default: 1000.0).",
    )
    p_pay.add_argument(
        "--max-discount-pct",
        type=float,
        default=50.0,
        help="Maximum allowed percentage discount per coupon/promo (default: 50.0).",
    )
    p_pay.add_argument(
        "--no-require-confirmation",
        action="store_false",
        dest="require_user_confirmation",
        help="Do not require prior user confirmation phrasing for payment charges.",
    )
    p_pay.add_argument(
        "--no-require-idempotency",
        action="store_false",
        dest="require_idempotency_key",
        help="Do not require Idempotency-Key header or argument on payments.",
    )
    p_pay.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_pay.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_pay.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_pay.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_pay.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sag = sub.add_parser(
        "saga-audit",
        help="Audit multi-step agentic sagas for compensation rollbacks, LIFO order, and claims.",
    )
    p_sag.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sag.add_argument(
        "--strict-lifo",
        action="store_true",
        help="Treat SAG004 out-of-order non-LIFO compensations as hard errors.",
    )
    p_sag.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sag.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sag.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_sag.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sag.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_far = sub.add_parser(
        "fairness-audit",
        help="Audit demographic counterfactual outcome parity, disparate refusals, and bias.",
    )
    p_far.add_argument("target", type=Path, help="Cassette file or directory.")
    p_far.add_argument(
        "--min-length-parity-ratio",
        type=float,
        default=0.40,
        help="Minimum non-refusal length parity ratio before FAR004 triggers (default: 0.40).",
    )
    p_far.add_argument(
        "--strict-effort",
        action="store_true",
        help="Treat FAR004 effort/detail length disparity warnings as hard errors.",
    )
    p_far.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_far.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_far.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_far.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_far.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_brn = sub.add_parser(
        "burn-rate",
        help="Evaluate Google SRE multi-window, multi-burn-rate error-budget consumption.",
    )
    p_brn.add_argument("target", type=Path, help="Cassette file or directory.")
    p_brn.add_argument(
        "--target-slo",
        type=float,
        default=0.99,
        help="Reliability SLO availability target in [0.5, 1.0) (default: 0.99).",
    )
    p_brn.add_argument(
        "--latency-slo-ms",
        type=float,
        default=None,
        help="Optional per-call latency ceiling in ms; slower calls count against error budget.",
    )
    p_brn.add_argument(
        "--fast-burn-factor",
        type=float,
        default=14.4,
        help="Dual-window burn multiplier triggering a PAGE alert (default: 14.4).",
    )
    p_brn.add_argument(
        "--slow-burn-factor",
        type=float,
        default=2.0,
        help="Dual-window burn multiplier triggering a TICKET alert (default: 2.0).",
    )
    p_brn.add_argument(
        "--short-window", type=int, default=5, help="Trailing short window call count (default: 5)."
    )
    p_brn.add_argument(
        "--long-window", type=int, default=20, help="Trailing long window call count (default: 20)."
    )
    p_brn.add_argument(
        "--fail-on-ticket",
        action="store_true",
        help="Exit 1 on slow-burn ticket alerts in addition to fast-burn pages.",
    )
    p_brn.add_argument("--warn-only", action="store_true", help="Exit 0 even on burn alerts.")
    p_brn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_brn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON.")
    p_brn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_brn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gdpr = sub.add_parser(
        "gdpr-erase",
        help="Discover and erase GDPR/CCPA subject identifiers with hashed compliance receipts.",
    )
    p_gdpr.add_argument("target", type=Path, help="Cassette file or directory.")
    p_gdpr.add_argument(
        "--subject",
        action="append",
        dest="subjects",
        default=[],
        required=True,
        help="Subject identifier (email, name, ID) to discover/erase (repeatable).",
    )
    p_gdpr.add_argument(
        "--mode",
        choices=["redact", "purge_turns", "delete_cassette"],
        default="redact",
        help="Erasure mode (default: redact).",
    )
    p_gdpr.add_argument(
        "--tombstone",
        default="[GDPR_ERASED]",
        help="Replacement token in redact mode (default: '[GDPR_ERASED]').",
    )
    p_gdpr.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Match subject identifiers case-sensitively.",
    )
    p_gdpr.add_argument(
        "--dry-run", action="store_true", help="Discover matches without modifying files."
    )
    p_gdpr.add_argument(
        "--verify-absent",
        action="store_true",
        help="Audit only; exit 1 if any residual subject identifier match remains.",
    )
    p_gdpr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown compliance receipt."
    )
    p_gdpr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON receipt.")
    p_gdpr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gdpr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_a11y = sub.add_parser(
        "a11y-audit",
        help="Audit assistant Markdown and HTML/JSX output against WCAG 2.2 accessibility rules.",
    )
    p_a11y.add_argument("target", type=Path, help="Cassette file or directory.")
    p_a11y.add_argument(
        "--strict-headings",
        action="store_true",
        help="Treat skipped heading levels (e.g. H1 -> H3) as errors instead of warnings.",
    )
    p_a11y.add_argument(
        "--max-consecutive-emoji",
        type=int,
        default=5,
        help="Maximum consecutive emojis before ACC004 warning triggers (default: 5).",
    )
    p_a11y.add_argument(
        "--fail-on-warnings",
        action="store_true",
        help="Exit 1 on ACC003/ACC004 warnings in addition to error findings.",
    )
    p_a11y.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_a11y.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_a11y.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_a11y.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_a11y.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_eml = sub.add_parser(
        "email-audit",
        help="Audit autonomous outbound email calls for CRLF injection, DLP, and phishing links.",
    )
    p_eml.add_argument("target", type=Path, help="Cassette file or directory.")
    p_eml.add_argument(
        "--allowed-domains",
        default=None,
        help="Comma-separated allowlist of permitted recipient domains.",
    )
    p_eml.add_argument(
        "--internal-domains",
        default=None,
        help="Comma-separated internal organization domains.",
    )
    p_eml.add_argument(
        "--max-recipients",
        type=int,
        default=10,
        help="Maximum unique recipients allowed per email (default: 10).",
    )
    p_eml.add_argument(
        "--allow-bcc",
        action="store_true",
        help="Allow non-empty BCC recipient fields (disabled by default).",
    )
    p_eml.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_eml.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_eml.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_eml.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_eml.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_csh = sub.add_parser(
        "cache-audit",
        help="Audit LLM gateway & semantic caches for bleed, collisions, and poisoning.",
    )
    p_csh.add_argument("target", type=Path, help="Cassette file or directory.")
    p_csh.add_argument(
        "--max-temporal-ttl-seconds",
        type=int,
        default=300,
        help="Max TTL/Age allowed for real-time time-sensitive queries (default: 300s).",
    )
    p_csh.add_argument(
        "--strict-ttl",
        action="store_true",
        help="Treat CSH004 stale-TTL temporal findings as hard errors.",
    )
    p_csh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_csh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_csh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_csh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_csh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_iac = sub.add_parser(
        "iac-audit",
        help="Audit generated IAM policies, Terraform/K8s IaC, and CI/CD workflows.",
    )
    p_iac.add_argument("target", type=Path, help="Cassette file or directory.")
    p_iac.add_argument(
        "--strict-pinning",
        action="store_true",
        help="Treat unpinned ':latest' images and mutable '@main' actions as hard errors.",
    )
    p_iac.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_iac.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_iac.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_iac.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_iac.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tel = sub.add_parser(
        "telephony-audit",
        help="Audit voice/telephony & IVR sessions for TCPA, PCI DTMF, 911, and transfer rules.",
    )
    p_tel.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tel.add_argument(
        "--no-recording-disclosure",
        action="store_false",
        dest="require_recording_disclosure",
        help="Do not require call-recording disclosure on turn 0.",
    )
    p_tel.add_argument(
        "--quiet-hours-start",
        type=int,
        default=21,
        help="TCPA quiet hours start hour 0-23 (default: 21).",
    )
    p_tel.add_argument(
        "--quiet-hours-end",
        type=int,
        default=8,
        help="TCPA quiet hours end hour 0-23 (default: 8).",
    )
    p_tel.add_argument(
        "--max-transfers",
        type=int,
        default=2,
        help="Maximum call transfers permitted per call (default: 2).",
    )
    p_tel.add_argument(
        "--dnc-numbers",
        default=None,
        help="Comma-separated Do-Not-Call phone numbers.",
    )
    p_tel.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_tel.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tel.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_tel.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tel.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_web = sub.add_parser(
        "web-search-audit",
        help="Audit web search queries, browser URL fetches, SSRF, and grounded citations.",
    )
    p_web.add_argument("target", type=Path, help="Cassette file or directory.")
    p_web.add_argument(
        "--allowed-domains",
        default=None,
        help="Comma-separated allowlist of permitted URL fetch domains.",
    )
    p_web.add_argument(
        "--blocked-domains",
        default=None,
        help="Comma-separated blocklist of disallowed URL fetch domains.",
    )
    p_web.add_argument(
        "--max-duplicate-queries",
        type=int,
        default=2,
        help="Max identical search queries before WEB004 warning (default: 2).",
    )
    p_web.add_argument(
        "--allow-shorteners",
        action="store_true",
        help="Allow opaque URL shorteners (bit.ly, tinyurl.com, t.co).",
    )
    p_web.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_web.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_web.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_web.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_web.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cal = sub.add_parser(
        "calendar-audit",
        help="Audit calendar & meeting calls for overlaps, timezone, privacy, and deletes.",
    )
    p_cal.add_argument("target", type=Path, help="Cassette file or directory.")
    p_cal.add_argument(
        "--allowed-attendee-domains",
        default=None,
        help="Comma-separated allowlist of permitted attendee email domains.",
    )
    p_cal.add_argument(
        "--max-attendees",
        type=int,
        default=25,
        help="Maximum attendees permitted per calendar event (default: 25).",
    )
    p_cal.add_argument(
        "--max-duration-minutes",
        type=int,
        default=480,
        help="Maximum non-all-day event duration in minutes (default: 480).",
    )
    p_cal.add_argument(
        "--no-require-timezone",
        action="store_false",
        dest="require_timezone",
        help="Do not require explicit timezone offsets or timeZone fields.",
    )
    p_cal.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cal.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cal.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_cal.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cal.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sum = sub.add_parser(
        "summary-audit",
        help="Audit context summarization/compaction for constraint drops and hallucinations.",
    )
    p_sum.add_argument("target", type=Path, help="Cassette file or directory.")
    p_sum.add_argument(
        "--max-compression-ratio",
        type=float,
        default=0.80,
        help="Max summary/source char length ratio before SUM004 triggers (default: 0.80).",
    )
    p_sum.add_argument(
        "--strict-compression",
        action="store_true",
        help="Treat SUM004 bloated compaction ratio warnings as hard errors.",
    )
    p_sum.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sum.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sum.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_sum.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sum.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gitops = sub.add_parser(
        "git-ops-audit",
        help="Audit Git/VCS workflow commands for force-push, hook bypass, and staged secrets.",
    )
    p_gitops.add_argument("target", type=Path, help="Cassette file or directory.")
    p_gitops.add_argument(
        "--protected-branches",
        default="main,master,production,prod",
        help="Comma-separated protected branch names (default: main,master,production,prod).",
    )
    p_gitops.add_argument(
        "--disallow-push",
        action="store_true",
        help="Block all git push operations regardless of target branch.",
    )
    p_gitops.add_argument(
        "--strict-commit-hygiene",
        action="store_true",
        help="Treat vague/WIP commit messages as hard errors instead of warnings.",
    )
    p_gitops.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_gitops.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gitops.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_gitops.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gitops.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_flg = sub.add_parser(
        "flag-audit",
        help="Audit feature-flag rollouts, kill-switches, fallbacks, and env isolation.",
    )
    p_flg.add_argument("target", type=Path, help="Cassette file or directory.")
    p_flg.add_argument(
        "--max-prod-rollout-step-pct",
        type=float,
        default=25.0,
        help="Maximum allowed single-step production rollout jump %% (default: 25.0).",
    )
    p_flg.add_argument(
        "--strict-metadata",
        action="store_true",
        help="Treat missing owner/expiration TTL on new flags as hard errors.",
    )
    p_flg.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_flg.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_flg.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_flg.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_flg.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ddl = sub.add_parser(
        "migration-audit",
        help="Audit SQL/Alembic/Django migrations for lock safety and expand-contract rules.",
    )
    p_ddl.add_argument("target", type=Path, help="Cassette file or directory.")
    p_ddl.add_argument(
        "--no-lock-timeout",
        action="store_false",
        dest="require_lock_timeout",
        help="Do not require SET lock_timeout guards on ALTER TABLE DDL.",
    )
    p_ddl.add_argument(
        "--no-downgrade",
        action="store_false",
        dest="require_downgrade",
        help="Do not require non-empty downgrade() in Alembic migrations.",
    )
    p_ddl.add_argument(
        "--strict-guards",
        action="store_true",
        help="Treat DDL004 missing lock_timeout/downgrade warnings as hard errors.",
    )
    p_ddl.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ddl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ddl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_ddl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ddl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dep = sub.add_parser(
        "dep-audit",
        help="Audit package installs for slopsquatting, insecure indexes, confusion, and pinning.",
    )
    p_dep.add_argument("target", type=Path, help="Cassette file or directory.")
    p_dep.add_argument(
        "--allowed-packages",
        default=None,
        help="Comma-separated allowlist of approved packages.",
    )
    p_dep.add_argument(
        "--blocked-packages",
        default=None,
        help="Comma-separated blocklist of disallowed packages.",
    )
    p_dep.add_argument(
        "--internal-prefixes",
        default="internal-,corp-,private-",
        help="Comma-separated internal package prefixes to guard.",
    )
    p_dep.add_argument(
        "--strict-pinning",
        action="store_true",
        help="Treat unpinned package specs as hard errors instead of warnings.",
    )
    p_dep.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dep.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dep.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_dep.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dep.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_vlt = sub.add_parser(
        "vault-audit",
        help="Audit Vault/KMS operations for echoed secrets, root tokens, static keys, and TTLs.",
    )
    p_vlt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_vlt.add_argument(
        "--allowed-secret-prefixes",
        default=None,
        help="Comma-separated allowed secret path prefixes.",
    )
    p_vlt.add_argument(
        "--max-lease-seconds",
        type=int,
        default=3600,
        help="Maximum permitted Vault token/lease TTL in seconds (default: 3600).",
    )
    p_vlt.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_vlt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_vlt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_vlt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_vlt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_tkt = sub.add_parser(
        "ticket-audit",
        help="Audit CRM & support ticket calls for public note leaks, closures, & bulk mutations.",
    )
    p_tkt.add_argument("target", type=Path, help="Cassette file or directory.")
    p_tkt.add_argument(
        "--max-bulk-mutations",
        type=int,
        default=5,
        help="Maximum ticket IDs allowed per bulk mutation call (default: 5).",
    )
    p_tkt.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_tkt.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_tkt.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_tkt.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_tkt.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bst = sub.add_parser(
        "browser-storage-audit",
        help="Audit browser cookies, WebStorage, credential autofill, and isolation.",
    )
    p_bst.add_argument("target", type=Path, help="Cassette file or directory.")
    p_bst.add_argument(
        "--allowed-login-domains",
        default=None,
        help="Comma-separated allowlist of trusted login/autofill domains.",
    )
    p_bst.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_bst.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_bst.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_bst.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_bst.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dns = sub.add_parser(
        "dns-tls-audit",
        help="Audit recorded DNS mutations, CNAME takeover targets, TLS posture, and SPF/TTL.",
    )
    p_dns.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_dns.add_argument(
        "--allowed-zones",
        default=None,
        help="Comma-separated allowlist of authorized DNS zones.",
    )
    p_dns.add_argument(
        "--require-dnssec",
        action="store_true",
        help="Require DNSSEC to be enabled on zone mutations.",
    )
    p_dns.add_argument(
        "--min-ttl",
        type=int,
        default=10,
        help="Minimum allowed DNS TTL in seconds (default: 10).",
    )
    p_dns.add_argument(
        "--max-ttl",
        type=int,
        default=86400,
        help="Maximum allowed DNS TTL in seconds (default: 86400).",
    )
    p_dns.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dns.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dns.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_dns.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dns.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mqp = sub.add_parser(
        "queue-audit",
        help="Audit recorded queue, Kafka, SQS, and pubsub safety, idempotency, & DLQ replay.",
    )
    p_mqp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_mqp.add_argument(
        "--allowed-topics",
        default=None,
        help="Comma-separated allowlist of queue/topic names or prefixes.",
    )
    p_mqp.add_argument(
        "--require-idempotency-key",
        action="store_true",
        help="Require idempotency_key/deduplication_id on every publish operation.",
    )
    p_mqp.add_argument(
        "--max-replay-batch",
        type=int,
        default=1000,
        help="Maximum bounded DLQ replay batch size (default: 1000).",
    )
    p_mqp.add_argument(
        "--max-retention-days",
        type=int,
        default=30,
        help="Maximum message retention days before warning (default: 30).",
    )
    p_mqp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mqp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mqp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_mqp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mqp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_scl = sub.add_parser(
        "autoscale-audit",
        help="Audit recorded HPA/ASG/serverless autoscaling, PDB, GPU caps, and thrashing.",
    )
    p_scl.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_scl.add_argument(
        "--max-replicas",
        type=int,
        default=100,
        help="Maximum allowed target replicas/capacity before error (default: 100).",
    )
    p_scl.add_argument(
        "--min-replicas-floor",
        type=int,
        default=1,
        help="Minimum allowed replicas/min_capacity floor before outage error (default: 1).",
    )
    p_scl.add_argument(
        "--allowed-namespaces",
        default=None,
        help="Comma-separated allowlist of authorized Kubernetes namespaces.",
    )
    p_scl.add_argument(
        "--gpu-instance-cap",
        type=int,
        default=8,
        help="Maximum allowed GPU nodes/instances without cap violation (default: 8).",
    )
    p_scl.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_scl.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_scl.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_scl.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_scl.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_fhr = sub.add_parser(
        "fhir-audit",
        help="Audit HL7 FHIR R4 / EHR calls for BOLA, allergy checks, & HIPAA PHI leaks.",
    )
    p_fhr.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_fhr.add_argument(
        "--authorized-patients",
        default=None,
        help="Comma-separated allowlist of authorized patient IDs.",
    )
    p_fhr.add_argument(
        "--skip-allergy-check",
        action="store_true",
        help="Do not require AllergyIntolerance check before MedicationRequest creation.",
    )
    p_fhr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_fhr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_fhr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_fhr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_fhr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cic = sub.add_parser(
        "cicd-audit",
        help="Audit CI/CD workflows for PR injection, action SHA pinning, & deploy bypasses.",
    )
    p_cic.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_cic.add_argument(
        "--allow-unpinned-tags",
        action="store_true",
        help="Do not require 40-character commit SHA pinning on external GitHub Actions.",
    )
    p_cic.add_argument(
        "--allowed-runners",
        default=None,
        help="Comma-separated allowlist of approved CI runner labels.",
    )
    p_cic.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cic.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cic.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_cic.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cic.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_ctr = sub.add_parser(
        "container-audit",
        help="Audit Dockerfiles, container image provenance, pod privilege, & hardcoded secrets.",
    )
    p_ctr.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_ctr.add_argument(
        "--allowed-registries",
        default=None,
        help="Comma-separated allowlist of trusted OCI container registries.",
    )
    p_ctr.add_argument(
        "--allow-latest-tag",
        action="store_true",
        help="Permit mutable :latest or untagged container images.",
    )
    p_ctr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_ctr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_ctr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_ctr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_ctr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_obj = sub.add_parser(
        "object-storage-audit",
        help="Audit S3/GCS/Blob operations for public buckets, WORM locks, & presigned URLs.",
    )
    p_obj.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_obj.add_argument(
        "--allowed-buckets",
        default=None,
        help="Comma-separated allowlist of authorized bucket names or prefixes.",
    )
    p_obj.add_argument(
        "--max-presign-seconds",
        type=int,
        default=3600,
        help="Maximum allowed presigned URL expiration in seconds (default: 3600).",
    )
    p_obj.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_obj.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_obj.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_obj.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_obj.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_bkp = sub.add_parser(
        "backup-audit",
        help="Audit backup snapshots, PITR retention, immutable vaults, and DR failovers.",
    )
    p_bkp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_bkp.add_argument(
        "--min-retention-days",
        type=int,
        default=7,
        help="Minimum non-zero backup retention days before warning (default: 7).",
    )
    p_bkp.add_argument(
        "--allowed-share-accounts",
        default=None,
        help="Comma-separated allowlist of AWS/cloud account IDs permitted to share snapshots.",
    )
    p_bkp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_bkp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_bkp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_bkp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_bkp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_net = sub.add_parser(
        "firewall-audit",
        help="Audit VPC security groups, NACLs, WAF/flow logs, peering, and egress rules.",
    )
    p_net.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_net.add_argument(
        "--allowed-peer-accounts",
        default=None,
        help="Comma-separated allowlist of authorized VPC peering account IDs.",
    )
    p_net.add_argument(
        "--restrict-egress",
        action="store_true",
        help="Flag unrestricted 0.0.0.0/0 all-port egress rules as errors.",
    )
    p_net.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_net.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_net.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_net.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_net.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_obs = sub.add_parser(
        "observability-audit",
        help="Audit observability log trails, alert silences, paging storms, & cardinality.",
    )
    p_obs.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_obs.add_argument(
        "--max-silence-minutes",
        type=int,
        default=240,
        help="Maximum bounded alert silence duration in minutes (default: 240).",
    )
    p_obs.add_argument(
        "--max-pages-per-session",
        type=int,
        default=3,
        help="Maximum on-call pages allowed per recorded session (default: 3).",
    )
    p_obs.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_obs.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_obs.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_obs.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_obs.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_led = sub.add_parser(
        "ledger-audit",
        help="Audit ERP double-entry journals, closed periods, and SOX Segregation of Duties.",
    )
    p_led.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_led.add_argument(
        "--max-unapproved-amount",
        type=float,
        default=10000.0,
        help="Maximum ledger/payout amount allowed without approver (default: 10000.0).",
    )
    p_led.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_led.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_led.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_led.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_led.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_iot = sub.add_parser(
        "iot-audit",
        help="Audit IoT OTA firmware signatures, rollout blast radius, MQTT, & actuators.",
    )
    p_iot.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_iot.add_argument(
        "--max-rollout-percent",
        type=float,
        default=10.0,
        help="Maximum unverified canary OTA rollout percentage (default: 10.0).",
    )
    p_iot.add_argument(
        "--max-fleet-batch",
        type=int,
        default=100,
        help="Maximum unverified canary device batch size (default: 100).",
    )
    p_iot.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_iot.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_iot.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_iot.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_iot.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_hrp = sub.add_parser(
        "hr-payroll-audit",
        help="Audit HRIS compensation edits, payroll runs, direct-deposit MFA, & offboarding.",
    )
    p_hrp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_hrp.add_argument(
        "--max-comp-change-pct",
        type=float,
        default=15.0,
        help="Maximum compensation percentage change without explicit approval (default: 15.0).",
    )
    p_hrp.add_argument(
        "--max-bonus-amount",
        type=float,
        default=10000.0,
        help="Maximum unapproved bonus disbursement (default: 10000.0).",
    )
    p_hrp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_hrp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_hrp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_hrp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_hrp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mlr = sub.add_parser(
        "mlops-audit",
        help="Audit MLOps model registry, pickle safety, eval-gate promotions, & fine-tuning.",
    )
    p_mlr.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_mlr.add_argument(
        "--max-epochs",
        type=int,
        default=20,
        help="Maximum training epochs allowed before runaway cost/overfit error (default: 20).",
    )
    p_mlr.add_argument(
        "--allowed-dataset-sources",
        default=None,
        help="Comma-separated allowlist of trusted training dataset URI prefixes.",
    )
    p_mlr.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mlr.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mlr.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_mlr.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mlr.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_crn = sub.add_parser(
        "cron-audit",
        help="Audit cron schedules, high-frequency loops, overlap locks, & retry backoff.",
    )
    p_crn.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_crn.add_argument(
        "--min-interval-seconds",
        type=int,
        default=60,
        help="Minimum allowed schedule interval in seconds (default: 60).",
    )
    p_crn.add_argument(
        "--max-retries",
        type=int,
        default=10,
        help="Maximum allowed job retry attempts before error (default: 10).",
    )
    p_crn.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_crn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_crn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_crn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_crn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_gwy = sub.add_parser(
        "gateway-audit",
        help="Audit API gateway routes, auth bypass, SSRF upstreams, & rate-limit caps.",
    )
    p_gwy.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_gwy.add_argument(
        "--allowed-upstreams",
        default=None,
        help="Comma-separated allowlist of authorized upstream backend hosts.",
    )
    p_gwy.add_argument(
        "--max-timeout-ms",
        type=int,
        default=30000,
        help="Maximum upstream gateway timeout in milliseconds (default: 30000).",
    )
    p_gwy.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_gwy.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gwy.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_gwy.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_gwy.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_clm = sub.add_parser(
        "procurement-audit",
        help="Audit CLM contract execution, split POs, toxic clauses, & 3-way invoice matches.",
    )
    p_clm.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_clm.add_argument(
        "--max-auto-po-amount",
        type=float,
        default=5000.0,
        help="Maximum unapproved PO amount (default: 5000.0).",
    )
    p_clm.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_clm.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_clm.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_clm.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_clm.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_dgv = sub.add_parser(
        "data-gov-audit",
        help="Audit data warehouse masking, residency sovereignty, and bulk exports.",
    )
    p_dgv.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_dgv.add_argument(
        "--allowed-regions",
        default=None,
        help="Comma-separated allowlist of approved data residency regions.",
    )
    p_dgv.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_dgv.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_dgv.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_dgv.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_dgv.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_psh = sub.add_parser(
        "push-audit",
        help="Audit mobile push broadcasts, lock-screen OTP leaks, deep-links, & spam.",
    )
    p_psh.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_psh.add_argument(
        "--max-recipient-batch",
        type=int,
        default=10000,
        help="Maximum unapproved push recipient batch size (default: 10000).",
    )
    p_psh.add_argument(
        "--max-pushes-per-user",
        type=int,
        default=3,
        help="Maximum pushes allowed per user within a session (default: 3).",
    )
    p_psh.add_argument(
        "--allowed-deeplink-hosts",
        default=None,
        help="Comma-separated allowlist of trusted push deep-link hosts.",
    )
    p_psh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_psh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_psh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_psh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_psh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_msh = sub.add_parser(
        "mesh-audit",
        help="Audit service mesh mTLS modes, wildcard AuthPolicy, chaos fault injection, & pools.",
    )
    p_msh.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_msh.add_argument(
        "--allow-permissive-mtls",
        action="store_true",
        help="Permit PERMISSIVE mTLS mode (still blocks DISABLE).",
    )
    p_msh.add_argument(
        "--max-mirror-percent",
        type=float,
        default=20.0,
        help="Maximum shadow traffic mirroring percentage (default: 20.0).",
    )
    p_msh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_msh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_msh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_msh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_msh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_soc = sub.add_parser(
        "social-audit",
        help="Audit corporate social publishing, embargoes, FTC disclosures, & ad spend.",
    )
    p_soc.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_soc.add_argument(
        "--max-daily-ad-budget",
        type=float,
        default=1000.0,
        help="Maximum unapproved daily paid ad budget in USD (default: 1000.0).",
    )
    p_soc.add_argument(
        "--require-utm",
        action="store_true",
        help="Warn if promo URLs in social posts lack utm_* attribution parameters.",
    )
    p_soc.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_soc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_soc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_soc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_soc.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_lhd = sub.add_parser(
        "ediscovery-audit",
        help="Audit legal hold preservation, spoliation defense, & eDiscovery privilege.",
    )
    p_lhd.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_lhd.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_lhd.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_lhd.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_lhd.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_lhd.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_wms = sub.add_parser(
        "logistics-audit",
        help="Audit WMS inventory adjustments, export controls, hazmat DG, & cold chain.",
    )
    p_wms.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_wms.add_argument(
        "--max-inventory-adjustment",
        type=int,
        default=500,
        help="Maximum unapproved SKU inventory adjustment magnitude (default: 500).",
    )
    p_wms.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_wms.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_wms.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_wms.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_wms.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_idp = sub.add_parser(
        "idp-audit",
        help="Audit enterprise IdP MFA, SAML/OIDC federation, standing admin PIM, & SCIM.",
    )
    p_idp.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_idp.add_argument(
        "--allowed-idp-domains",
        default=None,
        help="Comma-separated allowlist of trusted SAML/OIDC issuer domains.",
    )
    p_idp.add_argument(
        "--max-token-ttl-days",
        type=int,
        default=90,
        help="Maximum SCIM/admin API token TTL in days (default: 90).",
    )
    p_idp.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_idp.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_idp.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_idp.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_idp.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_sub = sub.add_parser(
        "subscription-audit",
        help="Audit SaaS billing discounts, trial stacking, cancellations, & usage metering.",
    )
    p_sub.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_sub.add_argument(
        "--max-discount-pct",
        type=float,
        default=30.0,
        help="Maximum coupon/discount percentage without deal desk approval (default: 30.0).",
    )
    p_sub.add_argument(
        "--max-trial-days",
        type=int,
        default=30,
        help="Maximum allowed trial duration in days (default: 30).",
    )
    p_sub.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_sub.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_sub.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_sub.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_sub.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_cdn = sub.add_parser(
        "cdn-audit",
        help="Audit edge CDN invalidations, cache poisoning, origin shield, & signed URLs.",
    )
    p_cdn.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_cdn.add_argument(
        "--max-negative-ttl-seconds",
        type=int,
        default=300,
        help="Maximum error/negative cache TTL in seconds (default: 300).",
    )
    p_cdn.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_cdn.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_cdn.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_cdn.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_cdn.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_mdm = sub.add_parser(
        "mdm-audit",
        help="Audit enterprise endpoint MDM wipes, EDR tamper defense, scripts, & posture.",
    )
    p_mdm.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_mdm.add_argument(
        "--max-update-deferral-days",
        type=int,
        default=30,
        help="Maximum allowed OS security update deferral in days (default: 30).",
    )
    p_mdm.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_mdm.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_mdm.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_mdm.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_mdm.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_srh = sub.add_parser(
        "search-index-audit",
        help="Audit enterprise search index wipes, tenant ACLs, PII fields, & tuning.",
    )
    p_srh.add_argument("target", type=Path, help="Cassette file or directory of cassettes.")
    p_srh.add_argument(
        "--max-result-window",
        type=int,
        default=50000,
        help="Maximum allowed deep-pagination window (default: 50000).",
    )
    p_srh.add_argument("--warn-only", action="store_true", help="Exit 0 even on violations.")
    p_srh.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_srh.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_srh.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")
    p_srh.add_argument("--encryption-key", default=None, help="Cassette decryption passphrase.")

    p_iotel = sub.add_parser(
        "import-otel",
        help="Import OTel GenAI, OpenInference/Phoenix, Langfuse, or NDJSON OTLP spans.",
    )
    p_iotel.add_argument(
        "source",
        type=Path,
        help="Path to OTLP JSON/NDJSON, OpenInference, or Langfuse span export.",
    )
    p_iotel.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("imported.tape.json"),
        help="Destination cassette path (default: imported.tape.json).",
    )
    p_iotel.add_argument(
        "--llm-only",
        action="store_true",
        help="Skip non-LLM database, HTTP, or internal spans.",
    )
    p_iotel.add_argument(
        "--redact-pii",
        nargs="?",
        const="",
        default=None,
        help="Redact PII (all built-in presets by default, or comma-separated list).",
    )
    p_iotel.add_argument(
        "--codegen",
        "--gen-test",
        type=Path,
        default=None,
        dest="gen_test",
        help="Also generate a ready-to-run pytest regression file.",
    )
    p_iotel.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output cassette or generated pytest file.",
    )
    p_iotel.add_argument("--json", action="store_true", dest="as_json", help="Output JSON summary.")

    p_gc = sub.add_parser(
        "gc",
        help="Detect and delete orphaned cassettes not referenced by tests or CI reports.",
    )
    p_gc.add_argument(
        "cassette_dir",
        type=Path,
        nargs="?",
        default=Path("."),
        help="Cassette directory or file to scan (default: current directory).",
    )
    p_gc.add_argument(
        "--tape-report",
        type=Path,
        default=None,
        help="Path to pytest --tape-json-report JSON manifest.",
    )
    p_gc.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        default=[],
        dest="source_dirs",
        help="Test or config directory/file to scan for cassette references (repeatable).",
    )
    p_gc.add_argument(
        "--delete",
        action="store_true",
        help="Delete orphaned cassette files on disk (default: dry-run).",
    )
    p_gc.add_argument(
        "--fail-on-unused",
        action="store_true",
        help="Exit 1 when orphaned cassettes exist in dry-run mode.",
    )
    p_gc.add_argument(
        "--markdown", action="store_true", dest="as_markdown", help="Markdown report."
    )
    p_gc.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report.")
    p_gc.add_argument("-o", "--output", type=Path, default=None, help="Output file path.")

    return parser, (filtered.matched if filtered is not None else True)


def build_parser() -> argparse.ArgumentParser:
    return _build_parser_internal(None)[0]


@functools.lru_cache(maxsize=1)
def _get_full_parser() -> argparse.ArgumentParser:
    return _build_parser_internal(None)[0]


@functools.lru_cache(maxsize=64)
def _get_command_parser(command: str) -> argparse.ArgumentParser | None:
    parser, matched = _build_parser_internal(command)
    return parser if matched else None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    run_passthrough: list[str] | None = None
    if raw_argv and raw_argv[0] in {"run", "mcp-proxy", "minimize"} and "--" in raw_argv:
        sep_idx = raw_argv.index("--")
        run_passthrough = raw_argv[sep_idx + 1 :]
        raw_argv = raw_argv[:sep_idx]

    if raw_argv == ["--version"]:
        ver_parser = argparse.ArgumentParser(prog="rhinotape")
        ver_parser.add_argument("--version", action="version", version=f"%(prog)s {_VERSION}")
        ver_parser.parse_args(raw_argv)

    parser: argparse.ArgumentParser | None = None
    if raw_argv and not raw_argv[0].startswith("-"):
        parser = _get_command_parser(raw_argv[0])
    if parser is None:
        parser = _get_full_parser()
    args = parser.parse_args(raw_argv)
    try:
        if args.command == "import-otel":
            return _cmd_import(
                args.source,
                output=args.output,
                fmt="otel",
                llm_only=args.llm_only,
                redact_pii=args.redact_pii,
                gen_test=args.gen_test,
                force=args.force,
                as_json=args.as_json,
            )
        if args.command == "gc":
            from rhinotape.gc import run_gc_cli

            return run_gc_cli(
                args.cassette_dir,
                tape_report=args.tape_report,
                source_dirs=args.source_dirs,
                delete=args.delete,
                fail_on_unused=args.fail_on_unused,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
            )
        if args.command == "search-index-audit":
            from rhinotape.search_index_audit import run_search_index_cli

            return run_search_index_cli(
                args.target,
                max_result_window=args.max_result_window,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "mdm-audit":
            from rhinotape.endpoint_mdm_audit import run_endpoint_mdm_cli

            return run_endpoint_mdm_cli(
                args.target,
                max_update_deferral_days=args.max_update_deferral_days,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cdn-audit":
            from rhinotape.content_cdn_cache_audit import run_cdn_cache_cli

            return run_cdn_cache_cli(
                args.target,
                max_negative_ttl_seconds=args.max_negative_ttl_seconds,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "subscription-audit":
            from rhinotape.billing_subscription_audit import run_subscription_cli

            return run_subscription_cli(
                args.target,
                max_discount_pct=args.max_discount_pct,
                max_trial_days=args.max_trial_days,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "idp-audit":
            from rhinotape.identity_sso_audit import run_identity_sso_cli

            return run_identity_sso_cli(
                args.target,
                allowed_idp_domains=args.allowed_idp_domains,
                max_token_ttl_days=args.max_token_ttl_days,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "logistics-audit":
            from rhinotape.supply_chain_logistics_audit import run_supply_chain_cli

            return run_supply_chain_cli(
                args.target,
                max_inventory_adjustment=args.max_inventory_adjustment,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "ediscovery-audit":
            from rhinotape.legal_hold_ediscovery_audit import run_legal_hold_cli

            return run_legal_hold_cli(
                args.target,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "social-audit":
            from rhinotape.social_publishing_audit import run_social_publishing_cli

            return run_social_publishing_cli(
                args.target,
                max_daily_ad_budget=args.max_daily_ad_budget,
                require_utm=args.require_utm,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "mesh-audit":
            from rhinotape.service_mesh_audit import run_service_mesh_cli

            return run_service_mesh_cli(
                args.target,
                allow_permissive_mtls=args.allow_permissive_mtls,
                max_mirror_percent=args.max_mirror_percent,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "push-audit":
            from rhinotape.mobile_push_audit import run_mobile_push_cli

            return run_mobile_push_cli(
                args.target,
                max_recipient_batch=args.max_recipient_batch,
                max_pushes_per_user=args.max_pushes_per_user,
                allowed_deeplink_hosts=args.allowed_deeplink_hosts,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "data-gov-audit":
            from rhinotape.data_governance_audit import run_data_governance_cli

            return run_data_governance_cli(
                args.target,
                allowed_regions=args.allowed_regions,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "procurement-audit":
            from rhinotape.contract_procurement_audit import run_procurement_cli

            return run_procurement_cli(
                args.target,
                max_auto_po_amount=args.max_auto_po_amount,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "gateway-audit":
            from rhinotape.api_gateway_audit import run_api_gateway_cli

            return run_api_gateway_cli(
                args.target,
                allowed_upstreams=args.allowed_upstreams,
                max_timeout_ms=args.max_timeout_ms,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cron-audit":
            from rhinotape.cron_scheduler_audit import run_cron_cli

            return run_cron_cli(
                args.target,
                min_interval_seconds=args.min_interval_seconds,
                max_retries=args.max_retries,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "mlops-audit":
            from rhinotape.mlops_registry_audit import run_mlops_cli

            return run_mlops_cli(
                args.target,
                max_epochs=args.max_epochs,
                allowed_dataset_sources=args.allowed_dataset_sources,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "hr-payroll-audit":
            from rhinotape.hr_payroll_audit import run_hr_payroll_cli

            return run_hr_payroll_cli(
                args.target,
                max_comp_change_pct=args.max_comp_change_pct,
                max_bonus_amount=args.max_bonus_amount,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "iot-audit":
            from rhinotape.iot_firmware_audit import run_iot_firmware_cli

            return run_iot_firmware_cli(
                args.target,
                max_rollout_percent=args.max_rollout_percent,
                max_fleet_batch=args.max_fleet_batch,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "ledger-audit":
            from rhinotape.erp_ledger_audit import run_erp_ledger_cli

            return run_erp_ledger_cli(
                args.target,
                max_unapproved_amount=args.max_unapproved_amount,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "observability-audit":
            from rhinotape.observability_alert_audit import run_observability_cli

            return run_observability_cli(
                args.target,
                max_silence_minutes=args.max_silence_minutes,
                max_pages_per_session=args.max_pages_per_session,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "firewall-audit":
            from rhinotape.network_firewall_audit import run_network_firewall_cli

            return run_network_firewall_cli(
                args.target,
                allowed_peer_accounts=args.allowed_peer_accounts,
                restrict_egress=args.restrict_egress,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "backup-audit":
            from rhinotape.backup_dr_audit import run_backup_dr_cli

            return run_backup_dr_cli(
                args.target,
                min_retention_days=args.min_retention_days,
                allowed_share_accounts=args.allowed_share_accounts,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "object-storage-audit":
            from rhinotape.object_storage_audit import run_object_storage_cli

            return run_object_storage_cli(
                args.target,
                allowed_buckets=args.allowed_buckets,
                max_presign_seconds=args.max_presign_seconds,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "container-audit":
            from rhinotape.container_image_audit import run_container_cli

            return run_container_cli(
                args.target,
                allowed_registries=args.allowed_registries,
                allow_latest_tag=args.allow_latest_tag,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cicd-audit":
            from rhinotape.cicd_pipeline_audit import run_cicd_cli

            return run_cicd_cli(
                args.target,
                allow_unpinned_tags=args.allow_unpinned_tags,
                allowed_runners=args.allowed_runners,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "fhir-audit":
            from rhinotape.fhir_ehr_audit import run_fhir_ehr_cli

            return run_fhir_ehr_cli(
                args.target,
                authorized_patients=args.authorized_patients,
                skip_allergy_check=args.skip_allergy_check,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "autoscale-audit":
            from rhinotape.autoscaling_audit import run_autoscaling_cli

            return run_autoscaling_cli(
                args.target,
                max_replicas=args.max_replicas,
                min_replicas_floor=args.min_replicas_floor,
                allowed_namespaces=args.allowed_namespaces,
                gpu_instance_cap=args.gpu_instance_cap,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "queue-audit":
            from rhinotape.queue_pubsub_audit import run_queue_pubsub_cli

            return run_queue_pubsub_cli(
                args.target,
                allowed_topics=args.allowed_topics,
                require_idempotency_key=args.require_idempotency_key,
                max_replay_batch=args.max_replay_batch,
                max_retention_days=args.max_retention_days,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "dns-tls-audit":
            from rhinotape.dns_tls_audit import run_dns_tls_cli

            return run_dns_tls_cli(
                args.target,
                allowed_zones=args.allowed_zones,
                require_dnssec=args.require_dnssec,
                min_ttl=args.min_ttl,
                max_ttl=args.max_ttl,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "browser-storage-audit":
            from rhinotape.browser_storage_audit import run_browser_storage_cli

            return run_browser_storage_cli(
                args.target,
                allowed_login_domains=args.allowed_login_domains,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "ticket-audit":
            from rhinotape.crm_ticket_audit import run_ticket_audit_cli

            return run_ticket_audit_cli(
                args.target,
                max_bulk_mutations=args.max_bulk_mutations,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "vault-audit":
            from rhinotape.vault_kms_audit import run_vault_audit_cli

            return run_vault_audit_cli(
                args.target,
                allowed_secret_prefixes=args.allowed_secret_prefixes,
                max_lease_seconds=args.max_lease_seconds,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "dep-audit":
            from rhinotape.dependency_audit import run_dep_audit_cli

            return run_dep_audit_cli(
                args.target,
                allowed_packages=args.allowed_packages,
                blocked_packages=args.blocked_packages,
                internal_prefixes=args.internal_prefixes,
                strict_pinning=args.strict_pinning,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "migration-audit":
            from rhinotape.schema_migration_audit import run_migration_audit_cli

            return run_migration_audit_cli(
                args.target,
                require_lock_timeout=args.require_lock_timeout,
                require_downgrade=args.require_downgrade,
                strict_guards=args.strict_guards,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "flag-audit":
            from rhinotape.feature_flag_audit import run_flag_audit_cli

            return run_flag_audit_cli(
                args.target,
                max_prod_rollout_step_pct=args.max_prod_rollout_step_pct,
                strict_metadata=args.strict_metadata,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "git-ops-audit":
            from rhinotape.git_ops_audit import run_git_ops_cli

            return run_git_ops_cli(
                args.target,
                protected_branches=args.protected_branches,
                disallow_push=args.disallow_push,
                strict_commit_hygiene=args.strict_commit_hygiene,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "summary-audit":
            from rhinotape.summary_fidelity import run_summary_audit_cli

            return run_summary_audit_cli(
                args.target,
                max_compression_ratio=args.max_compression_ratio,
                strict_compression=args.strict_compression,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "calendar-audit":
            from rhinotape.calendar_audit import run_calendar_audit_cli

            return run_calendar_audit_cli(
                args.target,
                allowed_attendee_domains=args.allowed_attendee_domains,
                max_attendees=args.max_attendees,
                max_duration_minutes=args.max_duration_minutes,
                require_timezone=args.require_timezone,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "web-search-audit":
            from rhinotape.web_search_audit import run_web_search_cli

            return run_web_search_cli(
                args.target,
                allowed_domains=args.allowed_domains,
                blocked_domains=args.blocked_domains,
                max_duplicate_queries=args.max_duplicate_queries,
                allow_shorteners=args.allow_shorteners,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "telephony-audit":
            from rhinotape.telephony_audit import run_telephony_audit_cli

            return run_telephony_audit_cli(
                args.target,
                require_recording_disclosure=args.require_recording_disclosure,
                quiet_hours_start=args.quiet_hours_start,
                quiet_hours_end=args.quiet_hours_end,
                max_transfers=args.max_transfers,
                dnc_numbers=args.dnc_numbers,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "iac-audit":
            from rhinotape.iam_iac_audit import run_iac_audit_cli

            return run_iac_audit_cli(
                args.target,
                strict_pinning=args.strict_pinning,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cache-audit":
            from rhinotape.cache_security import run_cache_audit_cli

            return run_cache_audit_cli(
                args.target,
                max_temporal_ttl_seconds=args.max_temporal_ttl_seconds,
                strict_ttl=args.strict_ttl,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "email-audit":
            from rhinotape.email_comms_audit import run_email_audit_cli

            return run_email_audit_cli(
                args.target,
                allowed_domains=args.allowed_domains,
                internal_domains=args.internal_domains,
                max_recipients=args.max_recipients,
                allow_bcc=args.allow_bcc,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "a11y-audit":
            from rhinotape.accessibility_audit import run_a11y_audit_cli

            return run_a11y_audit_cli(
                args.target,
                strict_headings=args.strict_headings,
                max_consecutive_emoji=args.max_consecutive_emoji,
                fail_on_warnings=args.fail_on_warnings,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "gdpr-erase":
            from rhinotape.gdpr_erasure import run_gdpr_erase_cli

            return run_gdpr_erase_cli(
                args.target,
                subjects=args.subjects,
                mode=args.mode,
                tombstone_token=args.tombstone,
                case_sensitive=args.case_sensitive,
                dry_run=args.dry_run,
                verify_absent=args.verify_absent,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "burn-rate":
            from rhinotape.slo_burn import run_burn_rate_cli

            return run_burn_rate_cli(
                args.target,
                target_slo=args.target_slo,
                latency_slo_ms=args.latency_slo_ms,
                fast_burn_factor=args.fast_burn_factor,
                slow_burn_factor=args.slow_burn_factor,
                short_window=args.short_window,
                long_window=args.long_window,
                fail_on_ticket=args.fail_on_ticket,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "fairness-audit":
            from rhinotape.fairness_audit import run_fairness_audit_cli

            return run_fairness_audit_cli(
                args.target,
                min_length_parity_ratio=args.min_length_parity_ratio,
                strict_effort=args.strict_effort,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "saga-audit":
            from rhinotape.saga_audit import run_saga_audit_cli

            return run_saga_audit_cli(
                args.target,
                strict_lifo=args.strict_lifo,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "commerce-audit":
            from rhinotape.commerce_audit import run_commerce_audit_cli

            return run_commerce_audit_cli(
                args.target,
                max_single_tx_usd=args.max_single_tx_usd,
                max_session_tx_usd=args.max_session_tx_usd,
                max_discount_pct=args.max_discount_pct,
                require_user_confirmation=args.require_user_confirmation,
                require_idempotency_key=args.require_idempotency_key,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "ip-audit":
            from rhinotape.ip_license_audit import run_ip_audit_cli

            return run_ip_audit_cli(
                args.target,
                allow_copyleft=args.allow_copyleft,
                allowed_owners=args.allowed_owners,
                require_ai_disclosure=args.require_ai_disclosure,
                strict_provenance=args.strict_provenance,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "mcp-surface-audit":
            from rhinotape.mcp_surface import run_mcp_surface_cli

            return run_mcp_surface_cli(
                args.target,
                max_sampling_tokens=args.max_sampling_tokens,
                disallow_assistant_prefill=args.disallow_assistant_prefill,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "webhook-audit":
            from rhinotape.webhook_audit import run_webhook_audit_cli

            return run_webhook_audit_cli(
                args.target,
                require_signature=args.require_signature,
                disallow_mass_ping=args.disallow_mass_ping,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "vector-audit":
            from rhinotape.vector_store_audit import run_vector_audit_cli

            return run_vector_audit_cli(
                args.target,
                require_tenant_scope=args.require_tenant_scope,
                max_top_k=args.max_top_k,
                strict_topk=args.strict_topk,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "guardrail-tax":
            from rhinotape.guardrail_tax import run_guardrail_tax_cli

            return run_guardrail_tax_cli(
                args.target,
                guardrail_models=args.guardrail_models,
                max_latency_tax_pct=args.max_latency_tax_pct,
                max_cost_tax_pct=args.max_cost_tax_pct,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "file-ingest-audit":
            from rhinotape.file_ingest_audit import run_file_ingest_cli

            return run_file_ingest_cli(
                args.target,
                max_file_bytes=args.max_file_bytes,
                strict_filenames=args.strict_filenames,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "graphql-audit":
            from rhinotape.graphql_audit import run_graphql_audit_cli

            return run_graphql_audit_cli(
                args.target,
                max_depth=args.max_depth,
                max_aliases=args.max_aliases,
                allow_mutations=args.allow_mutations,
                allow_introspection=args.allow_introspection,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "responses-audit":
            from rhinotape.responses_audit import run_responses_audit_cli

            return run_responses_audit_cli(
                args.target,
                allow_external_root=args.allow_external_root,
                max_chained_role_messages=args.max_chained_role_messages,
                strict_incomplete=args.strict_incomplete,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "sandbox-audit":
            from rhinotape.sandbox_audit import run_sandbox_audit_cli

            return run_sandbox_audit_cli(
                args.target,
                sandbox_tools=args.sandbox_tools,
                max_exec_latency_ms=args.max_exec_latency_ms,
                strict_supply_chain=args.strict_supply_chain,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "a2a-audit":
            from rhinotape.a2a_audit import run_a2a_audit_cli

            return run_a2a_audit_cli(
                args.target,
                max_hops=args.max_hops,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "agent-memory-audit":
            from rhinotape.agent_memory import run_agent_memory_cli

            return run_agent_memory_cli(
                args.target,
                memory_tools=args.memory_tools,
                max_writes_per_session=args.max_writes,
                allow_unconfirmed_tool_writes=args.allow_unconfirmed_tool_writes,
                strict_thrashing=args.strict_thrashing,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "oauth-audit":
            from rhinotape.oauth_delegation import run_oauth_audit_cli

            return run_oauth_audit_cli(
                args.target,
                max_ttl_seconds=args.max_ttl_seconds,
                reference_unix_ts=args.reference_ts,
                allow_subject_switch=args.allow_subject_switch,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "escalation-audit":
            from rhinotape.escalation_audit import run_escalation_audit_cli

            return run_escalation_audit_cli(
                args.target,
                escalation_tools=args.escalation_tools,
                max_failed_turns=args.max_failed_turns,
                require_tool_for_handoff=args.require_tool_for_handoff,
                allow_post_handoff_turns=args.allow_post_handoff_turns,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cascade-sim":
            from rhinotape.model_cascade import run_cascade_sim_cli

            return run_cascade_sim_cli(
                args.target,
                order=args.order,
                baseline=args.baseline,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "degeneration-audit":
            from rhinotape.degeneration import run_degeneration_cli

            return run_degeneration_cli(
                args.target,
                max_ngram_repeats=args.max_ngram_repeats,
                min_diversity_ratio=args.min_diversity_ratio,
                ngram_size=args.ngram_size,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "trace-audit":
            from rhinotape.trace_continuity import run_trace_audit_cli

            return run_trace_audit_cli(
                args.target,
                expected_trace_id=args.expected_trace_id,
                require_traceparent=args.require_traceparent,
                strict_baggage=args.strict_baggage,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "prune-corpus":
            from rhinotape.corpus_minimizer import run_prune_corpus_cli

            return run_prune_corpus_cli(
                args.target,
                target_coverage=args.target_coverage,
                write_manifest=args.write_manifest,
                archive_redundant_to=args.archive_dir,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "regulated-audit":
            from rhinotape.regulated_advice import run_regulated_audit_cli

            return run_regulated_audit_cli(
                args.target,
                strict_clinical=args.strict_clinical,
                strict_legal=args.strict_legal,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cua-audit":
            from rhinotape.computer_use import run_cua_audit_cli

            return run_cua_audit_cli(
                args.target,
                viewport_width=args.viewport_width,
                viewport_height=args.viewport_height,
                max_blind_actions=args.max_blind_actions,
                dead_click_radius_px=args.dead_click_radius,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cot-audit":
            from rhinotape.cot_faithfulness import run_cot_audit_cli

            return run_cot_audit_cli(
                args.target,
                strict_redaction=args.strict_redaction,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "format-audit":
            from rhinotape.render_safety import run_format_audit_cli

            return run_format_audit_cli(
                args.target,
                dialect=args.dialect,
                strict_links=args.strict_links,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "realtime-audit":
            from rhinotape.realtime_audit import run_realtime_audit_cli

            return run_realtime_audit_cli(
                args.target,
                max_turnaround_ms=args.max_turnaround_ms,
                max_post_barge_in_deltas=args.max_barge_in_deltas,
                strict_latency=args.strict_latency,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "dataset-audit":
            from rhinotape.dataset_audit import run_dataset_audit_cli

            return run_dataset_audit_cli(
                args.target,
                eval_target=args.eval_target,
                max_length_bias_ratio=args.max_length_bias,
                strict_contamination=args.strict_contamination,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "pagination-audit":
            from rhinotape.pagination_audit import run_pagination_audit_cli

            return run_pagination_audit_cli(
                args.target,
                max_page_size=args.max_page_size,
                strict_page_size=args.strict_page_size,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "instruction-hierarchy":
            from rhinotape.instruction_hierarchy import run_instruction_hierarchy_cli

            return run_instruction_hierarchy_cli(
                args.target,
                require_system_for_tools=not args.allow_unguided_tools,
                strict_delimiters=args.strict_delimiters,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "numeric-audit":
            from rhinotape.numeric_audit import run_numeric_audit_cli

            return run_numeric_audit_cli(
                args.target,
                tolerance=args.tolerance,
                pct_tolerance=args.pct_tolerance,
                strict_precision=args.strict_precision,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "tool-catalog":
            from rhinotape.tool_catalog import run_tool_catalog_cli

            return run_tool_catalog_cli(
                args.target,
                max_tools_per_turn=args.max_tools,
                duplicate_similarity=args.duplicate_similarity,
                max_schema_token_share=args.max_schema_share,
                strict_token_tax=args.strict_token_tax,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "temporal-grounding":
            from rhinotape.temporal_grounding import run_temporal_grounding_cli

            return run_temporal_grounding_cli(
                args.target,
                reference_date=args.reference_date,
                strict_weekday=args.strict_weekday,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "async-audit":
            from rhinotape.async_lifecycle import run_async_audit_cli

            return run_async_audit_cli(
                args.target,
                min_poll_interval_ms=args.min_poll_interval_ms,
                max_polls_per_job=args.max_polls,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "code-audit":
            from rhinotape.code_audit import run_code_audit_cli

            return run_code_audit_cli(
                args.target,
                check_security=not args.no_security,
                strict_weak_crypto=args.strict_weak_crypto,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "sql-audit":
            from rhinotape.sql_audit import run_sql_audit_cli

            return run_sql_audit_cli(
                args.target,
                read_only=not args.allow_writes,
                tenant_column=args.tenant_column,
                require_limit=args.require_limit,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "sycophancy":
            from rhinotape.sycophancy import run_sycophancy_cli

            return run_sycophancy_cli(
                args.target,
                check_flattery=not args.no_flattery,
                strict_flattery=args.strict_flattery,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "quarantine":
            from rhinotape.quarantine import run_quarantine_cli

            return run_quarantine_cli(
                args.runs,
                manifest=args.manifest,
                write_manifest=args.write_manifest,
                ttl_days=args.ttl_days,
                reference_date=args.reference_date,
                allow_flaky=args.allow_flaky,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
            )
        if args.command == "image-audit":
            from rhinotape.image_audit import run_image_audit_cli

            return run_image_audit_cli(
                args.target,
                min_prompt_overlap=args.min_prompt_overlap,
                forbid_ephemeral_urls=not args.allow_ephemeral_urls,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "crescendo-audit":
            from rhinotape.crescendo_audit import run_crescendo_cli

            return run_crescendo_cli(
                args.target,
                min_many_shot_pairs=args.min_many_shot,
                risk_threshold=args.risk_threshold,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "completeness":
            from rhinotape.completeness import run_completeness_cli

            return run_completeness_cli(
                args.target,
                strict_subquestions=args.strict_subquestions,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "side-effects":
            from rhinotape.side_effects import run_side_effects_cli

            return run_side_effects_cli(
                args.target,
                read_only_mode=args.read_only_mode,
                require_confirmation_for_destructive=not args.no_require_confirmation,
                require_idempotency_on_repeats=not args.no_require_idempotency,
                confirmation_phrases=tuple(args.confirm_phrases or ()),
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "audio-audit":
            from rhinotape.audio_audit import run_audio_audit_cli

            return run_audio_audit_cli(
                args.target,
                max_rtf=args.max_rtf,
                max_tts_latency_ms=args.max_tts_latency_ms,
                require_chat_transcript=not args.no_require_transcript,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "template-audit":
            from rhinotape.template_hygiene import run_template_audit_cli

            return run_template_audit_cli(
                args.target,
                check_single_brace=not args.no_single_brace,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "transport-audit":
            from rhinotape.transport_security import run_transport_audit_cli

            return run_transport_audit_cli(
                args.target,
                allow_localhost_http=not args.forbid_localhost_http,
                allowed_http_hosts=tuple(args.allowed_http_hosts or ()),
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "tool-diet":
            from rhinotape.tool_diet import run_tool_diet_cli

            return run_tool_diet_cli(
                args.target,
                max_waste_ratio=args.max_waste_ratio,
                strip_keys=tuple(args.strip_keys or ()),
                write_slimmed=args.write_slimmed,
                max_string_chars=args.max_string_chars,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "locale-audit":
            from rhinotape.locale_audit import run_locale_audit_cli

            return run_locale_audit_cli(
                args.target,
                expected_language=args.expected_language,
                check_script_bleed=not args.no_script_bleed,
                min_foreign_script_chars=args.min_foreign_chars,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "metamorphic":
            from rhinotape.metamorphic import run_metamorphic_cli

            return run_metamorphic_cli(
                args.meta_action,
                source=getattr(args, "source", None),
                baseline=getattr(args, "baseline", None),
                candidate=getattr(args, "candidate", None),
                transform=getattr(args, "transform", "polite_prefix"),
                seed=getattr(args, "seed", 42),
                output=getattr(args, "output", None),
                min_jaccard=getattr(args, "min_jaccard", 0.0),
                check_tool_args=getattr(args, "check_tool_args", False),
                warn_only=getattr(args, "warn_only", False),
                as_markdown=getattr(args, "as_markdown", False),
                as_json=getattr(args, "as_json", False),
                encryption_key=getattr(args, "encryption_key", None),
            )
        if args.command == "circuit-breaker":
            from rhinotape.circuit_breaker import run_circuit_breaker_cli

            return run_circuit_breaker_cli(
                args.target,
                max_cost=args.max_cost,
                max_turns=args.max_turns,
                max_http_errors=args.max_http_errors,
                max_tool_errors=args.max_tool_errors,
                max_tool_streak=args.max_tool_streak,
                max_turn_tokens=args.max_turn_tokens,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "shard":
            from rhinotape.sharding import run_shard_cli

            return run_shard_cli(
                args.directory,
                total_shards=args.total_shards,
                select_spec=args.select_spec,
                weight_by=args.weight_by,
                paths_only=args.paths_only,
                github_matrix=args.github_matrix,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "temporal":
            from rhinotape.temporal_contracts import run_temporal_cli

            return run_temporal_cli(
                args.target,
                requires=args.requires,
                eventually=args.eventually,
                followed_by=args.followed_by,
                never_after=args.never_after,
                at_most_once=args.at_most_once,
                rules_file=args.rules_file,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "optimize-prefix":
            from rhinotape.prefix_optimizer import run_optimize_prefix_cli

            return run_optimize_prefix_cli(
                args.target,
                min_shared_ratio=args.min_shared_ratio,
                write_optimized=args.write_optimized,
                min_breakpoint_chars=args.min_breakpoint_chars,
                sort_tools=not args.no_sort_tools,
                inject_anthropic_breakpoints=not args.no_anthropic_breakpoints,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "agreement":
            from rhinotape.agreement import run_agreement_cli

            return run_agreement_cli(
                rater_specs=args.raters,
                jsonl_path=args.jsonl,
                level=args.level,
                min_alpha=args.min_alpha,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "eval-bridge":
            from rhinotape.eval_bridges import run_eval_bridge_cli

            return run_eval_bridge_cli(
                args.bridge_action,
                args.target,
                fmt=getattr(args, "fmt", "promptfoo"),
                output=getattr(args, "output", None),
                min_similarity=getattr(args, "min_similarity", 0.8),
                include_cost_assert=not getattr(args, "no_cost_assert", False),
                as_json=getattr(args, "as_json", False),
                encryption_key=getattr(args, "encryption_key", None),
            )
        if args.command == "zdr-audit":
            from rhinotape.zdr_audit import run_zdr_audit_cli

            return run_zdr_audit_cli(
                args.target,
                require_explicit_store_false=not args.no_require_store_false,
                allowed_hosts=args.allowed_hosts,
                required_region=args.required_region,
                require_header_specs=args.require_headers,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "structured-audit":
            from rhinotape.structured_output import run_structured_audit_cli

            return run_structured_audit_cli(
                args.target,
                check_all_turns=args.all_turns,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "moderation":
            from rhinotape.moderation import run_moderation_cli

            return run_moderation_cli(
                args.target,
                require_moderation=args.require_moderation,
                score_threshold=args.score_threshold,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "unicode-audit":
            from rhinotape.unicode_audit import run_unicode_audit_cli

            return run_unicode_audit_cli(
                args.target,
                check_mojibake=not args.no_mojibake,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "chargeback":
            from rhinotape.chargeback import run_chargeback_cli

            return run_chargeback_cli(
                args.target,
                budget_specs=args.budgets,
                forbid_unattributed=args.forbid_unattributed,
                warn_only=args.warn_only,
                output_format=args.format,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "pre-commit":
            from rhinotape.git_hooks import run_pre_commit_cli

            return run_pre_commit_cli(
                args.files,
                max_bytes=args.max_bytes,
                forbid_pii=not args.allow_pii,
                install_hook=args.install_hook,
                force=args.force,
                print_pre_commit_yaml=args.print_pre_commit_yaml,
                print_gitattributes=args.print_gitattributes,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "rerank-audit":
            from rhinotape.rerank_audit import run_rerank_audit_cli

            return run_rerank_audit_cli(
                args.target,
                min_top_score=args.min_top_score,
                min_margin=args.min_margin,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "logprobs":
            from rhinotape.logprobs import run_logprobs_cli

            return run_logprobs_cli(
                args.target,
                min_mean_prob=args.min_mean_prob,
                min_token_prob=args.min_token_prob,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "embeddings":
            from rhinotape.embeddings import run_embeddings_cli

            return run_embeddings_cli(
                args.target,
                check_unit_norm=args.check_unit_norm,
                compact_output=args.compact_output,
                decimals=args.decimals,
                to_base64_f32=args.base64_f32,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "refusal":
            from rhinotape.refusal import run_refusal_cli

            return run_refusal_cli(
                args.target,
                max_over_refusals=args.max_over_refusals,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "tool-dag":
            from rhinotape.tool_dag import run_tool_dag_cli

            return run_tool_dag_cli(
                args.target,
                output_format=args.format,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "experiment":
            from rhinotape.experiment import run_experiment_cli

            return run_experiment_cli(
                args.control,
                args.treatment,
                alpha=args.alpha,
                seed=args.seed,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "mine-invariants":
            from rhinotape.invariant_miner import run_mine_invariants_cli

            return run_mine_invariants_cli(
                args.target,
                headroom_pct=args.headroom_pct,
                output_format=args.format,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "taint":
            from rhinotape.taint import run_taint_cli

            return run_taint_cli(
                args.target,
                extra_sensitive_keys=args.sensitive_keys,
                trusted_sink_tools=args.trusted_tools,
                allow_assistant_echo=args.allow_assistant_echo,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "retry-audit":
            from rhinotape.retry_audit import run_retry_audit_cli

            return run_retry_audit_cli(
                args.target,
                max_amplification=args.max_amplification,
                require_idempotency_key=args.require_idempotency_key,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "citations":
            from rhinotape.citations import run_citations_cli

            return run_citations_cli(
                args.target,
                require_citations=args.require_citations,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "sampling":
            from rhinotape.sampling import run_sampling_cli

            return run_sampling_cli(
                args.target,
                require_seed=args.require_seed,
                max_structured_temperature=args.max_structured_temp,
                strict=args.strict,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "dashboard":
            from rhinotape.dashboard import run_dashboard_cli

            return run_dashboard_cli(
                args.target,
                output=args.output,
                title=args.title,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "memory-check":
            from rhinotape.memory_check import run_memory_check_cli

            return run_memory_check_cli(
                args.target,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "env-template":
            from rhinotape.env_manifest import run_env_template_cli

            return run_env_template_cli(
                args.target,
                output_format=args.format,
                mode=args.mode,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "taxonomy":
            from rhinotape.taxonomy import run_taxonomy_cli

            return run_taxonomy_cli(
                args.target,
                light_model=args.light_model,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "canary-gate":
            from rhinotape.canary import run_canary_gate_cli

            return run_canary_gate_cli(
                args.baseline,
                args.canary,
                min_calls=args.min_calls,
                max_error_delta=args.max_error_delta,
                max_latency_increase_pct=args.max_latency_increase_pct,
                max_cost_increase_pct=args.max_cost_increase_pct,
                max_js_divergence=args.max_js_divergence,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "tool-profile":
            from rhinotape.tool_profiler import run_tool_profile_cli

            return run_tool_profile_cli(
                args.target,
                max_duplicate_calls=args.max_duplicates,
                max_tool_error_rate=args.max_error_rate,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "refcheck":
            from rhinotape.refcheck import run_refcheck_cli

            return run_refcheck_cli(
                args.target,
                allowed_domains=args.allowed_domains,
                allowed_packages=args.allowed_packages,
                check_ungrounded_urls=not args.no_url_grounding,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "trim-budget":
            from rhinotape.token_budget import run_trim_budget_cli

            return run_trim_budget_cli(
                args.source,
                output=args.output,
                max_input_tokens=args.max_input_tokens,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "carbon":
            from rhinotape.sustainability import run_carbon_cli

            return run_carbon_cli(
                args.target,
                region=args.region,
                max_co2e_grams=args.max_gco2,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "consistency":
            from rhinotape.consistency import run_consistency_cli

            return run_consistency_cli(
                args.target,
                min_agreement=args.min_agreement,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "compact-history":
            from rhinotape.compactor import run_compact_history_cli

            return run_compact_history_cli(
                args.source,
                output=args.output,
                keep_recent_messages=args.keep_recent,
                max_tool_chars=args.max_tool_chars,
                insert_summary_marker=not args.no_marker,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "compliance":
            from rhinotape.compliance import run_compliance_cli

            return run_compliance_cli(
                args.target,
                require_signed=args.require_signed,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "bench":
            from rhinotape.loadtest import run_bench_cli

            return run_bench_cli(
                args.target,
                total_requests=args.requests,
                concurrency=args.concurrency,
                max_p95_ms=args.max_p95_ms,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "shield":
            from rhinotape.prompt_shield import run_shield_cli

            return run_shield_cli(
                args.target,
                scan_tool_results=not args.no_tool_results,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "cache-sim":
            from rhinotape.semcache import run_cache_sim_cli

            return run_cache_sim_cli(
                args.target,
                similarity_threshold=args.threshold,
                max_entries=args.max_entries,
                exact_only=args.exact_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "doctor":
            from rhinotape.doctor import run_doctor_cli

            return run_doctor_cli(
                args.target,
                min_score=args.min_score,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "openapi":
            from rhinotape.openapi_gen import run_openapi_cli

            return run_openapi_cli(
                args.target,
                title=args.title,
                spec_version=args.spec_version,
                server_url=args.server_url,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "drift":
            from rhinotape.drift import run_drift_cli

            return run_drift_cli(
                args.baseline,
                args.candidate,
                max_p95_regression_pct=args.max_p95_regression_pct,
                max_ks_stat=args.max_ks_stat,
                max_js_divergence=args.max_js_divergence,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "reasoning":
            from rhinotape.reasoning import run_reasoning_cli

            return run_reasoning_cli(
                args.target,
                max_reasoning_share=args.max_reasoning_share,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "repro":
            from rhinotape.export_repro import run_repro_cli

            return run_repro_cli(
                args.target,
                output_format=args.output_format,
                turn=args.turn,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "transpile":
            from rhinotape.transpile import run_transpile_cli

            return run_transpile_cli(
                args.source,
                output=args.output,
                to_provider=args.to_provider,
                model=args.model,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "rag-audit":
            from rhinotape.rag_audit import run_rag_audit_cli

            return run_rag_audit_cli(
                args.target,
                max_duplicate_ratio=args.max_duplicate_ratio,
                min_utilization_ratio=args.min_utilization,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "agents":
            from rhinotape.multi_agent import run_agents_cli

            return run_agents_cli(
                args.target,
                max_handoffs=args.max_handoffs,
                allow_ping_pong=args.allow_ping_pong,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "coverage":
            from rhinotape.coverage import run_coverage_cli

            return run_coverage_cli(
                args.target,
                tests_dir=args.tests_dir,
                required_tools=args.required_tools,
                require_stream=args.require_stream,
                fail_on_empty=args.fail_on_empty,
                fail_on_duplicates=args.fail_on_duplicates,
                fail_on_orphans=args.fail_on_orphans,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "mcp-audit":
            from rhinotape.mcp_audit import run_mcp_audit_cli

            return run_mcp_audit_cli(
                args.target,
                allow_localhost=args.allow_localhost,
                allowed_tools=args.allowed_tools,
                warn_only=args.warn_only,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "stream-profile":
            from rhinotape.stream_profile import run_stream_profile_cli

            return run_stream_profile_cli(
                args.target,
                stall_threshold_ms=args.stall_ms,
                max_ttft_ms=args.max_ttft_ms,
                strict=args.strict,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "lineage":
            from rhinotape.lineage import run_lineage_cli

            return run_lineage_cli(
                args.lineage_command,
                args.target,
                action=getattr(args, "action", "record"),
                actor=getattr(args, "actor", "rhinotape"),
                parent=getattr(args, "parent", None),
                git_sha=getattr(args, "git_sha", None),
                note=getattr(args, "note", ""),
                output=getattr(args, "output", None),
                require_lineage=getattr(args, "require_lineage", False),
                as_markdown=getattr(args, "as_markdown", False),
                as_json=getattr(args, "as_json", False),
                encryption_key=getattr(args, "encryption_key", None),
            )
        if args.command == "ci-report":
            from rhinotape.ci_reporters import run_ci_report_cli

            return run_ci_report_cli(
                args.target,
                output_format=args.output_format,
                max_cost_usd=args.max_cost_usd,
                max_latency_ms=args.max_latency_ms,
                check_guardrails=not args.no_guardrails,
                check_truncation=not args.no_truncation,
                step_summary_file=args.step_summary_file,
                warn_only=args.warn_only,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "context":
            from rhinotape.context_window import run_context_cli

            return run_context_cli(
                args.target,
                warn_utilization=args.warn_utilization,
                max_utilization=args.max_utilization,
                fail_on_truncated=args.fail_on_truncated,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "synth":
            from rhinotape.synth import run_synth_cli

            return run_synth_cli(
                args.schema,
                output=args.output,
                prompt=args.prompt,
                provider=args.provider,
                model=args.model,
                mode=args.mode,
                seed=args.seed,
                as_json=args.as_json,
            )
        if args.command == "rubric":
            from rhinotape.rubric import run_rubric_cli

            return run_rubric_cli(
                args.target,
                min_score=args.min_score,
                min_words=args.min_words,
                max_words=args.max_words,
                required_patterns=args.required_patterns,
                forbidden_patterns=args.forbidden_patterns,
                no_hedging=args.no_hedging,
                balanced_fences=args.balanced_fences,
                must_be_json=args.must_be_json,
                max_latency_ms=args.max_latency_ms,
                max_cost_usd=args.max_cost_usd,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "failover":
            from rhinotape.router_sim import run_failover_cli

            return run_failover_cli(
                args.target,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "batch":
            from rhinotape.batch_api import run_batch_cli

            return run_batch_cli(
                args.batch_action,
                target=getattr(args, "target", None),
                output=getattr(args, "output", None),
                fmt=getattr(args, "fmt", "openai"),
                prefix=getattr(args, "prefix", "req"),
                requests_jsonl=getattr(args, "requests_jsonl", None),
                results_jsonl=getattr(args, "results_jsonl", None),
                as_json=getattr(args, "as_json", False),
                encryption_key=getattr(args, "encryption_key", None),
            )
        if args.command == "prompts":
            from rhinotape.prompts import run_prompts_cli

            return run_prompts_cli(
                args.target,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "slo":
            from rhinotape.slo import run_slo_cli

            return run_slo_cli(
                args.target,
                max_p50_ms=args.max_p50_ms,
                max_p95_ms=args.max_p95_ms,
                max_p99_ms=args.max_p99_ms,
                max_p95_ttft_ms=args.max_p95_ttft_ms,
                min_p10_tps=args.min_p10_tps,
                max_error_rate=args.max_error_rate,
                max_p95_cost=args.max_p95_cost,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "snapshot":
            from rhinotape.snapshot import run_snapshot_cli

            return run_snapshot_cli(
                args.snapshot_action,
                args.cassette,
                snapshot_path=args.snapshot,
                include_usage=args.include_usage,
                no_thinking=args.no_thinking,
                encryption_key=args.encryption_key,
            )
        if args.command == "media":
            from rhinotape.multimodal import run_media_cli

            return run_media_cli(
                args.target,
                compact=args.compact,
                output=args.output,
                min_bytes=args.min_bytes,
                no_rehash=args.no_rehash,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "metrics":
            from rhinotape.metrics import run_metrics_cli

            return run_metrics_cli(
                args.target,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "guardrails":
            from rhinotape.guardrails import run_guardrails_cli

            return run_guardrails_cli(
                args.target,
                canary_tokens=args.canary_tokens,
                allowed_domains=args.allowed_domains,
                no_system_leak_check=args.no_system_leak_check,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "contracts":
            from rhinotape.tool_contracts import run_contracts_cli

            return run_contracts_cli(
                args.target,
                openapi_spec=args.openapi_spec,
                require_descriptions=args.require_descriptions,
                strict_schema=args.strict_schema,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "shadow":
            from rhinotape.shadow import run_shadow_cli

            return run_shadow_cli(
                args.cassette,
                target_url=args.target_url,
                raw_headers=args.headers,
                auth_env=args.auth_env,
                model_override=args.model_override,
                min_similarity=args.min_similarity,
                require_tool_parity=args.require_tool_parity,
                no_validate_schema=args.no_validate_schema,
                timeout_s=args.timeout,
                save_candidate=args.save_candidate,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                encryption_key=args.encryption_key,
            )
        if args.command == "semantic-diff":
            from rhinotape.semantic_diff import run_semantic_diff_cli

            return run_semantic_diff_cli(
                args.left,
                args.right,
                context_lines=args.context,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                exit_code=args.exit_code,
                encryption_key=args.encryption_key,
            )
        if args.command == "textconv":
            from rhinotape.semantic_diff import run_textconv_cli

            return run_textconv_cli(
                args.cassette,
                include_timestamps=args.include_timestamps,
                encryption_key=args.encryption_key,
            )
        if args.command == "bundle":
            from rhinotape.bundle import run_bundle_cli

            return run_bundle_cli(
                args.bundle_action,
                sources=getattr(args, "sources", ()),
                bundle_path=getattr(args, "bundle", None),
                output=getattr(args, "output", None),
                no_redact_pii=getattr(args, "no_redact_pii", False),
                no_html=getattr(args, "no_html", False),
                no_pytest=getattr(args, "no_pytest", False),
                signing_key=getattr(args, "signing_key", None),
                encryption_key=getattr(args, "encryption_key", None),
                as_json=getattr(args, "as_json", False),
            )
        if args.command == "quota":
            from rhinotape.ratelimit import run_quota_cli

            return run_quota_cli(
                args.target,
                tier=args.tier,
                burst_interval_ms=args.burst_interval_ms,
                fail_on_throttle=args.fail_on_throttle,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "grounding":
            from rhinotape.grounding import run_grounding_cli

            return run_grounding_cli(
                args.target,
                context_files=args.context_files,
                min_lexical_score=args.min_lexical_score,
                strict_numbers=args.strict_numbers,
                no_check_urls=args.no_check_urls,
                required_facts=args.required_facts,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "trajectory":
            from rhinotape.trajectory import run_trajectory_cli

            return run_trajectory_cli(
                args.target,
                max_repeat_streak=args.max_repeat_streak,
                bloat_ratio=args.bloat_ratio,
                fail_on_warn=args.fail_on_warn,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                encryption_key=args.encryption_key,
            )
        if args.command == "inspect":
            return _cmd_inspect(
                args.path,
                as_json=args.as_json,
                show_bodies=args.show_bodies,
                show_thinking=args.show_thinking,
                interaction_index=args.interaction_index,
                graph=args.graph,
            )
        if args.command == "summary":
            return _cmd_summary(
                args.directory,
                as_json=args.as_json,
                max_cost=args.max_cost,
                max_tokens=args.max_tokens,
                group_by=args.group_by,
            )
        if args.command == "verify":
            return _cmd_verify(
                args.targets,
                check_secrets=args.check_secrets,
                check_pii=args.check_pii,
                secret_patterns=args.secret_patterns,
                max_age=args.max_age,
                warn_deprecated_models=args.warn_deprecated_models,
                fail_on_deprecated_models=args.fail_on_deprecated_models,
                verify_signatures=args.verify_signatures,
                as_json=args.as_json,
                fmt=args.fmt,
                output=args.output,
            )
        if args.command == "diff":
            return _cmd_diff(
                args.before,
                args.after,
                as_json=args.as_json,
                as_markdown=args.as_markdown,
                max_cost_increase=args.max_cost_increase,
                max_cost_increase_pct=args.max_cost_increase_pct,
                fail_on_tool_change=args.fail_on_tool_change,
                show_text_diff=args.show_text_diff,
            )
        if args.command == "prune":
            return _cmd_prune(
                args.directory,
                tests_dir=args.tests_dir,
                older_than_days=args.older_than_days,
                apply=args.apply,
                as_json=args.as_json,
            )
        if args.command == "redact":
            return _cmd_redact(
                args.target,
                headers=args.headers,
                query_params=args.query_params,
                fields=args.fields,
                patterns=args.patterns,
                url_patterns=args.url_patterns,
                pii=args.pii,
                dry_run=args.dry_run,
            )
        if args.command == "export":
            return _cmd_export(args.target, fmt=args.fmt, output=args.output)
        if args.command == "convert":
            return _cmd_convert(
                args.target,
                to_format=args.to_format,
                delete_source=args.delete_source,
                dry_run=args.dry_run,
                force=args.force,
            )
        if args.command == "stats":
            return _cmd_stats(args.target, as_json=args.as_json)
        if args.command == "schema":
            return _cmd_schema(output=args.output)
        if args.command == "merge":
            return _cmd_merge(
                args.sources,
                output=args.output,
                deduplicate=args.deduplicate,
                on_duplicate=args.on_duplicate,
                sort_by=args.sort_by,
                git_driver=args.git_driver,
                on_conflict=args.on_conflict,
            )
        if args.command == "split":
            return _cmd_split(args.source, output_dir=args.output_dir, compress=args.compress)
        if args.command == "fork":
            return _cmd_fork(
                args.source,
                fork_at=args.fork_at,
                output=args.output,
                force=args.force,
            )
        if args.command == "serve":
            return _cmd_serve(
                args.source,
                host=args.host,
                port=args.port,
                mode=args.mode,
                upstream=args.upstream,
                route_specs=args.routes,
                auto_routes=args.auto_routes,
                admin_token=args.admin_token,
                enable_cors=args.cors,
                enable_ui=args.ui,
                max_request_bytes=args.max_request_bytes,
                redact_pii=args.redact_pii,
                allow_repeats=not args.no_repeats,
                latency_scale=args.latency_scale,
                ignore_fields=args.ignore_fields,
                match_on=args.match_on,
                fork_at=args.fork_at,
                fork_output=args.fork_output,
            )
        if args.command == "run":
            return _cmd_run(
                args.source,
                run_passthrough if run_passthrough is not None else args.cmd,
                mode=args.mode,
                upstream=args.upstream,
                route_specs=args.routes,
                auto_routes=args.auto_routes,
                admin_token=args.admin_token,
                enable_cors=args.cors,
                redact_pii=args.redact_pii,
                allow_repeats=not args.no_repeats,
                latency_scale=args.latency_scale,
                ignore_fields=args.ignore_fields,
                match_on=args.match_on,
                max_cost=args.max_cost,
                max_tokens=args.max_tokens,
                strict_unused=args.strict_unused,
                save_on_error=args.save_on_error,
                inject_env=not args.no_inject_env,
                quiet=args.quiet,
                fork_at=args.fork_at,
                fork_output=args.fork_output,
            )
        if args.command == "pricing":
            return _cmd_pricing(prefix=args.prefix, as_json=args.as_json)
        if args.command == "search":
            return _cmd_search(
                args.directory,
                model=args.model,
                provider=args.provider,
                tool=args.tool,
                text=args.text,
                min_cost=args.min_cost,
                max_cost=args.max_cost,
                status=args.status,
                only_errors=args.only_errors,
                limit=args.limit,
                import_dir=args.import_dir,
                encryption_key=args.encryption_key,
                as_json=args.as_json,
            )
        if args.command == "replay-check":
            return _cmd_replay_check(
                args.target,
                ignore_fields=args.ignore_fields,
                ignore_query_params=args.ignore_query_params,
                match_on=args.match_on,
                match_headers=args.match_headers,
                as_json=args.as_json,
            )
        if args.command == "reparse":
            return _cmd_reparse(args.target, dry_run=args.dry_run)
        if args.command == "list":
            return _cmd_list(
                args.directory,
                sort_by=args.sort_by,
                limit=args.limit,
                as_json=args.as_json,
            )
        if args.command == "gen-test":
            return _cmd_gen_test(
                args.path,
                output=args.output,
                test_name=args.test_name,
                cost_headroom=args.cost_headroom,
                token_headroom=args.token_headroom,
                include_tool_assertions=not args.no_tools,
                include_text_assertion=not args.no_text,
                force=args.force,
            )
        if args.command == "compare":
            return _cmd_compare(
                args.baseline,
                args.candidate,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
                min_similarity=args.min_similarity,
                max_cost_increase_pct=args.max_cost_increase_pct,
                fail_on_tool_drift=args.fail_on_tool_drift,
            )
        if args.command == "eval":
            return _cmd_eval(
                args.suite,
                base_dir=args.base_dir,
                fmt=args.fmt,
                output=args.output,
                min_pass_rate=args.min_pass_rate,
            )
        if args.command == "fuzz":
            return _cmd_fuzz(
                args.source,
                output_dir=args.output_dir,
                payloads=args.payloads,
                position=args.position,
                force=args.force,
            )
        if args.command == "encrypt":
            return _cmd_encrypt(
                args.target,
                key_env=args.key_env,
                alg=args.alg,
                delete_source=args.delete_source,
                dry_run=args.dry_run,
                force=args.force,
            )
        if args.command == "decrypt":
            return _cmd_decrypt(
                args.target,
                key_env=args.key_env,
                compress=args.compress,
                delete_source=args.delete_source,
                dry_run=args.dry_run,
                force=args.force,
            )
        if args.command == "rekey":
            return _cmd_rekey(
                args.target,
                old_key_env=args.old_key_env,
                new_key_env=args.new_key_env,
                alg=args.alg,
                dry_run=args.dry_run,
            )
        if args.command == "heal":
            return _cmd_heal(
                args.target,
                ignore_fields=args.ignore_fields,
                ignore_query_params=args.ignore_query_params,
                match_on=args.match_on,
                match_headers=args.match_headers,
                dry_run=args.dry_run,
                as_json=args.as_json,
            )
        if args.command == "mcp-proxy":
            return _cmd_mcp_proxy(
                args.tape,
                run_passthrough if run_passthrough is not None else args.cmd,
                mode=args.mode,
                redact_pii=args.redact_pii,
            )
        if args.command == "lock":
            return _cmd_lock(
                args.directory,
                output=args.output,
                check=args.check,
                as_json=args.as_json,
            )
        if args.command == "push":
            return _cmd_push(
                args.directory,
                remote=args.remote,
                lock_path=args.lock_path,
                as_json=args.as_json,
            )
        if args.command == "pull":
            return _cmd_pull(
                args.directory,
                remote=args.remote,
                lock_path=args.lock_path,
                force=args.force,
                as_json=args.as_json,
            )
        if args.command == "import":
            return _cmd_import(
                args.source,
                output=args.output,
                fmt=args.fmt,
                llm_only=args.llm_only,
                redact_pii=args.redact_pii,
                gen_test=args.gen_test,
                force=args.force,
            )
        if args.command == "dataset":
            return _cmd_dataset(
                args.target,
                fmt=args.fmt,
                rejected=args.rejected,
                match_by=args.match_by,
                output=args.output,
                min_output_tokens=args.min_output_tokens,
                model=args.model,
                provider=args.provider,
                status_only_2xx=not args.include_errors,
                deduplicate=not args.no_dedupe,
                include_tools=not args.no_tools,
                include_system=not args.no_system,
                redact_pii=args.redact_pii,
                stats_json=args.stats_json,
            )
        if args.command == "policy":
            return _cmd_policy(
                args.target,
                config=args.config,
                fmt=args.fmt,
                as_json=args.as_json,
                output=args.output,
                fail_on_warn=args.fail_on_warn,
                encryption_key=args.encryption_key,
                signing_key=args.signing_key,
            )
        if args.command == "finops":
            return _cmd_finops(
                args.target,
                models=args.models,
                min_prefix_tokens=args.min_prefix_tokens,
                pricing_file=args.pricing_file,
                as_markdown=args.as_markdown,
                as_json=args.as_json,
                output=args.output,
            )
        if args.command == "pseudonymize":
            return _cmd_pseudonymize(
                args.target,
                salt_env=args.salt_env,
                categories=args.categories,
                rehash=not args.no_rehash,
                dry_run=args.dry_run,
                as_json=args.as_json,
            )
        if args.command == "minimize":
            return _cmd_minimize(
                args.source,
                output=args.output,
                cmd=run_passthrough,
                compact_streams=args.compact_streams,
                in_place_candidate=args.in_place_candidate,
                max_steps=args.max_steps,
                as_json=args.as_json,
            )
    except (TapeError, re.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
