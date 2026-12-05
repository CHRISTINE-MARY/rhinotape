"""Tests for compact compressed/encrypted cassette serialization and memoized multi-turn verify."""

from __future__ import annotations

import base64
import gzip
import json
import re
import time
from pathlib import Path
from typing import Any

import pytest

from rhinotape import Cassette, CassetteBuilder, decrypt_bytes
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    ToolCall,
    Usage,
)
from rhinotape.sarif import (
    MAX_SECRET_SCAN_CACHE_SIZE,
    MIN_SECRET_SCAN_CACHE_LEN,
    SecretScanCache,
    build_sarif_report,
    compile_verify_patterns,
)


def _build_multi_turn_cassette(
    path: Path,
    *,
    turns: int = 40,
    system_prompt: str | None = None,
    num_tools: int = 30,
    leak_turn0_prompt: str | None = None,
    leak_turn15_reply: str | None = None,
) -> Cassette:
    sys_text = (
        system_prompt
        or (
            "You are an autonomous production reliability engineer operating under strict safety "
            "guidelines. Always inspect metrics, logs, traces, and rollout history before acting. "
        )
        * 82
    )  # ~15 KB
    tools: list[dict[str, Any]] = [
        {
            "name": f"diag_tool_{i:02d}",
            "description": (
                f"Diagnostic tool #{i:02d} querying service health metrics, pod lifecycle events, "
                f"and alert routing rules for subsystem {i:02d}."
            ),
            "input_schema": {
                "type": "object",
                "required": ["service", "window_minutes"],
                "properties": {
                    "service": {
                        "type": "string",
                        "description": f"Canonical service name in cluster for tool {i:02d}.",
                    },
                    "window_minutes": {
                        "type": "integer",
                        "description": f"Lookback window in minutes (1..1440) for tool {i:02d}.",
                    },
                },
            },
        }
        for i in range(num_tools)
    ]

    messages: list[dict[str, Any]] = []
    interactions: list[Interaction] = []
    for turn in range(turns):
        if turn == 0 and leak_turn0_prompt is not None:
            user_text = leak_turn0_prompt
        else:
            user_text = (
                f"Turn {turn}: Inspect p99 latency on checkout-service shard-{turn % 8} "
                f"and summarize root cause."
            )
        messages.append({"role": "user", "content": user_text})
        req_body: dict[str, Any] = {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 4096,
            "system": sys_text,
            "tools": tools,
            "messages": [dict(m) for m in messages],
        }
        if turn == 15 and leak_turn15_reply is not None:
            reply_text = leak_turn15_reply
        else:
            reply_text = (
                f"Turn {turn} summary: Shard-{turn % 8} connection pool utilization is normal "
                f"with healthy upstream replicas."
            )
        resp_body: dict[str, Any] = {
            "id": f"msg_{turn:04d}",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-20250514",
            "content": [{"type": "text", "text": reply_text}],
            "usage": {"input_tokens": 5000 + turn * 100, "output_tokens": 80},
        }
        messages.append({"role": "assistant", "content": reply_text})
        interactions.append(
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://api.anthropic.com/v1/messages",
                    headers={"content-type": "application/json", "x-api-key": "[REDACTED]"},
                    body=req_body,
                    fingerprint=f"fp_{turn:04d}",
                    body_encoding="json",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body=resp_body,
                    body_encoding="json",
                ),
                latency_ms=250.0,
                llm=LLMCallSummary(
                    provider="anthropic",
                    model="claude-sonnet-4-20250514",
                    usage=Usage(input_tokens=5000 + turn * 100, output_tokens=80),
                    estimated_cost_usd=0.015,
                    text=reply_text,
                ),
            )
        )

    return Cassette(
        path=path,
        recorded_at="2026-01-15T12:00:00+00:00",
        interactions=interactions,
    )


def _naive_reference_scan(
    cassette: Cassette,
    patterns: list[tuple[str, re.Pattern[str]]],
) -> list[dict[str, str]]:
    """Reference uncached JSON-dump regex scan to verify 100% bit-for-bit identical findings."""

    def _scan_str(txt: str, loc: str) -> list[dict[str, str]]:
        if not txt:
            return []
        return [{"pattern": name, "location": loc} for name, rx in patterns if rx.search(txt)]

    findings: list[dict[str, str]] = []
    if cassette.metadata:
        findings.extend(_scan_str(json.dumps(cassette.metadata, ensure_ascii=False), "metadata"))
    for idx, inter in enumerate(cassette.interactions):
        prefix = f"interactions[{idx}]"
        findings.extend(_scan_str(inter.request.url, f"{prefix}.request.url"))
        for k, v in inter.request.headers.items():
            if v != "[REDACTED]":
                findings.extend(_scan_str(v, f"{prefix}.request.headers.{k}"))
        if inter.request.body_encoding != "empty" and inter.request.body is not None:
            req_txt = (
                base64.b64decode(inter.request.body).decode("utf-8", errors="ignore")
                if inter.request.body_encoding == "base64" and isinstance(inter.request.body, str)
                else (
                    inter.request.body
                    if isinstance(inter.request.body, str)
                    else json.dumps(inter.request.body, ensure_ascii=False)
                )
            )
            findings.extend(_scan_str(req_txt, f"{prefix}.request.body"))
        for k, v in inter.response.headers.items():
            if v != "[REDACTED]":
                findings.extend(_scan_str(v, f"{prefix}.response.headers.{k}"))
        if inter.response.body_encoding != "empty" and inter.response.body is not None:
            resp_txt = (
                base64.b64decode(inter.response.body).decode("utf-8", errors="ignore")
                if inter.response.body_encoding == "base64" and isinstance(inter.response.body, str)
                else (
                    inter.response.body
                    if isinstance(inter.response.body, str)
                    else json.dumps(inter.response.body, ensure_ascii=False)
                )
            )
            findings.extend(_scan_str(resp_txt, f"{prefix}.response.body"))
        if inter.response.stream_chunks:
            findings.extend(
                _scan_str("".join(inter.response.stream_chunks), f"{prefix}.response.stream_chunks")
            )
        findings.extend(_scan_str(inter.llm.text, f"{prefix}.llm.text"))
        findings.extend(_scan_str(inter.llm.thinking, f"{prefix}.llm.thinking"))
        for tc_idx, tc in enumerate(inter.llm.tool_calls):
            findings.extend(
                _scan_str(
                    json.dumps(tc.arguments, ensure_ascii=False),
                    f"{prefix}.llm.tool_calls[{tc_idx}].arguments",
                )
            )
    return findings


def test_cassette_to_bytes_compact_gzip_pretty_default_and_determinism(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "sample.tape.json")
        .add_openai_chat("Summarize status", reply="All systems nominal.")
        .build()
    )

    # 1. to_bytes(compress=False) defaults to pretty indent=2
    plain = cas.to_bytes(compress=False)
    assert plain.startswith(b'{\n  "schema_version": 2,\n')
    assert plain.endswith(b"\n")
    assert Cassette.from_bytes(plain).to_json() == cas.to_json()

    # Explicit indent=None on uncompressed to_bytes/to_json uses compact separators=(",", ":")
    compact_plain = cas.to_bytes(compress=False, indent=None)
    assert compact_plain.startswith(b'{"schema_version":2,"recorded_at":')
    assert compact_plain.endswith(b"\n")
    assert b'": ' not in compact_plain
    assert len(compact_plain) < len(plain)

    # 2. to_bytes(compress=True) defaults to compact JSON with separators=(",", ":")
    gz_default = cas.to_bytes(compress=True)
    assert gz_default[:2] == b"\x1f\x8b"
    # mtime=0 header bytes [4:8] and deterministic output
    assert gz_default[4:8] == b"\x00\x00\x00\x00"
    assert gz_default == cas.to_bytes(compress=True)

    decompressed = gzip.decompress(gz_default)
    assert decompressed == compact_plain
    assert decompressed.startswith(b'{"schema_version":2,')

    # Round-trips identically via Cassette.from_bytes()
    roundtripped = Cassette.from_bytes(gz_default, path=tmp_path / "sample.tape.json.gz")
    assert roundtripped.content_hash() == cas.content_hash()
    assert roundtripped.to_json() == cas.to_json()

    # 3. Explicit to_bytes(compress=True, indent=2) honors caller's indent=2
    gz_indented = cas.to_bytes(compress=True, indent=2)
    decompressed_indented = gzip.decompress(gz_indented)
    assert decompressed_indented == plain
    assert decompressed_indented.startswith(b'{\n  "schema_version": 2,\n')
    assert Cassette.from_bytes(gz_indented).content_hash() == cas.content_hash()


def test_encrypted_cassette_uses_compact_inner_json_and_honors_explicit_indent(
    tmp_path: Path,
) -> None:
    enc_path = tmp_path / "vault.tape.json.enc"
    cas = CassetteBuilder(enc_path).add_openai_chat("Hello", reply="World").build()
    key = "perf-opt-secret-key"

    # Default encrypted serialization compacts inner JSON before gzip+encrypt
    enc_default = cas.to_bytes(encryption_key=key)
    decrypted_inner = decrypt_bytes(enc_default, key)
    assert decrypted_inner.startswith(b'{"schema_version":2,')
    assert Cassette.from_bytes(enc_default, path=enc_path, encryption_key=key).to_json() == (
        cas.to_json()
    )

    # Explicit indent=2 preserves inner 2-space formatting
    enc_pretty = cas.to_bytes(encryption_key=key, indent=2)
    assert decrypt_bytes(enc_pretty, key).startswith(b'{\n  "schema_version": 2,\n')

    # Explicit indent=None compacts outer envelope as well
    enc_compact_env = cas.to_bytes(encryption_key=key, indent=None)
    assert enc_compact_env.startswith(b'{"rhinotape_encrypted":1,')
    assert Cassette.from_bytes(enc_compact_env, path=enc_path, encryption_key=key).to_json() == (
        cas.to_json()
    )

    # Cassette.save() on .gz and .enc writes compact inner payloads and loads identically
    gz_path = tmp_path / "saved.tape.json.gz"
    cas.clone(gz_path).save()
    assert gzip.decompress(gz_path.read_bytes()).startswith(b'{"schema_version":2,')
    assert Cassette.load(gz_path).content_hash() == cas.content_hash()


def test_secret_scan_cache_bounds_base64_and_custom_patterns(tmp_path: Path) -> None:
    assert MAX_SECRET_SCAN_CACHE_SIZE == 16_384
    assert MIN_SECRET_SCAN_CACHE_LEN == 24

    patterns = compile_verify_patterns(
        check_secrets=True,
        check_pii=True,
        secret_patterns=[r'"custom_token":\s*"TOK_[0-9]{6}"'],
    )
    cache = SecretScanCache(patterns, max_entries=16, min_len=24)

    for i in range(40):
        res = cache.scan_string(f"clean_repeated_payload_segment_number_{i:04d}_padding")
        assert res == ()
        assert cache.cache_size <= 16

    # Dirty string is memoized with its exact matched pattern tuple (not suppressed!)
    leaked_str = "Contact alice@example.com with key sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234"
    first_hit = cache.scan_string(leaked_str)
    second_hit = cache.scan_string(leaked_str)
    assert first_hit == ("openai_key", "pii_email")
    assert second_hit == first_hit

    # Base64 secret scan memoization
    raw_secret = b"hf_" + b"A" * 28 + b" and bob@example.org"
    b64_payload = base64.b64encode(raw_secret).decode("ascii")
    assert cache.scan_base64(b64_payload) == ("huggingface_token", "pii_email")
    assert cache.base64_cache_size == 1
    assert cache.scan_base64(b64_payload) == ("huggingface_token", "pii_email")

    # Custom cross-field JSON pattern still matches alongside leaf-level built-in/PII scans
    cas = Cassette(
        path=tmp_path / "custom.tape.json",
        metadata={"custom_token": "TOK_123456"},
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://api.openai.com/v1/chat/completions",
                    headers={},
                    body=b64_payload,
                    fingerprint="fp_b64",
                    body_encoding="base64",
                ),
                response=RecordedResponse(status_code=200, headers={}, body={"ok": True}),
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    tool_calls=(ToolCall(name="notify", arguments={"custom_token": "TOK_654321"}),),
                ),
            )
        ],
    )
    findings = cache.scan_cassette(cas)
    assert findings == _naive_reference_scan(cas, patterns)


def test_verify_40_turn_multi_turn_findings_parity_cli_and_sarif(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    openai_leak = "sk-proj-1234567890abcdefghij1234567890"
    anth_leak = "sk-ant-1234567890abcdefghij1234567890"
    tape_path = tmp_path / "dirty_40_turns.tape.json.gz"
    cas = _build_multi_turn_cassette(
        tape_path,
        turns=40,
        num_tools=10,
        leak_turn0_prompt=f"Debug issue for alice@example.com using {openai_leak}",
        leak_turn15_reply=f"Escalated to ops@corp.io with backup key {anth_leak}",
    )
    cas.save(compress=True)

    patterns = compile_verify_patterns(check_secrets=True, check_pii=True)
    expected_findings = [
        {"path": str(tape_path), **hit} for hit in _naive_reference_scan(cas, patterns)
    ]
    # Turn 0 leak repeats in request.body across all 40 turns (40 * 2 = 80)
    # Turn 15 leak appears in response.body (2) + llm.text (2) + turns 16..39 request.body (24)
    assert len(expected_findings) == 80 + 2 + 2 + 24

    # 1. CLI text mode reports every per-turn finding and exits with 1
    rc_text = cli_main(["verify", str(tape_path), "--check-secrets", "--check-pii"])
    assert rc_text == 1
    err_text = capsys.readouterr().err
    assert f"{len(expected_findings)} secret finding(s)" in err_text
    assert "interactions[0].request.body" in err_text
    assert "interactions[39].request.body" in err_text
    assert "interactions[15].llm.text" in err_text

    # 2. CLI --json mode matches naive uncached reference findings 100% bit-for-bit
    rc_json = cli_main(["verify", str(tape_path), "--check-secrets", "--check-pii", "--json"])
    assert rc_json == 1
    json_report = json.loads(capsys.readouterr().out)
    assert json_report["ok"] is False
    assert json_report["secret_findings"] == expected_findings

    # 3. CLI --format sarif and build_sarif_report produce identical SARIF v2.1.0 results
    rc_sarif = cli_main(
        ["verify", str(tape_path), "--check-secrets", "--check-pii", "--format", "sarif"]
    )
    assert rc_sarif == 1
    cli_sarif = json.loads(capsys.readouterr().out)
    direct_sarif = build_sarif_report(cas, check_secrets=True, check_pii=True)
    path_sarif = build_sarif_report(tape_path, check_secrets=True, check_pii=True)

    assert cli_sarif == direct_sarif
    assert cli_sarif == path_sarif
    sarif_results = cli_sarif["runs"][0]["results"]
    assert len(sarif_results) == len(expected_findings)
    assert {r["ruleId"] for r in sarif_results} == {"RHINO001", "RHINO002"}


def test_40_turn_large_prompt_serialize_and_verify_performance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tape_path = tmp_path / "clean_40_turns.tape.json.gz"
    cas = _build_multi_turn_cassette(tape_path, turns=40, num_tools=30)

    t0 = time.perf_counter()
    gz_bytes = cas.to_bytes(compress=True)
    serialize_s = time.perf_counter() - t0
    tape_path.write_bytes(gz_bytes)

    # Compact gzip serialization completes rapidly and stays compact
    assert serialize_s < 1.0
    assert len(gz_bytes) < 120 * 1024

    t1 = time.perf_counter()
    rc = cli_main(["verify", str(tape_path), "--check-secrets", "--check-pii", "--json"])
    verify_s = time.perf_counter() - t1
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert out["ok"] is True
    assert out["secret_findings"] == []
    assert verify_s < 1.5

    t2 = time.perf_counter()
    sarif_doc = build_sarif_report(cas, check_secrets=True, check_pii=True)
    sarif_s = time.perf_counter() - t2
    assert sarif_doc["runs"][0]["results"] == []
    assert sarif_s < 1.0
