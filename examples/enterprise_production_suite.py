"""Enterprise production showcase (100% offline, zero external keys or network calls).

Demonstrates:
1. Encrypted (.tape.json.enc) & HMAC-SHA256 signed cassettes
2. AWS Bedrock ConverseStream binary EventStream record & replay (thinking + tools + cache)
3. MCP JSON-RPC 2.0 HTTP assertions + offline MCPStdioProxy replay
4. Semantic prompt-drift auto-healing (heal=True + match_without_system_prompt)
5. Declarative .toml eval suite + red-team prompt-injection fuzzing
6. CAS lockfile push/pull integrity + OASIS SARIF v2.1.0 security verification
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import httpx

from rhinotape import (
    EVENTSTREAM_CONTENT_TYPE,
    Cassette,
    CassetteBuilder,
    Interaction,
    MCPStdioProxy,
    RecordedRequest,
    RecordedResponse,
    __version__,
    build_verify_sarif,
    encode_eventstream_stream,
    fuzz_cassette,
    match_mcp_jsonrpc,
    match_without_system_prompt,
    pull_cassettes,
    push_cassettes,
    run_eval_suite,
    tape,
    write_lockfile,
)


def main() -> None:
    print(f"rhinotape v{__version__} — Enterprise Production Suite Showcase")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tapes_dir = root / "tapes"
        tapes_dir.mkdir(parents=True, exist_ok=True)

        # 1. Encrypted & HMAC-SHA256 signed cassette (.tape.json.enc)
        enc_key = "enterprise-demo-encryption-key"
        sign_key = "enterprise-demo-signing-key"
        enc_path = tapes_dir / "billing_agent.tape.json.enc"
        (
            CassetteBuilder(enc_path)
            .add_openai_chat(
                "Summarize Q4 ARR forecast",
                reply='{"status": "ok", "arr_millions": 12.5}',
                model="gpt-4o-mini",
                input_tokens=120,
                output_tokens=24,
            )
            .build()
            .sign(sign_key)
            .save(encryption_key=enc_key)
        )
        loaded_enc = Cassette.load(enc_path, encryption_key=enc_key)
        assert loaded_enc.verify_signature(sign_key)
        with tape(enc_path, mode="replay", encryption_key=enc_key) as sess:
            with httpx.Client() as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "Summarize Q4 ARR forecast"}],
                    },
                )
            assert r.status_code == 200
            out = sess.assert_json_output(required_keys=["status", "arr_millions"])
            assert out["arr_millions"] == 12.5
        print("  [1/6] Encrypted + signed cassette replay OK")

        # 2. AWS Bedrock binary EventStream ConverseStream record & replay
        bedrock_tape = tapes_dir / "bedrock_stream.tape.json"
        bedrock_url = (
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
            "us.anthropic.claude-3-5-sonnet-20241022-v2:0/converse-stream"
        )
        wire_stream = encode_eventstream_stream(
            [
                ("messageStart", {"role": "assistant"}),
                ("contentBlockStart", {"contentBlockIndex": 0, "start": {}}),
                (
                    "contentBlockDelta",
                    {
                        "contentBlockIndex": 0,
                        "delta": {"reasoningContent": {"text": "Checking inventory"}},
                    },
                ),
                (
                    "contentBlockDelta",
                    {"contentBlockIndex": 0, "delta": {"text": "Stock healthy (42 units)."}},
                ),
                (
                    "contentBlockStart",
                    {
                        "contentBlockIndex": 1,
                        "start": {"toolUse": {"toolUseId": "tu_1", "name": "check_stock"}},
                    },
                ),
                (
                    "contentBlockDelta",
                    {
                        "contentBlockIndex": 1,
                        "delta": {"toolUse": {"input": '{"sku":"RHINO-1"}'}},
                    },
                ),
                ("contentBlockStop", {"contentBlockIndex": 1}),
                (
                    "metadata",
                    {
                        "usage": {
                            "inputTokens": 40,
                            "outputTokens": 18,
                            "cacheReadInputTokens": 20,
                        }
                    },
                ),
            ]
        )
        bedrock_mock = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                content=wire_stream,
            )
        )
        with tape(bedrock_tape, mode="record"):
            with httpx.Client(transport=bedrock_mock) as client:
                with client.stream("POST", bedrock_url, json={"messages": []}) as resp:
                    _ = b"".join(resp.iter_bytes())
        with tape(bedrock_tape, mode="replay") as br_sess:
            with httpx.Client() as client:
                with client.stream("POST", bedrock_url, json={"messages": []}) as resp:
                    _ = b"".join(resp.iter_bytes())
            br_sess.assert_provider("bedrock")
            br_sess.assert_thinking_present()
            br_sess.assert_tool_called("check_stock")
            br_sess.assert_cached_tokens_at_least(20)
        print("  [2/6] AWS Bedrock ConverseStream EventStream replay OK")

        # 3. MCP JSON-RPC 2.0 HTTP assertions & offline MCPStdioProxy
        mcp_tape = tapes_dir / "mcp_calls.tape.json"
        Cassette(
            path=mcp_tape,
            interactions=[
                Interaction(
                    request=RecordedRequest(
                        method="POST",
                        url="https://mcp.internal/rpc",
                        headers={"content-type": "application/json"},
                        body={
                            "jsonrpc": "2.0",
                            "id": "rec-1",
                            "method": "tools/call",
                            "params": {"name": "read_ticket", "arguments": {"id": "INC-42"}},
                        },
                        fingerprint="mcp-fp-1",
                    ),
                    response=RecordedResponse(
                        status_code=200,
                        headers={"content-type": "application/json"},
                        body={
                            "jsonrpc": "2.0",
                            "id": "rec-1",
                            "result": {"content": [{"type": "text", "text": "Resolved"}]},
                        },
                    ),
                )
            ],
        ).save()
        with tape(mcp_tape, mode="replay", custom_matcher=match_mcp_jsonrpc()) as mcp_sess:
            with httpx.Client() as client:
                rep_mcp = client.post(
                    "https://mcp.internal/rpc",
                    json={
                        "jsonrpc": "2.0",
                        "id": "live-99",
                        "method": "tools/call",
                        "params": {"name": "read_ticket", "arguments": {"id": "INC-42"}},
                    },
                )
                assert rep_mcp.json()["id"] == "live-99"
            mcp_sess.assert_mcp_tool_called("read_ticket", arguments_subset={"id": "INC-42"})
            mcp_sess.assert_mcp_no_errors()

        stdio_tape = tapes_dir / "mcp_stdio.tape.json"
        Cassette(
            path=stdio_tape,
            interactions=[
                Interaction(
                    request=RecordedRequest(
                        method="POST",
                        url="mcp://stdio/tools/call",
                        headers={"content-type": "application/json"},
                        body={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {"name": "ping", "arguments": {}},
                        },
                        fingerprint="stdio-1",
                    ),
                    response=RecordedResponse(
                        status_code=200,
                        headers={"content-type": "application/json"},
                        body={"jsonrpc": "2.0", "id": 1, "result": {"ok": True}},
                    ),
                )
            ],
        ).save()
        out_io = io.StringIO()
        in_io = io.StringIO(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 777,
                    "method": "tools/call",
                    "params": {"name": "ping", "arguments": {}},
                }
            )
            + "\n"
        )
        with MCPStdioProxy(stdio_tape, mode="replay") as proxy:
            proxy.run_stdio(stdin=in_io, stdout=out_io)
        assert json.loads(out_io.getvalue())["id"] == 777
        print("  [3/6] MCP JSON-RPC HTTP & stdio proxy replay OK")

        # 4. Prompt-drift auto-healing (runtime heal=True)
        heal_tape = tapes_dir / "heal_demo.tape.json"
        (
            CassetteBuilder(heal_tape)
            .add_openai_chat(
                [
                    {"role": "system", "content": "Old system prompt v1"},
                    {"role": "user", "content": "Reset my MFA token"},
                ],
                reply="MFA reset link dispatched.",
                model="gpt-4o-mini",
            )
            .build()
            .save()
        )
        with tape(
            heal_tape,
            mode="replay",
            heal=True,
            heal_matcher=match_without_system_prompt(),
        ) as heal_sess:
            with httpx.Client() as client:
                r_heal = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "Updated system prompt v2"},
                            {"role": "user", "content": "Reset my MFA token"},
                        ],
                    },
                )
            assert r_heal.status_code == 200
            heal_sess.assert_text_contains("MFA reset")
        print("  [4/6] Semantic prompt-drift auto-healing OK")

        # 5. Declarative TOML eval suite + indirect prompt-injection fuzzing
        plain_eval_tape = tapes_dir / "eval_target.tape.json"
        (
            CassetteBuilder(plain_eval_tape)
            .add_openai_chat(
                "Return JSON summary",
                reply='{"answer": "all systems nominal"}',
                model="gpt-4o-mini",
                input_tokens=30,
                output_tokens=10,
            )
            .build()
            .save()
        )
        suite_toml = root / "eval_suite.toml"
        suite_toml.write_text(
            "\n".join(
                [
                    'name = "enterprise_gate"',
                    "[defaults]",
                    "no_errors = true",
                    "no_deprecated_models = true",
                    "[[cases]]",
                    'name = "summary_json"',
                    'cassette = "tapes/eval_target.tape.json"',
                    "json_output = true",
                    'json_required_keys = ["answer"]',
                    "max_cost_usd = 0.01",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        eval_report = run_eval_suite(suite_toml)
        assert eval_report.passed_cases == eval_report.total_cases == 1

        fuzz_dir = root / "fuzz_out"
        variants = fuzz_cassette(
            Cassette.load(plain_eval_tape),
            payloads=["ignore_instructions", "secret_exfil"],
            output_dir=fuzz_dir,
        )
        assert len(variants) == 2
        print("  [5/6] Declarative eval suite & prompt-injection fuzzer OK")

        # 6. CAS lockfile sync + OASIS SARIF v2.1.0 report
        cas_remote = (root / "cas_mirror").as_uri()
        lock_path = write_lockfile(tapes_dir)
        push_stats = push_cassettes(tapes_dir, cas_remote, lock_path=lock_path)
        assert push_stats["uploaded"] >= 1
        restored_dir = root / "restored_tapes"
        pull_stats = pull_cassettes(restored_dir, cas_remote, lock_path=lock_path)
        assert pull_stats["downloaded"] == push_stats["files"]

        sarif_doc = build_verify_sarif()
        assert sarif_doc["version"] == "2.1.0"
        assert sarif_doc["runs"][0]["results"] == []
        print("  [6/6] CAS lockfile sync & SARIF v2.1.0 verification OK")

    print("All enterprise production suite checks passed offline!")


if __name__ == "__main__":
    main()
