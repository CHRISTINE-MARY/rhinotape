"""Tests for generated code AST syntax, dangerous-sink, and weak-crypto verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    audit_generated_code,
    render_code_audit_markdown,
    render_code_audit_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_clean_python_json_and_safe_stdlib_pass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Parse YAML and hash ID cleanly.",
            reply=(
                "```python\n"
                "import hashlib\n"
                "import yaml\n\n"
                "def digest_key(raw: bytes) -> str:\n"
                "    return hashlib.md5(raw, usedforsecurity=False).hexdigest()\n\n"
                "def load_cfg(text: str) -> dict:\n"
                "    return yaml.load(text, Loader=yaml.SafeLoader)\n"
                "```\n\n"
                "```json\n"
                '{"ok": true, "version": 2}\n'
                "```"
            ),
        )
        .add_openai_chat(
            "Run JS snippet",
            tool_calls=[
                {
                    "name": "sandbox_exec",
                    "arguments": {"language": "javascript", "code": "const x = 1;"},
                }
            ],
        )
        .build()
    )
    rep = audit_generated_code(cas, strict_weak_crypto=True)
    assert rep.passed is True
    assert rep.python_blocks == 1
    assert rep.json_blocks == 1
    assert rep.issues == []


def test_ast001_detects_python_and_json_syntax_errors_with_line_numbers() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Write helper",
            reply=(
                '```python\ndef broken(x):\n    return x +\n```\n\n```json\n{"a": 1,\n"b": }\n```'
            ),
        )
        .build()
    )
    rep = audit_generated_code(cas)
    assert rep.passed is False
    assert rep.syntax_errors == 2
    py_err = [i for i in rep.issues if i.language == "python"][0]
    js_err = [i for i in rep.issues if i.language == "json"][0]
    assert py_err.rule_id == "AST001" and py_err.line == 2
    assert js_err.rule_id == "AST001" and js_err.line == 2


def test_ast002_detects_dangerous_sinks_in_fences_and_tool_calls() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Run command",
            reply=(
                "```python\n"
                "import subprocess\n"
                "import yaml\n"
                "data = yaml.load(payload)\n"
                "subprocess.run(cmd, shell=True)\n"
                "```"
            ),
            tool_calls=[
                {
                    "name": "python_interpreter",
                    "arguments": {"python": "import pickle\nobj = pickle.loads(blob)\neval(x)"},
                }
            ],
        )
        .build()
    )
    rep = audit_generated_code(cas)
    assert rep.passed is False
    ast002 = [i for i in rep.issues if i.rule_id == "AST002"]
    assert len(ast002) == 4


def test_ast003_weak_crypto_and_verify_false_warning_vs_strict() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Fetch data",
            reply=(
                "```python\n"
                "import hashlib, requests\n"
                "h = hashlib.md5(secret)\n"
                "r = requests.get('https://api.example.com', verify=False)\n"
                "```"
            ),
        )
        .build()
    )
    rep_warn = audit_generated_code(cas)
    assert rep_warn.passed is True
    assert rep_warn.security_findings == 2
    assert all(i.rule_id == "AST003" and i.severity == "warning" for i in rep_warn.issues)

    rep_strict = audit_generated_code(cas, strict_weak_crypto=True)
    assert rep_strict.passed is False
    assert all(i.severity == "error" for i in rep_strict.issues)

    rep_nosec = audit_generated_code(cas, check_security=False)
    assert rep_nosec.passed is True
    assert rep_nosec.issues == []


def test_mcp_tool_call_code_extraction(tmp_path: Path) -> None:
    inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://mcp.internal/rpc",
            headers={"content-type": "application/json"},
            body={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "run_python",
                    "arguments": {"code": "import os\nos.system('rm -rf /')"},
                },
            },
            fingerprint="mcp-code-1",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"jsonrpc": "2.0", "id": 12, "result": {"exit": 0}},
        ),
    )
    rep = audit_generated_code(Cassette(path=tmp_path / "mcp_code.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert rep.issues[0].rule_id == "AST002"


def test_directory_warn_only_and_renderers(tmp_path: Path) -> None:
    path = tmp_path / "code.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat("Write code", reply="```python\ndef f(:\n    pass\n```")
        .save(path)
    )
    rep = audit_generated_code(tmp_path)
    assert rep.passed is False
    assert "AST001" in render_code_audit_text(rep)
    assert "| `AST001`" in render_code_audit_markdown(rep)

    rep_warn = audit_generated_code(tmp_path, warn_only=True)
    assert rep_warn.passed is True

    with pytest.raises(TapeNotFoundError):
        audit_generated_code(tmp_path / "missing.tape.json")


def test_cli_code_audit_flags_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_code.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Check",
            reply="```python\nimport hashlib\nx = hashlib.sha1(b'pw').hexdigest()\n```",
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["code-audit", str(cas_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["security_findings"] == 1

    assert cli_main(["code-audit", str(cas_path), "--strict-weak-crypto"]) == 1

    out_md = tmp_path / "code.md"
    assert (
        cli_main(
            [
                "code-audit",
                str(cas_path),
                "--strict-weak-crypto",
                "--no-security",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Generated Code AST & Security Audit: `PASS`" in out_md.read_text(encoding="utf-8")


def test_tape_session_assert_valid_generated_code(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_code.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat("Eval", reply="```python\neval(user_input)\n```")
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Eval"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="AST002"):
            session.assert_valid_generated_code()


def test_ast_non_security_syntax_only_mode_still_catches_syntax_errors() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Snippet",
            tool_calls=[
                {
                    "name": "run_py",
                    "arguments": {"code": "exec('ok')\nif True\n    print(1)"},
                }
            ],
        )
        .build()
    )
    rep = audit_generated_code(cas, check_security=False)
    assert rep.passed is False
    assert rep.syntax_errors == 1
    assert rep.issues[0].rule_id == "AST001"
