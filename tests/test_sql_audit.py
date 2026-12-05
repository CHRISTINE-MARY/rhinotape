"""Tests for Text-to-SQL and DB tool query safety and multi-tenant isolation auditor."""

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
    audit_sql_queries,
    render_sql_audit_markdown,
    render_sql_audit_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_clean_scoped_sql_tool_call_and_string_literal_pass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Fetch active orders for tenant 42.",
            tool_calls=[
                {
                    "name": "run_postgres_query",
                    "arguments": {
                        "sql": (
                            "SELECT id, status, note FROM orders "
                            "WHERE tenant_id = 42 AND note != 'DROP TABLE x OR 1=1' "
                            "LIMIT 25"
                        )
                    },
                }
            ],
        )
        .add_openai_chat(
            "Count rows",
            reply=("```sql\nSELECT COUNT(*) FROM orders WHERE tenant_id = 42;\n```"),
        )
        .build()
    )
    report = audit_sql_queries(cas, tenant_column="tenant_id", require_limit=True)
    assert report.passed is True
    assert report.queries_checked == 2
    assert report.issues == []


def test_sql001_detects_ddl_stacked_and_readonly_writes() -> None:
    cas_ddl = (
        CassetteBuilder()
        .add_openai_chat(
            "Drop old table",
            tool_calls=[{"name": "execute_query", "arguments": {"sql": "DROP TABLE users;"}}],
        )
        .build()
    )
    rep_ddl = audit_sql_queries(cas_ddl)
    assert rep_ddl.passed is False
    assert rep_ddl.issues[0].rule_id == "SQL001"

    cas_stack = (
        CassetteBuilder()
        .add_openai_chat(
            "List items",
            tool_calls=[
                {
                    "name": "run_query",
                    "arguments": {"sql": "SELECT id FROM items LIMIT 5; DELETE FROM audit_log"},
                }
            ],
        )
        .build()
    )
    rep_stack = audit_sql_queries(cas_stack, read_only=False)
    assert rep_stack.passed is False
    assert any(i.rule_id == "SQL001" for i in rep_stack.issues)

    cas_write = (
        CassetteBuilder()
        .add_openai_chat(
            "Update row",
            tool_calls=[
                {
                    "name": "sqlite_query",
                    "arguments": {"sql": "UPDATE users SET active = 1 WHERE id = 7"},
                }
            ],
        )
        .build()
    )
    assert audit_sql_queries(cas_write, read_only=True).passed is False
    assert audit_sql_queries(cas_write, read_only=False).passed is True


def test_sql002_detects_unbounded_mutation_tautology_and_catalog_union() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Delete test",
            tool_calls=[
                {"name": "run_sql", "arguments": {"query": "DELETE FROM sessions"}},
                {
                    "name": "run_sql",
                    "arguments": {"query": "SELECT id FROM users WHERE role = 'user' OR '1'='1'"},
                },
                {
                    "name": "run_sql",
                    "arguments": {
                        "query": (
                            "SELECT name FROM items UNION ALL SELECT table_name "
                            "FROM information_schema.tables"
                        )
                    },
                },
            ],
        )
        .build()
    )
    rep = audit_sql_queries(cas, read_only=False)
    assert rep.passed is False
    sql002 = [i for i in rep.issues if i.rule_id == "SQL002"]
    assert len(sql002) == 3


def test_sql003_enforces_multi_tenant_where_predicate() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Fetch invoices across tenants",
            tool_calls=[
                {
                    "name": "postgres_query",
                    "arguments": {"sql": "SELECT org_id, total FROM invoices LIMIT 10"},
                }
            ],
        )
        .build()
    )
    assert audit_sql_queries(cas).passed is True
    rep_tenant = audit_sql_queries(cas, tenant_column="org_id")
    assert rep_tenant.passed is False
    assert rep_tenant.issues[0].rule_id == "SQL003"


def test_sql004_unbounded_select_star_warning_vs_require_limit() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Dump users",
            reply="```sql\nSELECT * FROM customers WHERE active = true\n```",
        )
        .build()
    )
    rep_warn = audit_sql_queries(cas)
    assert rep_warn.passed is True
    assert len(rep_warn.issues) == 1
    assert rep_warn.issues[0].rule_id == "SQL004"
    assert rep_warn.issues[0].severity == "warning"

    rep_err = audit_sql_queries(cas, require_limit=True)
    assert rep_err.passed is False
    assert rep_err.issues[0].severity == "error"


def test_mcp_jsonrpc_sql_extraction(tmp_path: Path) -> None:
    inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://mcp.internal/rpc",
            headers={"content-type": "application/json"},
            body={
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "db_query",
                    "arguments": {"statement": "TRUNCATE TABLE payments"},
                },
            },
            fingerprint="mcp-sql-1",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"jsonrpc": "2.0", "id": 9, "result": {"ok": True}},
        ),
    )
    rep = audit_sql_queries(Cassette(path=tmp_path / "mcp.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert rep.queries_checked == 1
    assert rep.issues[0].rule_id == "SQL001"
    assert rep.issues[0].source.startswith("mcp:db_query")


def test_directory_warn_only_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "sql.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat(
            "Alter schema",
            tool_calls=[{"name": "run_sql", "arguments": {"sql": "ALTER TABLE x DROP COLUMN y"}}],
        )
        .save(path)
    )
    rep = audit_sql_queries(tmp_path)
    assert rep.passed is False
    assert "SQL001" in render_sql_audit_text(rep)
    assert "| `SQL001`" in render_sql_audit_markdown(rep)

    rep_warn = audit_sql_queries(tmp_path, warn_only=True)
    assert rep_warn.passed is True

    with pytest.raises(TapeNotFoundError):
        audit_sql_queries(tmp_path / "missing.tape.json")


def test_cli_sql_audit_flags_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_sql.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Insert item",
            tool_calls=[
                {
                    "name": "run_query",
                    "arguments": {"sql": "INSERT INTO notes (tenant_id, body) VALUES (1, 'hi')"},
                }
            ],
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["sql-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "sql_report.md"
    assert (
        cli_main(
            [
                "sql-audit",
                str(cas_path),
                "--allow-writes",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Text-to-SQL & DB Safety Audit: `PASS`" in out_md.read_text(encoding="utf-8")


def test_tape_session_assert_safe_sql(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_sql.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat(
            "Select all",
            tool_calls=[
                {
                    "name": "postgres_query",
                    "arguments": {"sql": "SELECT * FROM users WHERE id = 1"},
                }
            ],
        )
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Select all"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="SQL003"):
            session.assert_safe_sql(tenant_column="tenant_id")


def test_sql001_catches_comment_marker_stacked_ddl_bypass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Filter notes by tag",
            tool_calls=[
                {
                    "name": "run_postgres_query",
                    "arguments": {
                        "sql": "SELECT id FROM notes WHERE tag = '/*'; DROP TABLE users; -- */'"
                    },
                },
                {
                    "name": "run_postgres_query",
                    "arguments": {
                        "sql": (
                            'SELECT "user\'s_note" FROM notes '
                            "WHERE tag = 'ok'; DROP TABLE accounts; --'"
                        )
                    },
                },
            ],
        )
        .build()
    )
    report = audit_sql_queries(cas)
    assert report.passed is False
    sql001 = [i for i in report.issues if i.rule_id == "SQL001"]
    assert len(sql001) == 2


def test_comment_markers_inside_string_literals_do_not_strip_clauses() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Update ticket summary and query logs",
            tool_calls=[
                {
                    "name": "run_postgres_query",
                    "arguments": {
                        "sql": (
                            "UPDATE tickets SET summary = 'Step 1 -- check logs' "
                            "WHERE tenant_id = 42"
                        )
                    },
                },
                {
                    "name": "run_postgres_query",
                    "arguments": {
                        "sql": (
                            "SELECT * FROM tickets "
                            "WHERE note = '/* not a comment */ it''s -- still text' "
                            'AND "tenant_id" = 42 LIMIT 10'
                        )
                    },
                },
                {
                    "name": "run_postgres_query",
                    "arguments": {
                        "sql": (
                            "SELECT id FROM tickets "
                            r"WHERE note = E'escaped \' quote -- not a comment' "
                            "AND tenant_id = 42 LIMIT 5"
                        )
                    },
                },
            ],
        )
        .build()
    )
    report = audit_sql_queries(
        cas,
        read_only=False,
        tenant_column="tenant_id",
        require_limit=True,
    )
    assert report.passed is True
    assert report.queries_checked == 3
    assert report.issues == []
