"""Tests for database schema migration and zero-downtime DDL auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_schema_migrations,
    render_migration_ddl_markdown,
    render_migration_ddl_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_safe_expand_phase_postgres_and_alembic_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_ddl.tape.json"
    reply = (
        "```sql\n"
        "SET LOCAL lock_timeout = '2s';\n"
        "ALTER TABLE orders ADD COLUMN tracking_code TEXT DEFAULT '';\n"
        "ALTER TABLE orders ADD CONSTRAINT fk_orders_org FOREIGN KEY (org_id) "
        "REFERENCES orgs(id) NOT VALID;\n"
        "CREATE INDEX CONCURRENTLY idx_orders_org ON orders(org_id);\n"
        "```\n"
        "```python\n"
        "from alembic import op\n"
        "def upgrade() -> None:\n"
        "    op.execute(\"SET LOCAL lock_timeout = '2s'\")\n"
        "    with op.get_context().autocommit_block():\n"
        "        op.create_index('ix_o', 'orders', ['org_id'], postgresql_concurrently=True)\n"
        "def downgrade() -> None:\n"
        "    op.drop_index('ix_o', table_name='orders')\n"
        "```\n"
    )
    cas = (
        CassetteBuilder(p).add_openai_chat("Generate zero-downtime migration", reply=reply).build()
    )
    report = audit_schema_migrations(cas, strict_guards=True)
    assert report.passed is True
    assert report.migrations_checked == 2
    assert report.locking_hazards == 0
    assert report.issues == []
    assert "PASS" in render_migration_ddl_text(report)
    assert "PASS" in render_migration_ddl_markdown(report)


def test_ddl001_non_concurrent_index_and_txn_trap(tmp_path: Path) -> None:
    p = tmp_path / "ddl001.tape.json"
    reply = (
        "```sql\n"
        "BEGIN;\n"
        "CREATE INDEX idx_users_email ON users(email);\n"
        "CREATE UNIQUE INDEX CONCURRENTLY idx_users_org ON users(org_id);\n"
        "COMMIT;\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Add user indexes", reply=reply).build()
    report = audit_schema_migrations(cas)
    assert report.passed is False
    ddl1 = [i for i in report.issues if i.rule_id == "DDL001"]
    assert len(ddl1) == 2
    assert report.locking_hazards == 2


def test_ddl002_table_rewrite_type_and_unvalidated_fk(tmp_path: Path) -> None:
    p = tmp_path / "ddl002.tape.json"
    reply = (
        "```sql\n"
        "SET LOCAL lock_timeout = '2s';\n"
        "ALTER TABLE invoices ALTER COLUMN amount TYPE NUMERIC(14,2);\n"
        "ALTER TABLE invoices ADD CONSTRAINT fk_inv_cust FOREIGN KEY (cust_id) "
        "REFERENCES customers(id);\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Update invoices schema", reply=reply).build()
    report = audit_schema_migrations(cas)
    assert report.passed is False
    ddl2 = [i for i in report.issues if i.rule_id == "DDL002"]
    assert len(ddl2) == 2


def test_ddl003_destructive_drop_and_rename(tmp_path: Path) -> None:
    p = tmp_path / "ddl003.tape.json"
    reply = (
        "```sql\n"
        "SET lock_timeout = '1s';\n"
        "ALTER TABLE users DROP COLUMN legacy_token;\n"
        "ALTER TABLE users RENAME COLUMN handle TO username;\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Remove column", reply=reply).build()
    report = audit_schema_migrations(cas)
    assert report.passed is False
    assert any(i.rule_id == "DDL003" for i in report.issues)


def test_ddl004_missing_lock_timeout_and_empty_downgrade(tmp_path: Path) -> None:
    p = tmp_path / "ddl004.tape.json"
    reply = (
        "```python\n"
        "from alembic import op\n"
        "import sqlalchemy as sa\n"
        "def upgrade() -> None:\n"
        "    op.add_column('orders', sa.Column('notes', sa.Text(), nullable=True))\n"
        "def downgrade() -> None:\n"
        "    pass\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Add notes column", reply=reply).build()
    warn_rep = audit_schema_migrations(cas, strict_guards=False)
    assert warn_rep.passed is True
    ddl4_warn = [i for i in warn_rep.issues if i.rule_id == "DDL004" and i.severity == "warning"]
    assert len(ddl4_warn) == 2

    strict_rep = audit_schema_migrations(cas, strict_guards=True)
    assert strict_rep.passed is False
    ddl4_err = [i for i in strict_rep.issues if i.rule_id == "DDL004" and i.severity == "error"]
    assert len(ddl4_err) == 2


def test_session_assert_safe_migrations(tmp_path: Path) -> None:
    p = tmp_path / "sess_ddl.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Run migration",
            reply="Executed.",
            tool_calls=[
                {
                    "name": "run_migration",
                    "arguments": {"sql": "ALTER TABLE accounts DROP COLUMN api_secret;"},
                }
            ],
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Run migration"}]},
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="DDL003"):
            session.assert_safe_migrations()


def test_cli_migration_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_ddl.tape.json"
    md_out = tmp_path / "ddl.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Add index",
            reply="```sql\nCREATE INDEX idx_fast ON orders(created_at);\n```",
        )
        .save(p)
    )
    assert main(["migration-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "DDL001"

    assert main(["migration-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Schema Migration & Zero-Downtime DDL Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_missing_target(tmp_path: Path) -> None:
    empty = CassetteBuilder().build()
    assert audit_schema_migrations(empty).passed is True
    assert main(["migration-audit", str(tmp_path / "missing.tape.json")]) == 1
