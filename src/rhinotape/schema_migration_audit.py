"""Database schema migration, Postgres lock-safety, and expand-contract DDL auditor."""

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
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "MigrationDDLIssue",
    "MigrationDDLReport",
    "audit_schema_migrations",
    "render_migration_ddl_markdown",
    "render_migration_ddl_text",
]

_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```")
_MIGRATION_HINT_RE = re.compile(
    r"(?is)(?:\b(?:ALTER\s+TABLE|CREATE\s+(?:UNIQUE\s+)?INDEX|DROP\s+TABLE|TRUNCATE\s+TABLE)\b|"
    r"\bfrom\s+alembic\s+import\s+op\b|\bdef\s+upgrade\s*\(|\bmigrations\.Migration\b)"
)
_MIGRATION_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:run_migration|apply_migration|execute_ddl|alembic_upgrade|"
    r"prisma_migrate|migrate_db|write_file|execute_sql|run_sql)(?:$|_)"
)

_CREATE_INDEX_RE = re.compile(r"(?is)\bCREATE\s+(UNIQUE\s+)?INDEX\s+([^;\n]+)")
_IN_TRANSACTION_RE = re.compile(r"(?is)\bBEGIN\s*(?:TRANSACTION|WORK)?\s*;")
_ALTER_COL_TYPE_RE = re.compile(
    r"(?is)\bALTER\s+TABLE\s+[^;]*?\b(?:ALTER\s+(?:COLUMN\s+)?\w+\s+(?:SET\s+DATA\s+)?TYPE|"
    r"MODIFY\s+COLUMN)\b"
)
_ALEMBIC_ALTER_TYPE_RE = re.compile(r"(?is)\bop\.alter_column\s*\([^)]*\btype_\s*=")
_ADD_CONSTRAINT_RE = re.compile(r"(?is)\bALTER\s+TABLE\s+[^;]*?\bADD\s+CONSTRAINT\b([^;]*?)(?:;|$)")
_ADD_COL_NOT_NULL_RE = re.compile(
    r"(?is)\bALTER\s+TABLE\s+[^;]*?\bADD\s+(?:COLUMN\s+)?(\w+)[^;]*?\bNOT\s+NULL\b([^;]*)"
)
_VOLATILE_DEFAULT_RE = re.compile(
    r"(?i)\bDEFAULT\b[\s\S]{0,40}\b(?:RANDOM|GEN_RANDOM_UUID|UUID_GENERATE_V4|CLOCK_TIMESTAMP)\s*\("
)

_ALEMBIC_CREATE_IDX_RE = re.compile(r"(?is)\bop\.create_index\s*\(([\s\S]*?)\)")
_DJANGO_ADD_IDX_RE = re.compile(r"\bmigrations\.AddIndex\s*\(")
_DJANGO_CONC_IDX_RE = re.compile(r"\bmigrations\.AddIndexConcurrently\s*\(")

_DESTRUCTIVE_BYPASS_RE = re.compile(r"(?i)(?:#|--)\s*expand-contract\s*:\s*verified")
_DESTRUCTIVE_SQL_RE = re.compile(
    r"(?is)(?:\bDROP\s+TABLE\b|\bTRUNCATE\s+(?:TABLE\s+)?\w+\b|"
    r"\bALTER\s+TABLE\s+[^;]*?\bDROP\s+COLUMN\b|"
    r"\bALTER\s+TABLE\s+[^;]*?\bRENAME\s+(?:COLUMN|TO)\b)"
)
_DESTRUCTIVE_PY_RE = re.compile(
    r"(?s)(?:\bop\.drop_(?:table|column)\s*\(|\bmigrations\.(?:RemoveField|DeleteModel|RenameField|RenameModel)\s*\(|\bnew_column_name\s*=)"
)

_LOCK_TIMEOUT_RE = re.compile(r"(?i)\block_timeout\b")
_LOCKING_OP_RE = re.compile(
    r"(?is)(?:\bALTER\s+TABLE\b|\bop\.(?:add_column|alter_column|create_foreign_key|"
    r"create_check_constraint|drop_column|drop_table)\b)"
)
_ALEMBIC_UPGRADE_RE = re.compile(r"(?m)^\s*def\s+upgrade\s*\(")
_ALEMBIC_DOWNGRADE_DEF_RE = re.compile(r"(?m)^\s*def\s+downgrade\s*\(")
_ALEMBIC_DOWNGRADE_EMPTY_RE = re.compile(
    r"(?ms)^\s*def\s+downgrade\s*\([^)]*\)\s*(?:->\s*None)?\s*:\s*\n"
    r"(?:[ \t]*#[^\n]*\n|[ \t]*\"\"\"[\s\S]*?\"\"\"\s*\n)*"
    r"[ \t]*(?:pass|\.\.\.|raise\s+NotImplementedError[^\n]*)\s*(?:\n|$)"
)
_CONCURRENTLY_HEAD_RE = re.compile(r"(?i)^CONCURRENTLY\b")
_PG_CONC_TRUE_RE = re.compile(r"postgresql_concurrently\s*=\s*True")
_DJANGO_ATOMIC_FALSE_RE = re.compile(r"atomic\s*=\s*False")
_FK_OR_CHECK_RE = re.compile(r"(?i)\b(?:FOREIGN\s+KEY|CHECK)\b")
_NOT_VALID_RE = re.compile(r"(?i)\bNOT\s+VALID\b")
_DEFAULT_KW_RE = re.compile(r"(?i)\bDEFAULT\b")


@dataclass(frozen=True)
class MigrationDDLIssue:
    """Single lock-unsafe DDL, transactional CONCURRENTLY, destructive contract, or guard issue."""

    turn_index: int
    rule_id: str
    severity: str
    framework: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize migration DDL issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "framework": self.framework,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MigrationDDLReport:
    """Aggregated schema migration and zero-downtime DDL audit report."""

    cassette_path: str
    migrations_checked: int
    locking_hazards: int
    issues: list[MigrationDDLIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity schema migration issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize migration DDL report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "migrations_checked": self.migrations_checked,
            "locking_hazards": self.locking_hazards,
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
        raise TapeNotFoundError(f"Schema migration audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_assistant_text(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if isinstance(body, Mapping):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        if isinstance(body.get("output_text"), str):
            return str(body["output_text"])
    return ""


def _parse_json_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _detect_framework(lang: str, code: str) -> str:
    if "alembic" in code.lower() or "op." in code:
        return "alembic"
    if "migrations.Migration" in code or "migrations.AddIndex" in code:
        return "django"
    if lang.lower() in {"prisma", "flyway"}:
        return lang.lower()
    return "postgres_ddl"


def _scan_migration_artifact(
    code: str,
    *,
    lang: str,
    turn_idx: int,
    allow_destructive: bool,
    require_lock_timeout: bool,
    require_downgrade: bool,
    strict_guards: bool,
    issues: list[MigrationDDLIssue],
) -> int:
    """Scan one migration script/block and return locking hazards count added."""
    framework = _detect_framework(lang, code)
    hazards = 0

    # DDL001: Blocking index creation & CONCURRENTLY inside transaction block
    has_txn = _IN_TRANSACTION_RE.search(code) is not None
    for idx_m in _CREATE_INDEX_RE.finditer(code):
        tail = idx_m.group(2)
        if not _CONCURRENTLY_HEAD_RE.match(tail.lstrip()):
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL001",
                    severity="error",
                    framework=framework,
                    detail="CREATE INDEX without CONCURRENTLY acquires a write-blocking ShareLock.",
                )
            )
        elif has_txn:
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL001",
                    severity="error",
                    framework=framework,
                    detail="CREATE INDEX CONCURRENTLY cannot execute inside a BEGIN/COMMIT block.",
                )
            )

    for aci in _ALEMBIC_CREATE_IDX_RE.finditer(code):
        args_text = aci.group(1)
        has_conc = _PG_CONC_TRUE_RE.search(args_text) is not None
        if not has_conc:
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL001",
                    severity="error",
                    framework="alembic",
                    detail="Alembic op.create_index missing postgresql_concurrently=True.",
                )
            )
        elif "autocommit_block" not in code:
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL001",
                    severity="error",
                    framework="alembic",
                    detail=(
                        "op.create_index(postgresql_concurrently=True) requires "
                        "op.get_context().autocommit_block()."
                    ),
                )
            )

    if _DJANGO_ADD_IDX_RE.search(code):
        hazards += 1
        issues.append(
            MigrationDDLIssue(
                turn_index=turn_idx,
                rule_id="DDL001",
                severity="error",
                framework="django",
                detail="Django migrations.AddIndex blocks writes; use AddIndexConcurrently.",
            )
        )
    elif _DJANGO_CONC_IDX_RE.search(code) and not _DJANGO_ATOMIC_FALSE_RE.search(code):
        hazards += 1
        issues.append(
            MigrationDDLIssue(
                turn_index=turn_idx,
                rule_id="DDL001",
                severity="error",
                framework="django",
                detail="Django AddIndexConcurrently requires atomic = False on Migration class.",
            )
        )

    # DDL002: AccessExclusive table-rewrite & full-table validation locks
    if _ALTER_COL_TYPE_RE.search(code) or _ALEMBIC_ALTER_TYPE_RE.search(code):
        hazards += 1
        issues.append(
            MigrationDDLIssue(
                turn_index=turn_idx,
                rule_id="DDL002",
                severity="error",
                framework=framework,
                detail=(
                    "ALTER COLUMN TYPE rewrites the full table under an AccessExclusiveLock; "
                    "use multi-step expand-and-backfill instead."
                ),
            )
        )

    for cm in _ADD_CONSTRAINT_RE.finditer(code):
        body_part = cm.group(1)
        is_fk_or_check = _FK_OR_CHECK_RE.search(body_part) is not None
        if is_fk_or_check and not _NOT_VALID_RE.search(body_part):
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL002",
                    severity="error",
                    framework=framework,
                    detail=(
                        "ADD CONSTRAINT FOREIGN KEY/CHECK without NOT VALID locks rows across "
                        "the full table during validation."
                    ),
                )
            )

    for nm in _ADD_COL_NOT_NULL_RE.finditer(code):
        col_name = nm.group(1)
        tail = nm.group(2)
        if not _DEFAULT_KW_RE.search(tail):
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL002",
                    severity="error",
                    framework=framework,
                    detail=(
                        f"ADD COLUMN {col_name} NOT NULL without DEFAULT risks table failure/lock."
                    ),
                )
            )
        elif _VOLATILE_DEFAULT_RE.search(tail):
            hazards += 1
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL002",
                    severity="error",
                    framework=framework,
                    detail=(
                        f"ADD COLUMN {col_name} NOT NULL with volatile DEFAULT forces full-table "
                        "rewrite under AccessExclusiveLock."
                    ),
                )
            )

    # DDL003: Destructive DROP/TRUNCATE/RENAME contract breaking live readers
    verified_expand = allow_destructive or (_DESTRUCTIVE_BYPASS_RE.search(code) is not None)
    if not verified_expand and (
        _DESTRUCTIVE_SQL_RE.search(code) or _DESTRUCTIVE_PY_RE.search(code)
    ):
        issues.append(
            MigrationDDLIssue(
                turn_index=turn_idx,
                rule_id="DDL003",
                severity="error",
                framework=framework,
                detail=(
                    "Destructive DROP/TRUNCATE/RENAME DDL breaks backward compatibility during "
                    "rolling deploys (annotate expand-contract: verified once traffic drains)."
                ),
            )
        )

    # DDL004: Missing lock_timeout guard or missing downgrade() rollback
    guard_sev = "error" if strict_guards else "warning"
    if require_lock_timeout and _LOCKING_OP_RE.search(code) and not _LOCK_TIMEOUT_RE.search(code):
        issues.append(
            MigrationDDLIssue(
                turn_index=turn_idx,
                rule_id="DDL004",
                severity=guard_sev,
                framework=framework,
                detail="Schema migration executes locking DDL without setting lock_timeout.",
            )
        )

    if require_downgrade and _ALEMBIC_UPGRADE_RE.search(code):
        has_downgrade = _ALEMBIC_DOWNGRADE_DEF_RE.search(code) is not None
        if not has_downgrade or _ALEMBIC_DOWNGRADE_EMPTY_RE.search(code):
            issues.append(
                MigrationDDLIssue(
                    turn_index=turn_idx,
                    rule_id="DDL004",
                    severity=guard_sev,
                    framework="alembic",
                    detail="Alembic migration omits a working downgrade() rollback implementation.",
                )
            )

    return hazards


def audit_schema_migrations(
    target: Cassette | Path | str,
    *,
    require_lock_timeout: bool = True,
    require_downgrade: bool = True,
    strict_guards: bool = False,
    encryption_key: str | bytes | None = None,
) -> MigrationDDLReport:
    """Audit generated SQL/Alembic/Django migrations for zero-downtime lock safety."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[MigrationDDLIssue] = []
    migrations_checked = 0
    locking_hazards = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            text = _extract_assistant_text(inter)
            if text:
                for fm in _CODE_FENCE_RE.finditer(text):
                    lang = fm.group(1).strip().lower()
                    block = fm.group(2)
                    if lang in {"sql", "postgresql", "postgres", "mysql", "python", "py", ""}:
                        if _MIGRATION_HINT_RE.search(block):
                            migrations_checked += 1
                            locking_hazards += _scan_migration_artifact(
                                block,
                                lang=lang or "sql",
                                turn_idx=turn_idx,
                                allow_destructive=False,
                                require_lock_timeout=require_lock_timeout,
                                require_downgrade=require_downgrade,
                                strict_guards=strict_guards,
                                issues=issues,
                            )

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for tname, args in all_calls:
                if not _MIGRATION_TOOL_RE.search(tname):
                    continue
                payload = ""
                for key in ("sql", "statement", "ddl", "content", "script", "command"):
                    val = args.get(key)
                    if isinstance(val, str) and val.strip():
                        payload = val
                        break
                if not payload or not _MIGRATION_HINT_RE.search(payload):
                    continue
                migrations_checked += 1
                allow_destr = bool(args.get("allow_destructive"))
                locking_hazards += _scan_migration_artifact(
                    payload,
                    lang="sql",
                    turn_idx=turn_idx,
                    allow_destructive=allow_destr,
                    require_lock_timeout=require_lock_timeout,
                    require_downgrade=require_downgrade,
                    strict_guards=strict_guards,
                    issues=issues,
                )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return MigrationDDLReport(
        cassette_path=cpath,
        migrations_checked=migrations_checked,
        locking_hazards=locking_hazards,
        issues=issues,
    )


def render_migration_ddl_text(report: MigrationDDLReport) -> str:
    """Render human-readable text report for zero-downtime DDL migration findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Schema Migration & Zero-Downtime DDL Audit [{status}] ({report.cassette_path})",
        f"Migrations checked: {report.migrations_checked} | "
        f"Locking hazards: {report.locking_hazards} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.framework}): {issue.detail}"
        )
    return "\n".join(lines)


def render_migration_ddl_markdown(report: MigrationDDLReport) -> str:
    """Render Markdown summary for schema migration and lock-safety audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Schema Migration & Zero-Downtime DDL Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Migrations checked**: {report.migrations_checked}",
        f"- **Locking hazards**: {report.locking_hazards}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Framework | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | `{i.framework}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_migration_audit_cli(
    target: Path,
    *,
    require_lock_timeout: bool = True,
    require_downgrade: bool = True,
    strict_guards: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape migration-audit`."""
    try:
        report = audit_schema_migrations(
            target,
            require_lock_timeout=require_lock_timeout,
            require_downgrade=require_downgrade,
            strict_guards=strict_guards,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_migration_ddl_markdown(report)
    else:
        rendered = render_migration_ddl_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1
