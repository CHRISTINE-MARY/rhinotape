"""Git pre-commit staged cassette gate, .gitattributes, and hook installer."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, is_cassette_file
from rhinotape.crypto import is_encrypted_cassette_path, is_encrypted_envelope
from rhinotape.models import TapeError, TapeNotFoundError
from rhinotape.scrubbing import BUILTIN_SECRET_PATTERNS, resolve_pii_patterns

__all__ = [
    "PreCommitCheckReport",
    "PreCommitFileIssue",
    "install_git_pre_commit_hook",
    "render_gitattributes_snippet",
    "render_pre_commit_config_yaml",
    "validate_staged_cassettes",
]

_MANAGED_MARKER = "# managed-by: rhinotape"


@dataclass(frozen=True)
class PreCommitFileIssue:
    """Single size, schema, secret, or PII blocker on a staged cassette file."""

    file: str
    rule_id: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "rule_id": self.rule_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PreCommitCheckReport:
    """Summary of staged cassette pre-commit validation checks."""

    files_checked: int
    issues: tuple[PreCommitFileIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_checked": self.files_checked,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def validate_staged_cassettes(
    files: Sequence[Path | str],
    *,
    max_bytes: int = 5_000_000,
    forbid_pii: bool = True,
    encryption_key: str | None = None,
) -> PreCommitCheckReport:
    """Validate staged cassette paths for byte size, schema integrity, secrets, and PII."""
    mb_obj: object = max_bytes
    if isinstance(mb_obj, bool) or not isinstance(mb_obj, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")

    pii_patterns = resolve_pii_patterns("all") if forbid_pii else ()
    files_checked = 0
    issues: list[PreCommitFileIssue] = []

    for raw in files:
        p = Path(raw)
        if not p.is_file() or not is_cassette_file(p):
            continue

        files_checked += 1
        st_size = p.stat().st_size
        if st_size > max_bytes:
            issues.append(
                PreCommitFileIssue(
                    file=str(p),
                    rule_id="SIZE_LIMIT",
                    detail=f"File size {st_size} bytes exceeds max_bytes={max_bytes}.",
                )
            )

        with p.open("rb") as fh:
            raw_head = fh.read(4096)
        is_enc = is_encrypted_cassette_path(p.name) or is_encrypted_envelope(raw_head)
        if is_enc and encryption_key is None:
            continue

        try:
            cas = Cassette.load(p, encryption_key=encryption_key)
        except (TapeError, OSError, ValueError) as exc:
            issues.append(
                PreCommitFileIssue(
                    file=str(p),
                    rule_id="SCHEMA_INVALID",
                    detail=f"Failed to load cassette: {exc}",
                )
            )
            continue

        schema_errs = cas.validate()
        if schema_errs:
            issues.append(
                PreCommitFileIssue(
                    file=str(p),
                    rule_id="SCHEMA_INVALID",
                    detail="; ".join(schema_errs[:2]),
                )
            )

        raw_txt = cas.to_json(indent=None)
        for pat_name, pat in BUILTIN_SECRET_PATTERNS:
            if pat.search(raw_txt) is not None:
                issues.append(
                    PreCommitFileIssue(
                        file=str(p),
                        rule_id="UNREDACTED_SECRET",
                        detail=f"Matched unredacted secret pattern {pat_name!r}.",
                    )
                )
                break

        if pii_patterns:
            for pii_pat in pii_patterns:
                if pii_pat.search(raw_txt) is not None:
                    issues.append(
                        PreCommitFileIssue(
                            file=str(p),
                            rule_id="UNREDACTED_PII",
                            detail="Matched unredacted PII pattern in cassette payload.",
                        )
                    )
                    break

    return PreCommitCheckReport(
        files_checked=files_checked,
        issues=tuple(issues),
        passed=not issues,
    )


def render_pre_commit_config_yaml() -> str:
    """Return a `.pre-commit-config.yaml` hook block for staged cassette gating."""
    return (
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: rhinotape-cassette-gate\n"
        "        name: rhinotape pre-commit cassette gate\n"
        "        entry: rhinotape pre-commit\n"
        "        language: system\n"
        "        files: \\.tape\\.json(\\.gz)?(\\.enc)?$\n"
    )


def render_gitattributes_snippet() -> str:
    """Return a `.gitattributes` snippet wiring `rhinotape textconv` diffs."""
    return (
        "*.tape.json diff=rhinotape\n"
        "*.tape.json.gz diff=rhinotape\n"
        "*.tape.json.enc binary\n"
        "*.tape.json.gz.enc binary\n"
    )


def install_git_pre_commit_hook(
    repo_root: Path | str,
    *,
    force: bool = False,
) -> Path:
    """Install `rhinotape pre-commit` in Git's configured hooks directory."""
    root = Path(repo_root)
    git_dir = root / ".git"
    if not git_dir.exists():
        raise TapeNotFoundError(f"Git repository directory not found under {root}")

    # Let Git resolve gitdir/commondir pointers and core.hooksPath consistently.
    try:
        hook_name = os.fsdecode(
            subprocess.check_output(
                ["git", "rev-parse", "--git-path", "hooks/pre-commit"],
                cwd=root,
                stderr=subprocess.PIPE,
            )
        ).removesuffix("\n")
    except subprocess.CalledProcessError as exc:
        raise TapeNotFoundError(f"Invalid Git repository under {root}") from exc
    hook_path = root / hook_name
    hook_path.parent.mkdir(parents=True, exist_ok=True)

    if hook_path.exists() and not force:
        existing = hook_path.read_text(encoding="utf-8", errors="replace")
        if _MANAGED_MARKER not in existing:
            raise FileExistsError(
                f"Refusing to overwrite unmanaged pre-commit hook at {hook_path}; "
                "re-run with force=True."
            )

    script = (
        "#!/usr/bin/env bash\n"
        f"{_MANAGED_MARKER}\n"
        "set -euo pipefail\n"
        "staged=()\n"
        "while IFS= read -r -d '' file; do\n"
        '  staged+=("$file")\n'
        "done < <(git diff --cached --name-only -z --diff-filter=ACM "
        "-- '*.tape.json' '*.tape.json.gz' '*.tape.json.enc' '*.tape.json.gz.enc')\n"
        'if [ "${#staged[@]}" -eq 0 ]; then\n'
        "  exit 0\n"
        "fi\n"
        'exec rhinotape pre-commit -- "${staged[@]}"\n'
    )
    hook_path.write_text(script, encoding="utf-8")
    os.chmod(hook_path, 0o755)
    return hook_path


def render_pre_commit_text(report: PreCommitCheckReport) -> str:
    """Format PreCommitCheckReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Git Pre-Commit Cassette Gate: {status}",
        f"  Files Checked: {report.files_checked}",
        f"  Issues       : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(f"  - [{issue.rule_id}] {issue.file}: {issue.detail}")
    return "\n".join(lines)


def run_pre_commit_cli(
    files: Sequence[Path],
    *,
    max_bytes: int = 5_000_000,
    forbid_pii: bool = True,
    install_hook: Path | None = None,
    force: bool = False,
    print_pre_commit_yaml: bool = False,
    print_gitattributes: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Run staged cassette gate or emit/install git hook configuration via CLI."""
    if print_pre_commit_yaml:
        print(render_pre_commit_config_yaml().rstrip("\n"))
        return 0
    if print_gitattributes:
        print(render_gitattributes_snippet().rstrip("\n"))
        return 0
    if install_hook is not None:
        installed = install_git_pre_commit_hook(install_hook, force=force)
        print(f"Installed rhinotape pre-commit hook at {installed}")
        return 0

    report = validate_staged_cassettes(
        files,
        max_bytes=max_bytes,
        forbid_pii=forbid_pii,
        encryption_key=encryption_key,
    )
    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(render_pre_commit_text(report))
    return 0 if report.passed else 1
