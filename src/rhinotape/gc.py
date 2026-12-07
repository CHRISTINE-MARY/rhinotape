"""Cassette garbage collection: detect and prune orphaned .tape.json* files across test suites."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import CASSETTE_EXTENSIONS, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "CassetteGCReport",
    "collect_unused_cassettes",
    "render_gc_markdown",
    "render_gc_text",
    "run_gc_cli",
]

_SOURCE_EXTS: frozenset[str] = frozenset(
    {".py", ".toml", ".yaml", ".yml", ".json", ".ts", ".js", ".mjs", ".go", ".rs", ".md"}
)


@dataclass(frozen=True)
class CassetteGCReport:
    """Summary of referenced vs. orphaned cassette files and reclaimable disk space."""

    cassette_dir: str
    total_cassettes: int
    referenced_cassettes: int
    unused_cassettes: tuple[str, ...]
    deleted_cassettes: tuple[str, ...]
    reclaimable_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cassette_dir": self.cassette_dir,
            "total_cassettes": self.total_cassettes,
            "referenced_cassettes": self.referenced_cassettes,
            "unused_count": len(self.unused_cassettes),
            "unused_cassettes": list(self.unused_cassettes),
            "deleted_cassettes": list(self.deleted_cassettes),
            "reclaimable_bytes": self.reclaimable_bytes,
        }


def _strip_cassette_ext(filename: str) -> str:
    lower = filename.lower()
    for ext in sorted(CASSETTE_EXTENSIONS, key=len, reverse=True):
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def _collect_report_paths(tape_report: Path) -> set[Path]:
    if not tape_report.is_file():
        raise TapeNotFoundError(f"Tape report JSON not found: {tape_report}")
    raw = json.loads(tape_report.read_text(encoding="utf-8"))
    used: set[Path] = set()
    entries = raw.get("tests", []) if isinstance(raw, dict) else raw
    if isinstance(entries, list):
        for item in entries:
            if isinstance(item, dict) and isinstance(item.get("cassette"), str):
                cstr = item["cassette"].strip()
                if cstr:
                    cand = Path(cstr)
                    if cand.is_absolute():
                        used.add(cand.resolve())
                    else:
                        rel_report = (tape_report.parent / cand).resolve()
                        rel_cwd = cand.resolve()
                        if rel_report.exists() or not rel_cwd.exists():
                            used.add(rel_report)
                        if rel_cwd.exists() or not rel_report.exists():
                            used.add(rel_cwd)
    return used


def _collect_source_corpus(source_dirs: Sequence[Path]) -> str:
    blobs: list[str] = []
    for sdir in source_dirs:
        if not sdir.exists():
            continue
        files = [sdir] if sdir.is_file() else sorted(p for p in sdir.rglob("*") if p.is_file())
        for fp in files:
            if fp.suffix.lower() not in _SOURCE_EXTS or any(
                fp.name.lower().endswith(ext) for ext in CASSETTE_EXTENSIONS
            ):
                continue
            try:
                if fp.stat().st_size <= 5_000_000:
                    blobs.append(fp.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
    return "\n".join(blobs)


def collect_unused_cassettes(
    cassette_dir: Path | str,
    *,
    tape_report: Path | str | None = None,
    source_dirs: Sequence[Path | str] = (),
    delete: bool = False,
) -> CassetteGCReport:
    """Identify (and optionally delete) orphaned cassette files not referenced by tests."""
    root = Path(cassette_dir)
    if not root.exists():
        raise TapeNotFoundError(f"Cassette directory not found: {root}")
    root_resolved = root.resolve()

    all_files = [root_resolved] if root_resolved.is_file() else iter_cassette_files(root_resolved)
    report_used = _collect_report_paths(Path(tape_report)) if tape_report is not None else set()
    src_paths = [Path(d) for d in source_dirs]
    source_corpus = _collect_source_corpus(src_paths) if src_paths else ""
    check_sources = bool(src_paths)
    check_report = tape_report is not None

    if not check_report and not check_sources:
        raise ValueError(
            "Provide at least one of `tape_report` (--tape-report) or `source_dirs` (--source-dir)."
        )

    unused: list[Path] = []
    reclaimable = 0

    for cpath in all_files:
        resolved = cpath.resolve()
        is_used = False
        if check_report and resolved in report_used:
            is_used = True
        if not is_used and check_sources:
            stem = _strip_cassette_ext(resolved.name)
            if resolved.name in source_corpus or (
                bool(stem)
                and (
                    (len(stem) >= 3 and stem in source_corpus)
                    or (
                        len(stem) < 3
                        and re.search(
                            rf"""(?:['"]{re.escape(stem)}['"]|[/\\]{re.escape(stem)}(?=[.'"/\\\s)]|$))""",
                            source_corpus,
                        )
                        is not None
                    )
                )
            ):
                is_used = True
        if not is_used:
            unused.append(resolved)
            try:
                reclaimable += resolved.stat().st_size
            except OSError:
                pass

    deleted: list[str] = []
    unused_rel: list[str] = []
    base_for_rel = root_resolved.parent if root_resolved.is_file() else root_resolved
    for upath in unused:
        rel = (
            upath.relative_to(base_for_rel).as_posix()
            if upath.is_relative_to(base_for_rel)
            else str(upath)
        )
        unused_rel.append(rel)
        if delete:
            try:
                upath.unlink()
                deleted.append(rel)
            except OSError:
                pass

    return CassetteGCReport(
        cassette_dir=str(root),
        total_cassettes=len(all_files),
        referenced_cassettes=len(all_files) - len(unused),
        unused_cassettes=tuple(unused_rel),
        deleted_cassettes=tuple(deleted),
        reclaimable_bytes=reclaimable,
    )


def render_gc_text(report: CassetteGCReport) -> str:
    """Render plain-text summary of cassette garbage collection results."""
    mode_str = "DELETED" if report.deleted_cassettes else "DRY-RUN"
    lines = [
        f"Cassette Garbage Collection [{mode_str}]: {report.cassette_dir}",
        f"  Total Cassettes     : {report.total_cassettes}",
        f"  Referenced          : {report.referenced_cassettes}",
        (
            f"  Unused / Orphaned   : {len(report.unused_cassettes)} "
            f"({report.reclaimable_bytes} bytes)"
        ),
    ]
    for item in report.unused_cassettes:
        prefix = "deleted" if item in report.deleted_cassettes else "unused"
        lines.append(f"  - [{prefix}] {item}")
    return "\n".join(lines) + "\n"


def render_gc_markdown(report: CassetteGCReport) -> str:
    """Render GFM Markdown summary of cassette garbage collection results."""
    lines = [
        f"## Cassette Garbage Collection (`{report.cassette_dir}`)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total Cassettes | {report.total_cassettes} |",
        f"| Referenced Cassettes | {report.referenced_cassettes} |",
        f"| Unused Cassettes | {len(report.unused_cassettes)} |",
        f"| Reclaimable Bytes | {report.reclaimable_bytes} |",
    ]
    if report.unused_cassettes:
        lines.extend(["", "### Unused Cassettes", ""])
        for item in report.unused_cassettes:
            tag = " *(deleted)*" if item in report.deleted_cassettes else ""
            lines.append(f"- `{item}`{tag}")
    return "\n".join(lines) + "\n"


def run_gc_cli(
    cassette_dir: Path,
    *,
    tape_report: Path | None = None,
    source_dirs: Sequence[Path] = (),
    delete: bool = False,
    fail_on_unused: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
) -> int:
    """Execute `rhinotape gc` CLI subcommand."""
    eff_sources = list(source_dirs)
    if tape_report is None and not eff_sources:
        default_tests = Path("tests")
        if default_tests.exists():
            eff_sources = [default_tests]
        else:
            eff_sources = [Path(".")]

    report = collect_unused_cassettes(
        cassette_dir,
        tape_report=tape_report,
        source_dirs=eff_sources,
        delete=delete,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_gc_markdown(report)
    else:
        rendered = render_gc_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if fail_on_unused and report.unused_cassettes and not delete:
        return 1
    return 0
