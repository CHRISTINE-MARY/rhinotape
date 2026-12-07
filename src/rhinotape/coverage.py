"""Cassette suite coverage matrix, content deduplication, and test-orphan detector."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import CASSETTE_EXTENSIONS, Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

_SORTED_CASSETTE_EXTENSIONS: tuple[str, ...] = tuple(
    sorted((ext.lower() for ext in CASSETTE_EXTENSIONS), key=len, reverse=True)
)

__all__ = [
    "CassetteCoverageEntry",
    "SuiteCoverageReport",
    "analyze_suite_coverage",
    "render_coverage_markdown",
    "render_coverage_text",
]


@dataclass(frozen=True)
class CassetteCoverageEntry:
    """Per-cassette provider, model, tool, streaming, and error coverage metadata."""

    path: str
    calls: int
    providers: tuple[str, ...]
    models: tuple[str, ...]
    tools: tuple[str, ...]
    has_stream: bool
    has_error: bool
    content_hash: str
    referenced_by_tests: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "calls": self.calls,
            "providers": list(self.providers),
            "models": list(self.models),
            "tools": list(self.tools),
            "has_stream": self.has_stream,
            "has_error": self.has_error,
            "content_hash": self.content_hash,
            "referenced_by_tests": self.referenced_by_tests,
        }


@dataclass(frozen=True)
class SuiteCoverageReport:
    """Aggregated suite matrix of covered providers, models, tools, duplicates, and orphans."""

    target: str
    total_cassettes: int
    total_calls: int
    providers_covered: tuple[str, ...]
    models_covered: tuple[str, ...]
    tools_covered: tuple[str, ...]
    stream_cassettes: int
    error_cassettes: int
    empty_cassettes: tuple[str, ...]
    duplicate_groups: tuple[tuple[str, ...], ...]
    orphan_cassettes: tuple[str, ...]
    missing_required_tools: tuple[str, ...]
    entries: tuple[CassetteCoverageEntry, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_cassettes": self.total_cassettes,
            "total_calls": self.total_calls,
            "providers_covered": list(self.providers_covered),
            "models_covered": list(self.models_covered),
            "tools_covered": list(self.tools_covered),
            "stream_cassettes": self.stream_cassettes,
            "error_cassettes": self.error_cassettes,
            "empty_cassettes": list(self.empty_cassettes),
            "duplicate_groups": [list(g) for g in self.duplicate_groups],
            "orphan_cassettes": list(self.orphan_cassettes),
            "missing_required_tools": list(self.missing_required_tools),
            "entries": [e.to_dict() for e in self.entries],
            "passed": self.passed,
        }


def _strip_cassette_suffix(filename: str) -> str:
    lower = filename.lower()
    for ext in _SORTED_CASSETTE_EXTENSIONS:
        if lower.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def _load_test_corpus(tests_dir: Path | str | None) -> str | None:
    if tests_dir is None:
        return None
    tpath = Path(tests_dir)
    if not tpath.exists():
        return ""
    if tpath.is_file():
        return tpath.read_text(encoding="utf-8", errors="ignore")
    parts: list[str] = []
    for py_file in sorted(tpath.rglob("*.py")):
        try:
            parts.append(py_file.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return "\n".join(parts)


def _is_referenced(fpath: Path, root: Path, test_corpus: str | None) -> bool:
    if test_corpus is None:
        return True
    if not test_corpus:
        return False
    needles = [fpath.name, _strip_cassette_suffix(fpath.name)]
    if root.is_dir():
        try:
            rel_posix = fpath.relative_to(root).as_posix()
            needles.append(rel_posix)
        except ValueError:
            pass
    return any(needle and needle in test_corpus for needle in needles)


def analyze_suite_coverage(
    cassette_dir: Path | str,
    *,
    tests_dir: Path | str | None = None,
    required_tools: Sequence[str] = (),
    require_stream: bool = False,
    fail_on_empty: bool = False,
    fail_on_duplicates: bool = False,
    fail_on_orphans: bool = False,
    encryption_key: str | None = None,
) -> SuiteCoverageReport:
    """Analyze suite provider/model/tool coverage, exact duplicates, empty, and orphan tapes."""
    root = Path(cassette_dir)
    if not root.exists():
        raise TapeNotFoundError(f"Cassette target not found: {root}")
    files = [root] if root.is_file() else sorted(iter_cassette_files(root))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {root}")

    test_corpus = _load_test_corpus(tests_dir)
    entries: list[CassetteCoverageEntry] = []
    all_providers: set[str] = set()
    all_models: set[str] = set()
    all_tools: set[str] = set()
    empty_paths: list[str] = []
    orphan_paths: list[str] = []
    by_hash: dict[str, list[str]] = defaultdict(list)
    total_calls = 0
    stream_cassettes = 0
    error_cassettes = 0

    for fpath in files:
        cas = Cassette.load(fpath, encryption_key=encryption_key)
        fstr = str(fpath)
        calls = len(cas.interactions)
        total_calls += calls
        if calls == 0:
            empty_paths.append(fstr)

        provs = sorted(
            {
                i.llm.provider
                for i in cas.interactions
                if i.llm.provider and i.llm.provider != "unknown"
            }
        )
        models = sorted({i.llm.model for i in cas.interactions if i.llm.model})
        llm_tools = {tc.name for i in cas.interactions for tc in i.llm.tool_calls if tc.name}
        mcp_tools = {mc.name for mc in extract_mcp_tool_calls(cas.interactions) if mc.name}
        tools = sorted(llm_tools | mcp_tools)

        has_stream = any(
            i.llm.is_stream or i.response.stream_chunks is not None for i in cas.interactions
        )
        has_error = any(i.response.status_code >= 400 for i in cas.interactions)
        if has_stream:
            stream_cassettes += 1
        if has_error:
            error_cassettes += 1

        c_hash = cas.content_hash()
        by_hash[c_hash].append(fstr)
        referenced = _is_referenced(fpath, root, test_corpus)
        if tests_dir is not None and not referenced:
            orphan_paths.append(fstr)

        all_providers.update(provs)
        all_models.update(models)
        all_tools.update(tools)

        entries.append(
            CassetteCoverageEntry(
                path=fstr,
                calls=calls,
                providers=tuple(provs),
                models=tuple(models),
                tools=tuple(tools),
                has_stream=has_stream,
                has_error=has_error,
                content_hash=c_hash,
                referenced_by_tests=referenced,
            )
        )

    duplicate_groups = tuple(tuple(sorted(paths)) for paths in by_hash.values() if len(paths) >= 2)
    missing_tools = tuple(sorted(set(required_tools) - all_tools))

    passed = True
    if missing_tools:
        passed = False
    if require_stream and stream_cassettes == 0:
        passed = False
    if fail_on_empty and empty_paths:
        passed = False
    if fail_on_duplicates and duplicate_groups:
        passed = False
    if fail_on_orphans and orphan_paths:
        passed = False

    return SuiteCoverageReport(
        target=str(root),
        total_cassettes=len(files),
        total_calls=total_calls,
        providers_covered=tuple(sorted(all_providers)),
        models_covered=tuple(sorted(all_models)),
        tools_covered=tuple(sorted(all_tools)),
        stream_cassettes=stream_cassettes,
        error_cassettes=error_cassettes,
        empty_cassettes=tuple(empty_paths),
        duplicate_groups=duplicate_groups,
        orphan_cassettes=tuple(orphan_paths),
        missing_required_tools=missing_tools,
        entries=tuple(entries),
        passed=passed,
    )


def render_coverage_text(report: SuiteCoverageReport) -> str:
    """Render concise plain-text cassette suite coverage & hygiene report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Cassette Suite Coverage [{status}]: {report.target}",
        f"Cassettes: {report.total_cassettes} | Calls: {report.total_calls} | "
        f"Streams: {report.stream_cassettes} | Errors: {report.error_cassettes}",
        f"Providers ({len(report.providers_covered)}): "
        f"{', '.join(report.providers_covered) or '-'}",
        f"Models ({len(report.models_covered)}): {', '.join(report.models_covered) or '-'}",
        f"Tools ({len(report.tools_covered)}): {', '.join(report.tools_covered) or '-'}",
        f"Duplicates: {len(report.duplicate_groups)} group(s) | "
        f"Empty: {len(report.empty_cassettes)} | Orphans: {len(report.orphan_cassettes)}",
    ]
    if report.missing_required_tools:
        lines.append(f"Missing Required Tools: {', '.join(report.missing_required_tools)}")
    for group in report.duplicate_groups:
        lines.append(f"  Duplicate group: {', '.join(group)}")
    for orph in report.orphan_cassettes:
        lines.append(f"  Orphan: {orph}")
    return "\n".join(lines) + "\n"


def render_coverage_markdown(report: SuiteCoverageReport) -> str:
    """Render GFM Markdown cassette suite coverage report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Cassette Suite Coverage (`{report.target}`) — {status}",
        "",
        f"- **Cassettes / Calls:** {report.total_cassettes} / {report.total_calls}",
        f"- **Providers:** {', '.join(report.providers_covered) or 'None'}",
        f"- **Models:** {', '.join(report.models_covered) or 'None'}",
        f"- **Tools:** {', '.join(report.tools_covered) or 'None'}",
        f"- **Stream / Error Cassettes:** {report.stream_cassettes} / {report.error_cassettes}",
        f"- **Duplicates / Empty / Orphans:** "
        f"{len(report.duplicate_groups)} / {len(report.empty_cassettes)} / "
        f"{len(report.orphan_cassettes)}",
        "",
        "| Cassette | Calls | Models | Tools | Stream | Error | Referenced |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for e in report.entries:
        lines.append(
            f"| `{Path(e.path).name}` | {e.calls} | {', '.join(e.models) or '-'} | "
            f"{', '.join(e.tools) or '-'} | {e.has_stream} | {e.has_error} | "
            f"{e.referenced_by_tests} |"
        )
    return "\n".join(lines) + "\n"


def run_coverage_cli(
    target: Path,
    *,
    tests_dir: Path | None = None,
    required_tools: Sequence[str] = (),
    require_stream: bool = False,
    fail_on_empty: bool = False,
    fail_on_duplicates: bool = False,
    fail_on_orphans: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape coverage` CLI subcommand."""
    report = analyze_suite_coverage(
        target,
        tests_dir=tests_dir,
        required_tools=required_tools,
        require_stream=require_stream,
        fail_on_empty=fail_on_empty,
        fail_on_duplicates=fail_on_duplicates,
        fail_on_orphans=fail_on_orphans,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_coverage_markdown(report)
    else:
        rendered = render_coverage_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    return 0 if report.passed else 1
