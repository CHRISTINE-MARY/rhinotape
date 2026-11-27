"""Cassette corpus deduplication and greedy minimum set-cover selector."""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "CorpusEntryFeatures",
    "CorpusPruneReport",
    "render_corpus_prune_markdown",
    "render_corpus_prune_text",
    "select_minimal_corpus",
]


@dataclass(frozen=True)
class CorpusEntryFeatures:
    """Extracted behavioral feature signature for one recorded cassette file."""

    path: str
    interactions: int
    size_bytes: int
    features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize cassette entry features to a JSON-compatible dict."""
        return {
            "path": self.path,
            "interactions": self.interactions,
            "size_bytes": self.size_bytes,
            "features": list(self.features),
        }


@dataclass(frozen=True)
class CorpusPruneReport:
    """Aggregated greedy minimum set-cover deduplication report across a cassette directory."""

    total_cassettes: int
    selected_count: int
    redundant_count: int
    universe_features: int
    covered_features: int
    coverage_ratio: float
    saved_bytes: int
    saved_interactions: int
    selected_paths: list[str]
    redundant_paths: list[str]
    entries: list[CorpusEntryFeatures]

    def to_dict(self) -> dict[str, Any]:
        """Serialize corpus minimization report to a JSON-compatible dict."""
        return {
            "total_cassettes": self.total_cassettes,
            "selected_count": self.selected_count,
            "redundant_count": self.redundant_count,
            "universe_features": self.universe_features,
            "covered_features": self.covered_features,
            "coverage_ratio": round(self.coverage_ratio, 4),
            "saved_bytes": self.saved_bytes,
            "saved_interactions": self.saved_interactions,
            "selected_paths": list(self.selected_paths),
            "redundant_paths": list(self.redundant_paths),
            "entries": [e.to_dict() for e in self.entries],
        }


def _extract_cassette_features(cas: Cassette) -> set[str]:
    features: set[str] = set()
    tool_seq: list[str] = []

    for inter in cas.interactions:
        summary = inter.llm
        features.add(f"provider:{summary.provider}")
        features.add(f"model:{summary.model or 'none'}")
        url_path = urlsplit(inter.request.url).path or "/"
        features.add(f"endpoint:{inter.request.method.upper()}:{url_path}")
        code = inter.response.status_code
        features.add(f"status:{code // 100}xx")
        if code >= 400:
            features.add(f"code:{code}")
        features.add(f"stream:{summary.is_stream}")
        if summary.thinking:
            features.add("thinking:true")
        for tc in summary.tool_calls:
            features.add(f"tool:{tc.name}")
            tool_seq.append(tc.name)
        for mc in extract_mcp_tool_calls([inter]):
            features.add(f"mcp:{mc.name}")
            tool_seq.append(f"mcp:{mc.name}")

    for prev_t, curr_t in zip(tool_seq, tool_seq[1:], strict=False):
        features.add(f"tool_pair:{prev_t}->{curr_t}")

    if not features:
        features.add(f"turns:{len(cas.interactions)}")
    return features


def select_minimal_corpus(
    directory: Path | str,
    *,
    target_coverage: float = 1.0,
    encryption_key: str | bytes | None = None,
) -> CorpusPruneReport:
    """Select the smallest cassette subset maximizing behavioral feature coverage."""
    if (
        isinstance(target_coverage, bool)
        or not math.isfinite(target_coverage)
        or target_coverage <= 0.0
        or target_coverage > 1.0
    ):
        raise ValueError("target_coverage must be a finite float in (0.0, 1.0]")

    root = Path(directory)
    if not root.exists():
        raise TapeNotFoundError(f"Corpus directory not found: {root}")
    if not root.is_dir():
        raise TapeNotFoundError(f"Corpus target is not a directory: {root}")

    files = sorted(iter_cassette_files(root))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {root}")

    entries: list[CorpusEntryFeatures] = []
    feature_sets: list[set[str]] = []
    universe: set[str] = set()

    for fp in files:
        cas = Cassette.load(fp, encryption_key=encryption_key)
        fset = _extract_cassette_features(cas)
        size_bytes = fp.stat().st_size
        entries.append(
            CorpusEntryFeatures(
                path=str(fp),
                interactions=len(cas.interactions),
                size_bytes=size_bytes,
                features=tuple(sorted(fset)),
            )
        )
        feature_sets.append(fset)
        universe |= fset

    covered: set[str] = set()
    selected_indices: list[int] = []
    remaining = set(range(len(entries)))
    total_u = len(universe)

    while remaining and total_u > 0 and (len(covered) / total_u) < (target_coverage - 1e-12):
        best_idx = max(
            remaining,
            key=lambda i: (
                len(feature_sets[i] - covered),
                -entries[i].size_bytes,
                -entries[i].interactions,
                -i,
            ),
        )
        gain = len(feature_sets[best_idx] - covered)
        if gain == 0:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        covered |= feature_sets[best_idx]

    selected_set = set(selected_indices)
    selected_paths = [entries[i].path for i in selected_indices]
    redundant_paths = [entries[i].path for i in range(len(entries)) if i not in selected_set]
    saved_bytes = sum(entries[i].size_bytes for i in range(len(entries)) if i not in selected_set)
    saved_interactions = sum(
        entries[i].interactions for i in range(len(entries)) if i not in selected_set
    )
    cov_ratio = (len(covered) / total_u) if total_u > 0 else 1.0

    return CorpusPruneReport(
        total_cassettes=len(entries),
        selected_count=len(selected_paths),
        redundant_count=len(redundant_paths),
        universe_features=total_u,
        covered_features=len(covered),
        coverage_ratio=cov_ratio,
        saved_bytes=saved_bytes,
        saved_interactions=saved_interactions,
        selected_paths=selected_paths,
        redundant_paths=redundant_paths,
        entries=entries,
    )


def render_corpus_prune_text(report: CorpusPruneReport) -> str:
    """Format CorpusPruneReport as plain text."""
    lines = [
        "Cassette Corpus Minimization & Greedy Set-Cover Report",
        f"  Total Cassettes     : {report.total_cassettes}",
        f"  Selected Minimal    : {report.selected_count}",
        f"  Redundant Cassettes : {report.redundant_count}",
        f"  Feature Coverage    : {report.covered_features}/{report.universe_features} "
        f"({report.coverage_ratio * 100:.1f}%)",
        f"  Savings             : {report.saved_bytes} bytes, "
        f"{report.saved_interactions} interactions",
    ]
    if report.selected_paths:
        lines.append("  Selected:")
        for p in report.selected_paths:
            lines.append(f"    + {p}")
    if report.redundant_paths:
        lines.append("  Redundant:")
        for p in report.redundant_paths:
            lines.append(f"    - {p}")
    return "\n".join(lines)


def render_corpus_prune_markdown(report: CorpusPruneReport) -> str:
    """Format CorpusPruneReport as Markdown."""
    lines = [
        "## Cassette Corpus Minimization & Greedy Set-Cover Report",
        "",
        f"- **Total Cassettes**: {report.total_cassettes}",
        f"- **Selected Minimal Set**: {report.selected_count}",
        f"- **Redundant Cassettes**: {report.redundant_count}",
        f"- **Feature Coverage**: {report.covered_features}/{report.universe_features} "
        f"({report.coverage_ratio * 100:.1f}%)",
        f"- **Reclaimable Savings**: {report.saved_bytes} bytes "
        f"({report.saved_interactions} interactions)",
    ]
    if report.selected_paths:
        lines.extend(["", "### Selected Minimal Cassettes", ""])
        for p in report.selected_paths:
            lines.append(f"- `{p}`")
    if report.redundant_paths:
        lines.extend(["", "### Redundant Cassettes", ""])
        for p in report.redundant_paths:
            lines.append(f"- `{p}`")
    return "\n".join(lines)


def run_prune_corpus_cli(
    target: Path,
    *,
    target_coverage: float = 1.0,
    write_manifest: Path | None = None,
    archive_redundant_to: Path | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run corpus deduplication and minimum set-cover selection via CLI."""
    try:
        report = select_minimal_corpus(
            target,
            target_coverage=target_coverage,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if write_manifest is not None:
        write_manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest_payload = {
            "selected_paths": report.selected_paths,
            "redundant_paths": report.redundant_paths,
            "coverage_ratio": round(report.coverage_ratio, 4),
            "covered_features": report.covered_features,
            "universe_features": report.universe_features,
        }
        write_manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    if archive_redundant_to is not None and report.redundant_paths:
        root = Path(target).resolve()
        dest_root = Path(archive_redundant_to)
        dest_root.mkdir(parents=True, exist_ok=True)
        for raw_p in report.redundant_paths:
            src_p = Path(raw_p).resolve()
            try:
                rel = src_p.relative_to(root)
            except ValueError:
                rel = Path(src_p.name)
            dst_p = dest_root / rel
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_p), str(dst_p))

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_corpus_prune_markdown(report)
    else:
        rendered = render_corpus_prune_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0
