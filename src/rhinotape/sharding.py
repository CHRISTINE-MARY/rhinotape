"""LPT load-balanced CI cassette suite sharding and GitHub Actions matrix planner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "ShardAssignment",
    "SuiteShardPlan",
    "plan_suite_shards",
    "render_github_shard_matrix",
    "render_shards_markdown",
    "render_shards_text",
    "select_shard_files",
]

VALID_SHARD_WEIGHTS: tuple[str, ...] = ("interactions", "latency", "bytes")


@dataclass(frozen=True)
class ShardAssignment:
    """Work assigned to a single 1-indexed CI worker shard."""

    shard_index: int
    total_shards: int
    files: list[str]
    total_weight: float
    interaction_count: int
    estimated_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard assignment to a JSON-compatible dict."""
        return {
            "shard_index": self.shard_index,
            "total_shards": self.total_shards,
            "files": list(self.files),
            "total_weight": round(self.total_weight, 4),
            "interaction_count": self.interaction_count,
            "estimated_latency_ms": round(self.estimated_latency_ms, 2),
        }


@dataclass(frozen=True)
class SuiteShardPlan:
    """LPT-balanced sharding plan across a cassette suite directory."""

    total_files: int
    total_shards: int
    weight_by: str
    shards: list[ShardAssignment]
    imbalance_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard plan to a JSON-compatible dict."""
        return {
            "total_files": self.total_files,
            "total_shards": self.total_shards,
            "weight_by": self.weight_by,
            "shards": [s.to_dict() for s in self.shards],
            "imbalance_ratio": round(self.imbalance_ratio, 4),
        }


def plan_suite_shards(
    directory: Path | str,
    *,
    total_shards: int,
    weight_by: str = "interactions",
    encryption_key: str | bytes | None = None,
) -> SuiteShardPlan:
    """Partition cassette files into `total_shards` balanced buckets using LPT scheduling."""
    ts_obj: object = total_shards
    if isinstance(ts_obj, bool) or not isinstance(ts_obj, int) or ts_obj < 1:
        raise ValueError(f"total_shards must be an integer >= 1, got {total_shards!r}.")

    norm_weight = weight_by.strip().lower()
    if norm_weight not in VALID_SHARD_WEIGHTS:
        valid = ", ".join(VALID_SHARD_WEIGHTS)
        raise ValueError(f"Invalid weight_by {weight_by!r}; expected one of: {valid}.")

    root = Path(directory)
    if not root.exists():
        raise TapeNotFoundError(f"Cassette directory not found: {root}")
    if not root.is_dir():
        raise ValueError(f"Shard target must be a directory: {root}")

    files = iter_cassette_files(root)
    entries: list[tuple[float, str, int, float]] = []
    for fpath in files:
        rel = fpath.relative_to(root).as_posix()
        cas = Cassette.load(fpath, encryption_key=encryption_key)
        inter_cnt = len(cas.interactions)
        lat_sum = sum(max(0.0, float(i.latency_ms)) for i in cas.interactions)
        if norm_weight == "interactions":
            w = float(inter_cnt)
        elif norm_weight == "latency":
            w = lat_sum
        else:
            w = float(fpath.stat().st_size)
        entries.append((w, rel, inter_cnt, lat_sum))

    # Longest Processing Time (LPT) order: largest weight first, deterministic rel path tie-break.
    entries.sort(key=lambda item: (-item[0], item[1]))

    shard_weights = [0.0] * ts_obj
    shard_inters = [0] * ts_obj
    shard_lats = [0.0] * ts_obj
    shard_files: list[list[str]] = [[] for _ in range(ts_obj)]

    for weight, rel, inter_cnt, lat_sum in entries:
        target_idx = min(range(ts_obj), key=lambda idx: (shard_weights[idx], idx))
        shard_weights[target_idx] += weight
        shard_inters[target_idx] += inter_cnt
        shard_lats[target_idx] += lat_sum
        shard_files[target_idx].append(rel)

    assignments = [
        ShardAssignment(
            shard_index=idx + 1,
            total_shards=ts_obj,
            files=sorted(shard_files[idx]),
            total_weight=shard_weights[idx],
            interaction_count=shard_inters[idx],
            estimated_latency_ms=shard_lats[idx],
        )
        for idx in range(ts_obj)
    ]

    total_w = sum(shard_weights)
    if total_w <= 0.0:
        imbalance = 1.0
    else:
        mean_w = total_w / ts_obj
        imbalance = max(shard_weights) / mean_w

    return SuiteShardPlan(
        total_files=len(entries),
        total_shards=ts_obj,
        weight_by=norm_weight,
        shards=assignments,
        imbalance_ratio=imbalance,
    )


def _parse_shard_spec(shard_spec: str) -> tuple[int, int]:
    parts = shard_spec.strip().split("/")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid shard spec {shard_spec!r}; expected K/N with 1 <= K <= N.")
    k = int(parts[0])
    n = int(parts[1])
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Invalid shard spec {shard_spec!r}; expected 1 <= K <= N.")
    return (k, n)


def select_shard_files(
    directory: Path | str,
    shard_spec: str,
    *,
    weight_by: str = "interactions",
    encryption_key: str | bytes | None = None,
) -> list[Path]:
    """Return resolved cassette Paths assigned to shard `K/N` (1-indexed)."""
    k, n = _parse_shard_spec(shard_spec)
    plan = plan_suite_shards(
        directory,
        total_shards=n,
        weight_by=weight_by,
        encryption_key=encryption_key,
    )
    root = Path(directory)
    return [root / rel for rel in plan.shards[k - 1].files]


def render_github_shard_matrix(plan: SuiteShardPlan) -> dict[str, Any]:
    """Render GitHub Actions dynamic strategy.matrix JSON payload."""
    return {
        "shard": [f"{s.shard_index}/{s.total_shards}" for s in plan.shards],
        "include": [
            {
                "shard": f"{s.shard_index}/{s.total_shards}",
                "shard_index": s.shard_index,
                "total_shards": s.total_shards,
                "file_count": len(s.files),
                "interaction_count": s.interaction_count,
                "files": list(s.files),
            }
            for s in plan.shards
        ],
    }


def render_shards_text(plan: SuiteShardPlan) -> str:
    """Format SuiteShardPlan as plain text."""
    lines = [
        f"CI Cassette Suite Shard Plan ({plan.total_files} files -> {plan.total_shards} shards)",
        f"  Weight Metric   : {plan.weight_by}",
        f"  Imbalance Ratio : {plan.imbalance_ratio:.3f}x",
    ]
    for s in plan.shards:
        lines.append(
            f"  - Shard {s.shard_index}/{s.total_shards}: {len(s.files)} file(s), "
            f"weight={s.total_weight:.1f}, interactions={s.interaction_count}, "
            f"latency={s.estimated_latency_ms:.1f}ms"
        )
    return "\n".join(lines)


def render_shards_markdown(plan: SuiteShardPlan) -> str:
    """Format SuiteShardPlan as Markdown."""
    lines = [
        f"## CI Cassette Suite Shard Plan ({plan.total_shards} Shards)",
        "",
        f"- **Total Files**: {plan.total_files}",
        f"- **Weight Metric**: `{plan.weight_by}`",
        f"- **Imbalance Ratio**: `{plan.imbalance_ratio:.3f}x`",
        "",
        "| Shard | Files | Weight | Interactions | Est. Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s in plan.shards:
        lines.append(
            f"| `{s.shard_index}/{s.total_shards}` | {len(s.files)} | "
            f"{s.total_weight:.1f} | {s.interaction_count} | "
            f"{s.estimated_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def run_shard_cli(
    directory: Path,
    *,
    total_shards: int = 2,
    select_spec: str | None = None,
    weight_by: str = "interactions",
    paths_only: bool = False,
    github_matrix: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run CI cassette suite sharding planner via CLI."""
    if select_spec is not None:
        selected = select_shard_files(
            directory,
            select_spec,
            weight_by=weight_by,
            encryption_key=encryption_key,
        )
        if paths_only or (not as_json and not as_markdown and not github_matrix):
            rendered = "\n".join(str(p) for p in selected)
        elif as_json:
            rendered = json.dumps(
                {"shard": select_spec, "files": [str(p) for p in selected]},
                indent=2,
            )
        else:
            rendered = "\n".join(f"- `{p}`" for p in selected) or "_(no files in shard)_"
    else:
        plan = plan_suite_shards(
            directory,
            total_shards=total_shards,
            weight_by=weight_by,
            encryption_key=encryption_key,
        )
        if github_matrix:
            rendered = json.dumps(render_github_shard_matrix(plan), indent=2)
        elif as_json:
            rendered = json.dumps(plan.to_dict(), indent=2)
        elif as_markdown:
            rendered = render_shards_markdown(plan)
        else:
            rendered = render_shards_text(plan)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") or not rendered else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        if rendered:
            print(rendered)
    return 0
