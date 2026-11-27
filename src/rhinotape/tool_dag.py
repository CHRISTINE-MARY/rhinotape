"""Tool data-dependency DAG extraction and parallelization critical-path optimizer."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ToolDAGNode",
    "ToolDAGReport",
    "analyze_tool_dag",
    "render_tool_dag_markdown",
    "render_tool_dag_mermaid",
    "render_tool_dag_text",
]

_TRIVIAL_TOKENS = frozenset({"true", "false", "null", "none", "ok", "success", "error"})


@dataclass(frozen=True)
class ToolDAGNode:
    """Single tool invocation node with inferred data dependencies and parallel stage."""

    node_id: str
    turn_index: int
    tool_name: str
    depends_on: tuple[str, ...]
    parallel_stage: int
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "turn_index": self.turn_index,
            "tool_name": self.tool_name,
            "depends_on": list(self.depends_on),
            "parallel_stage": self.parallel_stage,
            "latency_ms": round(self.latency_ms, 2),
        }


@dataclass(frozen=True)
class ToolDAGReport:
    """Suite or session tool dependency DAG and parallelization savings summary."""

    target: str
    total_tool_calls: int
    actual_sequential_rounds: int
    critical_path_rounds: int
    parallelizable_calls: int
    estimated_latency_saved_ms: float
    nodes: tuple[ToolDAGNode, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_tool_calls": self.total_tool_calls,
            "actual_sequential_rounds": self.actual_sequential_rounds,
            "critical_path_rounds": self.critical_path_rounds,
            "parallelizable_calls": self.parallelizable_calls,
            "estimated_latency_saved_ms": round(self.estimated_latency_saved_ms, 2),
            "nodes": [n.to_dict() for n in self.nodes],
        }


@dataclass
class _RawToolNode:
    node_id: str
    call_id: str | None
    turn_index: int
    tool_name: str
    args_str: str
    latency_ms: float
    scalar_outputs: list[str] = field(default_factory=list)


def _extract_scalar_tokens(obj: Any) -> Iterable[str]:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        s = str(obj).strip()
        if len(s) >= 3 and s.lower() not in _TRIVIAL_TOKENS:
            yield s
        return
    if isinstance(obj, str):
        stripped = obj.strip()
        if not stripped:
            return
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None:
                yield from _extract_scalar_tokens(parsed)
                return
        if len(stripped) >= 3 and stripped.lower() not in _TRIVIAL_TOKENS:
            yield stripped
        return
    if isinstance(obj, Mapping):
        for val in obj.values():
            yield from _extract_scalar_tokens(val)
        return
    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        for item in obj:
            yield from _extract_scalar_tokens(item)


def _attach_tool_results_from_request(
    inter: Interaction,
    turn_idx: int,
    raw_nodes: list[_RawToolNode],
) -> None:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return
    msgs = body.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, (str, bytes, bytearray)):
        return

    by_call_id = {n.call_id: n for n in raw_nodes if n.call_id}
    prev_turn_nodes = [n for n in raw_nodes if n.turn_index < turn_idx and not n.scalar_outputs]
    pos_cursor = 0

    for msg in msgs:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").lower()
        if role == "tool":
            cid = str(msg.get("tool_call_id") or "").strip() or None
            target_node = by_call_id.get(cid) if cid else None
            if target_node is None and pos_cursor < len(prev_turn_nodes):
                target_node = prev_turn_nodes[pos_cursor]
                pos_cursor += 1
            if target_node is not None and not target_node.scalar_outputs:
                target_node.scalar_outputs.extend(_extract_scalar_tokens(msg.get("content")))
            continue

        content = msg.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
            for block in content:
                if (
                    isinstance(block, Mapping)
                    and str(block.get("type") or "").lower() == "tool_result"
                ):
                    cid = str(block.get("tool_use_id") or "").strip() or None
                    target_node = by_call_id.get(cid) if cid else None
                    if target_node is None and pos_cursor < len(prev_turn_nodes):
                        target_node = prev_turn_nodes[pos_cursor]
                        pos_cursor += 1
                    if target_node is not None and not target_node.scalar_outputs:
                        target_node.scalar_outputs.extend(
                            _extract_scalar_tokens(block.get("content"))
                        )


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Tool DAG target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def analyze_tool_dag(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> ToolDAGReport:
    """Infer inter-turn tool data dependencies and critical-path parallelization potential."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    all_nodes: list[ToolDAGNode] = []
    total_seq_rounds = 0
    total_crit_rounds = 0
    total_parallelizable = 0
    total_saved_ms = 0.0

    for cas_idx, cas in enumerate(cassettes):
        raw_nodes: list[_RawToolNode] = []
        turn_latency: dict[int, float] = {}

        for turn_idx, inter in enumerate(cas.interactions):
            _attach_tool_results_from_request(inter, turn_idx, raw_nodes)
            turn_lat = float(inter.latency_ms) if inter.latency_ms >= 0.0 else 0.0

            seq = 0
            for tc in inter.llm.tool_calls:
                args_str = (
                    tc.arguments
                    if isinstance(tc.arguments, str)
                    else json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)
                )
                nid = f"n_{cas_idx}_{turn_idx}_{seq}"
                seq += 1
                raw_nodes.append(
                    _RawToolNode(
                        node_id=nid,
                        call_id=tc.call_id,
                        turn_index=turn_idx,
                        tool_name=tc.name,
                        args_str=args_str,
                        latency_ms=turn_lat,
                    )
                )
                turn_latency[turn_idx] = max(turn_latency.get(turn_idx, 0.0), turn_lat)

            for mcp_call in extract_mcp_tool_calls([inter]):
                if not mcp_call.name:
                    continue
                args_str = json.dumps(mcp_call.arguments, sort_keys=True, ensure_ascii=False)
                nid = f"n_{cas_idx}_{turn_idx}_{seq}"
                seq += 1
                raw_nodes.append(
                    _RawToolNode(
                        node_id=nid,
                        call_id=None if mcp_call.rpc_id is None else str(mcp_call.rpc_id),
                        turn_index=turn_idx,
                        tool_name=mcp_call.name,
                        args_str=args_str,
                        latency_ms=turn_lat,
                        scalar_outputs=list(_extract_scalar_tokens(mcp_call.result)),
                    )
                )
                turn_latency[turn_idx] = max(turn_latency.get(turn_idx, 0.0), turn_lat)

        if not raw_nodes:
            continue

        distinct_turns = sorted({n.turn_index for n in raw_nodes})
        round_of_turn = {t: r for r, t in enumerate(distinct_turns)}
        stage_by_id: dict[str, int] = {}
        stage_max_lat: dict[int, float] = defaultdict(float)

        for idx, node_b in enumerate(raw_nodes):
            deps: list[str] = []
            for node_a in raw_nodes[:idx]:
                if node_a.turn_index >= node_b.turn_index or not node_a.scalar_outputs:
                    continue
                if any(tok in node_b.args_str for tok in node_a.scalar_outputs):
                    deps.append(node_a.node_id)

            stage = 0 if not deps else (1 + max(stage_by_id[d] for d in deps))
            stage_by_id[node_b.node_id] = stage
            stage_max_lat[stage] = max(stage_max_lat[stage], node_b.latency_ms)

            if round_of_turn[node_b.turn_index] > stage:
                total_parallelizable += 1

            all_nodes.append(
                ToolDAGNode(
                    node_id=node_b.node_id,
                    turn_index=node_b.turn_index,
                    tool_name=node_b.tool_name,
                    depends_on=tuple(deps),
                    parallel_stage=stage,
                    latency_ms=node_b.latency_ms,
                )
            )

        seq_rounds = len(distinct_turns)
        crit_rounds = max(stage_by_id.values()) + 1
        actual_lat = sum(turn_latency[t] for t in distinct_turns)
        crit_lat = sum(stage_max_lat.values())
        total_seq_rounds += seq_rounds
        total_crit_rounds += crit_rounds
        total_saved_ms += max(0.0, actual_lat - crit_lat)

    return ToolDAGReport(
        target=target_label,
        total_tool_calls=len(all_nodes),
        actual_sequential_rounds=total_seq_rounds,
        critical_path_rounds=total_crit_rounds,
        parallelizable_calls=total_parallelizable,
        estimated_latency_saved_ms=total_saved_ms,
        nodes=tuple(all_nodes),
    )


def render_tool_dag_text(report: ToolDAGReport) -> str:
    """Format ToolDAGReport as plain text."""
    lines = [
        f"Tool Dependency DAG: {report.target}",
        f"  Total Tool Calls       : {report.total_tool_calls}",
        f"  Sequential Rounds      : {report.actual_sequential_rounds}",
        f"  Critical-Path Rounds   : {report.critical_path_rounds}",
        f"  Parallelizable Calls   : {report.parallelizable_calls}",
        f"  Est. Latency Savings   : {report.estimated_latency_saved_ms:.1f} ms",
    ]
    for n in report.nodes:
        dep_txt = ", ".join(n.depends_on) if n.depends_on else "root"
        lines.append(
            f"  - {n.node_id} (turn {n.turn_index}, stage {n.parallel_stage}): "
            f"{n.tool_name} <- [{dep_txt}] ({n.latency_ms:.1f} ms)"
        )
    return "\n".join(lines)


def render_tool_dag_markdown(report: ToolDAGReport) -> str:
    """Format ToolDAGReport as Markdown."""
    lines = [
        "## Tool Dependency DAG & Parallelization Plan",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Total Tool Calls**: {report.total_tool_calls}",
        (
            f"- **Rounds**: {report.actual_sequential_rounds} sequential -> "
            f"{report.critical_path_rounds} critical-path"
        ),
        f"- **Parallelizable Calls**: {report.parallelizable_calls}",
        f"- **Estimated Latency Saved**: `{report.estimated_latency_saved_ms:.1f} ms`",
    ]
    if report.nodes:
        lines.extend(
            [
                "",
                "| Node | Turn | Stage | Tool | Depends On | Latency |",
                "| --- | ---: | ---: | --- | --- | ---: |",
            ]
        )
        for n in report.nodes:
            deps = ", ".join(n.depends_on) if n.depends_on else "-"
            lines.append(
                f"| `{n.node_id}` | {n.turn_index} | {n.parallel_stage} | "
                f"`{n.tool_name}` | {deps} | {n.latency_ms:.1f} ms |"
            )
    return "\n".join(lines)


def render_tool_dag_mermaid(report: ToolDAGReport) -> str:
    """Render tool data-dependency DAG as a Mermaid `graph LR` flowchart."""
    lines = ["graph LR"]
    for n in report.nodes:
        lines.append(f'    {n.node_id}["{n.tool_name} (t{n.turn_index} / s{n.parallel_stage})"]')
    for n in report.nodes:
        for parent in n.depends_on:
            lines.append(f"    {parent} --> {n.node_id}")
    return "\n".join(lines) + "\n"


def run_tool_dag_cli(
    target: Path,
    *,
    output_format: str = "text",
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute tool dependency DAG analysis via CLI."""
    report = analyze_tool_dag(target, encryption_key=encryption_key)
    if output_format == "json":
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif output_format == "mermaid":
        rendered = render_tool_dag_mermaid(report)
    elif output_format == "markdown":
        rendered = render_tool_dag_markdown(report) + "\n"
    else:
        rendered = render_tool_dag_text(report) + "\n"

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered.rstrip("\n"))
    return 0
