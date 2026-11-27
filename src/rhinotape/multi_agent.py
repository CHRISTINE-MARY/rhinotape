"""Multi-agent turn attribution, handoff topology, acknowledgement, and ping-pong analyzer."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "AgentHandoff",
    "AgentNodeMetrics",
    "MultiAgentReport",
    "analyze_multi_agent",
    "render_multi_agent_markdown",
    "render_multi_agent_text",
]

_SYS_AGENT_RE = re.compile(r"(?i)you\s+are\s+(?:the\s+)?([a-z0-9_-]{2,32})\s+agent\b")
_SYS_PREFIX_RE = re.compile(r"(?im)^agent:\s*([a-z0-9_-]{2,32})\b")
_HANDOFF_PREFIXES = ("transfer_to_", "handoff_to_", "delegate_to_")
_HANDOFF_TOOL_NAMES = frozenset({"transfer_agent", "handoff", "delegate", "route_to_agent"})
_AGENT_HEADERS = ("x-agent-name", "x-rhinotape-agent", "x-agent-id")


@dataclass(frozen=True)
class AgentHandoff:
    """Recorded agent-to-agent delegation or transfer event."""

    turn_index: int
    from_agent: str
    to_agent: str
    via_tool: str | None
    acknowledged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "from_agent": self.from_agent,
            "to_agent": self.to_agent,
            "via_tool": self.via_tool,
            "acknowledged": self.acknowledged,
        }


@dataclass(frozen=True)
class AgentNodeMetrics:
    """Per-agent token, cost, latency, and tool usage summary."""

    agent: str
    turns: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    tool_calls: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "latency_ms": round(self.latency_ms, 2),
            "tool_calls": self.tool_calls,
        }


@dataclass(frozen=True)
class MultiAgentReport:
    """Aggregated multi-agent orchestration topology and anomaly report."""

    target: str
    total_turns: int
    agents: tuple[AgentNodeMetrics, ...]
    handoffs: tuple[AgentHandoff, ...]
    ping_pong_cycles: int
    unacknowledged_handoffs: int
    max_consecutive_handoffs: int
    anomalies: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_turns": self.total_turns,
            "agents": [a.to_dict() for a in self.agents],
            "handoffs": [h.to_dict() for h in self.handoffs],
            "ping_pong_cycles": self.ping_pong_cycles,
            "unacknowledged_handoffs": self.unacknowledged_handoffs,
            "max_consecutive_handoffs": self.max_consecutive_handoffs,
            "anomalies": list(self.anomalies),
            "passed": self.passed,
        }


def _extract_system_text(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    parts: list[str] = []
    for key in ("instructions", "system", "systemInstruction", "system_instruction"):
        val = body.get(key)
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower().strip()
            if role in {"system", "developer"} and isinstance(msg.get("content"), str):
                parts.append(msg["content"])
    return "\n".join(parts)


def _attribute_agent(inter: Interaction, pending_next: str | None) -> str:
    for hk, hv in inter.request.headers.items():
        if hk.lower().strip() in _AGENT_HEADERS and hv.strip():
            return hv.strip().lower()

    body = inter.request.body
    if isinstance(body, dict):
        meta = body.get("metadata")
        if isinstance(meta, dict):
            raw_meta_agent = meta.get("agent")
            if isinstance(raw_meta_agent, str) and raw_meta_agent.strip():
                return raw_meta_agent.strip().lower()
        for key in ("agent", "assistant_id"):
            raw_val = body.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                return raw_val.strip().lower()

    sys_text = _extract_system_text(body)
    if sys_text:
        m = _SYS_AGENT_RE.search(sys_text) or _SYS_PREFIX_RE.search(sys_text)
        if m is not None:
            return m.group(1).strip().lower()

    if pending_next:
        return pending_next
    return "primary"


def _extract_handoff_target(tool_name: str, raw_args: Any) -> str | None:
    low_name = tool_name.lower().strip()
    for prefix in _HANDOFF_PREFIXES:
        if low_name.startswith(prefix):
            suffix = low_name[len(prefix) :].strip()
            return suffix or None
    if low_name in _HANDOFF_TOOL_NAMES:
        args_dict: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args_dict = parsed
            except json.JSONDecodeError:
                args_dict = {}
        for key in ("agent", "target_agent", "to", "recipient", "agent_name"):
            val = args_dict.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return None


def _count_ping_pong_cycles(turn_agents: Sequence[str]) -> int:
    dedup_seq: list[str] = []
    for ag in turn_agents:
        if not dedup_seq or dedup_seq[-1] != ag:
            dedup_seq.append(ag)
    cycles = 0
    idx = 0
    while idx + 3 < len(dedup_seq):
        a, b, c, d = dedup_seq[idx], dedup_seq[idx + 1], dedup_seq[idx + 2], dedup_seq[idx + 3]
        if a != b and a == c and b == d:
            cycles += 1
            idx += 2
        else:
            idx += 1
    return cycles


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            cas = Cassette.load(path, encryption_key=encryption_key)
            return (str(path), list(cas.interactions))
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return (str(path), merged)
    return ("<interactions>", list(target))


def analyze_multi_agent(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    max_handoffs: int = 10,
    forbid_ping_pong: bool = True,
    encryption_key: str | None = None,
) -> MultiAgentReport:
    """Analyze multi-agent turn attribution, delegation handoffs, and ping-pong loops."""
    mh_obj: object = max_handoffs
    if isinstance(mh_obj, bool) or max_handoffs < 0:
        raise ValueError("max_handoffs must be a non-negative integer.")

    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    turn_agents: list[str] = []
    raw_handoffs: list[tuple[int, str, str, str, bool]] = []
    stats_map: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"turns": 0, "in_tok": 0, "out_tok": 0, "cost": 0.0, "lat": 0.0, "tools": 0}
    )
    agent_order: list[str] = []
    pending_next: str | None = None
    consecutive_handoffs = 0
    max_consecutive_handoffs = 0

    for idx, inter in enumerate(interactions):
        agent = _attribute_agent(inter, pending_next)
        turn_agents.append(agent)
        if agent not in stats_map:
            agent_order.append(agent)

        entry = stats_map[agent]
        entry["turns"] += 1
        entry["in_tok"] += inter.llm.usage.input_tokens
        entry["out_tok"] += inter.llm.usage.output_tokens
        entry["cost"] += inter.llm.estimated_cost_usd
        entry["lat"] += inter.latency_ms
        entry["tools"] += len(inter.llm.tool_calls)

        turn_had_handoff = False
        next_target: str | None = None
        for tc in inter.llm.tool_calls:
            handoff_to = _extract_handoff_target(tc.name, tc.arguments)
            if handoff_to is not None:
                turn_had_handoff = True
                next_target = handoff_to
                raw_handoffs.append(
                    (idx, agent, handoff_to, tc.name, inter.response.status_code < 400)
                )

        if turn_had_handoff:
            consecutive_handoffs += 1
            max_consecutive_handoffs = max(max_consecutive_handoffs, consecutive_handoffs)
            pending_next = next_target
        else:
            consecutive_handoffs = 0
            pending_next = None

    handoffs: list[AgentHandoff] = []
    for idx, from_ag, to_ag, via_tool, ok_http in raw_handoffs:
        ack = ok_http and any(t == to_ag for t in turn_agents[idx + 1 :])
        handoffs.append(
            AgentHandoff(
                turn_index=idx,
                from_agent=from_ag,
                to_agent=to_ag,
                via_tool=via_tool,
                acknowledged=ack,
            )
        )

    ping_pong_cycles = _count_ping_pong_cycles(turn_agents)
    unack_count = sum(1 for h in handoffs if not h.acknowledged)

    anomalies: list[str] = []
    if unack_count > 0:
        anomalies.append(f"{unack_count} unacknowledged handoff(s) never activated target agent.")
    if forbid_ping_pong and ping_pong_cycles > 0:
        anomalies.append(f"Detected {ping_pong_cycles} agent ping-pong delegation cycle(s).")
    if len(handoffs) > max_handoffs:
        anomalies.append(f"Total handoffs ({len(handoffs)}) exceeds max_handoffs ({max_handoffs}).")

    node_metrics = tuple(
        AgentNodeMetrics(
            agent=ag,
            turns=int(stats_map[ag]["turns"]),
            input_tokens=int(stats_map[ag]["in_tok"]),
            output_tokens=int(stats_map[ag]["out_tok"]),
            cost_usd=float(stats_map[ag]["cost"]),
            latency_ms=float(stats_map[ag]["lat"]),
            tool_calls=int(stats_map[ag]["tools"]),
        )
        for ag in agent_order
    )

    return MultiAgentReport(
        target=label,
        total_turns=len(interactions),
        agents=node_metrics,
        handoffs=tuple(handoffs),
        ping_pong_cycles=ping_pong_cycles,
        unacknowledged_handoffs=unack_count,
        max_consecutive_handoffs=max_consecutive_handoffs,
        anomalies=tuple(anomalies),
        passed=len(anomalies) == 0,
    )


def render_multi_agent_text(report: MultiAgentReport) -> str:
    """Render concise plain-text multi-agent topology and handoff report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Multi-Agent Topology [{status}]: {report.target}",
        f"Turns: {report.total_turns} | Agents: {len(report.agents)} | "
        f"Handoffs: {len(report.handoffs)} | Ping-Pong: {report.ping_pong_cycles} | "
        f"Unacknowledged: {report.unacknowledged_handoffs}",
    ]
    for a in report.agents:
        lines.append(
            f"  Agent {a.agent}: turns={a.turns}, in={a.input_tokens}, out={a.output_tokens}, "
            f"tools={a.tool_calls}, cost=${a.cost_usd:.6f}, lat={a.latency_ms:.1f}ms"
        )
    for h in report.handoffs:
        ack_tag = "ok" if h.acknowledged else "UNACK"
        lines.append(
            f"  Handoff #{h.turn_index}: {h.from_agent} -> {h.to_agent} "
            f"(via {h.via_tool or '-'}) [{ack_tag}]"
        )
    if report.anomalies:
        lines.append("Anomalies:")
        for item in report.anomalies:
            lines.append(f"  - {item}")
    return "\n".join(lines) + "\n"


def render_multi_agent_markdown(report: MultiAgentReport) -> str:
    """Render GFM Markdown multi-agent topology report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Multi-Agent Topology (`{report.target}`) — {status}",
        "",
        f"- **Turns / Agents / Handoffs:** {report.total_turns} / {len(report.agents)} / "
        f"{len(report.handoffs)}",
        f"- **Ping-Pong Cycles / Unacknowledged:** {report.ping_pong_cycles} / "
        f"{report.unacknowledged_handoffs}",
        "",
        "| Agent | Turns | Input | Output | Tools | Cost (USD) | Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a in report.agents:
        lines.append(
            f"| {a.agent} | {a.turns} | {a.input_tokens} | {a.output_tokens} | "
            f"{a.tool_calls} | ${a.cost_usd:.6f} | {a.latency_ms:.1f} |"
        )
    if report.anomalies:
        lines.extend(["", "### Anomalies", ""])
        for item in report.anomalies:
            lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def run_agents_cli(
    target: Path,
    *,
    max_handoffs: int = 10,
    allow_ping_pong: bool = False,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape agents` CLI subcommand."""
    report = analyze_multi_agent(
        target,
        max_handoffs=max_handoffs,
        forbid_ping_pong=not allow_ping_pong,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_multi_agent_markdown(report)
    else:
        rendered = render_multi_agent_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0
