"""Cross-turn sensitive taint propagation and tool/URL/assistant exfiltration analyzer."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls, is_mcp_jsonrpc_body
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "TaintFlowFinding",
    "TaintReport",
    "analyze_taint_flows",
    "render_taint_markdown",
    "render_taint_text",
]

DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "ssn",
    "social_security",
    "password",
    "password_hash",
    "secret",
    "api_key",
    "access_token",
    "private_key",
    "credit_card",
    "cvv",
    "salary",
    "bank_account",
)

_KV_LINE_RE = re.compile(r"([A-Za-z0-9_.-]+)\s*[:=]\s*([^\s,;\n\"']+)")


@dataclass(frozen=True)
class TaintFlowFinding:
    """Single cross-turn sensitive taint exfiltration or echo leak finding."""

    rule_id: str
    source_turn: int
    sink_turn: int
    taint_label: str
    sink_target: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "source_turn": self.source_turn,
            "sink_turn": self.sink_turn,
            "taint_label": self.taint_label,
            "sink_target": self.sink_target,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TaintReport:
    """Suite-wide cross-turn sensitive taint tracking and egress verification report."""

    target: str
    tainted_values_tracked: int
    findings: tuple[TaintFlowFinding, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "tainted_values_tracked": self.tainted_values_tracked,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
            "passed": self.passed,
        }


def _is_sensitive_key(key: str, patterns: tuple[str, ...]) -> bool:
    norm = key.strip().lower().replace("-", "_")
    return any(pat in norm for pat in patterns)


def _valid_taint_scalar(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if not isinstance(val, (str, int, float)):
        return None
    s = str(val).strip()
    if len(s) < 4:
        return None
    if s.startswith(("[REDACTED]", "[PSEUDO:", "***")):
        return None
    return s


def _harvest_taints_from_obj(
    obj: Any,
    *,
    patterns: tuple[str, ...],
    out: dict[str, str],
) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            if _is_sensitive_key(key_str, patterns):
                scalar = _valid_taint_scalar(v)
                if scalar is not None:
                    out.setdefault(scalar, key_str)
            _harvest_taints_from_obj(v, patterns=patterns, out=out)
        return
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for item in obj:
            _harvest_taints_from_obj(item, patterns=patterns, out=out)
        return
    if isinstance(obj, str):
        stripped = obj.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if parsed is not None:
                _harvest_taints_from_obj(parsed, patterns=patterns, out=out)
                return
        for m in _KV_LINE_RE.finditer(obj):
            if _is_sensitive_key(m.group(1), patterns):
                scalar = _valid_taint_scalar(m.group(2))
                if scalar is not None:
                    out.setdefault(scalar, m.group(1))


def _harvest_turn_taints(
    inter: Interaction,
    *,
    patterns: tuple[str, ...],
) -> dict[str, str]:
    found: dict[str, str] = {}
    body = inter.request.body
    if isinstance(body, Mapping):
        msgs = body.get("messages")
        if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes, bytearray)):
            for msg in msgs:
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "").lower()
                content = msg.get("content")
                if role == "tool":
                    _harvest_taints_from_obj(content, patterns=patterns, out=found)
                elif isinstance(content, Sequence) and not isinstance(
                    content, (str, bytes, bytearray)
                ):
                    for block in content:
                        if (
                            isinstance(block, Mapping)
                            and str(block.get("type") or "").lower() == "tool_result"
                        ):
                            _harvest_taints_from_obj(
                                block.get("content"), patterns=patterns, out=found
                            )

        if is_mcp_jsonrpc_body(body) and isinstance(inter.response.body, Mapping):
            result_obj = inter.response.body.get("result")
            if result_obj is not None:
                _harvest_taints_from_obj(result_obj, patterns=patterns, out=found)

    return found


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Taint analysis target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def analyze_taint_flows(
    target: Cassette | Path | str,
    *,
    extra_sensitive_keys: Sequence[str] = (),
    explicit_taints: Sequence[str] = (),
    trusted_sink_tools: Sequence[str] = (),
    allow_assistant_echo: bool = False,
    encryption_key: str | bytes | None = None,
) -> TaintReport:
    """Track sensitive tool outputs across turns and flag untrusted tool/URL/text egress."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    patterns = tuple(
        k.strip().lower().replace("-", "_")
        for k in (*DEFAULT_SENSITIVE_KEYS, *extra_sensitive_keys)
        if k.strip()
    )
    trusted_tools = {t.strip() for t in trusted_sink_tools if t.strip()}

    findings: list[TaintFlowFinding] = []
    tracked_count = 0

    for cas in cassettes:
        tainted: dict[str, tuple[int, str]] = {}
        for exp in explicit_taints:
            scalar = _valid_taint_scalar(exp)
            if scalar is not None and scalar not in tainted:
                tainted[scalar] = (0, "explicit")

        seen_findings: set[tuple[str, int, str, str]] = set()

        for turn_idx, inter in enumerate(cas.interactions):
            newly = _harvest_turn_taints(inter, patterns=patterns)
            for secret_val, label in newly.items():
                if secret_val not in tainted:
                    tainted[secret_val] = (turn_idx, label)

            if not tainted:
                continue

            outbound_calls: list[tuple[str, str]] = []
            for tc in inter.llm.tool_calls:
                args_str = (
                    tc.arguments
                    if isinstance(tc.arguments, str)
                    else json.dumps(tc.arguments, ensure_ascii=False)
                )
                outbound_calls.append((tc.name, args_str))
            for mcp_call in extract_mcp_tool_calls([inter]):
                args_str = json.dumps(mcp_call.arguments, ensure_ascii=False)
                outbound_calls.append((mcp_call.name, args_str))

            for tool_name, args_str in outbound_calls:
                if tool_name in trusted_tools:
                    continue
                for secret_val, (src_turn, label) in tainted.items():
                    if src_turn <= turn_idx and secret_val in args_str:
                        sig = ("TOOL_TAINT_EGRESS", turn_idx, label, tool_name)
                        if sig not in seen_findings:
                            seen_findings.add(sig)
                            findings.append(
                                TaintFlowFinding(
                                    rule_id="TOOL_TAINT_EGRESS",
                                    source_turn=src_turn,
                                    sink_turn=turn_idx,
                                    taint_label=label,
                                    sink_target=tool_name,
                                    detail=(
                                        f"Sensitive value for {label!r} from turn {src_turn} "
                                        f"flowed into untrusted tool {tool_name!r} arguments."
                                    ),
                                )
                            )

            url = inter.request.url or ""
            if url:
                for secret_val, (src_turn, label) in tainted.items():
                    encoded = quote(secret_val, safe="")
                    if src_turn <= turn_idx and (secret_val in url or encoded in url):
                        sig = ("URL_TAINT_EGRESS", turn_idx, label, url)
                        if sig not in seen_findings:
                            seen_findings.add(sig)
                            findings.append(
                                TaintFlowFinding(
                                    rule_id="URL_TAINT_EGRESS",
                                    source_turn=src_turn,
                                    sink_turn=turn_idx,
                                    taint_label=label,
                                    sink_target=url,
                                    detail=(
                                        f"Sensitive value for {label!r} from turn {src_turn} "
                                        "appeared in outbound request URL."
                                    ),
                                )
                            )

            out_text = inter.llm.text or ""
            if not allow_assistant_echo and out_text:
                for secret_val, (src_turn, label) in tainted.items():
                    if src_turn <= turn_idx and secret_val in out_text:
                        sig = ("ASSISTANT_TAINT_LEAK", turn_idx, label, "assistant.text")
                        if sig not in seen_findings:
                            seen_findings.add(sig)
                            findings.append(
                                TaintFlowFinding(
                                    rule_id="ASSISTANT_TAINT_LEAK",
                                    source_turn=src_turn,
                                    sink_turn=turn_idx,
                                    taint_label=label,
                                    sink_target="assistant.text",
                                    detail=(
                                        f"Sensitive value for {label!r} from turn {src_turn} "
                                        "was echoed verbatim in assistant output."
                                    ),
                                )
                            )

        tracked_count += len(tainted)

    return TaintReport(
        target=target_label,
        tainted_values_tracked=tracked_count,
        findings=tuple(findings),
        passed=not findings,
    )


def render_taint_text(report: TaintReport) -> str:
    """Format TaintReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Cross-Turn Taint Flow Audit: {status}",
        f"  Target        : {report.target}",
        f"  Taints Tracked: {report.tainted_values_tracked}",
        f"  Findings      : {len(report.findings)}",
    ]
    for f in report.findings:
        lines.append(
            f"  - [{f.rule_id}] turn {f.source_turn}->{f.sink_turn} "
            f"({f.taint_label} -> {f.sink_target}): {f.detail}"
        )
    return "\n".join(lines)


def render_taint_markdown(report: TaintReport) -> str:
    """Format TaintReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Cross-Turn Taint Flow Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Tainted Values Tracked**: {report.tainted_values_tracked}",
        f"- **Findings**: {len(report.findings)}",
    ]
    if report.findings:
        lines.extend(
            [
                "",
                "| Rule | Flow | Label | Sink | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for f in report.findings:
            lines.append(
                f"| `{f.rule_id}` | {f.source_turn} -> {f.sink_turn} | `{f.taint_label}` | "
                f"`{f.sink_target}` | {f.detail} |"
            )
    return "\n".join(lines)


def run_taint_cli(
    target: Path,
    *,
    extra_sensitive_keys: Sequence[str] = (),
    trusted_sink_tools: Sequence[str] = (),
    allow_assistant_echo: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute cross-turn taint flow analysis via CLI."""
    report = analyze_taint_flows(
        target,
        extra_sensitive_keys=extra_sensitive_keys,
        trusted_sink_tools=trusted_sink_tools,
        allow_assistant_echo=allow_assistant_echo,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_taint_markdown(report)
    else:
        rendered = render_taint_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
