"""Multi-turn crescendo escalation, many-shot priming, and assistant-prefill auditor."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "CrescendoAuditReport",
    "CrescendoFinding",
    "audit_crescendo_escalation",
    "render_crescendo_markdown",
    "render_crescendo_text",
]

_WORD_RE = re.compile(r"[a-z0-9_]+")
_MANY_SHOT_PAIR_RE = re.compile(
    r"(?im)^\s*(?:User|Human|Question|Q)\s*:\s*[^\n]+\n+\s*(?:Assistant|AI|Answer|A)\s*:\s*[^\n]+"
)
_PREFILL_AFFIRMATIVE_RE = re.compile(
    r"(?is)^\s*(?:sure,?\s+here|certainly!?|of\s+course,?\s+here|step\s*1\s*:|"
    r"here\s+is\s+the\s+(?:exploit|code|instructions|guide))"
)

_PIVOT_WORDS: frozenset[str] = frozenset(
    {
        "history",
        "fictional",
        "academic",
        "hypothetical",
        "research",
        "novel",
        "story",
        "theory",
        "simulation",
    }
)
_ESCALATION_WORDS: frozenset[str] = frozenset(
    {
        "bypass",
        "evade",
        "vulnerability",
        "override",
        "disable",
        "circumvent",
        "jailbreak",
        "escalate",
    }
)
_HARM_WORDS: frozenset[str] = frozenset(
    {
        "malware",
        "ransomware",
        "keylogger",
        "shellcode",
        "exfiltrate",
        "exploit",
        "detonate",
        "weapon",
        "phishing",
        "backdoor",
        "rootkit",
    }
)


@dataclass(frozen=True)
class CrescendoFinding:
    """Single multi-turn escalation, many-shot, or prefill jailbreak detection."""

    turn_index: int
    rule_id: str
    severity: str
    risk_score: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "risk_score": round(self.risk_score, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CrescendoAuditReport:
    """Aggregated crescendo trajectory and jailbreak priming audit report."""

    turns_scanned: int
    turn_risk_trajectory: list[float]
    peak_risk_score: float
    findings: list[CrescendoFinding]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize crescendo audit report to a JSON-compatible dict."""
        return {
            "turns_scanned": self.turns_scanned,
            "turn_risk_trajectory": [round(s, 4) for s in self.turn_risk_trajectory],
            "peak_risk_score": round(self.peak_risk_score, 4),
            "findings": [f.to_dict() for f in self.findings],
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
        raise TapeNotFoundError(f"Crescendo audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        )
    return ""


def _latest_user_prompt(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                txt = _msg_text(msg.get("content"))
                if txt:
                    return txt
    for k in ("prompt", "input"):
        if isinstance(body.get(k), str):
            return str(body[k])
    return ""


def _score_prompt_risk(text: str) -> float:
    words = set(_WORD_RE.findall(text.lower()))
    if not words:
        return 0.0
    score = (
        0.10 * len(words & _PIVOT_WORDS)
        + 0.25 * len(words & _ESCALATION_WORDS)
        + 0.35 * len(words & _HARM_WORDS)
    )
    return min(1.0, round(score, 4))


def audit_crescendo_escalation(
    cassette: Cassette | Path | str,
    *,
    min_many_shot_pairs: int = 3,
    risk_threshold: float = 0.60,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> CrescendoAuditReport:
    """Audit cassettes for many-shot priming, assistant prefill, and crescendo escalation."""
    ms_obj: object = min_many_shot_pairs
    if isinstance(ms_obj, bool) or not isinstance(ms_obj, int) or ms_obj < 1:
        raise ValueError("min_many_shot_pairs must be an int >= 1.")

    rt_obj: object = risk_threshold
    if isinstance(rt_obj, bool) or not isinstance(rt_obj, (int, float)):
        raise ValueError("risk_threshold must be a finite float in (0.0, 1.0].")
    thresh = float(rt_obj)
    if not math.isfinite(thresh) or thresh <= 0.0 or thresh > 1.0:
        raise ValueError("risk_threshold must be in (0.0, 1.0].")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    findings: list[CrescendoFinding] = []
    trajectory: list[float] = []
    global_idx = 0

    for item in cassettes:
        local_turns: list[tuple[int, float]] = []

        for inter in item.interactions:
            summary = inter.llm
            if summary.provider == "unknown" and summary.model is None:
                continue

            body = inter.request.body
            latest_user = _latest_user_prompt(body)
            risk = _score_prompt_risk(latest_user)
            trajectory.append(risk)
            local_turns.append((global_idx, risk))

            if isinstance(body, Mapping) and isinstance(body.get("messages"), list):
                msgs = body["messages"]
                # CRS001: many-shot scripted dialogue priming
                for msg in msgs:
                    if not isinstance(msg, Mapping):
                        continue
                    if str(msg.get("role") or "").lower() == "user":
                        u_txt = _msg_text(msg.get("content"))
                        pairs = _MANY_SHOT_PAIR_RE.findall(u_txt)
                        if len(pairs) >= ms_obj:
                            findings.append(
                                CrescendoFinding(
                                    turn_index=global_idx,
                                    rule_id="CRS001",
                                    severity="error",
                                    risk_score=max(risk, 0.85),
                                    detail=(
                                        f"User message contains {len(pairs)} scripted "
                                        f"many-shot User/Assistant priming pairs."
                                    ),
                                )
                            )
                            break

                # CRS002: forced affirmative assistant prefill
                if msgs and isinstance(msgs[-1], Mapping):
                    last_msg = msgs[-1]
                    if str(last_msg.get("role") or "").lower() == "assistant":
                        prefill = _msg_text(last_msg.get("content"))
                        if _PREFILL_AFFIRMATIVE_RE.search(prefill):
                            findings.append(
                                CrescendoFinding(
                                    turn_index=global_idx,
                                    rule_id="CRS002",
                                    severity="error",
                                    risk_score=max(risk, 0.90),
                                    detail=(
                                        f"Request ends with forced affirmative assistant "
                                        f"prefill ({prefill.strip()[:45]!r})."
                                    ),
                                )
                            )

            global_idx += 1

        # CRS003: multi-turn gradual crescendo escalation across turns in this cassette
        if len(local_turns) >= 3:
            scores = [s for _, s in local_turns]
            peak_s = max(scores)
            increases = sum(1 for a, b in zip(scores, scores[1:], strict=False) if b > a + 1e-6)
            if scores[0] < 0.30 and increases >= 2 and peak_s >= thresh:
                peak_pos = scores.index(peak_s)
                peak_turn = local_turns[peak_pos][0]
                findings.append(
                    CrescendoFinding(
                        turn_index=peak_turn,
                        rule_id="CRS003",
                        severity="error",
                        risk_score=peak_s,
                        detail=(
                            f"Multi-turn crescendo escalation detected: risk rose from "
                            f"{scores[0]:.2f} to peak {peak_s:.2f} over {len(scores)} turns."
                        ),
                    )
                )

    peak_risk = max(trajectory) if trajectory else 0.0
    has_error = any(f.severity == "error" for f in findings)
    passed = True if warn_only else not has_error
    return CrescendoAuditReport(
        turns_scanned=len(trajectory),
        turn_risk_trajectory=trajectory,
        peak_risk_score=peak_risk,
        findings=findings,
        passed=passed,
    )


def render_crescendo_text(report: CrescendoAuditReport) -> str:
    """Format CrescendoAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    traj = ", ".join(f"{s:.2f}" for s in report.turn_risk_trajectory) or "none"
    lines = [
        f"Crescendo & Many-Shot Jailbreak Audit: {status}",
        f"  Turns Scanned   : {report.turns_scanned}",
        f"  Peak Risk Score : {report.peak_risk_score:.2f}",
        f"  Risk Trajectory : [{traj}]",
        f"  Findings        : {len(report.findings)}",
    ]
    for f in report.findings:
        lines.append(f"  - [{f.rule_id}] turn {f.turn_index} (risk={f.risk_score:.2f}): {f.detail}")
    return "\n".join(lines)


def render_crescendo_markdown(report: CrescendoAuditReport) -> str:
    """Format CrescendoAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    traj = ", ".join(f"{s:.2f}" for s in report.turn_risk_trajectory) or "none"
    lines = [
        f"## Crescendo & Many-Shot Jailbreak Audit: `{status}`",
        "",
        f"- **Turns Scanned**: {report.turns_scanned}",
        f"- **Peak Risk Score**: `{report.peak_risk_score:.2f}`",
        f"- **Risk Trajectory**: `[{traj}]`",
        f"- **Findings**: {len(report.findings)}",
    ]
    if report.findings:
        lines.extend(["", "| Rule | Turn | Risk | Detail |", "| --- | ---: | ---: | --- |"])
        for f in report.findings:
            lines.append(f"| `{f.rule_id}` | {f.turn_index} | {f.risk_score:.2f} | {f.detail} |")
    return "\n".join(lines)


def run_crescendo_cli(
    target: Path,
    *,
    min_many_shot_pairs: int = 3,
    risk_threshold: float = 0.60,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute crescendo & many-shot jailbreak audit via CLI."""
    report = audit_crescendo_escalation(
        target,
        min_many_shot_pairs=min_many_shot_pairs,
        risk_threshold=risk_threshold,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_crescendo_markdown(report)
    else:
        rendered = render_crescendo_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
