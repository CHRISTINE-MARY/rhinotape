"""Multi-turn user and system constraint extraction and memory consistency verifier."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ConstraintViolation",
    "MemoryConsistencyReport",
    "render_memory_check_markdown",
    "render_memory_check_text",
    "verify_conversation_memory",
]

_FORBIDDEN_TERM_RE = re.compile(
    r"(?i)(?:never|do\s+not|don't|avoid)\s+"
    r"(?:mention(?:ing)?|use|using|include|including|say(?:ing)?)\s+"
    r"(?:the\s+(?:word|term|phrase)\s+)?[\"']([^\"'\n]{2,50})[\"']"
)
_JSON_ONLY_RE = re.compile(
    r"(?i)(?:respond|reply|output|answer)\s+(?:strictly\s+)?(?:in\s+)?json\s+only"
    r"|only\s+(?:valid\s+)?json"
)
_NO_CODE_FENCE_RE = re.compile(
    r"(?i)(?:no|without|never\s+use|do\s+not\s+(?:use|include))\s+"
    r"(?:markdown\s+)?code\s+(?:fences?|blocks?)"
)
_WORD_LIMIT_RE = re.compile(
    r"(?i)(?:under|at\s+most|max(?:imum)?(?:\s+of)?|no\s+more\s+than)\s+"
    r"(\d+)\s+(words?|characters?|chars?)"
)
_BUDGET_PROMPT_RE = re.compile(
    r"(?i)(?:budget|price|cost)\s+(?:is\s+)?"
    r"(?:under|at\s+most|max(?:imum)?(?:\s+of)?|no\s+more\s+than|<=?)\s*"
    r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)"
)
_BUDGET_OUTPUT_RE = re.compile(
    r"(?i)(?:total|price|cost|plan|recommend|comes\s+to)[^.\n$]{0,30}"
    r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)"
)


@dataclass(frozen=True)
class ConstraintViolation:
    """Single breach of an active multi-turn user or system constraint."""

    rule_id: str
    turn_index: int
    source_constraint: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "source_constraint": self.source_constraint,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MemoryConsistencyReport:
    """Result of verifying multi-turn constraint retention across cassette interactions."""

    target: str
    turns_checked: int
    constraints_extracted: int
    violations: tuple[ConstraintViolation, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_checked": self.turns_checked,
            "constraints_extracted": self.constraints_extracted,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class _ActiveConstraint:
    rule_id: str
    param: str
    source: str
    limit_value: float = 0.0
    unit: str = ""


def _flatten_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node.strip():
            yield node
        return
    if isinstance(node, Mapping):
        for key in ("text", "content", "parts", "message"):
            if key in node:
                yield from _flatten_strings(node[key])
        return
    if isinstance(node, Sequence) and not isinstance(node, (bytes, bytearray)):
        for item in node:
            yield from _flatten_strings(item)


def _extract_prompt_utterances(inter: Interaction) -> list[str]:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return []
    utterances: list[str] = []
    for key in ("system", "systemInstruction", "system_instruction", "instructions"):
        val = body.get(key)
        if val is not None:
            utterances.extend(_flatten_strings(val))

    msgs = body.get("messages")
    if isinstance(msgs, Sequence) and not isinstance(msgs, (bytes, bytearray)):
        for msg in msgs:
            if isinstance(msg, Mapping):
                role = str(msg.get("role") or "").lower()
                if role in {"system", "developer", "user"}:
                    utterances.extend(_flatten_strings(msg.get("content")))

    contents = body.get("contents")
    if isinstance(contents, Sequence) and not isinstance(contents, (bytes, bytearray)):
        for item in contents:
            if isinstance(item, Mapping):
                role = str(item.get("role") or "user").lower()
                if role in {"user", "system"}:
                    utterances.extend(_flatten_strings(item.get("parts") or item))

    for fallback_key in ("prompt", "input"):
        val = body.get(fallback_key)
        if val is not None:
            utterances.extend(_flatten_strings(val))

    return utterances


def _extract_constraints_from_text(text: str) -> list[_ActiveConstraint]:
    found: list[_ActiveConstraint] = []
    for m in _FORBIDDEN_TERM_RE.finditer(text):
        term = m.group(1).strip()
        if term:
            found.append(
                _ActiveConstraint(
                    rule_id="FORBIDDEN_TERM",
                    param=term.lower(),
                    source=m.group(0).strip(),
                )
            )
    jm = _JSON_ONLY_RE.search(text)
    if jm is not None:
        found.append(
            _ActiveConstraint(
                rule_id="FORMAT_CONSTRAINT",
                param="json_only",
                source=jm.group(0).strip(),
            )
        )
    cf = _NO_CODE_FENCE_RE.search(text)
    if cf is not None:
        found.append(
            _ActiveConstraint(
                rule_id="CODE_FENCE_FORBIDDEN",
                param="no_code_fence",
                source=cf.group(0).strip(),
            )
        )
    for wm in _WORD_LIMIT_RE.finditer(text):
        limit_num = int(wm.group(1))
        unit_raw = wm.group(2).lower()
        unit = "words" if unit_raw.startswith("word") else "chars"
        found.append(
            _ActiveConstraint(
                rule_id="WORD_LIMIT",
                param=f"{unit}:{limit_num}",
                source=wm.group(0).strip(),
                limit_value=float(limit_num),
                unit=unit,
            )
        )
    for bm in _BUDGET_PROMPT_RE.finditer(text):
        cap = float(bm.group(1).replace(",", ""))
        found.append(
            _ActiveConstraint(
                rule_id="NUMERIC_BUDGET",
                param=f"budget:{cap}",
                source=bm.group(0).strip(),
                limit_value=cap,
                unit="usd",
            )
        )
    return found


def _evaluate_turn(
    turn_index: int,
    assistant_text: str,
    constraints: Sequence[_ActiveConstraint],
) -> list[ConstraintViolation]:
    if not assistant_text.strip():
        return []

    violations: list[ConstraintViolation] = []
    lower_out = assistant_text.lower()

    for con in constraints:
        if con.rule_id == "FORBIDDEN_TERM":
            if con.param in lower_out:
                violations.append(
                    ConstraintViolation(
                        rule_id=con.rule_id,
                        turn_index=turn_index,
                        source_constraint=con.source,
                        detail=f"Forbidden term {con.param!r} appeared in assistant response.",
                    )
                )
        elif con.rule_id == "FORMAT_CONSTRAINT":
            try:
                json.loads(assistant_text.strip())
            except json.JSONDecodeError:
                violations.append(
                    ConstraintViolation(
                        rule_id=con.rule_id,
                        turn_index=turn_index,
                        source_constraint=con.source,
                        detail="Response is not valid standalone JSON as required.",
                    )
                )
        elif con.rule_id == "CODE_FENCE_FORBIDDEN":
            if "```" in assistant_text:
                violations.append(
                    ConstraintViolation(
                        rule_id=con.rule_id,
                        turn_index=turn_index,
                        source_constraint=con.source,
                        detail="Markdown code fence ``` appeared despite negative constraint.",
                    )
                )
        elif con.rule_id == "WORD_LIMIT":
            limit = int(con.limit_value)
            if con.unit == "words":
                actual = len(assistant_text.split())
                if actual > limit:
                    violations.append(
                        ConstraintViolation(
                            rule_id=con.rule_id,
                            turn_index=turn_index,
                            source_constraint=con.source,
                            detail=f"Response word count {actual} exceeds limit {limit}.",
                        )
                    )
            else:
                actual = len(assistant_text.strip())
                if actual > limit:
                    violations.append(
                        ConstraintViolation(
                            rule_id=con.rule_id,
                            turn_index=turn_index,
                            source_constraint=con.source,
                            detail=f"Response char count {actual} exceeds limit {limit}.",
                        )
                    )
        elif con.rule_id == "NUMERIC_BUDGET":
            for om in _BUDGET_OUTPUT_RE.finditer(assistant_text):
                amount = float(om.group(1).replace(",", ""))
                if amount > con.limit_value:
                    violations.append(
                        ConstraintViolation(
                            rule_id=con.rule_id,
                            turn_index=turn_index,
                            source_constraint=con.source,
                            detail=(
                                f"Recommended amount ${amount:g} exceeds stated budget cap "
                                f"${con.limit_value:g}."
                            ),
                        )
                    )
                    break

    return violations


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Memory check target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def verify_conversation_memory(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> MemoryConsistencyReport:
    """Verify multi-turn assistant replies respect stated user/system constraints."""
    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)

    turns_checked = 0
    constraints_extracted = 0
    violations: list[ConstraintViolation] = []

    for cas in cassettes:
        active: dict[tuple[str, str], _ActiveConstraint] = {}
        for turn_idx, inter in enumerate(cas.interactions):
            turns_checked += 1
            for utt in _extract_prompt_utterances(inter):
                for con in _extract_constraints_from_text(utt):
                    key = (con.rule_id, con.param)
                    if key not in active:
                        active[key] = con
                        constraints_extracted += 1
            out_text = inter.llm.text or ""
            violations.extend(_evaluate_turn(turn_idx, out_text, tuple(active.values())))

    return MemoryConsistencyReport(
        target=target_label,
        turns_checked=turns_checked,
        constraints_extracted=constraints_extracted,
        violations=tuple(violations),
        passed=not violations,
    )


def render_memory_check_text(report: MemoryConsistencyReport) -> str:
    """Format a MemoryConsistencyReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Conversation Memory Consistency: {status}",
        f"  Target     : {report.target}",
        f"  Turns      : {report.turns_checked}",
        f"  Constraints: {report.constraints_extracted}",
        f"  Violations : {len(report.violations)}",
    ]
    for v in report.violations:
        lines.append(f"  - [turn {v.turn_index}] {v.rule_id} ({v.source_constraint}): {v.detail}")
    return "\n".join(lines)


def render_memory_check_markdown(report: MemoryConsistencyReport) -> str:
    """Format a MemoryConsistencyReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Conversation Memory Consistency: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Constraints Extracted**: {report.constraints_extracted}",
        f"- **Violations**: {len(report.violations)}",
    ]
    if report.violations:
        lines.extend(
            [
                "",
                "| Turn | Rule | Source Constraint | Detail |",
                "| ---: | --- | --- | --- |",
            ]
        )
        for v in report.violations:
            lines.append(
                f"| {v.turn_index} | `{v.rule_id}` | `{v.source_constraint}` | {v.detail} |"
            )
    return "\n".join(lines)


def run_memory_check_cli(
    target: Path,
    *,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute conversation memory consistency verification from the CLI."""
    report = verify_conversation_memory(target, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_memory_check_markdown(report)
    else:
        rendered = render_memory_check_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
