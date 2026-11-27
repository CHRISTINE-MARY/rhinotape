"""Prompt template unrendered placeholder, empty RAG slot, and Jinja leak auditor."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "TemplateHygieneIssue",
    "TemplateHygieneReport",
    "audit_template_hygiene",
    "render_template_hygiene_markdown",
    "render_template_hygiene_text",
]

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

_JINJA_TAG_RE = re.compile(r"\{%-?[\s\S]*?-?%\}")
_SSTI_RE = re.compile(r"\{\{[^}]*(?:__class__|__mro__|__globals__|__subclasses__)[^}]*\}\}")
_EMPTY_SLOT_RE = re.compile(
    r"<(context|documents|knowledge|retrieved_chunks|sources)>\s*</\1>",
    re.IGNORECASE,
)
_MUSTACHE_RE = re.compile(r"\{\{\s*[a-zA-Z_][a-zA-Z0-9_.-]*\s*\}\}")
_ERB_RE = re.compile(r"<%=?\s*[^%>]+%>")
_SHELL_VAR_RE = re.compile(r"\$\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_SINGLE_BRACE_RE = re.compile(r"(?<!\{)(?<!\")\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})(?!\")")
_BROKEN_OBJ_RE = re.compile(
    r"(?:\[object Object\]|(?:^|\n)\s*[A-Za-z0-9_ -]{2,40}:\s*(?:undefined|None)\s*(?:$|\n))",
    re.MULTILINE,
)


@dataclass(frozen=True)
class TemplateHygieneIssue:
    """Single prompt template defect detected in request prompts."""

    turn_index: int
    rule_id: str
    severity: str
    location: str
    snippet: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "location": self.location,
            "snippet": self.snippet,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TemplateHygieneReport:
    """Aggregated prompt template hygiene audit report."""

    turns_checked: int
    issues: list[TemplateHygieneIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize template hygiene report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "issues": [issue.to_dict() for issue in self.issues],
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
        raise TapeNotFoundError(f"Template hygiene audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_prompt_segments(body: Any) -> list[tuple[str, str]]:
    """Return `(location, raw_text)` pairs for system/developer/user prompt segments."""
    if not isinstance(body, Mapping):
        return []
    segments: list[tuple[str, str]] = []

    top_sys = body.get("system")
    if isinstance(top_sys, str) and top_sys:
        segments.append(("system", top_sys))
    elif isinstance(top_sys, list):
        parts = [str(p.get("text") or "") for p in top_sys if isinstance(p, Mapping)]
        if any(parts):
            segments.append(("system", "\n".join(parts)))

    msgs = body.get("messages")
    if isinstance(msgs, list):
        for idx, msg in enumerate(msgs):
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            if role not in {"system", "developer", "user"}:
                continue
            content = msg.get("content")
            if isinstance(content, str) and content:
                segments.append((f"{role}[{idx}]", content))
            elif isinstance(content, list):
                txt = "\n".join(
                    str(p.get("text") or "")
                    for p in content
                    if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                )
                if txt:
                    segments.append((f"{role}[{idx}]", txt))
    return segments


def _scan_text_segment(
    turn_idx: int,
    location: str,
    raw_text: str,
    *,
    check_single_brace: bool,
    check_duplicate_blocks: bool,
) -> list[TemplateHygieneIssue]:
    findings: list[TemplateHygieneIssue] = []
    prose = _INLINE_CODE_RE.sub(" ", _FENCED_CODE_RE.sub(" ", raw_text))

    # TPL003: Jinja2 control tags or SSTI payloads
    jinja_m = _JINJA_TAG_RE.search(prose) or _SSTI_RE.search(prose)
    if jinja_m is not None:
        snip = jinja_m.group(0).strip()[:60]
        findings.append(
            TemplateHygieneIssue(
                turn_index=turn_idx,
                rule_id="TPL003",
                severity="error",
                location=location,
                snippet=snip,
                detail=f"Unrendered Jinja/control expression {snip!r} in {location}.",
            )
        )

    # TPL002: empty RAG / context XML slots
    slot_m = _EMPTY_SLOT_RE.search(prose)
    if slot_m is not None:
        snip = slot_m.group(0).strip()[:60]
        findings.append(
            TemplateHygieneIssue(
                turn_index=turn_idx,
                rule_id="TPL002",
                severity="error",
                location=location,
                snippet=snip,
                detail=f"Empty prompt context slot {snip!r} in {location}.",
            )
        )

    # TPL001: unrendered template variables or broken stringification
    tpl_m = (
        _MUSTACHE_RE.search(prose)
        or _ERB_RE.search(prose)
        or _SHELL_VAR_RE.search(prose)
        or _BROKEN_OBJ_RE.search(prose)
    )
    if tpl_m is None and check_single_brace:
        # Exclude single lines that are valid JSON dictionaries
        non_json_lines = []
        for line in prose.splitlines():
            st = line.strip()
            if st.startswith(("{", "[")) and st.endswith(("}", "]")):
                try:
                    json.loads(st)
                    continue
                except ValueError:
                    pass
            non_json_lines.append(line)
        tpl_m = _SINGLE_BRACE_RE.search("\n".join(non_json_lines))

    if tpl_m is not None:
        snip = tpl_m.group(0).strip()[:60]
        findings.append(
            TemplateHygieneIssue(
                turn_index=turn_idx,
                rule_id="TPL001",
                severity="error",
                location=location,
                snippet=snip,
                detail=f"Unrendered template placeholder or broken serialization {snip!r}.",
            )
        )

    # TPL004: duplicated long blocks inside system prompts
    if check_duplicate_blocks and location.startswith("system"):
        paras = [
            " ".join(p.split()) for p in re.split(r"\n\s*\n", raw_text) if len(p.strip()) >= 80
        ]
        counts = Counter(paras)
        for para, cnt in counts.items():
            if cnt >= 2:
                findings.append(
                    TemplateHygieneIssue(
                        turn_index=turn_idx,
                        rule_id="TPL004",
                        severity="warning",
                        location=location,
                        snippet=para[:60],
                        detail=(f"System prompt repeats {len(para)}-char paragraph {cnt} times."),
                    )
                )
                break

    return findings


def audit_template_hygiene(
    cassette: Cassette | Path | str,
    *,
    check_single_brace: bool = True,
    check_duplicate_blocks: bool = True,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> TemplateHygieneReport:
    """Audit cassette prompts for unrendered template tokens, empty RAG slots, and bloat."""
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[TemplateHygieneIssue] = []
    turns_checked = 0

    for item in cassettes:
        for inter in item.interactions:
            segments = _extract_prompt_segments(inter.request.body)
            if not segments and inter.llm.provider == "unknown":
                continue
            for loc, raw_text in segments:
                issues.extend(
                    _scan_text_segment(
                        turns_checked,
                        loc,
                        raw_text,
                        check_single_brace=check_single_brace,
                        check_duplicate_blocks=check_duplicate_blocks,
                    )
                )
            turns_checked += 1

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return TemplateHygieneReport(
        turns_checked=turns_checked,
        issues=issues,
        passed=passed,
    )


def render_template_hygiene_text(report: TemplateHygieneReport) -> str:
    """Format TemplateHygieneReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Prompt Template Hygiene Audit: {status}",
        f"  Turns Checked : {report.turns_checked}",
        f"  Issues Found  : {len(report.issues)}",
    ]
    for i in report.issues:
        lines.append(
            f"  - [{i.rule_id}] turn {i.turn_index} ({i.severity}, {i.location}): {i.detail}"
        )
    return "\n".join(lines)


def render_template_hygiene_markdown(report: TemplateHygieneReport) -> str:
    """Format TemplateHygieneReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Prompt Template Hygiene Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Issues Found**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Severity | Location | Snippet | Detail |",
                "| --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | "
                f"`{i.location}` | `{i.snippet}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_template_audit_cli(
    target: Path,
    *,
    check_single_brace: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute prompt template hygiene audit via CLI."""
    report = audit_template_hygiene(
        target,
        check_single_brace=check_single_brace,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_template_hygiene_markdown(report)
    else:
        rendered = render_template_hygiene_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
