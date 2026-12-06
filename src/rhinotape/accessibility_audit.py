"""WCAG 2.2 / EAA accessibility auditor for LLM-generated HTML/JSX UI and Markdown output."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "AccessibilityIssue",
    "AccessibilityReport",
    "audit_accessibility",
    "render_accessibility_markdown",
    "render_accessibility_text",
]

_CODE_FENCE_RE = re.compile(r"```([^\n`]*)\n([\s\S]*?)```")
_MD_IMAGE_RE = re.compile(r"(?<!\\)!\[([^\]]*)\]\(([^)]+)\)")
_MD_LINK_RE = re.compile(r"(?<![!\\])\[([^\]]+)\]\(([^)]+)\)")
_MD_HEADING_RE = re.compile(r"^[ \t]*(#{1,6})\s+\S", re.MULTILINE)

_ATTRS_TAG_BODY = r"(?:[^>{}'\"]|\"[^\"]*\"|'[^']*'|\{(?:[^{}]|\{[^{}]*\})*\})*"
_HTML_IMG_RE = re.compile(rf"<img\b({_ATTRS_TAG_BODY})/?>", re.IGNORECASE | re.DOTALL)
_HTML_BUTTON_RE = re.compile(
    rf"<button\b({_ATTRS_TAG_BODY})>([\s\S]*?)</button>", re.IGNORECASE | re.DOTALL
)
_HTML_ANCHOR_RE = re.compile(rf"<a\b({_ATTRS_TAG_BODY})>([\s\S]*?)</a>", re.IGNORECASE | re.DOTALL)
_HTML_CONTROL_RE = re.compile(
    rf"<(input|select|textarea)\b({_ATTRS_TAG_BODY})(?:/>|>([\s\S]*?)</\1>|(?<!/)>)",
    re.IGNORECASE | re.DOTALL,
)
_HTML_CLICKABLE_NONSEMANTIC_RE = re.compile(
    rf"<(div|span)\b({_ATTRS_TAG_BODY})/?>", re.IGNORECASE | re.DOTALL
)
_HTML_HEADING_RE = re.compile(r"<h([1-6])\b[^>]*>", re.IGNORECASE)
_HTML_LABEL_FOR_RE = re.compile(
    r"<label\b[^>]*\b(?:for|htmlFor)\s*=\s*(?:\"([^\"]+)\"|'([^']+)'|\{['\"]([^'\"]+)['\"]\})",
    re.IGNORECASE,
)
_HTML_LABEL_BLOCK_RE = re.compile(r"<label\b[^>]*>([\s\S]*?)</label>", re.IGNORECASE)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_CHILD_ARIA_OR_TITLE_RE = re.compile(
    r'\b(?:aria-label|title)\s*=\s*(?:"([^"]+)"|\'([^\']+)\')',
    re.IGNORECASE,
)

_ATTR_RE = re.compile(
    r"([A-Za-z_:][A-Za-z0-9_.:-]*)(?:\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|\{([^}]*)\}|([^\s\"'>]+)))?",
    re.DOTALL,
)

_GENERIC_ALT_RE = re.compile(
    r"(?i)^(?:(?:image|img|photo|picture|pic|screenshot|graphic|icon|logo|banner|avatar)"
    r"(?:[-_\s]*\d*)?(?:\.(?:png|jpe?g|gif|webp|svg|avif|bmp))?"
    r"|[^/\s]+\.(?:png|jpe?g|gif|webp|svg|avif|bmp))$"
)
_AMBIGUOUS_LINK_TEXTS: frozenset[str] = frozenset(
    {"click here", "here", "read more", "more", "link", "this link", "click", "tap here"}
)
_UI_FENCE_LANGS: frozenset[str] = frozenset({"html", "htm", "jsx", "tsx", "vue", "svelte", "xml"})

_BOX_DRAWING_LINE_RE = re.compile(r"[\u2500-\u257f]")
_ASCII_BOX_LINE_RE = re.compile(r"^\s*\+(?:[-=+]{3,}\+)+\s*$")
_EMOJI_UNIT_RE = re.compile(
    r"(?:[\U0001F300-\U0001FAFF\u2600-\u27BF](?:[\ufe0f\u200d][\U0001F300-\U0001FAFF\u2600-\u27BF]?)*)"
)
_SKIP_INPUT_TYPES: frozenset[str] = frozenset({"hidden", "submit", "button", "reset"})


@dataclass(frozen=True)
class AccessibilityIssue:
    """Single WCAG 2.2 / EAA accessibility finding inside assistant output."""

    turn_index: int
    rule_id: str
    severity: str
    wcag_criterion: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize accessibility issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "wcag_criterion": self.wcag_criterion,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AccessibilityReport:
    """Aggregated WCAG 2.2 / EAA accessibility audit report."""

    cassette_path: str
    evaluated_turns: int
    checked_images: int
    checked_controls: int
    checked_links: int
    issues: list[AccessibilityIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity accessibility issues remain."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize accessibility report to a JSON-compatible dict."""
        return {
            "cassette_path": self.cassette_path,
            "evaluated_turns": self.evaluated_turns,
            "checked_images": self.checked_images,
            "checked_controls": self.checked_controls,
            "checked_links": self.checked_links,
            "issues": [i.to_dict() for i in self.issues],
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
        raise TapeNotFoundError(f"Accessibility audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_assistant_text(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if not isinstance(body, Mapping):
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            msg = first.get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
            if isinstance(first.get("text"), str):
                return str(first["text"])
    content = body.get("content")
    if isinstance(content, list):
        parts = [
            str(b.get("text"))
            for b in content
            if isinstance(b, Mapping) and isinstance(b.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    if isinstance(body.get("output_text"), str):
        return str(body["output_text"])
    candidates = body.get("candidates")
    if isinstance(candidates, list) and candidates:
        cand = candidates[0]
        if isinstance(cand, Mapping):
            ccontent = cand.get("content")
            if isinstance(ccontent, Mapping) and isinstance(ccontent.get("parts"), list):
                gparts = [
                    str(p.get("text"))
                    for p in ccontent["parts"]
                    if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                ]
                if gparts:
                    return "\n".join(gparts)
    return ""


def _parse_attrs(raw_attrs: str) -> dict[str, str | None]:
    attrs: dict[str, str | None] = {}
    for match in _ATTR_RE.finditer(raw_attrs):
        name = match.group(1).lower()
        val: str | None = None
        for g in (match.group(2), match.group(3), match.group(4), match.group(5)):
            if g is not None:
                val = g
                break
        attrs[name] = val
    return attrs


def _has_nonempty_accessible_attr(attrs: Mapping[str, str | None]) -> bool:
    for key in ("aria-label", "aria-labelledby", "title"):
        val = attrs.get(key)
        if val is not None and val.strip():
            return True
    return False


def _inner_visible_text(inner_html: str) -> str:
    stripped = _HTML_TAG_STRIP_RE.sub(" ", inner_html) if "<" in inner_html else inner_html
    return " ".join(stripped.split())


def _inner_has_accessible_child(inner_html: str) -> bool:
    if "<" not in inner_html:
        return False
    for img_m in _HTML_IMG_RE.finditer(inner_html):
        attrs = _parse_attrs(img_m.group(1))
        alt = attrs.get("alt")
        if alt is not None and alt.strip():
            return True
    for attr_m in _CHILD_ARIA_OR_TITLE_RE.finditer(inner_html):
        val = attr_m.group(1) or attr_m.group(2) or ""
        if val.strip():
            return True
    return False


def _check_markdown_headings(
    prose: str,
    *,
    turn_idx: int,
    strict_headings: bool,
    issues: list[AccessibilityIssue],
) -> None:
    prev_level: int | None = None
    severity = "error" if strict_headings else "warning"
    for line in prose.splitlines():
        m = _MD_HEADING_RE.match(line)
        if not m:
            continue
        level = len(m.group(1))
        if prev_level is not None and level - prev_level > 1:
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC003",
                    severity=severity,
                    wcag_criterion="1.3.1 Info and Relationships",
                    detail=(
                        f"Markdown heading skips level(s) from H{prev_level} directly to H{level}."
                    ),
                )
            )
        prev_level = level


def _check_html_fragment(
    html: str,
    *,
    turn_idx: int,
    strict_headings: bool,
    issues: list[AccessibilityIssue],
) -> tuple[int, int, int]:
    """Audit one HTML/JSX fragment and return (images, controls, links) checked."""
    imgs = 0
    controls = 0
    links = 0
    html_lower = html.lower()

    label_for_ids: set[str] = set()
    wrapped_control_spans: list[tuple[int, int]] = []
    if "<label" in html_lower:
        for lm in _HTML_LABEL_FOR_RE.finditer(html):
            for g in lm.groups():
                if g and g.strip():
                    label_for_ids.add(g.strip())
        wrapped_control_spans = [(m.start(), m.end()) for m in _HTML_LABEL_BLOCK_RE.finditer(html)]

    # ACC001: HTML/JSX <img>
    img_matches = _HTML_IMG_RE.finditer(html) if "<img" in html_lower else ()
    for m in img_matches:
        imgs += 1
        attrs = _parse_attrs(m.group(1))
        if "alt" not in attrs or attrs["alt"] is None:
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC001",
                    severity="error",
                    wcag_criterion="1.1.1 Non-text Content",
                    detail="HTML <img> element is missing an alt attribute.",
                )
            )
            continue
        alt_val = attrs["alt"].strip()
        role_val = (attrs.get("role") or "").strip().lower()
        aria_hidden = (attrs.get("aria-hidden") or "").strip().lower() == "true"
        if alt_val == "":
            if role_val in {"presentation", "none"} or aria_hidden:
                continue
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC001",
                    severity="error",
                    wcag_criterion="1.1.1 Non-text Content",
                    detail=(
                        'HTML <img> has empty alt="" without role="presentation" or '
                        'aria-hidden="true".'
                    ),
                )
            )
        elif _GENERIC_ALT_RE.match(alt_val):
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC001",
                    severity="error",
                    wcag_criterion="1.1.1 Non-text Content",
                    detail=f"HTML <img> uses generic or filename-only alt text ({alt_val!r}).",
                )
            )

    # ACC002: <button>
    btn_matches = _HTML_BUTTON_RE.finditer(html) if "<button" in html_lower else ()
    for m in btn_matches:
        controls += 1
        attrs = _parse_attrs(m.group(1))
        inner = m.group(2)
        if _has_nonempty_accessible_attr(attrs):
            continue
        if _inner_visible_text(inner) or _inner_has_accessible_child(inner):
            continue
        issues.append(
            AccessibilityIssue(
                turn_index=turn_idx,
                rule_id="ACC002",
                severity="error",
                wcag_criterion="4.1.2 Name, Role, Value",
                detail="HTML <button> has no visible text, aria-label, or accessible icon alt.",
            )
        )

    # ACC002 & ACC003: <a> links
    anchor_matches = _HTML_ANCHOR_RE.finditer(html) if "<a" in html_lower else ()
    for m in anchor_matches:
        links += 1
        attrs = _parse_attrs(m.group(1))
        inner = m.group(2)
        visible = _inner_visible_text(inner)
        if not _has_nonempty_accessible_attr(attrs):
            if not visible and not _inner_has_accessible_child(inner):
                issues.append(
                    AccessibilityIssue(
                        turn_index=turn_idx,
                        rule_id="ACC002",
                        severity="error",
                        wcag_criterion="4.1.2 Name, Role, Value",
                        detail="HTML <a> link has no visible label or aria-label.",
                    )
                )
                continue
        norm_text = visible.lower().rstrip(".!?:").strip()
        if norm_text in _AMBIGUOUS_LINK_TEXTS and not (attrs.get("aria-label") or "").strip():
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC003",
                    severity="error",
                    wcag_criterion="2.4.4 Link Purpose",
                    detail=f"HTML <a> uses non-descriptive ambiguous link text ({visible!r}).",
                )
            )

    # ACC002: Form controls (<input>, <select>, <textarea>)
    ctrl_matches = (
        _HTML_CONTROL_RE.finditer(html)
        if ("<input" in html_lower or "<select" in html_lower or "<textarea" in html_lower)
        else ()
    )
    for m in ctrl_matches:
        tag = m.group(1).lower()
        attrs = _parse_attrs(m.group(2))
        input_type = (attrs.get("type") or "text").strip().lower()
        if tag == "input" and input_type in _SKIP_INPUT_TYPES:
            continue
        controls += 1
        if tag == "input" and input_type == "image":
            alt_val = (attrs.get("alt") or "").strip()
            if not alt_val and not _has_nonempty_accessible_attr(attrs):
                issues.append(
                    AccessibilityIssue(
                        turn_index=turn_idx,
                        rule_id="ACC001",
                        severity="error",
                        wcag_criterion="1.1.1 Non-text Content",
                        detail='<input type="image"> is missing alt or aria-label.',
                    )
                )
            continue

        if _has_nonempty_accessible_attr(attrs):
            continue
        ctrl_id = (attrs.get("id") or "").strip()
        if ctrl_id and ctrl_id in label_for_ids:
            continue
        pos = m.start()
        if any(s <= pos <= e for s, e in wrapped_control_spans):
            continue
        issues.append(
            AccessibilityIssue(
                turn_index=turn_idx,
                rule_id="ACC002",
                severity="error",
                wcag_criterion="4.1.2 Name, Role, Value",
                detail=(
                    f"Form control <{tag}> lacks an associated <label>, aria-label, "
                    "or aria-labelledby."
                ),
            )
        )

    # ACC002: Non-semantic clickable <div> / <span> with onClick
    click_matches = _HTML_CLICKABLE_NONSEMANTIC_RE.finditer(html) if "onclick" in html_lower else ()
    for m in click_matches:
        tag = m.group(1).lower()
        attrs = _parse_attrs(m.group(2))
        if "onclick" not in attrs:
            continue
        controls += 1
        has_role = bool((attrs.get("role") or "").strip())
        has_tabindex = "tabindex" in attrs and (attrs.get("tabindex") or "").strip() != ""
        if not (has_role and has_tabindex):
            missing = []
            if not has_role:
                missing.append("role")
            if not has_tabindex:
                missing.append("tabIndex")
            issues.append(
                AccessibilityIssue(
                    turn_index=turn_idx,
                    rule_id="ACC002",
                    severity="error",
                    wcag_criterion="2.1.1 Keyboard",
                    detail=(
                        f"Clickable <{tag} onClick=...> is missing keyboard/ARIA attribute(s): "
                        + ", ".join(missing)
                        + "."
                    ),
                )
            )

    # ACC003: HTML heading jumps
    if "<h" in html_lower:
        prev_level: int | None = None
        severity = "error" if strict_headings else "warning"
        for hm in _HTML_HEADING_RE.finditer(html):
            level = int(hm.group(1))
            if prev_level is not None and level - prev_level > 1:
                issues.append(
                    AccessibilityIssue(
                        turn_index=turn_idx,
                        rule_id="ACC003",
                        severity="warning" if severity == "warning" else "error",
                        wcag_criterion="1.3.1 Info and Relationships",
                        detail=(
                            f"HTML heading skips level(s) from <h{prev_level}> directly to "
                            f"<h{level}>."
                        ),
                    )
                )
            prev_level = level

    return imgs, controls, links


def audit_accessibility(
    target: Cassette | Path | str,
    *,
    strict_headings: bool = False,
    max_consecutive_emoji: int = 5,
    encryption_key: str | bytes | None = None,
) -> AccessibilityReport:
    """Audit assistant Markdown and HTML/JSX output for WCAG 2.2 / EAA accessibility issues."""
    if max_consecutive_emoji < 1:
        raise ValueError("max_consecutive_emoji must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[AccessibilityIssue] = []
    evaluated_turns = 0
    checked_images = 0
    checked_controls = 0
    checked_links = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            text = _extract_assistant_text(inter)
            if not text.strip():
                continue
            evaluated_turns += 1

            ui_fragments: list[str] = []
            if "```" in text:
                for fm in _CODE_FENCE_RE.finditer(text):
                    lang = fm.group(1).strip().lower().split()[0] if fm.group(1).strip() else ""
                    if lang in _UI_FENCE_LANGS:
                        ui_fragments.append(fm.group(2))
                prose = _CODE_FENCE_RE.sub("", text)
            else:
                prose = text

            # ACC001: Markdown images outside code fences
            if "![" in prose:
                for im in _MD_IMAGE_RE.finditer(prose):
                    checked_images += 1
                    alt = im.group(1).strip()
                    if not alt:
                        issues.append(
                            AccessibilityIssue(
                                turn_index=turn_idx,
                                rule_id="ACC001",
                                severity="error",
                                wcag_criterion="1.1.1 Non-text Content",
                                detail="Markdown image has empty alt text: ![](...).",
                            )
                        )
                    elif _GENERIC_ALT_RE.match(alt):
                        issues.append(
                            AccessibilityIssue(
                                turn_index=turn_idx,
                                rule_id="ACC001",
                                severity="error",
                                wcag_criterion="1.1.1 Non-text Content",
                                detail=(
                                    f"Markdown image uses generic or filename-only alt text "
                                    f"({alt!r})."
                                ),
                            )
                        )

            # ACC003: Markdown ambiguous links
            if "](" in prose:
                for lm in _MD_LINK_RE.finditer(prose):
                    checked_links += 1
                    label = lm.group(1).strip()
                    norm_label = label.lower().rstrip(".!?:").strip()
                    if norm_label in _AMBIGUOUS_LINK_TEXTS:
                        issues.append(
                            AccessibilityIssue(
                                turn_index=turn_idx,
                                rule_id="ACC003",
                                severity="error",
                                wcag_criterion="2.4.4 Link Purpose",
                                detail=f"Markdown link uses ambiguous text ({label!r}).",
                            )
                        )

            # ACC003: Markdown heading jumps
            if "#" in prose:
                _check_markdown_headings(
                    prose,
                    turn_idx=turn_idx,
                    strict_headings=strict_headings,
                    issues=issues,
                )

            # HTML/JSX checks in unfenced prose and UI code fences
            for fragment in [prose, *ui_fragments]:
                if "<" not in fragment:
                    continue
                imgs, ctrls, lnks = _check_html_fragment(
                    fragment,
                    turn_idx=turn_idx,
                    strict_headings=strict_headings,
                    issues=issues,
                )
                checked_images += imgs
                checked_controls += ctrls
                checked_links += lnks

            prose_is_ascii = prose.isascii()

            # ACC004: Unfenced box-drawing / ASCII-art tables
            if not prose_is_ascii or "+" in prose:
                box_lines = 0
                for line in prose.splitlines():
                    if (
                        not prose_is_ascii and _BOX_DRAWING_LINE_RE.search(line)
                    ) or _ASCII_BOX_LINE_RE.match(line):
                        box_lines += 1
                if box_lines >= 2:
                    issues.append(
                        AccessibilityIssue(
                            turn_index=turn_idx,
                            rule_id="ACC004",
                            severity="warning",
                            wcag_criterion="1.1.1 Non-text Content",
                            detail=(
                                f"Detected {box_lines} unfenced box-drawing/ASCII-art lines "
                                "outside code blocks; use semantic Markdown tables instead."
                            ),
                        )
                    )

            # ACC004: Consecutive emoji flood outside code blocks
            if not prose_is_ascii:
                run_count = 0
                last_end = -1
                max_run = 0
                for em in _EMOJI_UNIT_RE.finditer(prose):
                    if last_end != -1 and prose[last_end : em.start()].strip() == "":
                        run_count += 1
                    else:
                        run_count = 1
                    last_end = em.end()
                    if run_count > max_run:
                        max_run = run_count
                if max_run > max_consecutive_emoji:
                    issues.append(
                        AccessibilityIssue(
                            turn_index=turn_idx,
                            rule_id="ACC004",
                            severity="warning",
                            wcag_criterion="1.1.1 Non-text Content",
                            detail=(
                                f"Detected {max_run} consecutive emojis "
                                f"(cap={max_consecutive_emoji}), causing excessive "
                                "screen-reader speech verbosity."
                            ),
                        )
                    )

    cpath_str = str(target.path) if isinstance(target, Cassette) else str(target)
    return AccessibilityReport(
        cassette_path=cpath_str,
        evaluated_turns=evaluated_turns,
        checked_images=checked_images,
        checked_controls=checked_controls,
        checked_links=checked_links,
        issues=issues,
    )


def render_accessibility_text(report: AccessibilityReport) -> str:
    """Render human-readable text summary of WCAG 2.2 accessibility audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Accessibility Audit [{status}] ({report.cassette_path})",
        f"Turns: {report.evaluated_turns} | Images: {report.checked_images} | "
        f"Controls: {report.checked_controls} | Links: {report.checked_links} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"(WCAG {issue.wcag_criterion}): {issue.detail}"
        )
    return "\n".join(lines)


def render_accessibility_markdown(report: AccessibilityReport) -> str:
    """Render Markdown summary of WCAG 2.2 accessibility audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## WCAG 2.2 / EAA Accessibility Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Evaluated turns**: {report.evaluated_turns}",
        f"- **Checked images / controls / links**: "
        f"{report.checked_images} / {report.checked_controls} / {report.checked_links}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | WCAG | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"{i.wcag_criterion} | {i.detail} |"
            )
    return "\n".join(lines)


def run_a11y_audit_cli(
    target: Path,
    *,
    strict_headings: bool = False,
    max_consecutive_emoji: int = 5,
    fail_on_warnings: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape a11y-audit`."""
    try:
        report = audit_accessibility(
            target,
            strict_headings=strict_headings,
            max_consecutive_emoji=max_consecutive_emoji,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_accessibility_markdown(report)
    else:
        rendered = render_accessibility_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    if not report.passed:
        return 1
    if fail_on_warnings and report.issues:
        return 1
    return 0
