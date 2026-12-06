"""Native CI/CD workflow annotations, job summaries, GitLab CodeQuality, and JUnit reporters."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.context_window import inspect_context_window
from rhinotape.guardrails import scan_guardrails
from rhinotape.models import TapeNotFoundError

__all__ = [
    "CIAnnotation",
    "CIReportSummary",
    "collect_ci_report",
    "format_pr_comment_markdown",
    "render_ci_junit_xml",
    "render_github_annotations",
    "render_github_step_summary",
    "render_gitlab_codequality",
    "resolve_github_pr_number",
    "upsert_github_pr_comment",
]


@dataclass(frozen=True)
class CIAnnotation:
    """Single actionable CI annotation anchored to a cassette file and turn/line."""

    severity: str  # "error" | "warning" | "notice"
    file: str
    line: int = 1
    title: str = ""
    message: str = ""
    rule_id: str = "RHINO"

    @property
    def fingerprint(self) -> str:
        raw = f"{self.rule_id}:{self.file}:{self.line}:{self.message}"
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:32]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "title": self.title,
            "message": self.message,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class CIReportSummary:
    """Aggregated CI verification findings across one or more cassettes."""

    target: str
    cassettes_checked: int
    total_calls: int
    total_tokens: int
    total_cost_usd: float
    annotations: tuple[CIAnnotation, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        error_count = sum(1 for a in self.annotations if a.severity == "error")
        warning_count = sum(1 for a in self.annotations if a.severity == "warning")
        notice_count = sum(1 for a in self.annotations if a.severity == "notice")
        return {
            "target": self.target,
            "cassettes_checked": self.cassettes_checked,
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "error_count": error_count,
            "warning_count": warning_count,
            "notice_count": notice_count,
            "passed": self.passed,
            "annotations": [a.to_dict() for a in self.annotations],
        }


def collect_ci_report(
    target: Path | str,
    *,
    max_cost_usd: float | None = None,
    max_latency_ms: float | None = None,
    check_guardrails: bool = True,
    check_truncation: bool = True,
    encryption_key: str | None = None,
) -> CIReportSummary:
    """Inspect a cassette file or directory and emit structured CI annotations."""
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Cassette target not found: {path}")

    files = [path] if path.is_file() else sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")

    annotations: list[CIAnnotation] = []
    total_calls = 0
    total_tokens = 0
    total_cost_usd = 0.0

    for fpath in files:
        cas = Cassette.load(fpath, encryption_key=encryption_key)
        file_str = str(fpath)
        total_calls += len(cas.interactions)
        total_tokens += sum(i.llm.usage.total_tokens for i in cas.interactions)
        total_cost_usd += sum(i.llm.estimated_cost_usd for i in cas.interactions)

        for idx, inter in enumerate(cas.interactions):
            if inter.response.status_code >= 400:
                annotations.append(
                    CIAnnotation(
                        severity="error",
                        file=file_str,
                        line=idx + 1,
                        title="Upstream HTTP Error",
                        message=(
                            f"Turn {idx} ({inter.llm.model or inter.llm.provider}) "
                            f"returned HTTP {inter.response.status_code}."
                        ),
                        rule_id="CI001",
                    )
                )
            if max_latency_ms is not None and inter.latency_ms > max_latency_ms:
                annotations.append(
                    CIAnnotation(
                        severity="error",
                        file=file_str,
                        line=idx + 1,
                        title="Latency Budget Exceeded",
                        message=(
                            f"Turn {idx} latency {inter.latency_ms:.1f}ms exceeds "
                            f"budget {max_latency_ms:.1f}ms."
                        ),
                        rule_id="CI004",
                    )
                )

        if check_guardrails:
            g_rep = scan_guardrails(cas)
            for finding in g_rep.findings:
                sev = "error" if finding.severity in {"error", "high", "critical"} else "warning"
                annotations.append(
                    CIAnnotation(
                        severity=sev,
                        file=file_str,
                        line=finding.turn_index + 1,
                        title=f"Guardrail: {finding.category}",
                        message=(
                            f"Turn {finding.turn_index} [{finding.location}]: {finding.detail}"
                        ),
                        rule_id="CI002",
                    )
                )

        if check_truncation:
            c_rep = inspect_context_window(cas)
            for turn in c_rep.turns:
                if turn.truncated:
                    annotations.append(
                        CIAnnotation(
                            severity="warning",
                            file=file_str,
                            line=turn.index + 1,
                            title="Truncated Model Output",
                            message=(
                                f"Turn {turn.index} ({turn.model or 'unknown'}) truncated: "
                                f"finish_reason={turn.finish_reason!r}."
                            ),
                            rule_id="CI003",
                        )
                    )

    if max_cost_usd is not None and total_cost_usd > max_cost_usd:
        annotations.append(
            CIAnnotation(
                severity="error",
                file=str(files[0]),
                line=1,
                title="Suite Cost Budget Exceeded",
                message=(
                    f"Total estimated cost ${total_cost_usd:.6f} exceeds limit ${max_cost_usd:.6f}."
                ),
                rule_id="CI005",
            )
        )

    passed = not any(a.severity == "error" for a in annotations)
    return CIReportSummary(
        target=str(path),
        cassettes_checked=len(files),
        total_calls=total_calls,
        total_tokens=total_tokens,
        total_cost_usd=total_cost_usd,
        annotations=tuple(annotations),
        passed=passed,
    )


_XML_FORBIDDEN_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _xml_safe(text: str) -> str:
    return _XML_FORBIDDEN_CTRL_RE.sub("\ufffd", text)


def _escape_gh_data(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_gh_prop(value: str) -> str:
    return _escape_gh_data(value).replace(":", "%3A").replace(",", "%2C")


def render_github_annotations(summary: CIReportSummary) -> str:
    """Render GitHub Actions workflow commands (`::error`, `::warning`, `::notice`)."""
    if not summary.annotations:
        msg = (
            f"All checks passed across {summary.cassettes_checked} cassette(s) "
            f"({summary.total_calls} calls, {summary.total_tokens} tokens)."
        )
        return f"::notice title=rhinotape CI::{_escape_gh_data(msg)}\n"

    lines: list[str] = []
    for ann in summary.annotations:
        sev = ann.severity if ann.severity in {"error", "warning", "notice"} else "warning"
        props = [f"file={_escape_gh_prop(ann.file)}", f"line={max(1, ann.line)}"]
        if ann.title:
            props.append(f"title={_escape_gh_prop(ann.title)}")
        lines.append(f"::{sev} {','.join(props)}::{_escape_gh_data(ann.message)}")
    return "\n".join(lines) + "\n"


def _escape_md_cell(value: str) -> str:
    single = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return single.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")


def _escape_md_code_cell(value: str) -> str:
    single = value.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    escaped = single.replace("\\", "\\\\").replace("|", "\\|")
    if "`" not in escaped:
        return f"`{escaped}`"
    max_ticks = max(len(m.group(0)) for m in re.finditer(r"`+", escaped))
    fence = "`" * (max_ticks + 1)
    return f"{fence} {escaped} {fence}"


def render_github_step_summary(summary: CIReportSummary) -> str:
    """Render a GFM Markdown job summary suitable for `$GITHUB_STEP_SUMMARY`."""
    status_label = "PASS" if summary.passed else "FAIL"
    lines = [
        f"## rhinotape CI Report — {status_label}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Target | {_escape_md_code_cell(summary.target)} |",
        f"| Cassettes Checked | {summary.cassettes_checked} |",
        f"| LLM Calls | {summary.total_calls} |",
        f"| Total Tokens | {summary.total_tokens} |",
        f"| Estimated Cost (USD) | ${summary.total_cost_usd:.6f} |",
        f"| Annotations | {len(summary.annotations)} |",
    ]
    if summary.annotations:
        lines.extend(
            [
                "",
                "| Severity | Rule | File | Line | Title | Message |",
                "| --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for ann in summary.annotations:
            sev = _escape_md_cell(ann.severity.upper())
            rule = _escape_md_cell(ann.rule_id)
            file_cell = _escape_md_code_cell(ann.file)
            title = _escape_md_cell(ann.title)
            msg = _escape_md_cell(ann.message)
            lines.append(f"| {sev} | {rule} | {file_cell} | {ann.line} | {title} | {msg} |")
    return "\n".join(lines) + "\n"


def render_gitlab_codequality(summary: CIReportSummary) -> str:
    """Render GitLab CodeQuality JSON artifact report."""
    sev_map = {"error": "major", "warning": "minor", "notice": "info"}
    items: list[dict[str, Any]] = []
    for ann in summary.annotations:
        desc = f"{ann.title}: {ann.message}" if ann.title else ann.message
        items.append(
            {
                "description": desc,
                "check_name": ann.rule_id,
                "fingerprint": ann.fingerprint,
                "severity": sev_map.get(ann.severity, "minor"),
                "location": {
                    "path": ann.file,
                    "lines": {"begin": max(1, ann.line)},
                },
            }
        )
    return json.dumps(items, indent=2, ensure_ascii=False) + "\n"


def render_ci_junit_xml(summary: CIReportSummary) -> str:
    """Render JUnit XML `<testsuite>` suitable for GitHub/GitLab/Jenkins test tabs."""
    errors = [a for a in summary.annotations if a.severity == "error"]
    total_tests = max(1, len(summary.annotations))
    suite = ET.Element(
        "testsuite",
        attrib={
            "name": "rhinotape-ci",
            "tests": str(total_tests),
            "failures": str(len(errors)),
            "errors": "0",
            "skipped": "0",
        },
    )
    if not summary.annotations:
        ET.SubElement(
            suite,
            "testcase",
            attrib={
                "classname": "rhinotape.ci",
                "name": _xml_safe(f"verify:{summary.target}"),
                "time": "0",
            },
        )
    else:
        for ann in summary.annotations:
            safe_rule_id = _xml_safe(ann.rule_id)
            safe_file = _xml_safe(ann.file)
            safe_title = _xml_safe(ann.title)
            safe_msg = _xml_safe(ann.message)
            tc_name = (
                f"{safe_file}:{ann.line} {safe_title}" if safe_title else f"{safe_file}:{ann.line}"
            )
            tc = ET.SubElement(
                suite,
                "testcase",
                attrib={
                    "classname": f"rhinotape.ci.{safe_rule_id}",
                    "name": tc_name,
                    "time": "0",
                },
            )
            if ann.severity == "error":
                fail = ET.SubElement(
                    tc,
                    "failure",
                    attrib={"message": safe_msg, "type": safe_rule_id},
                )
                fail.text = safe_msg
            else:
                out = ET.SubElement(tc, "system-out")
                out.text = f"[{_xml_safe(ann.severity.upper())}] {safe_msg}"

    xml_str = ET.tostring(suite, encoding="unicode")
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_str}\n'


def run_ci_report_cli(
    target: Path,
    *,
    output_format: str = "github",
    max_cost_usd: float | None = None,
    max_latency_ms: float | None = None,
    check_guardrails: bool = True,
    check_truncation: bool = True,
    step_summary_file: Path | None = None,
    warn_only: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape ci-report` CLI subcommand."""
    summary = collect_ci_report(
        target,
        max_cost_usd=max_cost_usd,
        max_latency_ms=max_latency_ms,
        check_guardrails=check_guardrails,
        check_truncation=check_truncation,
        encryption_key=encryption_key,
    )
    if output_format == "json":
        rendered = json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif output_format == "step-summary":
        rendered = render_github_step_summary(summary)
    elif output_format == "gitlab":
        rendered = render_gitlab_codequality(summary)
    elif output_format == "junit":
        rendered = render_ci_junit_xml(summary)
    else:
        rendered = render_github_annotations(summary)

    if step_summary_file is not None:
        step_summary_file.parent.mkdir(parents=True, exist_ok=True)
        with step_summary_file.open("a", encoding="utf-8") as sf:
            sf.write(render_github_step_summary(summary))

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if warn_only or summary.passed:
        return 0
    return 1


_SAFE_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SAFE_COMMENT_TAG_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_PR_REF_RE = re.compile(r"^refs/pull/(\d+)/")


def format_pr_comment_markdown(
    body_markdown: str,
    *,
    comment_tag: str = "rhinotape-ci-report",
) -> str:
    """Attach an idempotent HTML marker comment for sticky GitHub PR updates."""
    clean_tag = comment_tag.strip()
    if not clean_tag or not _SAFE_COMMENT_TAG_RE.match(clean_tag):
        raise ValueError(f"Invalid comment_tag {comment_tag!r}; use alphanumeric/dash characters.")
    marker = f"<!-- {clean_tag} -->"
    stripped = body_markdown.strip()
    if marker in stripped:
        return stripped + "\n"
    return f"{marker}\n{stripped}\n"


def resolve_github_pr_number(
    *,
    event_path: Path | str | None = None,
    github_ref: str | None = None,
) -> int | None:
    """Extract pull request number from GITHUB_EVENT_PATH payload or GITHUB_REF."""
    if event_path:
        p = Path(event_path)
        if p.is_file():
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                pr_obj = payload.get("pull_request")
                if isinstance(pr_obj, dict):
                    num = pr_obj.get("number")
                    if isinstance(num, int) and not isinstance(num, bool) and num > 0:
                        return num
                issue_obj = payload.get("issue")
                if isinstance(issue_obj, dict) and "pull_request" in issue_obj:
                    num = issue_obj.get("number")
                    if isinstance(num, int) and not isinstance(num, bool) and num > 0:
                        return num
                raw_num = payload.get("number")
                if (
                    isinstance(raw_num, int)
                    and not isinstance(raw_num, bool)
                    and raw_num > 0
                    and isinstance(payload.get("pull_request"), dict)
                ):
                    return raw_num

    if github_ref:
        m = _PR_REF_RE.match(github_ref.strip())
        if m is not None:
            return int(m.group(1))
    return None


def upsert_github_pr_comment(
    repo: str,
    pr_number: int,
    body_markdown: str,
    *,
    token: str,
    api_url: str = "https://api.github.com",
    comment_tag: str = "rhinotape-ci-report",
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Create or update a single sticky GitHub PR comment identified by `comment_tag`."""
    clean_repo = repo.strip()
    if not _SAFE_REPO_RE.match(clean_repo):
        raise ValueError(f"Invalid GitHub repository slug {repo!r}; expected 'owner/name'.")
    if isinstance(pr_number, bool) or not isinstance(pr_number, int) or pr_number < 1:
        raise ValueError(f"pr_number must be a positive integer, got {pr_number!r}.")
    clean_token = token.strip()
    if not clean_token:
        raise ValueError("GitHub token must be a non-empty string.")
    base = api_url.strip().rstrip("/")
    parsed_api = urlsplit(base)
    if parsed_api.scheme not in {"http", "https"} or not parsed_api.netloc:
        raise ValueError(f"Invalid GitHub API URL {api_url!r}.")

    marked_body = format_pr_comment_markdown(body_markdown, comment_tag=comment_tag)
    marker = f"<!-- {comment_tag.strip()} -->"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {clean_token}",
        "Content-Type": "application/json",
        "User-Agent": "rhinotape-ci",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    existing_id: int | None = None
    for page in range(1, 11):
        list_url = f"{base}/repos/{clean_repo}/issues/{pr_number}/comments?per_page=100&page={page}"
        req = urllib.request.Request(list_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            items = json.loads(resp.read().decode("utf-8"))
        if not isinstance(items, list) or not items:
            break
        for item in items:
            if isinstance(item, dict) and marker in str(item.get("body") or ""):
                cid = item.get("id")
                if isinstance(cid, int) and not isinstance(cid, bool):
                    existing_id = cid
                    break
        if existing_id is not None or len(items) < 100:
            break

    payload_bytes = json.dumps({"body": marked_body}, ensure_ascii=False).encode("utf-8")
    if existing_id is not None:
        target_url = f"{base}/repos/{clean_repo}/issues/comments/{existing_id}"
        method = "PATCH"
        action = "updated"
    else:
        target_url = f"{base}/repos/{clean_repo}/issues/{pr_number}/comments"
        method = "POST"
        action = "created"

    write_req = urllib.request.Request(
        target_url, data=payload_bytes, headers=headers, method=method
    )
    with urllib.request.urlopen(write_req, timeout=timeout) as resp:  # noqa: S310
        created_or_updated = json.loads(resp.read().decode("utf-8"))

    out_id = (
        created_or_updated.get("id", existing_id)
        if isinstance(created_or_updated, dict)
        else existing_id
    )
    html_url = (
        str(created_or_updated.get("html_url") or "")
        if isinstance(created_or_updated, dict)
        else ""
    )
    return {
        "action": action,
        "comment_id": out_id,
        "html_url": html_url,
    }
