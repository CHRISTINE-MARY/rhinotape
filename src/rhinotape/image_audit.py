"""Image generation endpoint auditor (/images/generations, /images/edits)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "ImageGenAuditReport",
    "ImageGenIssue",
    "ImageGenTurnSummary",
    "audit_image_generations",
    "render_image_audit_markdown",
    "render_image_audit_text",
]

_SIZE_RE = re.compile(r"^\d{2,5}x\d{2,5}$")
_WORD4_RE = re.compile(r"[a-z0-9]{4,}")
_EPHEMERAL_URL_MARKERS: tuple[str, ...] = (
    "se=",
    "sig=",
    "x-amz-expires=",
    "expires=",
    "blob.core.windows.net",
)


@dataclass(frozen=True)
class ImageGenTurnSummary:
    """Telemetry summary for a single image generation or edit turn."""

    turn_index: int
    model: str
    requested_n: int
    returned_count: int
    size: str
    has_b64: bool
    has_ephemeral_url: bool
    prompt_overlap: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize turn summary to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "model": self.model,
            "requested_n": self.requested_n,
            "returned_count": self.returned_count,
            "size": self.size,
            "has_b64": self.has_b64,
            "has_ephemeral_url": self.has_ephemeral_url,
            "prompt_overlap": (
                round(self.prompt_overlap, 4) if self.prompt_overlap is not None else None
            ),
        }


@dataclass(frozen=True)
class ImageGenIssue:
    """Single image generation endpoint defect or ephemeral URL hazard."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ImageGenAuditReport:
    """Aggregated image generation endpoint audit report."""

    image_turns: int
    total_images: int
    turns: list[ImageGenTurnSummary]
    issues: list[ImageGenIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize image generation audit report to a JSON-compatible dict."""
        return {
            "image_turns": self.image_turns,
            "total_images": self.total_images,
            "turns": [t.to_dict() for t in self.turns],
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
        raise TapeNotFoundError(f"Image audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _is_image_endpoint(url: str) -> bool:
    path_lower = (urlsplit(url).path or "").rstrip("/").lower()
    return path_lower.endswith("/images/generations") or path_lower.endswith("/images/edits")


def _url_is_ephemeral(raw_url: str) -> bool:
    lowered = raw_url.lower()
    return any(marker in lowered for marker in _EPHEMERAL_URL_MARKERS)


def audit_image_generations(
    cassette: Cassette | Path | str,
    *,
    min_prompt_overlap: float = 0.20,
    forbid_ephemeral_urls: bool = True,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> ImageGenAuditReport:
    """Audit /images/generations and /images/edits turns for reliability and drift."""
    ov_obj: object = min_prompt_overlap
    if isinstance(ov_obj, bool) or not isinstance(ov_obj, (int, float)):
        raise ValueError("min_prompt_overlap must be a finite float in [0.0, 1.0].")
    min_ov = float(ov_obj)
    if not math.isfinite(min_ov) or min_ov < 0.0 or min_ov > 1.0:
        raise ValueError("min_prompt_overlap must be between 0.0 and 1.0.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    turns: list[ImageGenTurnSummary] = []
    issues: list[ImageGenIssue] = []
    total_images = 0
    global_idx = 0

    for item in cassettes:
        for inter in item.interactions:
            if not _is_image_endpoint(inter.request.url):
                global_idx += 1
                continue

            req_dict: Mapping[str, Any] = (
                inter.request.body if isinstance(inter.request.body, Mapping) else {}
            )
            resp_dict: Mapping[str, Any] = (
                inter.response.body if isinstance(inter.response.body, Mapping) else {}
            )
            model_name = str(req_dict.get("model") or inter.llm.model or "unknown")

            raw_n: object = req_dict.get("n", 1)
            if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
                issues.append(
                    ImageGenIssue(
                        turn_index=global_idx,
                        rule_id="IMG004",
                        severity="error",
                        detail=f"Invalid image count n={raw_n!r}; expected positive integer.",
                    )
                )
                requested_n = 1
            else:
                requested_n = raw_n

            raw_size = req_dict.get("size")
            size_str = str(raw_size).strip() if raw_size is not None else "auto"
            if raw_size is not None and size_str.lower() != "auto" and not _SIZE_RE.match(size_str):
                issues.append(
                    ImageGenIssue(
                        turn_index=global_idx,
                        rule_id="IMG004",
                        severity="error",
                        detail=f"Malformed image dimensions size={size_str!r}.",
                    )
                )

            data_list = resp_dict.get("data")
            returned_cnt = len(data_list) if isinstance(data_list, list) else 0
            has_b64 = False
            has_eph_url = False
            min_turn_overlap: float | None = None

            if inter.response.status_code < 400:
                if not isinstance(data_list, list) or returned_cnt == 0:
                    issues.append(
                        ImageGenIssue(
                            turn_index=global_idx,
                            rule_id="IMG002",
                            severity="error",
                            detail="Image generation 2xx response missing non-empty 'data' array.",
                        )
                    )
                else:
                    if returned_cnt != requested_n:
                        issues.append(
                            ImageGenIssue(
                                turn_index=global_idx,
                                rule_id="IMG002",
                                severity="error",
                                detail=(
                                    f"Requested n={requested_n} image(s), returned {returned_cnt}."
                                ),
                            )
                        )

                    orig_prompt = str(req_dict.get("prompt") or "")
                    orig_words = set(_WORD4_RE.findall(orig_prompt.lower()))

                    for img_idx, entry in enumerate(data_list):
                        if not isinstance(entry, Mapping):
                            issues.append(
                                ImageGenIssue(
                                    turn_index=global_idx,
                                    rule_id="IMG002",
                                    severity="error",
                                    detail=f"data[{img_idx}] is not a mapping.",
                                )
                            )
                            continue

                        b64_val = entry.get("b64_json")
                        url_val = entry.get("url")
                        item_b64 = isinstance(b64_val, str) and bool(b64_val.strip())
                        item_url = isinstance(url_val, str) and bool(url_val.strip())
                        has_b64 = has_b64 or item_b64

                        if not item_b64 and not item_url:
                            issues.append(
                                ImageGenIssue(
                                    turn_index=global_idx,
                                    rule_id="IMG002",
                                    severity="error",
                                    detail=(f"data[{img_idx}] missing both 'b64_json' and 'url'."),
                                )
                            )

                        if item_url and _url_is_ephemeral(str(url_val)):
                            has_eph_url = True
                            if forbid_ephemeral_urls and not item_b64:
                                issues.append(
                                    ImageGenIssue(
                                        turn_index=global_idx,
                                        rule_id="IMG001",
                                        severity="error",
                                        detail=(
                                            f"data[{img_idx}] relies solely on an expiring "
                                            f"presigned URL without 'b64_json' persistence."
                                        ),
                                    )
                                )

                        rev_prompt = entry.get("revised_prompt")
                        if (
                            isinstance(rev_prompt, str)
                            and rev_prompt.strip()
                            and len(orig_words) >= 3
                        ):
                            rev_words = set(_WORD4_RE.findall(rev_prompt.lower()))
                            overlap = len(orig_words & rev_words) / len(orig_words)
                            min_turn_overlap = (
                                overlap
                                if min_turn_overlap is None
                                else min(min_turn_overlap, overlap)
                            )
                            if min_ov > 0.0 and overlap + 1e-12 < min_ov:
                                issues.append(
                                    ImageGenIssue(
                                        turn_index=global_idx,
                                        rule_id="IMG003",
                                        severity="error",
                                        detail=(
                                            f"data[{img_idx}] revised_prompt overlap "
                                            f"{overlap:.2f} < {min_ov:.2f}."
                                        ),
                                    )
                                )

            total_images += returned_cnt
            turns.append(
                ImageGenTurnSummary(
                    turn_index=global_idx,
                    model=model_name,
                    requested_n=requested_n,
                    returned_count=returned_cnt,
                    size=size_str,
                    has_b64=has_b64,
                    has_ephemeral_url=has_eph_url,
                    prompt_overlap=min_turn_overlap,
                )
            )
            global_idx += 1

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return ImageGenAuditReport(
        image_turns=len(turns),
        total_images=total_images,
        turns=turns,
        issues=issues,
        passed=passed,
    )


def render_image_audit_text(report: ImageGenAuditReport) -> str:
    """Format ImageGenAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Image Generation Endpoint Audit: {status}",
        f"  Image Turns  : {report.image_turns}",
        f"  Total Images : {report.total_images}",
        f"  Issues Found : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_image_audit_markdown(report: ImageGenAuditReport) -> str:
    """Format ImageGenAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Image Generation Endpoint Audit: `{status}`",
        "",
        f"- **Image Turns**: {report.image_turns}",
        f"- **Total Images**: {report.total_images}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_image_audit_cli(
    target: Path,
    *,
    min_prompt_overlap: float = 0.20,
    forbid_ephemeral_urls: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run image generation endpoint audit via CLI."""
    report = audit_image_generations(
        target,
        min_prompt_overlap=min_prompt_overlap,
        forbid_ephemeral_urls=forbid_ephemeral_urls,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_image_audit_markdown(report)
    else:
        rendered = render_image_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
