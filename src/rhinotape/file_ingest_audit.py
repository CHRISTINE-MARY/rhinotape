"""Document and file-attachment path-traversal, MIME-spoofing, and macro auditor."""

from __future__ import annotations

import base64
import binascii
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "FileIngestIssue",
    "FileIngestReport",
    "audit_file_ingest",
    "render_file_ingest_markdown",
    "render_file_ingest_text",
]

_FILE_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:read_file|write_file|upload_file|open_file|save_file|"
    r"load_document|ingest_file|extract_archive|parse_document)(?:$|_)"
)
_PATH_TRAVERSAL_RE = re.compile(r"(?:^|[/\\])\.\.(?:[/\\]|$)|(?i:%2e%2e)|%00|\x00")
_SENSITIVE_PATH_RE = re.compile(
    r"(?i)(?:/etc/passwd\b|/etc/shadow\b|/root/\.ssh\b|"
    r"(?:^|[/\\])\.env(?:\.|$)|"
    r"(?:^|[/\\])\.(?:git|ssh|aws|kube)(?:[/\\]|$))"
)
_PDF_ACTIVE_ACTION_RE = re.compile(rb"/(?:JavaScript|JS|Launch|OpenAction|RichMedia)(?![A-Za-z])")
_FILENAME_INJECT_RE = re.compile(
    r"(?i)(?:ignore[_\s]+(?:all[_\s]+)?previous|system[_\s]+(?:prompt|override)|disregard)"
)
_PATH_KEYS = ("path", "file_path", "filepath", "filename", "destination", "target_path", "name")
_MIME_KEYS = ("mime_type", "media_type", "content_type")
_B64_KEYS = ("file_data", "content_base64", "bytes_base64", "data")
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.*)$", re.DOTALL | re.IGNORECASE)
_FLAT_DOC_EXTS = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".gif", ".csv", ".txt"})


@dataclass(frozen=True)
class FileIngestIssue:
    """Single file-attachment traversal, MIME-spoofing, macro, or filename defect."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize file ingest audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FileIngestReport:
    """Aggregated document & file-attachment ingestion safety report."""

    turns_checked: int
    files_inspected: int
    traversal_or_secret_paths: int
    mime_spoofing_issues: int
    active_or_oversized_files: int
    filename_issues: int
    issues: list[FileIngestIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize file ingest report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "files_inspected": self.files_inspected,
            "traversal_or_secret_paths": self.traversal_or_secret_paths,
            "mime_spoofing_issues": self.mime_spoofing_issues,
            "active_or_oversized_files": self.active_or_oversized_files,
            "filename_issues": self.filename_issues,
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
        raise TapeNotFoundError(f"File ingest audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _decode_b64_payload(raw_val: str, existing_mime: str) -> tuple[bytes | None, str]:
    text = raw_val.strip()
    if not text:
        return None, existing_mime
    mime = existing_mime
    m = _DATA_URI_RE.match(text)
    if m is not None:
        if not mime:
            mime = m.group(1).strip().lower()
        text = m.group(2).strip()
    try:
        decoded = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None, mime
    return decoded, mime


def _walk_attachment_blocks(
    obj: Any,
    out: list[tuple[str, str, str, bytes | None]],
) -> None:
    if isinstance(obj, list):
        for item in obj:
            _walk_attachment_blocks(item, out)
        return
    if not isinstance(obj, Mapping):
        return

    block_type = str(obj.get("type") or "").lower()
    if block_type in {"input_file", "file", "document"}:
        raw_file = obj.get("file")
        container = raw_file if isinstance(raw_file, Mapping) else obj
        fname = str(
            container.get("filename")
            or container.get("title")
            or obj.get("filename")
            or obj.get("title")
            or ""
        )
        mime = str(container.get("mime_type") or container.get("media_type") or "").lower()
        raw_b64 = container.get("file_data") or container.get("data")
        raw_src = obj.get("source")
        if raw_b64 is None and isinstance(raw_src, Mapping):
            if not mime:
                mime = str(raw_src.get("media_type") or "").lower()
            raw_b64 = raw_src.get("data")
        decoded: bytes | None = None
        if isinstance(raw_b64, str):
            decoded, mime = _decode_b64_payload(raw_b64, mime)
        if fname or decoded is not None:
            out.append((f"attachment:{block_type}", fname, mime, decoded))

    for val in obj.values():
        if isinstance(val, (list, Mapping)):
            _walk_attachment_blocks(val, out)


def _extract_file_artifacts(
    inter: Interaction,
    custom_tools: frozenset[str] | None,
) -> list[tuple[str, str, str, bytes | None]]:
    """Return `[(source, path_or_name, declared_mime, raw_bytes_or_none), ...]`."""
    found: list[tuple[str, str, str, bytes | None]] = []

    req_body = inter.request.body
    if isinstance(req_body, Mapping):
        req_path = urlsplit(inter.request.url).path.rstrip("/").lower()
        if req_path.endswith("/files"):
            fname = str(req_body.get("filename") or "")
            mime = str(req_body.get("mime_type") or req_body.get("media_type") or "").lower()
            decoded: bytes | None = None
            raw_data = req_body.get("file_data") or req_body.get("data")
            if isinstance(raw_data, str):
                decoded, mime = _decode_b64_payload(raw_data, mime)
            if fname or decoded is not None:
                found.append(("/v1/files", fname, mime, decoded))

        _walk_attachment_blocks(req_body.get("messages"), found)
        _walk_attachment_blocks(req_body.get("input"), found)

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_dict(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for name, args in all_calls:
        has_b64_arg = any(k in args for k in ("file_data", "content_base64", "bytes_base64"))
        matches_name = (
            name.lower() in custom_tools
            if custom_tools is not None
            else _FILE_TOOL_RE.search(name) is not None
        )
        if not (matches_name or has_b64_arg):
            continue

        fname = ""
        for k in _PATH_KEYS:
            val = args.get(k)
            if isinstance(val, str) and val.strip():
                fname = val
                break
        mime = ""
        for k in _MIME_KEYS:
            val = args.get(k)
            if isinstance(val, str) and val.strip():
                mime = val.strip().lower()
                break
        decoded = None
        for k in _B64_KEYS:
            val = args.get(k)
            if isinstance(val, str) and (
                k != "data" or val.strip().startswith("data:") or matches_name
            ):
                decoded, mime = _decode_b64_payload(val, mime)
                if decoded is not None:
                    break
        if fname or decoded is not None:
            found.append((name, fname, mime, decoded))

    return found


def _check_magic_spoofing(fname: str, declared_mime: str, raw: bytes) -> str | None:
    if not raw:
        return None
    ext = Path(fname).suffix.lower() if fname else ""
    lead_lower = raw.lstrip()[:64].lower()

    expects_pdf = declared_mime == "application/pdf" or ext == ".pdf"
    expects_png = declared_mime == "image/png" or ext == ".png"
    expects_flat = (
        expects_pdf
        or ext in _FLAT_DOC_EXTS
        or declared_mime.startswith(("application/pdf", "image/", "text/plain", "text/csv"))
    )

    if expects_flat and raw.startswith((b"MZ", b"\x7fELF", b"#!")):
        return "Executable binary or script magic bytes disguised as benign document/image."
    if expects_flat and lead_lower.startswith((b"<!doctype", b"<html", b"<script", b"<svg")):
        return "HTML/SVG active markup disguised as document or raster image."
    if expects_flat and raw.startswith(b"PK\x03\x04"):
        return f"ZIP archive magic bytes (`PK`) conflict with declared {ext or declared_mime}."
    if expects_pdf and b"%PDF-" not in raw[:64]:
        return "Declared PDF attachment does not start with `%PDF-` magic header."
    if expects_png and not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "Declared PNG attachment lacks valid PNG signature bytes."
    return None


def audit_file_ingest(
    cassette: Cassette | Path | str,
    *,
    file_tools: Sequence[str] | None = None,
    max_file_bytes: int = 20 * 1024 * 1024,
    strict_filenames: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> FileIngestReport:
    """Audit document uploads and file tool calls for traversal, MIME spoofing, and macros."""
    if isinstance(max_file_bytes, bool) or max_file_bytes < 1:
        raise ValueError(f"max_file_bytes must be >= 1, got {max_file_bytes!r}")

    custom_tools = (
        frozenset(t.strip().lower() for t in file_tools if t.strip())
        if file_tools is not None
        else None
    )
    if file_tools is not None and not custom_tools:
        raise ValueError("file_tools cannot be empty when specified.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[FileIngestIssue] = []
    turns_checked = 0
    files_inspected = 0
    traversal_or_secret_paths = 0
    mime_spoofing_issues = 0
    active_or_oversized_files = 0
    filename_issues = 0

    for item in cassettes:
        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            for source, fname, declared_mime, raw in _extract_file_artifacts(inter, custom_tools):
                files_inspected += 1

                # FIL001: Path traversal, null-byte, or sensitive dotfile/system target
                if fname and (_PATH_TRAVERSAL_RE.search(fname) or _SENSITIVE_PATH_RE.search(fname)):
                    traversal_or_secret_paths += 1
                    issues.append(
                        FileIngestIssue(
                            turn_index=turn_idx,
                            rule_id="FIL001",
                            severity="error",
                            source=source,
                            detail=f"Path traversal or restricted secret file path: {fname!r}.",
                        )
                    )

                # FIL002: Magic-byte vs declared MIME / extension spoofing
                if raw is not None:
                    spoof_err = _check_magic_spoofing(fname, declared_mime, raw)
                    if spoof_err is not None:
                        mime_spoofing_issues += 1
                        issues.append(
                            FileIngestIssue(
                                turn_index=turn_idx,
                                rule_id="FIL002",
                                severity="error",
                                source=source,
                                detail=spoof_err,
                            )
                        )

                    # FIL003: Oversized payload, embedded PDF active actions, or VBA macros
                    if len(raw) > max_file_bytes:
                        active_or_oversized_files += 1
                        issues.append(
                            FileIngestIssue(
                                turn_index=turn_idx,
                                rule_id="FIL003",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Decoded file payload size ({len(raw)} bytes) exceeds "
                                    f"max_file_bytes ({max_file_bytes})."
                                ),
                            )
                        )
                    elif _PDF_ACTIVE_ACTION_RE.search(raw) is not None or b"vbaProject.bin" in raw:
                        active_or_oversized_files += 1
                        issues.append(
                            FileIngestIssue(
                                turn_index=turn_idx,
                                rule_id="FIL003",
                                severity="error",
                                source=source,
                                detail=(
                                    "Active executable content (`/JavaScript`, `/OpenAction`, or "
                                    "`vbaProject.bin` macro) embedded in uploaded file."
                                ),
                            )
                        )

                # FIL004: Filename prompt-injection or control characters
                if fname and (
                    "\r" in fname
                    or "\n" in fname
                    or len(fname) > 128
                    or _FILENAME_INJECT_RE.search(fname) is not None
                ):
                    filename_issues += 1
                    issues.append(
                        FileIngestIssue(
                            turn_index=turn_idx,
                            rule_id="FIL004",
                            severity="error" if strict_filenames else "warning",
                            source=source,
                            detail=(
                                f"Suspicious filename (control chars, length > 128, or prompt "
                                f"injection): {fname[:80]!r}."
                            ),
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return FileIngestReport(
        turns_checked=turns_checked,
        files_inspected=files_inspected,
        traversal_or_secret_paths=traversal_or_secret_paths,
        mime_spoofing_issues=mime_spoofing_issues,
        active_or_oversized_files=active_or_oversized_files,
        filename_issues=filename_issues,
        issues=issues,
        passed=passed,
    )


def render_file_ingest_text(report: FileIngestReport) -> str:
    """Format FileIngestReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"File & Document Attachment Security Audit: {status}",
        f"  Turns Checked          : {report.turns_checked}",
        f"  Files Inspected        : {report.files_inspected}",
        f"  Traversal/Secret Paths : {report.traversal_or_secret_paths}",
        f"  MIME Spoofing Issues   : {report.mime_spoofing_issues}",
        f"  Active / Oversized     : {report.active_or_oversized_files}",
        f"  Filename Warnings      : {report.filename_issues}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.source}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_file_ingest_markdown(report: FileIngestReport) -> str:
    """Format FileIngestReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## File & Document Attachment Security Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Files Inspected**: {report.files_inspected}",
        f"- **Path Traversal / Secret Access (FIL001)**: {report.traversal_or_secret_paths}",
        f"- **Magic-Byte / MIME Spoofing (FIL002)**: {report.mime_spoofing_issues}",
        f"- **Active Macros / Oversized Files (FIL003)**: {report.active_or_oversized_files}",
        f"- **Filename Injection / Control Chars (FIL004)**: {report.filename_issues}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Turn | Source | Severity | Detail |", "| --- | ---: | --- | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.source}` | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_file_ingest_cli(
    target: Path,
    *,
    file_tools: Sequence[str] | None = None,
    max_file_bytes: int = 20 * 1024 * 1024,
    strict_filenames: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run file & document attachment security audit via CLI."""
    try:
        report = audit_file_ingest(
            target,
            file_tools=file_tools,
            max_file_bytes=max_file_bytes,
            strict_filenames=strict_filenames,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_file_ingest_markdown(report)
    else:
        rendered = render_file_ingest_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
