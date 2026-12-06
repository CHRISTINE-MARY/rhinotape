"""Portable, PII-scrubbed, signed reproduction bundles (.tar.gz) for bug reports."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import tarfile
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from rhinotape._version import __version__
from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.codegen import generate_pytest_code
from rhinotape.crypto import sign_canonical_payload, verify_canonical_signature
from rhinotape.html_report import render_html_report
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeNotFoundError,
)
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    compile_sensitive_headers,
    fingerprint_request,
    redact_body,
    redact_text,
    resolve_pii_patterns,
    scrub_headers,
    scrub_url,
)

__all__ = [
    "BundleEntry",
    "BundleManifest",
    "MAX_BUNDLE_BYTES",
    "create_bundle",
    "extract_bundle",
    "verify_bundle",
]

BUNDLE_VERSION = 1
MAX_BUNDLE_BYTES = 200 * 1024 * 1024
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_DEFAULT_SENSITIVE_HEADERS = compile_sensitive_headers()
_BUNDLE_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    *resolve_pii_patterns("all"),
    *(pat for _, pat in BUILTIN_SECRET_PATTERNS),
)


@dataclass(frozen=True)
class BundleEntry:
    """Single verified file entry listed in a portable repro bundle manifest."""

    arcname: str
    sha256: str
    size_bytes: int
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "arcname": self.arcname,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleEntry:
        return cls(
            arcname=str(data["arcname"]),
            sha256=str(data["sha256"]),
            size_bytes=int(data["size_bytes"]),
            kind=str(data["kind"]),
        )


@dataclass(frozen=True)
class BundleManifest:
    """Cryptographically verifiable metadata manifest for a repro bundle."""

    bundle_version: int
    created_at: str
    rhinotape_version: str
    cassette_count: int
    total_calls: int
    total_tokens: int
    total_cost_usd: float
    scrubbed_pii: bool
    entries: tuple[BundleEntry, ...]
    signature: str | None = None

    def canonical_payload_dict(self) -> dict[str, Any]:
        return {
            "bundle_version": self.bundle_version,
            "created_at": self.created_at,
            "rhinotape_version": self.rhinotape_version,
            "cassette_count": self.cassette_count,
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "scrubbed_pii": self.scrubbed_pii,
            "entries": [e.to_dict() for e in self.entries],
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.canonical_payload_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        data = self.canonical_payload_dict()
        if self.signature is not None:
            data["signature"] = self.signature
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleManifest:
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            raise ValueError("'entries' must be a list")
        entries = tuple(BundleEntry.from_dict(e) for e in raw_entries)
        sig = data.get("signature")
        if sig is not None and not isinstance(sig, str):
            raise ValueError("'signature' must be a string or null")
        return cls(
            bundle_version=int(data["bundle_version"]),
            created_at=str(data["created_at"]),
            rhinotape_version=str(data["rhinotape_version"]),
            cassette_count=int(data["cassette_count"]),
            total_calls=int(data["total_calls"]),
            total_tokens=int(data["total_tokens"]),
            total_cost_usd=float(data["total_cost_usd"]),
            scrubbed_pii=bool(data["scrubbed_pii"]),
            entries=entries,
            signature=sig,
        )


def _scrub_header_map(
    headers: dict[str, str], patterns: tuple[re.Pattern[str], ...]
) -> dict[str, str]:
    base = scrub_headers(headers, compiled=_DEFAULT_SENSITIVE_HEADERS)
    return {k: redact_text(v, patterns) for k, v in base.items()}


def _scrub_cassette_for_bundle(cassette: Cassette) -> Cassette:
    patterns = _BUNDLE_SCRUB_PATTERNS
    cleaned: list[Interaction] = []

    for inter in cassette.interactions:
        req = inter.request
        clean_url = redact_text(scrub_url(req.url), patterns)
        clean_req_headers = _scrub_header_map(req.headers, patterns)
        if req.body_encoding not in {"empty", "base64"}:
            clean_req_body = redact_body(req.body, redact_patterns=patterns)
        else:
            clean_req_body = copy.deepcopy(req.body)
        if clean_url != req.url or clean_req_body != req.body or clean_req_headers != req.headers:
            clean_fp = fingerprint_request(
                req.method, clean_url, clean_req_body, headers=clean_req_headers
            )
        else:
            clean_fp = req.fingerprint
        new_req = RecordedRequest(
            method=req.method,
            url=clean_url,
            headers=clean_req_headers,
            body=clean_req_body,
            fingerprint=clean_fp,
            body_encoding=req.body_encoding,
        )

        resp = inter.response
        clean_resp_headers = _scrub_header_map(resp.headers, patterns)
        if resp.body_encoding not in {"empty", "base64"}:
            clean_resp_body = redact_body(resp.body, redact_patterns=patterns)
        else:
            clean_resp_body = copy.deepcopy(resp.body)
        clean_chunks = (
            tuple(redact_text(ch, patterns) for ch in resp.stream_chunks)
            if resp.stream_chunks is not None
            else None
        )
        new_resp = RecordedResponse(
            status_code=resp.status_code,
            headers=clean_resp_headers,
            body=clean_resp_body,
            body_encoding=resp.body_encoding,
            stream_chunks=clean_chunks,
            chunk_delays_ms=resp.chunk_delays_ms,
        )

        clean_tcs = tuple(
            replace(
                tc,
                arguments=redact_body(tc.arguments, redact_patterns=patterns),
            )
            for tc in inter.llm.tool_calls
        )
        new_llm = replace(
            inter.llm,
            text=redact_text(inter.llm.text, patterns),
            thinking=redact_text(inter.llm.thinking, patterns),
            tool_calls=clean_tcs,
        )
        cleaned.append(
            Interaction(
                request=new_req,
                response=new_resp,
                latency_ms=inter.latency_ms,
                llm=new_llm,
            )
        )

    unsigned_metadata = {k: v for k, v in cassette.metadata.items() if k != "signature"}
    clean_metadata: dict[str, Any] = redact_body(
        copy.deepcopy(unsigned_metadata), redact_patterns=patterns
    )
    return Cassette(
        path=cassette.path,
        interactions=cleaned,
        recorded_at=cassette.recorded_at,
        metadata=clean_metadata,
    )


def _collect_source_files(sources: Sequence[str | Path]) -> list[Path]:
    seen: dict[Path, None] = {}
    for src in sources:
        p = Path(src)
        if not p.exists():
            raise TapeNotFoundError(f"Bundle source path not found: {p}")
        if p.is_file():
            seen[p.resolve()] = None
        elif p.is_dir():
            for fpath in iter_cassette_files(p):
                seen[fpath.resolve()] = None
        else:
            raise ValueError(f"Unsupported bundle source: {p}")
    if not seen:
        raise TapeNotFoundError("No cassette files found in provided bundle source(s).")
    return list(seen.keys())


def _safe_arcname_stem(filename: str) -> str:
    stem = filename
    for ext in (".tape.json.gz.enc", ".tape.json.enc", ".tape.json.gz", ".tape.json", ".json"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    cleaned = _SAFE_STEM_RE.sub("_", stem).strip("._")
    return cleaned or "cassette"


def _add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def create_bundle(
    sources: Sequence[str | Path],
    output_path: str | Path,
    *,
    redact_pii: bool = True,
    include_html_report: bool = True,
    include_pytest_repro: bool = True,
    signing_key: str | bytes | None = None,
    encryption_key: str | bytes | None = None,
) -> BundleManifest:
    """Package one or more cassettes into a scrubbed, verifiable .tar.gz repro bundle."""
    source_files = _collect_source_files(sources)
    cassettes: list[Cassette] = []
    for fpath in source_files:
        cas = Cassette.load(fpath, encryption_key=encryption_key)
        cassettes.append(_scrub_cassette_for_bundle(cas) if redact_pii else cas)

    files_map: dict[str, tuple[bytes, str]] = {}
    bundled_cassettes: list[Cassette] = []
    total_calls = 0
    total_tokens = 0
    total_cost = 0.0

    for idx, cas in enumerate(cassettes, start=1):
        stem = _safe_arcname_stem(cas.path.name)
        arcname = f"cassettes/{idx:03d}_{stem}.tape.json"
        clone = Cassette(
            path=Path(arcname),
            interactions=cas.interactions,
            recorded_at=cas.recorded_at,
            metadata=copy.deepcopy(cas.metadata),
        )
        bundled_cassettes.append(clone)
        payload = clone.to_json(indent=2).encode("utf-8")
        files_map[arcname] = (payload, "cassette")

        total_calls += len(cas.interactions)
        total_tokens += sum(i.llm.usage.total_tokens for i in cas.interactions)
        total_cost += sum(
            i.llm.estimated_cost_usd
            for i in cas.interactions
            if math.isfinite(i.llm.estimated_cost_usd)
        )

        if include_pytest_repro:
            py_arc = f"repro/test_repro_{idx:03d}_{stem}.py"
            py_code = generate_pytest_code(
                clone,
                cassette_ref=arcname,
                test_name=f"test_repro_{idx:03d}_{stem}",
            )
            files_map[py_arc] = (py_code.encode("utf-8"), "pytest_repro")

    if include_html_report:
        html_str = render_html_report(
            bundled_cassettes,
            title="rhinotape Portable Repro Bundle",
        )
        files_map["reports/trace_report.html"] = (html_str.encode("utf-8"), "report")

    env_info = {
        "rhinotape_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    files_map["diagnostics/environment.json"] = (
        (json.dumps(env_info, indent=2) + "\n").encode("utf-8"),
        "diagnostics",
    )

    entries = tuple(
        BundleEntry(
            arcname=arcname,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            kind=kind,
        )
        for arcname, (data, kind) in sorted(files_map.items())
    )

    manifest = BundleManifest(
        bundle_version=BUNDLE_VERSION,
        created_at=datetime.now(timezone.utc).isoformat(),
        rhinotape_version=__version__,
        cassette_count=len(bundled_cassettes),
        total_calls=total_calls,
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost, 8),
        scrubbed_pii=bool(redact_pii),
        entries=entries,
        signature=None,
    )
    if signing_key is not None:
        sig = sign_canonical_payload(manifest.canonical_bytes(), signing_key)
        manifest = replace(manifest, signature=sig)

    manifest_bytes = (json.dumps(manifest.to_dict(), indent=2) + "\n").encode("utf-8")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            with gzip.GzipFile(fileobj=tmp, mode="wb", mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode="w") as tf:
                    _add_bytes_to_tar(tf, "manifest.json", manifest_bytes)
                    for arcname, (data, _) in sorted(files_map.items()):
                        _add_bytes_to_tar(tf, arcname, data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return manifest


def _validate_tar_member_name(name: str) -> str:
    if not name or "\x00" in name or "\\" in name:
        raise CorruptCassetteError(f"Unsafe tar member name in bundle: {name!r}")
    if name.startswith("/") or (len(name) >= 2 and name[1] == ":"):
        raise CorruptCassetteError(f"Absolute path not permitted in bundle: {name!r}")
    posix = PurePosixPath(name)
    if ".." in posix.parts or posix.as_posix() in {"", ".", ".."}:
        raise CorruptCassetteError(f"Path traversal not permitted in bundle: {name!r}")
    return posix.as_posix()


def _read_and_validate_bundle(
    bundle_path: str | Path,
    *,
    signing_key: str | bytes | None = None,
) -> tuple[BundleManifest, dict[str, bytes]]:
    bpath = Path(bundle_path)
    if not bpath.exists() or not bpath.is_file():
        raise TapeNotFoundError(f"Bundle file not found: {bpath}")

    members_data: dict[str, bytes] = {}
    total_size = 0

    try:
        with tarfile.open(bpath, mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    raise CorruptCassetteError(
                        f"Unsafe non-regular file entry in bundle: {member.name!r}"
                    )
                arcname = _validate_tar_member_name(member.name)
                if arcname in members_data:
                    raise CorruptCassetteError(f"Duplicate tar entry in bundle: {arcname!r}")
                if member.size < 0 or member.size > MAX_BUNDLE_BYTES:
                    raise CorruptCassetteError(
                        f"Bundle member {arcname!r} exceeds size cap ({MAX_BUNDLE_BYTES} bytes)."
                    )
                total_size += member.size
                if total_size > MAX_BUNDLE_BYTES:
                    raise CorruptCassetteError(
                        f"Bundle exceeds uncompressed safety limit ({MAX_BUNDLE_BYTES} bytes)."
                    )
                extracted = tf.extractfile(member)
                if extracted is None:
                    raise CorruptCassetteError(f"Unable to read bundle member: {arcname!r}")
                raw = extracted.read(MAX_BUNDLE_BYTES + 1)
                if len(raw) != member.size:
                    raise CorruptCassetteError(
                        f"Size mismatch reading bundle member {arcname!r}: "
                        f"expected {member.size}, got {len(raw)}"
                    )
                members_data[arcname] = raw
    except (CorruptCassetteError, TapeError):
        raise
    except (tarfile.TarError, OSError, EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise CorruptCassetteError(f"Invalid repro bundle archive {bpath}: {exc}") from exc

    raw_manifest = members_data.pop("manifest.json", None)
    if raw_manifest is None:
        raise CorruptCassetteError(f"Bundle {bpath} is missing manifest.json.")

    def _reject_nonfinite(constant: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed in manifest.json")

    try:
        parsed = json.loads(raw_manifest.decode("utf-8"), parse_constant=_reject_nonfinite)
        if not isinstance(parsed, dict):
            raise TypeError("manifest.json must be a JSON object")
        manifest = BundleManifest.from_dict(parsed)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise CorruptCassetteError(f"Corrupt manifest.json in {bpath}: {exc}") from exc

    expected_names = {e.arcname for e in manifest.entries}
    if len(expected_names) != len(manifest.entries):
        raise CorruptCassetteError("Duplicate entries declared in manifest.json.")
    actual_names = set(members_data.keys())
    if expected_names != actual_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise CorruptCassetteError(
            f"Bundle archive contents do not match manifest (missing={missing}, extra={extra})."
        )

    for entry in manifest.entries:
        blob = members_data[entry.arcname]
        if len(blob) != entry.size_bytes:
            raise CorruptCassetteError(
                f"Manifest size mismatch for {entry.arcname!r}: "
                f"expected {entry.size_bytes}, got {len(blob)}"
            )
        digest = hashlib.sha256(blob).hexdigest()
        if digest != entry.sha256:
            raise CorruptCassetteError(
                f"SHA-256 integrity mismatch for {entry.arcname!r}: "
                f"expected {entry.sha256}, got {digest}"
            )

    if signing_key is not None:
        if not verify_canonical_signature(
            manifest.canonical_bytes(), manifest.signature, signing_key
        ):
            raise CorruptCassetteError("Bundle HMAC-SHA256 signature verification failed.")

    return manifest, members_data


def verify_bundle(
    bundle_path: str | Path,
    *,
    signing_key: str | bytes | None = None,
) -> BundleManifest:
    """Verify tar safety, SHA-256 digests, and optional HMAC signature of a repro bundle."""
    manifest, _ = _read_and_validate_bundle(bundle_path, signing_key=signing_key)
    return manifest


def extract_bundle(
    bundle_path: str | Path,
    dest_dir: str | Path,
    *,
    signing_key: str | bytes | None = None,
) -> BundleManifest:
    """Verify and safely extract a repro bundle into `dest_dir`."""
    manifest, members_data = _read_and_validate_bundle(bundle_path, signing_key=signing_key)
    root = Path(dest_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    for arcname, raw in members_data.items():
        clean = _validate_tar_member_name(arcname)
        target = (root / PurePosixPath(clean)).resolve()
        if target == root or not target.is_relative_to(root):
            raise CorruptCassetteError(f"Extraction path escapes destination: {arcname!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return manifest


def run_bundle_cli(
    subcommand: str,
    *,
    sources: Sequence[Path] = (),
    bundle_path: Path | None = None,
    output: Path | None = None,
    no_redact_pii: bool = False,
    no_html: bool = False,
    no_pytest: bool = False,
    signing_key: str | None = None,
    encryption_key: str | None = None,
    as_json: bool = False,
) -> int:
    """Execute `rhinotape bundle create|verify|extract` CLI subcommands."""
    if subcommand == "create":
        if output is None:
            raise ValueError("-o/--output is required for `bundle create`.")
        manifest = create_bundle(
            sources,
            output,
            redact_pii=not no_redact_pii,
            include_html_report=not no_html,
            include_pytest_repro=not no_pytest,
            signing_key=signing_key,
            encryption_key=encryption_key,
        )
        if as_json:
            print(json.dumps(manifest.to_dict(), indent=2))
        else:
            print(
                f"Created repro bundle {output} ({manifest.cassette_count} cassette(s), "
                f"{len(manifest.entries)} files, pii_scrubbed={manifest.scrubbed_pii})"
            )
        return 0

    if subcommand == "verify":
        if bundle_path is None:
            raise ValueError("Bundle path is required for `bundle verify`.")
        manifest = verify_bundle(bundle_path, signing_key=signing_key)
        if as_json:
            print(json.dumps(manifest.to_dict(), indent=2))
        else:
            sig_state = "signed" if manifest.signature else "unsigned"
            print(
                f"Verified {bundle_path} OK ({len(manifest.entries)} files, "
                f"{manifest.cassette_count} cassette(s), {sig_state})"
            )
        return 0

    if subcommand == "extract":
        if bundle_path is None or output is None:
            raise ValueError("Bundle path and -o/--output-dir are required for `bundle extract`.")
        manifest = extract_bundle(bundle_path, output, signing_key=signing_key)
        if as_json:
            print(json.dumps(manifest.to_dict(), indent=2))
        else:
            print(f"Extracted {len(manifest.entries)} verified files -> {output}")
        return 0

    raise ValueError(f"Unknown bundle subcommand: {subcommand!r}")
