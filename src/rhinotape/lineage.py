"""Cryptographic hash-chained cassette provenance and tamper-verification helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "LINEAGE_METADATA_KEY",
    "LineageHop",
    "LineageReport",
    "render_lineage_markdown",
    "render_lineage_text",
    "stamp_cassette_lineage",
    "verify_cassette_lineage",
]

LINEAGE_METADATA_KEY = "lineage"


@dataclass(frozen=True)
class LineageHop:
    """Immutable hash-chained provenance record for one cassette lifecycle event."""

    index: int
    action: str
    timestamp: str
    actor: str
    content_hash: str
    parent_content_hash: str | None = None
    parent_path: str | None = None
    git_sha: str | None = None
    note: str = ""
    prev_hop_digest: str | None = None
    hop_digest: str = ""

    def compute_digest(self) -> str:
        """Compute canonical SHA-256 hex digest over all hop fields except `hop_digest`."""
        payload = {
            "index": self.index,
            "action": self.action,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "content_hash": self.content_hash,
            "parent_content_hash": self.parent_content_hash,
            "parent_path": self.parent_path,
            "git_sha": self.git_sha,
            "note": self.note,
            "prev_hop_digest": self.prev_hop_digest,
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "content_hash": self.content_hash,
            "parent_content_hash": self.parent_content_hash,
            "parent_path": self.parent_path,
            "git_sha": self.git_sha,
            "note": self.note,
            "prev_hop_digest": self.prev_hop_digest,
            "hop_digest": self.hop_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LineageHop:
        raw_idx = data["index"]
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
            raise ValueError(f"Invalid hop index: {raw_idx!r}")
        action = str(data["action"]).strip()
        if not action:
            raise ValueError("Lineage hop action cannot be empty.")
        raw_parent_hash = data.get("parent_content_hash")
        raw_parent_path = data.get("parent_path")
        raw_git_sha = data.get("git_sha")
        raw_prev = data.get("prev_hop_digest")
        return cls(
            index=raw_idx,
            action=action,
            timestamp=str(data["timestamp"]),
            actor=str(data["actor"]),
            content_hash=str(data["content_hash"]),
            parent_content_hash=None if raw_parent_hash is None else str(raw_parent_hash),
            parent_path=None if raw_parent_path is None else str(raw_parent_path),
            git_sha=None if raw_git_sha is None else str(raw_git_sha),
            note=str(data.get("note", "")),
            prev_hop_digest=None if raw_prev is None else str(raw_prev),
            hop_digest=str(data.get("hop_digest", "")),
        )


@dataclass(frozen=True)
class LineageReport:
    """Verification report for a cassette's provenance chain and content binding."""

    target: str
    current_content_hash: str
    forked_from: dict[str, Any] | None
    hops: tuple[LineageHop, ...]
    chain_valid: bool
    issues: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "current_content_hash": self.current_content_hash,
            "forked_from": self.forked_from,
            "hop_count": len(self.hops),
            "chain_valid": self.chain_valid,
            "issues": list(self.issues),
            "hops": [h.to_dict() for h in self.hops],
        }


def _parse_hops_from_metadata(metadata: Mapping[str, Any]) -> tuple[list[LineageHop], str | None]:
    raw = metadata.get(LINEAGE_METADATA_KEY)
    if raw is None:
        return ([], None)
    if isinstance(raw, list):
        raw_hops = raw
    elif isinstance(raw, Mapping):
        candidate = raw.get("hops")
        if candidate is None:
            return ([], None)
        if not isinstance(candidate, list):
            return ([], "metadata['lineage']['hops'] must be a list.")
        raw_hops = candidate
    else:
        return ([], "metadata['lineage'] must be a mapping or list.")

    parsed: list[LineageHop] = []
    for pos, item in enumerate(raw_hops):
        if not isinstance(item, Mapping):
            return ([], f"Lineage hop #{pos} must be a mapping.")
        try:
            parsed.append(LineageHop.from_dict(item))
        except (KeyError, TypeError, ValueError) as exc:
            return ([], f"Malformed lineage hop #{pos}: {exc}")
    return (parsed, None)


def _validate_hop_chain(
    hops: list[LineageHop],
    current_content_hash: str,
    *,
    require_lineage: bool = False,
) -> list[str]:
    issues: list[str] = []
    if require_lineage and not hops:
        issues.append("Lineage metadata is required but no provenance hops were found.")
        return issues
    for idx, hop in enumerate(hops):
        if hop.index != idx:
            issues.append(f"Hop #{idx} has non-sequential index {hop.index}.")
        expected_digest = hop.compute_digest()
        if hop.hop_digest != expected_digest:
            issues.append(f"Hop #{idx} ({hop.action}) digest mismatch: metadata appears tampered.")
        expected_prev = None if idx == 0 else hops[idx - 1].hop_digest
        if hop.prev_hop_digest != expected_prev:
            issues.append(
                f"Hop #{idx} ({hop.action}) prev_hop_digest does not link to hop #{idx - 1}."
            )
    if hops and hops[-1].content_hash != current_content_hash:
        issues.append(
            "Latest lineage hop content_hash does not match current cassette interactions."
        )
    return issues


def stamp_cassette_lineage(
    cassette: Cassette,
    *,
    action: str = "record",
    actor: str = "rhinotape",
    parent: Cassette | None = None,
    git_sha: str | None = None,
    note: str = "",
    timestamp: str | None = None,
) -> Cassette:
    """Append a hash-chained provenance hop to `cassette` and return a new Cassette."""
    clean_action = action.strip()
    clean_actor = actor.strip()
    if not clean_action:
        raise ValueError("action must be a non-empty string.")
    if not clean_actor:
        raise ValueError("actor must be a non-empty string.")

    hops, parse_err = _parse_hops_from_metadata(cassette.metadata)
    if parse_err is not None:
        raise ValueError(f"Cannot stamp cassette with corrupt lineage: {parse_err}")

    for idx, hop in enumerate(hops):
        if hop.index != idx or hop.hop_digest != hop.compute_digest():
            raise ValueError(f"Existing lineage hop #{idx} failed integrity check.")
        expected_prev = None if idx == 0 else hops[idx - 1].hop_digest
        if hop.prev_hop_digest != expected_prev:
            raise ValueError(f"Existing lineage chain broken before hop #{idx}.")

    c_hash = cassette.content_hash()
    prev_digest = hops[-1].hop_digest if hops else None
    ts = timestamp or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    parent_hash = parent.content_hash() if parent is not None else None
    parent_path = str(parent.path) if parent is not None else None

    draft = LineageHop(
        index=len(hops),
        action=clean_action,
        timestamp=ts,
        actor=clean_actor,
        content_hash=c_hash,
        parent_content_hash=parent_hash,
        parent_path=parent_path,
        git_sha=git_sha,
        note=note,
        prev_hop_digest=prev_digest,
        hop_digest="",
    )
    final_hop = replace(draft, hop_digest=draft.compute_digest())
    updated_hops = [*hops, final_hop]

    new_meta = {k: copy.deepcopy(v) for k, v in cassette.metadata.items() if k != "signature"}
    new_meta[LINEAGE_METADATA_KEY] = {
        "schema_version": 1,
        "hops": [h.to_dict() for h in updated_hops],
    }
    return Cassette(
        path=cassette.path,
        interactions=list(cassette.interactions),
        recorded_at=cassette.recorded_at,
        metadata=new_meta,
    )


def verify_cassette_lineage(
    target: Cassette | Path | str,
    *,
    require_lineage: bool = False,
    encryption_key: str | None = None,
) -> LineageReport:
    """Verify integrity and content-hash binding of a cassette's provenance chain."""
    if isinstance(target, Cassette):
        cas = target
        label = str(target.path)
    else:
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette not found: {path}")
        cas = Cassette.load(path, encryption_key=encryption_key)
        label = str(path)

    current_hash = cas.content_hash()
    raw_forked = cas.metadata.get("forked_from")
    forked_from = dict(raw_forked) if isinstance(raw_forked, dict) else None

    hops, parse_err = _parse_hops_from_metadata(cas.metadata)
    if parse_err is not None:
        return LineageReport(
            target=label,
            current_content_hash=current_hash,
            forked_from=forked_from,
            hops=(),
            chain_valid=False,
            issues=(parse_err,),
        )

    issues = _validate_hop_chain(hops, current_hash, require_lineage=require_lineage)
    return LineageReport(
        target=label,
        current_content_hash=current_hash,
        forked_from=forked_from,
        hops=tuple(hops),
        chain_valid=len(issues) == 0,
        issues=tuple(issues),
    )


def render_lineage_text(report: LineageReport) -> str:
    """Render concise plain-text provenance inspection report."""
    status = "VALID" if report.chain_valid else "INVALID"
    lines = [
        f"Cassette Lineage [{status}]: {report.target}",
        f"Content SHA-256: {report.current_content_hash}",
        f"Hops: {len(report.hops)}",
    ]
    if report.forked_from:
        lines.append(f"Forked From: {report.forked_from}")
    for hop in report.hops:
        parent_info = f" parent={hop.parent_content_hash[:12]}" if hop.parent_content_hash else ""
        git_info = f" git={hop.git_sha}" if hop.git_sha else ""
        lines.append(
            f"  #{hop.index} [{hop.action}] by {hop.actor} @ {hop.timestamp} "
            f"content={hop.content_hash[:12]} digest={hop.hop_digest[:12]}"
            f"{parent_info}{git_info}"
        )
    if report.issues:
        lines.append("Issues:")
        for issue in report.issues:
            lines.append(f"  - {issue}")
    return "\n".join(lines) + "\n"


def render_lineage_markdown(report: LineageReport) -> str:
    """Render GFM Markdown provenance table and chain verification status."""
    status = "VALID" if report.chain_valid else "INVALID"
    lines = [
        f"## Cassette Lineage (`{report.target}`) — {status}",
        "",
        f"- **Current Content Hash:** `{report.current_content_hash}`",
        f"- **Hop Count:** {len(report.hops)}",
        "",
        "| # | Action | Actor | Timestamp | Content Hash | Hop Digest |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]
    for h in report.hops:
        lines.append(
            f"| {h.index} | {h.action} | {h.actor} | {h.timestamp} | "
            f"`{h.content_hash[:12]}` | `{h.hop_digest[:12]}` |"
        )
    if report.issues:
        lines.extend(["", "### Issues", ""])
        for issue in report.issues:
            lines.append(f"- {issue}")
    return "\n".join(lines) + "\n"


def run_lineage_cli(
    subcommand: str,
    target: Path,
    *,
    action: str = "record",
    actor: str = "rhinotape",
    parent: Path | None = None,
    git_sha: str | None = None,
    note: str = "",
    output: Path | None = None,
    require_lineage: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape lineage stamp|verify` CLI subcommands."""
    if subcommand == "stamp":
        if not target.exists():
            raise TapeNotFoundError(f"Cassette not found: {target}")
        cas = Cassette.load(target, encryption_key=encryption_key)
        parent_cas = Cassette.load(parent, encryption_key=encryption_key) if parent else None
        stamped = stamp_cassette_lineage(
            cas,
            action=action,
            actor=actor,
            parent=parent_cas,
            git_sha=git_sha,
            note=note,
        )
        dest = output if output is not None else target
        stamped = Cassette(
            path=dest,
            interactions=list(stamped.interactions),
            recorded_at=stamped.recorded_at,
            metadata=stamped.metadata,
        )
        stamped.save(encryption_key=encryption_key)
        if as_json:
            rep = verify_cassette_lineage(stamped)
            print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"Stamped hop #{len(stamped.metadata['lineage']['hops']) - 1} -> {dest}")
        return 0

    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Cassette target not found: {path}")
    if path.is_file():
        report = verify_cassette_lineage(
            path,
            require_lineage=require_lineage,
            encryption_key=encryption_key,
        )
        if as_json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        elif as_markdown:
            print(render_lineage_markdown(report), end="")
        else:
            print(render_lineage_text(report), end="")
        return 0 if report.chain_valid else 1

    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    reports = [
        verify_cassette_lineage(
            fpath,
            require_lineage=require_lineage,
            encryption_key=encryption_key,
        )
        for fpath in files
    ]
    all_valid = all(r.chain_valid for r in reports)
    if as_json:
        payload = {
            "target": str(path),
            "all_valid": all_valid,
            "cassettes": [r.to_dict() for r in reports],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif as_markdown:
        print("\n".join(render_lineage_markdown(r).rstrip() for r in reports))
    else:
        print("\n".join(render_lineage_text(r).rstrip() for r in reports))
    return 0 if all_valid else 1
