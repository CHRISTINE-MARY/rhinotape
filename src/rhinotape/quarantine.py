"""Flaky eval & replay test Beta-Binomial analyzer and expiring quarantine manifest."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from rhinotape.models import TapeNotFoundError

__all__ = [
    "FlakeCaseStats",
    "QuarantineEntry",
    "QuarantineReport",
    "analyze_run_flakiness",
    "build_quarantine_manifest",
    "render_quarantine_markdown",
    "render_quarantine_text",
]


@dataclass(frozen=True)
class FlakeCaseStats:
    """Pass/fail distribution and flakiness score across multiple test/eval runs."""

    case_id: str
    total_runs: int
    pass_count: int
    fail_count: int
    pass_rate: float
    flake_score: float
    status: str  # "stable_pass" | "flaky" | "consistent_fail"

    def to_dict(self) -> dict[str, Any]:
        """Serialize case stats to a JSON-compatible dict."""
        return {
            "case_id": self.case_id,
            "total_runs": self.total_runs,
            "pass_count": self.pass_count,
            "fail_count": self.fail_count,
            "pass_rate": round(self.pass_rate, 6),
            "flake_score": round(self.flake_score, 6),
            "status": self.status,
        }


@dataclass(frozen=True)
class QuarantineEntry:
    """Time-bounded CI quarantine exemption for a flaky test/eval case."""

    case_id: str
    reason: str
    added_at: str
    expires_at: str
    flake_score: float
    owner: str = "ci"

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry to a JSON-compatible dict."""
        return {
            "case_id": self.case_id,
            "reason": self.reason,
            "added_at": self.added_at,
            "expires_at": self.expires_at,
            "flake_score": round(self.flake_score, 4),
            "owner": self.owner,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuarantineEntry:
        """Construct QuarantineEntry from a manifest mapping."""
        raw_score: object = data.get("flake_score", 0.0)
        score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
        return cls(
            case_id=str(data["case_id"]),
            reason=str(data.get("reason") or "flaky across CI runs"),
            added_at=str(data.get("added_at") or ""),
            expires_at=str(data["expires_at"]),
            flake_score=score,
            owner=str(data.get("owner") or "ci"),
        )


@dataclass(frozen=True)
class QuarantineReport:
    """Aggregated run flakiness and quarantine policy compliance report."""

    total_cases: int
    stable_pass_count: int
    flaky_count: int
    consistent_fail_count: int
    expired_quarantine_cases: list[str]
    unquarantined_failures: list[str]
    cases: list[FlakeCaseStats]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize quarantine report to a JSON-compatible dict."""
        return {
            "total_cases": self.total_cases,
            "stable_pass_count": self.stable_pass_count,
            "flaky_count": self.flaky_count,
            "consistent_fail_count": self.consistent_fail_count,
            "expired_quarantine_cases": list(self.expired_quarantine_cases),
            "unquarantined_failures": list(self.unquarantined_failures),
            "cases": [c.to_dict() for c in self.cases],
            "passed": self.passed,
        }


def _parse_iso_date(raw: str | None) -> date:
    if raw is None:
        return datetime.now(timezone.utc).date()
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date {raw!r}; expected YYYY-MM-DD.") from exc


def _load_single_run(source: Mapping[str, Any] | Any) -> dict[str, bool]:
    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise TapeNotFoundError(f"Run artifact not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        stripped = raw_text.lstrip()
        if path.suffix.lower() == ".xml" or stripped.startswith("<"):
            try:
                root = ET.fromstring(raw_text)
            except ET.ParseError as exc:
                raise ValueError(f"Invalid JUnit XML in {path}: {exc}") from exc
            outcomes: dict[str, bool] = {}
            for tc in root.iter("testcase"):
                name = tc.attrib.get("name")
                if not name:
                    continue
                classname = tc.attrib.get("classname")
                case_id = f"{classname}::{name}" if classname else name
                has_err = tc.find("failure") is not None or tc.find("error") is not None
                # Preserve worst outcome if duplicate testcase name appears in one XML
                outcomes[case_id] = outcomes.get(case_id, True) and (not has_err)
            return outcomes
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON run file {path}: {exc}") from exc
        return _load_single_run(parsed)

    # Support rhinotape.eval_runner.EvalSuiteReport (.results) and generic .cases objects
    seq_attr = getattr(source, "results", None)
    if seq_attr is None:
        seq_attr = getattr(source, "cases", None)
    if seq_attr is not None and not isinstance(source, Mapping):
        outcomes = {}
        for case_obj in seq_attr:
            cid = str(getattr(case_obj, "name", getattr(case_obj, "case_id", "")))
            if cid:
                outcomes[cid] = bool(getattr(case_obj, "passed", False))
        return outcomes

    if isinstance(source, Mapping):
        if isinstance(source.get("cases"), list):
            outcomes = {}
            for entry in source["cases"]:
                if isinstance(entry, Mapping):
                    cid = str(entry.get("name") or entry.get("case_id") or "")
                    if cid:
                        outcomes[cid] = bool(entry.get("passed", False))
            return outcomes
        if isinstance(source.get("results"), Mapping):
            return {str(k): bool(v) for k, v in source["results"].items()}
        return {str(k): bool(v) for k, v in source.items()}

    raise TypeError(f"Unsupported run input type: {type(source).__name__}")


def _load_manifest_entries(
    quarantine_manifest: Mapping[str, Any] | Path | str | None,
) -> list[QuarantineEntry]:
    if quarantine_manifest is None:
        return []
    if isinstance(quarantine_manifest, (Path, str)):
        path = Path(quarantine_manifest)
        if not path.exists() or not path.is_file():
            raise TapeNotFoundError(f"Quarantine manifest not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        return _load_manifest_entries(payload)
    raw_entries = quarantine_manifest.get("entries", [])
    if not isinstance(raw_entries, list):
        raise ValueError("Quarantine manifest 'entries' must be a list.")
    return [QuarantineEntry.from_dict(item) for item in raw_entries if isinstance(item, Mapping)]


def analyze_run_flakiness(
    runs: Sequence[Mapping[str, Any] | Any],
    *,
    quarantine_manifest: Mapping[str, Any] | Path | str | None = None,
    reference_date: str | None = None,
    fail_on_unquarantined_flaky: bool = True,
    fail_on_expired: bool = True,
    warn_only: bool = False,
) -> QuarantineReport:
    """Analyze multi-run pass/fail sequences and enforce expiring quarantine manifests."""
    if not runs:
        raise ValueError("analyze_run_flakiness requires at least one run result.")

    ref_date = _parse_iso_date(reference_date)
    entries = _load_manifest_entries(quarantine_manifest)

    active_quarantined: set[str] = set()
    expired_cases: list[str] = []
    for entry in entries:
        exp_d = _parse_iso_date(entry.expires_at)
        if exp_d < ref_date:
            if entry.case_id not in expired_cases:
                expired_cases.append(entry.case_id)
        else:
            active_quarantined.add(entry.case_id)

    case_history: dict[str, list[bool]] = defaultdict(list)
    for run in runs:
        outcomes = _load_single_run(run)
        for cid, passed in outcomes.items():
            case_history[cid].append(bool(passed))

    stats_list: list[FlakeCaseStats] = []
    stable_cnt = 0
    flaky_cnt = 0
    fail_cnt = 0
    unquarantined: list[str] = []

    for cid in sorted(case_history):
        hist = case_history[cid]
        total = len(hist)
        passes = sum(1 for ok in hist if ok)
        fails = total - passes
        p_rate = passes / total if total > 0 else 0.0
        flake_score = 4.0 * p_rate * (1.0 - p_rate)

        if fails == 0:
            status = "stable_pass"
            stable_cnt += 1
        elif passes == 0:
            status = "consistent_fail"
            fail_cnt += 1
            if cid not in active_quarantined:
                unquarantined.append(cid)
        else:
            status = "flaky"
            flaky_cnt += 1
            if fail_on_unquarantined_flaky and cid not in active_quarantined:
                unquarantined.append(cid)

        stats_list.append(
            FlakeCaseStats(
                case_id=cid,
                total_runs=total,
                pass_count=passes,
                fail_count=fails,
                pass_rate=p_rate,
                flake_score=flake_score,
                status=status,
            )
        )

    passed_gate = (
        True if warn_only else (not unquarantined and (not fail_on_expired or not expired_cases))
    )
    return QuarantineReport(
        total_cases=len(stats_list),
        stable_pass_count=stable_cnt,
        flaky_count=flaky_cnt,
        consistent_fail_count=fail_cnt,
        expired_quarantine_cases=sorted(expired_cases),
        unquarantined_failures=sorted(unquarantined),
        cases=stats_list,
        passed=passed_gate,
    )


def build_quarantine_manifest(
    report: QuarantineReport,
    *,
    ttl_days: int = 14,
    base_date: str | None = None,
    owner: str = "ci",
) -> dict[str, Any]:
    """Generate a time-bounded quarantine manifest JSON payload for flaky cases."""
    ttl_obj: object = ttl_days
    if isinstance(ttl_obj, bool) or not isinstance(ttl_obj, int) or ttl_obj < 1:
        raise ValueError("ttl_days must be an integer >= 1.")

    start_d = _parse_iso_date(base_date)
    expiry_d = start_d + timedelta(days=ttl_obj)
    entries = [
        QuarantineEntry(
            case_id=c.case_id,
            reason=f"flaky across {c.total_runs} runs ({c.pass_count} pass, {c.fail_count} fail)",
            added_at=start_d.isoformat(),
            expires_at=expiry_d.isoformat(),
            flake_score=c.flake_score,
            owner=owner,
        ).to_dict()
        for c in report.cases
        if c.status == "flaky"
    ]
    return {
        "schema_version": 1,
        "generated_at": start_d.isoformat(),
        "ttl_days": ttl_obj,
        "entries": entries,
    }


def render_quarantine_text(report: QuarantineReport) -> str:
    """Format QuarantineReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    expired_s = ", ".join(report.expired_quarantine_cases) or "none"
    unquar_s = ", ".join(report.unquarantined_failures) or "none"
    lines = [
        f"Flaky Eval / Quarantine Report: {status}",
        f"  Cases Analyzed (Pass/Flaky/Fail): {report.total_cases} "
        f"({report.stable_pass_count}/{report.flaky_count}/{report.consistent_fail_count})",
        f"  Expired Quarantine Entries      : {expired_s}",
        f"  Unquarantined Failures          : {unquar_s}",
    ]
    for c in report.cases:
        if c.status != "stable_pass":
            lines.append(
                f"  - {c.case_id} [{c.status}]: pass_rate={c.pass_rate:.2f} "
                f"flake_score={c.flake_score:.3f} ({c.pass_count}/{c.total_runs})"
            )
    return "\n".join(lines)


def render_quarantine_markdown(report: QuarantineReport) -> str:
    """Format QuarantineReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Flaky Eval / Quarantine Report: `{status}`",
        "",
        f"- **Stable / Flaky / Failing**: "
        f"{report.stable_pass_count} / {report.flaky_count} / {report.consistent_fail_count}",
        f"- **Expired Quarantines**: {len(report.expired_quarantine_cases)}",
        f"- **Unquarantined Failures**: {len(report.unquarantined_failures)}",
    ]
    non_stable = [c for c in report.cases if c.status != "stable_pass"]
    if non_stable:
        lines.extend(
            [
                "",
                "| Case | Status | Pass Rate | Flake Score | Passes/Runs |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for c in non_stable:
            lines.append(
                f"| `{c.case_id}` | `{c.status}` | {c.pass_rate * 100.0:.1f}% | "
                f"{c.flake_score:.3f} | {c.pass_count}/{c.total_runs} |"
            )
    return "\n".join(lines)


def run_quarantine_cli(
    runs: Sequence[Path],
    *,
    manifest: Path | None = None,
    write_manifest: Path | None = None,
    ttl_days: int = 14,
    reference_date: str | None = None,
    allow_flaky: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
) -> int:
    """Execute flaky eval analysis and expiring quarantine enforcement via CLI."""
    if not runs:
        raise ValueError("At least one --run PATH argument is required.")

    report = analyze_run_flakiness(
        list(runs),
        quarantine_manifest=manifest,
        reference_date=reference_date,
        fail_on_unquarantined_flaky=not allow_flaky,
        warn_only=warn_only,
    )

    if write_manifest is not None:
        manifest_payload = build_quarantine_manifest(
            report, ttl_days=ttl_days, base_date=reference_date
        )
        write_manifest.parent.mkdir(parents=True, exist_ok=True)
        write_manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_quarantine_markdown(report)
    else:
        rendered = render_quarantine_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
