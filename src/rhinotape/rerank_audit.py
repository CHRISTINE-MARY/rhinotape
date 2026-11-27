"""Cross-encoder reranker relevance, score margin, top_n, and rank-shift auditor."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "RerankAuditReport",
    "RerankIssue",
    "audit_rerank_calls",
    "render_rerank_markdown",
    "render_rerank_text",
]


@dataclass(frozen=True)
class RerankIssue:
    """Single cross-encoder reranker relevance, margin, pruning, or index integrity issue."""

    rule_id: str
    turn_index: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class RerankAuditReport:
    """Suite-wide two-stage reranker relevance, margin, and rank-shift telemetry report."""

    target: str
    rerank_calls: int
    avg_top1_score: float
    avg_rank_shift: float
    issues: tuple[RerankIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "rerank_calls": self.rerank_calls,
            "avg_top1_score": round(self.avg_top1_score, 6),
            "avg_rank_shift": round(self.avg_rank_shift, 4),
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _as_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _is_rerank_interaction(inter: Interaction) -> bool:
    url = inter.request.url.lower()
    if "/rerank" in url:
        return True
    req_b = inter.request.body
    resp_b = inter.response.body
    if isinstance(req_b, Mapping) and isinstance(resp_b, Mapping):
        if (
            "query" in req_b
            and "documents" in req_b
            and isinstance(resp_b.get("results"), Sequence)
        ):
            return True
    return False


def _canonical_doc(doc: Any) -> str:
    if isinstance(doc, str):
        return " ".join(doc.lower().split())
    return json.dumps(doc, sort_keys=True, ensure_ascii=False)


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Rerank audit target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def audit_rerank_calls(
    target: Cassette | Path | str,
    *,
    min_top_score: float = 0.25,
    min_margin: float = 0.03,
    encryption_key: str | bytes | None = None,
) -> RerankAuditReport:
    """Audit cross-encoder reranker relevance, margin, top_n pruning, and index validity."""
    ts_obj: object = min_top_score
    if (
        isinstance(ts_obj, bool)
        or not math.isfinite(min_top_score)
        or not (0.0 <= min_top_score <= 1.0)
    ):
        raise ValueError("min_top_score must be in [0.0, 1.0].")
    mm_obj: object = min_margin
    if isinstance(mm_obj, bool) or not math.isfinite(min_margin) or min_margin < 0.0:
        raise ValueError("min_margin must be finite and >= 0.0.")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    rerank_calls = 0
    top1_scores: list[float] = []
    rank_shifts: list[float] = []
    issues: list[RerankIssue] = []

    turn_idx = 0
    for cas in cassettes:
        for inter in cas.interactions:
            if not _is_rerank_interaction(inter):
                turn_idx += 1
                continue

            rerank_calls += 1
            req_b = inter.request.body if isinstance(inter.request.body, Mapping) else {}
            resp_b = inter.response.body if isinstance(inter.response.body, Mapping) else {}

            query = str(req_b.get("query") or "")
            raw_docs = req_b.get("documents")
            docs: Sequence[Any] = (
                raw_docs
                if isinstance(raw_docs, Sequence) and not isinstance(raw_docs, (str, bytes))
                else ()
            )

            if not query.strip():
                issues.append(
                    RerankIssue(
                        rule_id="RRK004",
                        turn_index=turn_idx,
                        detail="Rerank request submitted an empty query string.",
                    )
                )

            if docs:
                seen_docs: set[str] = set()
                dup_count = 0
                for d in docs:
                    key = _canonical_doc(d)
                    if key in seen_docs:
                        dup_count += 1
                    else:
                        seen_docs.add(key)
                if dup_count > 0:
                    issues.append(
                        RerankIssue(
                            rule_id="RRK004",
                            turn_index=turn_idx,
                            detail=(
                                f"Rerank request contains {dup_count} duplicate "
                                "candidate document(s)."
                            ),
                        )
                    )

                if len(docs) >= 10:
                    raw_top_n = (
                        req_b.get("top_n")
                        if req_b.get("top_n") is not None
                        else req_b.get("topN", req_b.get("top_k"))
                    )
                    top_n = (
                        int(raw_top_n)
                        if isinstance(raw_top_n, int) and not isinstance(raw_top_n, bool)
                        else None
                    )
                    if top_n is None or top_n >= len(docs):
                        issues.append(
                            RerankIssue(
                                rule_id="RRK003",
                                turn_index=turn_idx,
                                detail=(
                                    f"Rerank call has {len(docs)} candidate docs without "
                                    "constraining top_n < len(documents)."
                                ),
                            )
                        )

            raw_results = resp_b.get("results")
            if not isinstance(raw_results, Sequence) or isinstance(raw_results, (str, bytes)):
                raw_results = resp_b.get("data")
            results: Sequence[Any] = (
                raw_results
                if isinstance(raw_results, Sequence) and not isinstance(raw_results, (str, bytes))
                else ()
            )

            scores: list[float] = []
            oob_detected = False
            for pos, item in enumerate(results):
                if not isinstance(item, Mapping):
                    continue
                idx_val = item.get("index")
                orig_idx = (
                    int(idx_val)
                    if isinstance(idx_val, int) and not isinstance(idx_val, bool)
                    else None
                )
                if orig_idx is not None:
                    if orig_idx < 0 or (docs and orig_idx >= len(docs)):
                        oob_detected = True
                    else:
                        rank_shifts.append(float(abs(pos - orig_idx)))

                sc = _as_finite_float(item.get("relevance_score"))
                if sc is None:
                    sc = _as_finite_float(item.get("score"))
                if sc is not None:
                    scores.append(sc)

            if oob_detected:
                issues.append(
                    RerankIssue(
                        rule_id="RRK004",
                        turn_index=turn_idx,
                        detail="Rerank result returned an out-of-bounds document index.",
                    )
                )

            if scores:
                top1 = max(scores)
                top1_scores.append(top1)
                if top1 < min_top_score:
                    issues.append(
                        RerankIssue(
                            rule_id="RRK001",
                            turn_index=turn_idx,
                            detail=(
                                f"Top-1 rerank relevance score {top1:.4f} is below "
                                f"min_top_score={min_top_score:.4f}."
                            ),
                        )
                    )
                if len(scores) >= 3:
                    med = statistics.median(scores)
                    if (top1 - med) < min_margin:
                        issues.append(
                            RerankIssue(
                                rule_id="RRK002",
                                turn_index=turn_idx,
                                detail=(
                                    f"Flat rerank score distribution: top1-median="
                                    f"{top1 - med:.4f} < min_margin={min_margin:.4f}."
                                ),
                            )
                        )

            turn_idx += 1

    avg_top1 = (sum(top1_scores) / len(top1_scores)) if top1_scores else 0.0
    avg_shift = (sum(rank_shifts) / len(rank_shifts)) if rank_shifts else 0.0

    return RerankAuditReport(
        target=target_label,
        rerank_calls=rerank_calls,
        avg_top1_score=avg_top1,
        avg_rank_shift=avg_shift,
        issues=tuple(issues),
        passed=not issues,
    )


def render_rerank_text(report: RerankAuditReport) -> str:
    """Format RerankAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Cross-Encoder Rerank Audit: {status}",
        f"  Target         : {report.target}",
        f"  Rerank Calls   : {report.rerank_calls}",
        f"  Avg Top-1 Score: {report.avg_top1_score:.4f}",
        f"  Avg Rank Shift : {report.avg_rank_shift:.2f}",
        f"  Issues         : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(f"  - [{issue.rule_id}] turn {issue.turn_index}: {issue.detail}")
    return "\n".join(lines)


def render_rerank_markdown(report: RerankAuditReport) -> str:
    """Format RerankAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Cross-Encoder Rerank Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Rerank Calls**: {report.rerank_calls}",
        f"- **Average Top-1 Score**: `{report.avg_top1_score:.4f}`",
        f"- **Average Rank Shift**: `{report.avg_rank_shift:.2f}`",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Detail |",
                "| --- | ---: | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | {i.detail} |")
    return "\n".join(lines)


def run_rerank_audit_cli(
    target: Path,
    *,
    min_top_score: float = 0.25,
    min_margin: float = 0.03,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute cross-encoder reranker telemetry audit via CLI."""
    report = audit_rerank_calls(
        target,
        min_top_score=min_top_score,
        min_margin=min_margin,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_rerank_markdown(report)
    else:
        rendered = render_rerank_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
