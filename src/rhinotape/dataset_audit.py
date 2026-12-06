"""SFT / DPO fine-tuning dataset hygiene, role-alternation, and contamination auditor."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, is_cassette_file, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "DatasetAuditIssue",
    "DatasetAuditReport",
    "audit_dataset_hygiene",
    "render_dataset_audit_markdown",
    "render_dataset_audit_text",
]

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class DatasetAuditIssue:
    """Single SFT role/echo/conflict, DPO bias/degenerate, or contamination issue."""

    record_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "record_index": self.record_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DatasetAuditReport:
    """Aggregated SFT and DPO fine-tuning dataset quality & contamination report."""

    records_checked: int
    sft_records: int
    dpo_records: int
    contaminated_count: int
    chosen_longer_ratio: float | None
    issues: list[DatasetAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize dataset audit report to a JSON-compatible dict."""
        return {
            "records_checked": self.records_checked,
            "sft_records": self.sft_records,
            "dpo_records": self.dpo_records,
            "contaminated_count": self.contaminated_count,
            "chosen_longer_ratio": (
                None if self.chosen_longer_ratio is None else round(self.chosen_longer_ratio, 4)
            ),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _norm_text(text: str) -> str:
    return " ".join(text.lower().split())


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _ngrams_8(text: str) -> set[tuple[str, ...]]:
    toks = _words(text)
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def _extract_content_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, Mapping):
                txt = item.get("text") or item.get("content") or item.get("value")
                if isinstance(txt, str):
                    parts.append(txt)
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(parts)
    if isinstance(val, Mapping):
        txt = val.get("text") or val.get("content")
        return str(txt) if isinstance(txt, str) else ""
    return ""


def _normalize_role(raw_role: Any) -> str:
    role = str(raw_role or "").strip().lower()
    if role in {"human", "user"}:
        return "user"
    if role in {"gpt", "model", "assistant"}:
        return "assistant"
    if role in {"system", "developer"}:
        return role
    if role in {"tool", "function"}:
        return "tool"
    return role or "unknown"


def _normalize_record(obj: Mapping[str, Any]) -> tuple[str, Any]:
    """Classify a raw JSON dict into ('dpo', payload) or ('sft', normalized_messages)."""
    if "chosen" in obj and "rejected" in obj:
        prompt_s = _extract_content_str(obj.get("prompt") or "")
        chosen_s = _extract_content_str(obj.get("chosen"))
        rejected_s = _extract_content_str(obj.get("rejected"))
        return "dpo", {"prompt": prompt_s, "chosen": chosen_s, "rejected": rejected_s}

    raw_msgs = obj.get("messages")
    if isinstance(raw_msgs, list):
        norm: list[dict[str, Any]] = []
        for m in raw_msgs:
            if not isinstance(m, Mapping):
                continue
            tcs = m.get("tool_calls")
            norm.append(
                {
                    "role": _normalize_role(m.get("role")),
                    "text": _extract_content_str(m.get("content")),
                    "has_tool_calls": isinstance(tcs, list) and len(tcs) > 0,
                }
            )
        return "sft", norm

    raw_convs = obj.get("conversations")
    if isinstance(raw_convs, list):
        norm = [
            {
                "role": _normalize_role(c.get("from") or c.get("role")),
                "text": _extract_content_str(c.get("value") or c.get("content")),
                "has_tool_calls": False,
            }
            for c in raw_convs
            if isinstance(c, Mapping)
        ]
        return "sft", norm

    if "instruction" in obj or "output" in obj:
        msgs: list[dict[str, Any]] = []
        if isinstance(obj.get("system"), str) and str(obj["system"]).strip():
            msgs.append({"role": "system", "text": str(obj["system"]), "has_tool_calls": False})
        instr = str(obj.get("instruction") or "")
        inp = str(obj.get("input") or "")
        user_txt = f"{instr}\n{inp}".strip() if inp.strip() else instr
        msgs.append({"role": "user", "text": user_txt, "has_tool_calls": False})
        msgs.append(
            {
                "role": "assistant",
                "text": str(obj.get("output") or ""),
                "has_tool_calls": False,
            }
        )
        return "sft", msgs

    return "sft", []


def _cassette_to_records(cas: Cassette) -> list[tuple[str, Any]]:
    records: list[tuple[str, Any]] = []
    for inter in cas.interactions:
        summary = inter.llm
        body = inter.request.body if isinstance(inter.request.body, Mapping) else {}
        msgs: list[dict[str, Any]] = []
        raw_msgs = body.get("messages")
        if isinstance(raw_msgs, list):
            for m in raw_msgs:
                if not isinstance(m, Mapping):
                    continue
                tcs = m.get("tool_calls")
                msgs.append(
                    {
                        "role": _normalize_role(m.get("role")),
                        "text": _extract_content_str(m.get("content")),
                        "has_tool_calls": isinstance(tcs, list) and len(tcs) > 0,
                    }
                )
        elif isinstance(body.get("prompt"), str):
            msgs.append({"role": "user", "text": str(body["prompt"]), "has_tool_calls": False})
        if summary.text or summary.tool_calls:
            msgs.append(
                {
                    "role": "assistant",
                    "text": summary.text or "",
                    "has_tool_calls": bool(summary.tool_calls),
                }
            )
        if msgs:
            records.append(("sft", msgs))
    return records


def _load_dataset_records(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[tuple[str, Any]]:
    if isinstance(target, Cassette):
        return _cassette_to_records(target)
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Dataset audit target not found: {path}")

    records: list[tuple[str, Any]] = []
    files: list[Path]
    if path.is_file():
        files = [path]
    else:
        jsonl_files = sorted(path.rglob("*.jsonl"))
        tape_files = iter_cassette_files(path)
        files = sorted(set(jsonl_files) | set(tape_files))
        if not files:
            raise TapeNotFoundError(f"No .jsonl or cassette files found under {path}")

    for fp in files:
        if is_cassette_file(fp):
            cas = Cassette.load(fp, encryption_key=encryption_key)
            records.extend(_cassette_to_records(cas))
            continue
        for line_no, raw_line in enumerate(fp.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                loaded = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"Invalid JSONL at {fp}:{line_no}: {exc}") from exc
            if isinstance(loaded, Mapping):
                records.append(_normalize_record(loaded))
    return records


def _extract_sft_prompt_target(msgs: list[dict[str, Any]]) -> tuple[str, str]:
    target = ""
    prompt = ""
    for idx in range(len(msgs) - 1, -1, -1):
        if msgs[idx]["role"] == "assistant" and not target:
            target = msgs[idx]["text"]
            for j in range(idx - 1, -1, -1):
                if msgs[j]["role"] == "user":
                    prompt = msgs[j]["text"]
                    break
            break
    return prompt, target


def audit_dataset_hygiene(
    target: Cassette | Path | str,
    *,
    eval_target: Cassette | Path | str | None = None,
    max_length_bias_ratio: float = 0.85,
    min_dpo_pairs_for_bias: int = 4,
    strict_contamination: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> DatasetAuditReport:
    """Audit SFT & DPO JSONL/cassette datasets for role errors, conflicts, bias, and leakage."""
    if (
        isinstance(max_length_bias_ratio, bool)
        or not math.isfinite(max_length_bias_ratio)
        or max_length_bias_ratio <= 0.0
        or max_length_bias_ratio > 1.0
    ):
        raise ValueError("max_length_bias_ratio must be a finite float in (0.0, 1.0]")
    if isinstance(min_dpo_pairs_for_bias, bool) or min_dpo_pairs_for_bias < 1:
        raise ValueError("min_dpo_pairs_for_bias must be an integer >= 1")

    records = _load_dataset_records(target, encryption_key=encryption_key)
    eval_prompts: set[str] = set()
    eval_8grams: set[tuple[str, ...]] = set()
    if eval_target is not None:
        for ekind, epayload in _load_dataset_records(eval_target, encryption_key=encryption_key):
            ep_str = ""
            if ekind == "dpo":
                ep_str = str(epayload.get("prompt") or "")
            else:
                ep_str, _ = _extract_sft_prompt_target(epayload)
            norm_e = _norm_text(ep_str)
            if norm_e:
                eval_prompts.add(norm_e)
                eval_8grams.update(_ngrams_8(ep_str))

    issues: list[DatasetAuditIssue] = []
    sft_records = 0
    dpo_records = 0
    contaminated_count = 0
    chosen_longer = 0
    prompt_targets: dict[str, set[str]] = {}

    for rec_idx, (kind, payload) in enumerate(records):
        if kind == "dpo":
            dpo_records += 1
            prompt_s = str(payload["prompt"])
            chosen_s = str(payload["chosen"])
            rejected_s = str(payload["rejected"])

            # DSA003: Degenerate DPO pair
            if not chosen_s.strip() or not rejected_s.strip():
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA003",
                        severity="error",
                        detail="DPO record has empty chosen or rejected completion.",
                    )
                )
            elif _norm_text(chosen_s) == _norm_text(rejected_s):
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA003",
                        severity="error",
                        detail="DPO record has identical chosen and rejected completions.",
                    )
                )
            if len(chosen_s.strip()) > len(rejected_s.strip()):
                chosen_longer += 1

            # DSA004: Benchmark contamination
            if eval_target is not None and prompt_s.strip():
                norm_p = _norm_text(prompt_s)
                if norm_p in eval_prompts or (
                    bool(eval_8grams) and not eval_8grams.isdisjoint(_ngrams_8(prompt_s))
                ):
                    contaminated_count += 1
                    issues.append(
                        DatasetAuditIssue(
                            record_index=rec_idx,
                            rule_id="DSA004",
                            severity="error" if strict_contamination else "warning",
                            detail="Eval benchmark contamination detected in DPO training prompt.",
                        )
                    )
            continue

        # SFT validation
        sft_records += 1
        msgs: list[dict[str, Any]] = payload
        if not msgs:
            issues.append(
                DatasetAuditIssue(
                    record_index=rec_idx,
                    rule_id="DSA001",
                    severity="error",
                    detail="SFT record contains zero conversation messages.",
                )
            )
            continue

        # DSA001: Role alternation, terminal assistant, non-empty completion, orphaned tool
        last_msg = msgs[-1]
        if last_msg["role"] != "assistant":
            issues.append(
                DatasetAuditIssue(
                    record_index=rec_idx,
                    rule_id="DSA001",
                    severity="error",
                    detail=(
                        f"SFT conversation ends with role {last_msg['role']!r}, not 'assistant'."
                    ),
                )
            )
        elif not last_msg["text"].strip() and not last_msg["has_tool_calls"]:
            issues.append(
                DatasetAuditIssue(
                    record_index=rec_idx,
                    rule_id="DSA001",
                    severity="error",
                    detail="Final assistant completion is empty with no tool_calls.",
                )
            )

        conv_msgs = [m for m in msgs if m["role"] not in {"system", "developer"}]
        prev_role = ""
        prev_had_tools = False
        for m in conv_msgs:
            role = m["role"]
            if role == "user" and prev_role == "user":
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA001",
                        severity="error",
                        detail="Consecutive 'user' messages without assistant response.",
                    )
                )
                break
            if role == "assistant" and prev_role == "assistant" and not prev_had_tools:
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA001",
                        severity="error",
                        detail="Consecutive text-only 'assistant' turns violate role alternation.",
                    )
                )
                break
            if role == "tool" and not (
                (prev_role == "assistant" and prev_had_tools) or prev_role == "tool"
            ):
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA001",
                        severity="error",
                        detail="Orphaned 'tool' message not preceded by assistant tool_calls.",
                    )
                )
                break
            prev_role = role
            if role == "assistant":
                prev_had_tools = bool(m["has_tool_calls"])

        # DSA002: Prompt echo and conflicting duplicate supervision targets
        prompt_s, target_s = _extract_sft_prompt_target(msgs)
        norm_p = _norm_text(prompt_s)
        norm_t = _norm_text(target_s)
        len_p, len_t = len(norm_p), len(norm_t)
        if len_p >= 20 and len_t >= 20 and (2.0 * min(len_p, len_t)) / (len_p + len_t) >= 0.90:
            sm = SequenceMatcher(None, norm_p, norm_t)
            if sm.quick_ratio() >= 0.90 and sm.ratio() >= 0.90:
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA002",
                        severity="error",
                        detail="Assistant target echoes >= 90% of user prompt verbatim.",
                    )
                )
        if norm_p and norm_t:
            bucket = prompt_targets.setdefault(norm_p, set())
            if bucket and norm_t not in bucket:
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA002",
                        severity="error",
                        detail="Duplicate prompt has conflicting distinct assistant targets.",
                    )
                )
            bucket.add(norm_t)

        # DSA004: Benchmark contamination
        if eval_target is not None and norm_p:
            if norm_p in eval_prompts or (
                bool(eval_8grams) and not eval_8grams.isdisjoint(_ngrams_8(prompt_s))
            ):
                contaminated_count += 1
                issues.append(
                    DatasetAuditIssue(
                        record_index=rec_idx,
                        rule_id="DSA004",
                        severity="error" if strict_contamination else "warning",
                        detail="Eval benchmark contamination detected in SFT training prompt.",
                    )
                )

    chosen_longer_ratio: float | None = None
    if dpo_records > 0:
        chosen_longer_ratio = chosen_longer / dpo_records
        if dpo_records >= min_dpo_pairs_for_bias and chosen_longer_ratio > max_length_bias_ratio:
            issues.append(
                DatasetAuditIssue(
                    record_index=0,
                    rule_id="DSA003",
                    severity="error",
                    detail=(
                        f"DPO chosen>rejected verbosity skew {chosen_longer_ratio * 100:.1f}% "
                        f"exceeds max_length_bias_ratio ({max_length_bias_ratio * 100:.0f}%)."
                    ),
                )
            )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return DatasetAuditReport(
        records_checked=len(records),
        sft_records=sft_records,
        dpo_records=dpo_records,
        contaminated_count=contaminated_count,
        chosen_longer_ratio=chosen_longer_ratio,
        issues=issues,
        passed=passed,
    )


def render_dataset_audit_text(report: DatasetAuditReport) -> str:
    """Format DatasetAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    bias_str = (
        "n/a" if report.chosen_longer_ratio is None else f"{report.chosen_longer_ratio * 100:.1f}%"
    )
    lines = [
        f"Fine-Tuning SFT/DPO Dataset Hygiene Audit: {status}",
        f"  Records Checked     : {report.records_checked} "
        f"(sft={report.sft_records}, dpo={report.dpo_records})",
        f"  Contaminated Rows   : {report.contaminated_count}",
        f"  DPO Chosen>Rejected : {bias_str}",
        f"  Issues Found        : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] record #{issue.record_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_dataset_audit_markdown(report: DatasetAuditReport) -> str:
    """Format DatasetAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    bias_str = (
        "n/a" if report.chosen_longer_ratio is None else f"{report.chosen_longer_ratio * 100:.1f}%"
    )
    lines = [
        f"## Fine-Tuning SFT/DPO Dataset Hygiene Audit: `{status}`",
        "",
        f"- **Records Checked**: {report.records_checked} "
        f"(`sft`: {report.sft_records}, `dpo`: {report.dpo_records})",
        f"- **Contaminated Rows**: {report.contaminated_count}",
        f"- **DPO Chosen>Rejected Ratio**: {bias_str}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Record | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.record_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_dataset_audit_cli(
    target: Path,
    *,
    eval_target: Path | None = None,
    max_length_bias_ratio: float = 0.85,
    strict_contamination: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run SFT/DPO fine-tuning dataset hygiene audit via CLI."""
    try:
        report = audit_dataset_hygiene(
            target,
            eval_target=eval_target,
            max_length_bias_ratio=max_length_bias_ratio,
            strict_contamination=strict_contamination,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_dataset_audit_markdown(report)
    else:
        rendered = render_dataset_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
