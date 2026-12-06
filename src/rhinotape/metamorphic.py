"""Metamorphic testing perturbation generator and invariance relation verifier."""

from __future__ import annotations

import copy
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, RecordedRequest, TapeNotFoundError
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "MetamorphicCaseResult",
    "MetamorphicSuiteReport",
    "PERTURBATION_TRANSFORMS",
    "generate_metamorphic_cassette",
    "render_metamorphic_markdown",
    "render_metamorphic_text",
    "verify_metamorphic_relation",
]

PERTURBATION_TRANSFORMS: tuple[str, ...] = (
    "whitespace_jitter",
    "polite_prefix",
    "tool_schema_shuffle",
    "json_key_reorder",
    "system_paraphrase_wrap",
)
_WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class MetamorphicCaseResult:
    """Invariance verification outcome for a single aligned baseline/candidate pair."""

    turn_index: int
    passed: bool
    text_jaccard: float
    broken_relations: list[str]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-turn metamorphic result to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "passed": self.passed,
            "text_jaccard": round(self.text_jaccard, 6),
            "broken_relations": list(self.broken_relations),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MetamorphicSuiteReport:
    """Aggregated metamorphic relation verification report."""

    transform: str
    turns_compared: int
    passed_turns: int
    mean_text_jaccard: float
    relations_checked: list[str]
    cases: list[MetamorphicCaseResult]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize metamorphic report to a JSON-compatible dict."""
        return {
            "transform": self.transform,
            "turns_compared": self.turns_compared,
            "passed_turns": self.passed_turns,
            "mean_text_jaccard": round(self.mean_text_jaccard, 6),
            "relations_checked": list(self.relations_checked),
            "cases": [c.to_dict() for c in self.cases],
            "passed": self.passed,
        }


def _reorder_dict_keys_reverse(obj: Any) -> Any:
    if isinstance(obj, dict):
        keys = list(obj.keys())
        keys.reverse()
        return {k: _reorder_dict_keys_reverse(obj[k]) for k in keys}
    if isinstance(obj, list):
        return [_reorder_dict_keys_reverse(item) for item in obj]
    return obj


def _cow_mutate_last_user_text(body: dict[str, Any], fn: Any) -> dict[str, Any]:
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m_idx in range(len(msgs) - 1, -1, -1):
            msg = msgs[m_idx]
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    new_msgs = list(msgs)
                    new_msgs[m_idx] = {**msg, "content": fn(content)}
                    return {**body, "messages": new_msgs}
                if isinstance(content, list):
                    for p_idx in range(len(content) - 1, -1, -1):
                        part = content[p_idx]
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            new_parts = list(content)
                            new_parts[p_idx] = {**part, "text": fn(part["text"])}
                            new_msgs = list(msgs)
                            new_msgs[m_idx] = {**msg, "content": new_parts}
                            return {**body, "messages": new_msgs}
    contents = body.get("contents")
    if isinstance(contents, list):
        for c_idx in range(len(contents) - 1, -1, -1):
            entry = contents[c_idx]
            if isinstance(entry, dict) and entry.get("role", "user") == "user":
                parts = entry.get("parts")
                if isinstance(parts, list):
                    for p_idx, part in enumerate(parts):
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            new_parts = list(parts)
                            new_parts[p_idx] = {**part, "text": fn(part["text"])}
                            new_contents = list(contents)
                            new_contents[c_idx] = {**entry, "parts": new_parts}
                            return {**body, "contents": new_contents}
    for key in ("input", "prompt"):
        if isinstance(body.get(key), str):
            return {**body, key: fn(body[key])}
    return dict(body)


def generate_metamorphic_cassette(
    cassette: Cassette,
    transform: str,
    *,
    seed: int = 42,
) -> Cassette:
    """Create a semantics-preserving perturbed Cassette for metamorphic invariance testing."""
    norm = transform.strip().lower()
    if norm not in PERTURBATION_TRANSFORMS:
        valid = ", ".join(PERTURBATION_TRANSFORMS)
        raise ValueError(f"Unknown transform {transform!r}; expected one of: {valid}.")
    seed_obj: object = seed
    if isinstance(seed_obj, bool) or not isinstance(seed_obj, int):
        raise ValueError(f"seed must be an int, got {seed!r}.")

    rng = random.Random(seed_obj)
    new_interactions: list[Interaction] = []

    for inter in cassette.interactions:
        req = inter.request
        body = req.body
        if not isinstance(body, dict):
            new_interactions.append(inter)
            continue

        if norm == "whitespace_jitter":
            new_body = _cow_mutate_last_user_text(body, lambda s: f"{s}  ".replace(" ", "  ", 1))
        elif norm == "polite_prefix":
            new_body = _cow_mutate_last_user_text(
                body,
                lambda s, p="Please answer accurately: ": s if s.startswith(p) else f"{p}{s}",
            )
        elif norm == "tool_schema_shuffle":
            tools = body.get("tools")
            if isinstance(tools, list) and len(tools) > 1:
                shuffled = list(tools)
                rng.shuffle(shuffled)
                if shuffled == tools:
                    shuffled[0], shuffled[-1] = shuffled[-1], shuffled[0]
                new_body = {**body, "tools": shuffled}
            else:
                new_body = dict(body)
        elif norm == "json_key_reorder":
            new_body = _reorder_dict_keys_reverse(body)
        else:
            top_sys = body.get("system")
            if isinstance(top_sys, str):
                new_body = {
                    **body,
                    "system": f"[Instruction Block]\n{top_sys}\n[/Instruction Block]",
                }
            elif isinstance(body.get("messages"), list):
                orig_msgs = body["messages"]
                new_msgs = list(orig_msgs)
                wrapped = False
                for m_idx, msg in enumerate(orig_msgs):
                    if isinstance(msg, dict) and msg.get("role") in {"system", "developer"}:
                        if isinstance(msg.get("content"), str):
                            new_msgs[m_idx] = {
                                **msg,
                                "content": (
                                    f"[Instruction Block]\n{msg['content']}\n[/Instruction Block]"
                                ),
                            }
                            wrapped = True
                            break
                if not wrapped:
                    msg_content = "[Instruction Block]\nAnswer accurately.\n[/Instruction Block]"
                    new_msgs.insert(0, {"role": "system", "content": msg_content})
                new_body = {**body, "messages": new_msgs}
            else:
                new_body = dict(body)

        new_fp = (
            req.fingerprint
            if norm == "json_key_reorder"
            else fingerprint_request(req.method, req.url, new_body, headers=req.headers)
        )
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=new_body,
            fingerprint=new_fp,
            body_encoding=req.body_encoding,
        )
        new_interactions.append(
            Interaction(
                request=new_req,
                response=inter.response,
                latency_ms=inter.latency_ms,
                llm=inter.llm,
            )
        )

    meta = copy.deepcopy(cassette.metadata)
    meta["metamorphic_transform"] = norm
    meta["metamorphic_seed"] = seed_obj
    return Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=meta,
    )


def _coerce_cassette(
    source: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> Cassette:
    if isinstance(source, Cassette):
        return source
    path = Path(source)
    if not path.exists() or not path.is_file():
        raise TapeNotFoundError(f"Cassette file not found: {path}")
    return Cassette.load(path, encryption_key=encryption_key)


def _word_jaccard(left: str, right: str) -> float:
    toks_l = set(_WORD_RE.findall(left.lower()))
    toks_r = set(_WORD_RE.findall(right.lower()))
    if not toks_l and not toks_r:
        return 1.0
    if not toks_l or not toks_r:
        return 0.0
    inter = len(toks_l & toks_r)
    return inter / (len(toks_l) + len(toks_r) - inter)


def _try_parse_json_dict(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def verify_metamorphic_relation(
    baseline: Cassette | Path | str,
    candidate: Cassette | Path | str,
    *,
    check_tool_names: bool = True,
    check_tool_args: bool = False,
    check_json_keys: bool = True,
    check_status_codes: bool = True,
    min_text_jaccard: float = 0.0,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> MetamorphicSuiteReport:
    """Verify invariance relations between a baseline cassette and its perturbed twin."""
    jac_obj: object = min_text_jaccard
    if isinstance(jac_obj, bool) or not isinstance(jac_obj, (int, float)):
        raise ValueError("min_text_jaccard must be a finite float in [0.0, 1.0].")
    min_jac = float(jac_obj)
    if not math.isfinite(min_jac) or min_jac < 0.0 or min_jac > 1.0:
        raise ValueError("min_text_jaccard must be between 0.0 and 1.0.")

    base_cas = _coerce_cassette(baseline, encryption_key=encryption_key)
    cand_cas = _coerce_cassette(candidate, encryption_key=encryption_key)
    transform = str(cand_cas.metadata.get("metamorphic_transform") or "custom")

    relations: list[str] = []
    if check_status_codes:
        relations.append("status_codes")
    if check_tool_names:
        relations.append("tool_names")
    if check_tool_args:
        relations.append("tool_args")
    if check_json_keys:
        relations.append("json_keys")
    if min_jac > 0.0:
        relations.append("text_jaccard")

    pair_count = min(len(base_cas.interactions), len(cand_cas.interactions))
    cases: list[MetamorphicCaseResult] = []
    jaccards: list[float] = []

    for idx in range(pair_count):
        b_inter = base_cas.interactions[idx]
        c_inter = cand_cas.interactions[idx]
        broken: list[str] = []
        notes: list[str] = []

        if check_status_codes and b_inter.response.status_code != c_inter.response.status_code:
            broken.append("status_codes")
            notes.append(f"status {b_inter.response.status_code} != {c_inter.response.status_code}")

        b_names = [tc.name for tc in b_inter.llm.tool_calls]
        c_names = [tc.name for tc in c_inter.llm.tool_calls]
        if check_tool_names and b_names != c_names:
            broken.append("tool_names")
            notes.append(f"tools {b_names} != {c_names}")

        if check_tool_args:
            b_args = [tc.arguments for tc in b_inter.llm.tool_calls]
            c_args = [tc.arguments for tc in c_inter.llm.tool_calls]
            if b_args != c_args:
                broken.append("tool_args")
                notes.append("tool arguments diverged")

        if check_json_keys:
            b_json = _try_parse_json_dict(b_inter.llm.text)
            if b_json is not None:
                c_json = _try_parse_json_dict(c_inter.llm.text)
                if c_json is None or set(c_json.keys()) != set(b_json.keys()):
                    broken.append("json_keys")
                    notes.append("JSON top-level keys diverged")

        jac = _word_jaccard(b_inter.llm.text, c_inter.llm.text)
        jaccards.append(jac)
        if min_jac > 0.0 and jac + 1e-12 < min_jac:
            broken.append("text_jaccard")
            notes.append(f"jaccard {jac:.3f} < {min_jac:.3f}")

        ok = len(broken) == 0
        cases.append(
            MetamorphicCaseResult(
                turn_index=idx,
                passed=ok,
                text_jaccard=jac,
                broken_relations=broken,
                detail="; ".join(notes) if notes else "invariant relations preserved",
            )
        )

    if len(base_cas.interactions) != len(cand_cas.interactions):
        cases.append(
            MetamorphicCaseResult(
                turn_index=pair_count,
                passed=False,
                text_jaccard=0.0,
                broken_relations=["turn_count_mismatch"],
                detail=(
                    f"Interaction count differs: baseline={len(base_cas.interactions)}, "
                    f"candidate={len(cand_cas.interactions)}"
                ),
            )
        )

    mean_jac = sum(jaccards) / len(jaccards) if jaccards else 1.0
    passed_turns = sum(1 for c in cases if c.passed)
    all_ok = all(c.passed for c in cases)
    passed = True if warn_only else all_ok

    return MetamorphicSuiteReport(
        transform=transform,
        turns_compared=len(cases),
        passed_turns=passed_turns,
        mean_text_jaccard=mean_jac,
        relations_checked=relations,
        cases=cases,
        passed=passed,
    )


def render_metamorphic_text(report: MetamorphicSuiteReport) -> str:
    """Format MetamorphicSuiteReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Metamorphic Relation Verification: {status}",
        f"  Transform         : {report.transform}",
        f"  Turns Passed      : {report.passed_turns} / {report.turns_compared}",
        f"  Mean Text Jaccard : {report.mean_text_jaccard:.3f}",
        f"  Relations Checked : {', '.join(report.relations_checked) or 'none'}",
    ]
    for case in report.cases:
        if not case.passed:
            lines.append(
                f"  - turn {case.turn_index} BROKEN {case.broken_relations}: {case.detail}"
            )
    return "\n".join(lines)


def render_metamorphic_markdown(report: MetamorphicSuiteReport) -> str:
    """Format MetamorphicSuiteReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Metamorphic Relation Verification: `{status}`",
        "",
        f"- **Transform**: `{report.transform}`",
        f"- **Turns Passed**: {report.passed_turns} / {report.turns_compared}",
        f"- **Mean Text Jaccard**: `{report.mean_text_jaccard:.3f}`",
        "",
        "| Turn | Passed | Jaccard | Broken Relations | Detail |",
        "| ---: | :---: | ---: | --- | --- |",
    ]
    for case in report.cases:
        rels = ", ".join(f"`{r}`" for r in case.broken_relations) or "none"
        lines.append(
            f"| {case.turn_index} | {'yes' if case.passed else 'NO'} | "
            f"{case.text_jaccard:.3f} | {rels} | {case.detail} |"
        )
    return "\n".join(lines)


def run_metamorphic_cli(
    action: str,
    *,
    source: Path | None = None,
    baseline: Path | None = None,
    candidate: Path | None = None,
    transform: str = "polite_prefix",
    seed: int = 42,
    output: Path | None = None,
    min_jaccard: float = 0.0,
    check_tool_args: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute metamorphic cassette generation or invariance verification via CLI."""
    if action == "generate":
        if source is None:
            raise ValueError("Source cassette path is required for 'metamorphic generate'.")
        cas = _coerce_cassette(source, encryption_key=encryption_key)
        perturbed = generate_metamorphic_cassette(cas, transform, seed=seed)
        dest = output if output is not None else source.with_suffix(f".{transform}.tape.json")
        perturbed.path = dest
        perturbed.save()
        if as_json:
            print(
                json.dumps(
                    {
                        "transform": transform,
                        "seed": seed,
                        "interactions": len(perturbed.interactions),
                        "output": str(dest),
                    },
                    indent=2,
                )
            )
        else:
            print(
                f"Generated metamorphic cassette ({transform}) with "
                f"{len(perturbed.interactions)} turn(s) -> {dest}."
            )
        return 0

    if action == "verify":
        if baseline is None or candidate is None:
            raise ValueError("Both baseline and candidate paths are required for verify.")
        report = verify_metamorphic_relation(
            baseline,
            candidate,
            check_tool_args=check_tool_args,
            min_text_jaccard=min_jaccard,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
        if as_json:
            rendered = json.dumps(report.to_dict(), indent=2)
        elif as_markdown:
            rendered = render_metamorphic_markdown(report)
        else:
            rendered = render_metamorphic_text(report)

        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            out_str = rendered if rendered.endswith("\n") else rendered + "\n"
            output.write_text(out_str, encoding="utf-8")
        else:
            print(rendered)
        return 0 if report.passed else 1

    raise ValueError(f"Unknown metamorphic action {action!r}.")
