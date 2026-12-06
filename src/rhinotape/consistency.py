"""Multi-trial output self-consistency, Jaccard agreement, and Shannon entropy analyzer."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.matchers import normalize_dynamic_prompt
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ConsistencyReport",
    "PromptConsistencyGroup",
    "analyze_consistency",
    "render_consistency_markdown",
    "render_consistency_text",
]

_WORD_RE = re.compile(r"[a-z0-9']+")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PromptConsistencyGroup:
    """Consistency, agreement, and entropy metrics across repeated runs of one prompt."""

    prompt_key: str
    trials: int
    exact_match_rate: float
    shannon_entropy_bits: float
    pairwise_jaccard: float
    tool_agreement: float
    json_schema_stable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_key": self.prompt_key,
            "trials": self.trials,
            "exact_match_rate": round(self.exact_match_rate, 4),
            "shannon_entropy_bits": round(self.shannon_entropy_bits, 4),
            "pairwise_jaccard": round(self.pairwise_jaccard, 4),
            "tool_agreement": round(self.tool_agreement, 4),
            "json_schema_stable": self.json_schema_stable,
        }


@dataclass(frozen=True)
class ConsistencyReport:
    """Aggregate multi-trial self-consistency and output stability report."""

    target: str
    total_groups: int
    multi_trial_groups: int
    mean_agreement: float
    max_entropy_bits: float
    unstable_groups: tuple[str, ...]
    groups: tuple[PromptConsistencyGroup, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_groups": self.total_groups,
            "multi_trial_groups": self.multi_trial_groups,
            "mean_agreement": round(self.mean_agreement, 4),
            "max_entropy_bits": round(self.max_entropy_bits, 4),
            "unstable_groups": list(self.unstable_groups),
            "groups": [g.to_dict() for g in self.groups],
            "passed": self.passed,
        }


def _extract_raw_user_prompt(inter: Interaction) -> str:
    body = inter.request.body
    raw = ""
    if isinstance(body, str):
        raw = body
    elif isinstance(body, dict):
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for msg in reversed(msgs):
                if isinstance(msg, dict) and str(msg.get("role", "")).lower().strip() == "user":
                    cont = msg.get("content")
                    raw = cont if isinstance(cont, str) else json.dumps(cont, ensure_ascii=False)
                    break
        if not raw and isinstance(body.get("contents"), list):
            for item in reversed(body["contents"]):
                if isinstance(item, dict) and str(item.get("role", "user")).lower() == "user":
                    raw = json.dumps(item.get("parts", []), ensure_ascii=False)
                    break
        if not raw:
            for k in ("prompt", "input"):
                if isinstance(body.get(k), str):
                    raw = body[k]
                    break
    return raw


def _extract_user_prompt_key(inter: Interaction, memo: dict[str, str] | None = None) -> str:
    raw = _extract_raw_user_prompt(inter)
    if memo is not None:
        cached = memo.get(raw)
        if cached is not None:
            return cached
    norm = normalize_dynamic_prompt(raw)
    out = _WS_RE.sub(" ", norm).strip().lower()
    if memo is not None:
        memo[raw] = out
    return out


def _try_parse_json_keys(text: str) -> tuple[str, ...] | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            inner = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
            stripped = "\n".join(inner).strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict):
        return tuple(sorted(str(k) for k in parsed))
    return None


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            cas = Cassette.load(path, encryption_key=encryption_key)
            return (str(path), list(cas.interactions))
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return (str(path), merged)
    return ("<interactions>", list(target))


def analyze_consistency(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    min_agreement: float = 0.80,
    encryption_key: str | None = None,
) -> ConsistencyReport:
    """Group repeated prompts and measure agreement, Jaccard similarity, and entropy."""
    ma_obj: object = min_agreement
    if (
        isinstance(ma_obj, bool)
        or not math.isfinite(min_agreement)
        or not (0.0 <= min_agreement <= 1.0)
    ):
        raise ValueError("min_agreement must be in [0.0, 1.0].")

    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    grouped: dict[str, list[Interaction]] = defaultdict(list)
    order: list[str] = []
    prompt_key_memo: dict[str, str] = {}
    for idx, inter in enumerate(interactions):
        key = _extract_user_prompt_key(inter, prompt_key_memo) or f"<empty-{idx}>"
        if key not in grouped:
            order.append(key)
        grouped[key].append(inter)

    groups: list[PromptConsistencyGroup] = []
    unstable: list[str] = []

    for key in order:
        items = grouped[key]
        trials = len(items)
        if trials == 1:
            groups.append(
                PromptConsistencyGroup(
                    prompt_key=key,
                    trials=1,
                    exact_match_rate=1.0,
                    shannon_entropy_bits=0.0,
                    pairwise_jaccard=1.0,
                    tool_agreement=1.0,
                    json_schema_stable=True,
                )
            )
            continue

        replies = [inter.llm.text.strip() for inter in items]
        r_counts = Counter(replies)
        exact_rate = round(max(r_counts.values()) / trials, 4)
        entropy = round(
            max(
                0.0,
                -sum((cnt / trials) * math.log2(cnt / trials) for cnt in r_counts.values()),
            ),
            4,
        )

        if len(r_counts) == 1:
            mean_jaccard = 1.0
            json_stable = True
        else:
            unique_words = [(set(_WORD_RE.findall(r.lower())), cnt) for r, cnt in r_counts.items()]
            total_pairs = trials * (trials - 1) // 2
            score_sum = float(sum(cnt * (cnt - 1) // 2 for _, cnt in unique_words))
            n_unique = len(unique_words)
            for u in range(n_unique):
                a, cnt_a = unique_words[u]
                len_a = len(a)
                for v in range(u + 1, n_unique):
                    b, cnt_b = unique_words[v]
                    weight = cnt_a * cnt_b
                    if not a and not b:
                        score_sum += weight
                    elif a and b:
                        inter_len = len(a & b)
                        if inter_len:
                            score_sum += weight * (inter_len / (len_a + len(b) - inter_len))
            mean_jaccard = round(score_sum / total_pairs, 4) if total_pairs else 1.0

            unique_pks = [_try_parse_json_keys(r) for r in r_counts]
            if any(pk is not None for pk in unique_pks):
                first = unique_pks[0]
                json_stable = first is not None and all(pk == first for pk in unique_pks)
            else:
                json_stable = True

        tool_sigs = [tuple(tc.name for tc in inter.llm.tool_calls) for inter in items]
        t_counts = Counter(tool_sigs)
        tool_agr = round(max(t_counts.values()) / trials, 4)

        if (
            max(exact_rate, mean_jaccard) < min_agreement
            or tool_agr < min_agreement
            or not json_stable
        ):
            unstable.append(key)

        groups.append(
            PromptConsistencyGroup(
                prompt_key=key,
                trials=trials,
                exact_match_rate=exact_rate,
                shannon_entropy_bits=entropy,
                pairwise_jaccard=mean_jaccard,
                tool_agreement=tool_agr,
                json_schema_stable=json_stable,
            )
        )

    multi = [g for g in groups if g.trials >= 2]
    mean_agr = (
        round(sum(max(g.exact_match_rate, g.pairwise_jaccard) for g in multi) / len(multi), 4)
        if multi
        else 1.0
    )
    max_ent = max((g.shannon_entropy_bits for g in multi), default=0.0)

    return ConsistencyReport(
        target=label,
        total_groups=len(groups),
        multi_trial_groups=len(multi),
        mean_agreement=mean_agr,
        max_entropy_bits=max_ent,
        unstable_groups=tuple(unstable),
        groups=tuple(groups),
        passed=len(unstable) == 0,
    )


def render_consistency_text(report: ConsistencyReport) -> str:
    """Render concise plain-text multi-trial consistency & entropy report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Multi-Trial Output Consistency [{status}]: {report.target}",
        f"Groups: {report.total_groups} ({report.multi_trial_groups} multi-trial) | "
        f"Mean Agreement: {report.mean_agreement:.1%} | "
        f"Max Entropy: {report.max_entropy_bits:.3f} bits",
    ]
    for g in report.groups:
        lines.append(
            f"  [{g.trials}x] {g.prompt_key[:48]}: exact={g.exact_match_rate:.1%}, "
            f"jaccard={g.pairwise_jaccard:.2f}, H={g.shannon_entropy_bits:.2f}b, "
            f"tools={g.tool_agreement:.1%}, json_ok={g.json_schema_stable}"
        )
    if report.unstable_groups:
        lines.append("Unstable Groups:")
        for key in report.unstable_groups:
            lines.append(f"  - {key}")
    return "\n".join(lines) + "\n"


def render_consistency_markdown(report: ConsistencyReport) -> str:
    """Render GFM Markdown multi-trial output consistency report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Output Self-Consistency & Entropy (`{report.target}`) — {status}",
        "",
        f"- **Prompt Groups / Multi-Trial:** {report.total_groups} / {report.multi_trial_groups}",
        f"- **Mean Agreement:** {report.mean_agreement:.1%}",
        f"- **Max Shannon Entropy:** {report.max_entropy_bits:.3f} bits",
        "",
        "| Prompt | Trials | Exact | Jaccard | Entropy (bits) | Tool Agr | JSON Stable |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for g in report.groups:
        p = g.prompt_key[:50].replace("|", "\\|")
        lines.append(
            f"| {p} | {g.trials} | {g.exact_match_rate:.1%} | {g.pairwise_jaccard:.2f} | "
            f"{g.shannon_entropy_bits:.3f} | {g.tool_agreement:.1%} | {g.json_schema_stable} |"
        )
    return "\n".join(lines) + "\n"


def run_consistency_cli(
    target: Path,
    *,
    min_agreement: float = 0.80,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape consistency` CLI subcommand."""
    report = analyze_consistency(
        target,
        min_agreement=min_agreement,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_consistency_markdown(report)
    else:
        rendered = render_consistency_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0
