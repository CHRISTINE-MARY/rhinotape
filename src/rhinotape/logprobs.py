"""Token logprob perplexity, Shannon entropy, top-2 margin, and uncertainty spike analyzer."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "LogprobReport",
    "LogprobTokenSpike",
    "LogprobTurnStats",
    "analyze_logprobs",
    "render_logprobs_markdown",
    "render_logprobs_text",
]


@dataclass(frozen=True)
class LogprobTokenSpike:
    """Single low-probability token uncertainty spike indicative of brittle/hallucinated text."""

    turn_index: int
    token_index: int
    token: str
    probability: float
    logprob: float
    top2_margin: float | None
    entropy_bits: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "token_index": self.token_index,
            "token": self.token,
            "probability": round(self.probability, 6),
            "logprob": round(self.logprob, 6),
            "top2_margin": None if self.top2_margin is None else round(self.top2_margin, 6),
            "entropy_bits": None if self.entropy_bits is None else round(self.entropy_bits, 4),
        }


@dataclass(frozen=True)
class LogprobTurnStats:
    """Aggregate token probability and perplexity statistics for a single LLM response."""

    turn_index: int
    token_count: int
    mean_logprob: float
    geometric_mean_prob: float
    perplexity: float
    min_token_prob: float
    low_confidence_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "token_count": self.token_count,
            "mean_logprob": round(self.mean_logprob, 6),
            "geometric_mean_prob": round(self.geometric_mean_prob, 6),
            "perplexity": round(self.perplexity, 4),
            "min_token_prob": round(self.min_token_prob, 6),
            "low_confidence_tokens": self.low_confidence_tokens,
        }


@dataclass(frozen=True)
class LogprobReport:
    """Suite-wide token logprob calibration, perplexity, and hallucination-spike summary."""

    target: str
    turns_with_logprobs: int
    overall_perplexity: float
    min_mean_prob_observed: float
    turns: tuple[LogprobTurnStats, ...]
    spikes: tuple[LogprobTokenSpike, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_with_logprobs": self.turns_with_logprobs,
            "overall_perplexity": round(self.overall_perplexity, 4),
            "min_mean_prob_observed": round(self.min_mean_prob_observed, 6),
            "spike_count": len(self.spikes),
            "turns": [t.to_dict() for t in self.turns],
            "spikes": [s.to_dict() for s in self.spikes],
            "passed": self.passed,
        }


def _lp_to_prob(lp: float) -> float:
    return math.exp(max(-50.0, min(0.0, lp)))


def _as_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _compute_margin_and_entropy(top_lps: Sequence[float]) -> tuple[float | None, float | None]:
    if not top_lps:
        return (None, None)
    probs = sorted((_lp_to_prob(lp) for lp in top_lps), reverse=True)
    margin = (probs[0] - probs[1]) if len(probs) >= 2 else None
    total = sum(probs)
    if total <= 0.0:
        return (margin, None)
    entropy = 0.0
    for p in probs:
        np = p / total
        if np > 1e-12:
            entropy -= np * math.log2(np)
    return (margin, entropy)


def _extract_token_logprobs(
    inter: Interaction,
) -> list[tuple[str, float, list[float]]]:
    resp_body = inter.response.body
    if not isinstance(resp_body, Mapping):
        return []

    tokens_out: list[tuple[str, float, list[float]]] = []

    choices = resp_body.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            lp_obj = first.get("logprobs")
            if isinstance(lp_obj, Mapping):
                content = lp_obj.get("content")
                if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                    for item in content:
                        if not isinstance(item, Mapping):
                            continue
                        lp = _as_finite_float(item.get("logprob"))
                        if lp is None:
                            continue
                        tok_str = str(item.get("token") or "")
                        top_raw = item.get("top_logprobs")
                        top_lps: list[float] = []
                        if isinstance(top_raw, Sequence) and not isinstance(top_raw, (str, bytes)):
                            for cand in top_raw:
                                if isinstance(cand, Mapping):
                                    clp = _as_finite_float(cand.get("logprob"))
                                    if clp is not None:
                                        top_lps.append(clp)
                        tokens_out.append((tok_str, lp, top_lps))
                    if tokens_out:
                        return tokens_out

                tok_lps = lp_obj.get("token_logprobs")
                raw_toks = lp_obj.get("tokens")
                legacy_tops = lp_obj.get("top_logprobs")
                if isinstance(tok_lps, Sequence) and not isinstance(tok_lps, (str, bytes)):
                    for pos, raw_lp in enumerate(tok_lps):
                        lp = _as_finite_float(raw_lp)
                        if lp is None:
                            continue
                        tok_str = (
                            str(raw_toks[pos])
                            if isinstance(raw_toks, Sequence) and pos < len(raw_toks)
                            else ""
                        )
                        top_lps = []
                        if (
                            isinstance(legacy_tops, Sequence)
                            and pos < len(legacy_tops)
                            and isinstance(legacy_tops[pos], Mapping)
                        ):
                            for cand_lp in legacy_tops[pos].values():
                                clp = _as_finite_float(cand_lp)
                                if clp is not None:
                                    top_lps.append(clp)
                        tokens_out.append((tok_str, lp, top_lps))
                    if tokens_out:
                        return tokens_out

    cands = resp_body.get("candidates")
    if isinstance(cands, Sequence) and not isinstance(cands, (str, bytes)) and cands:
        first_c = cands[0]
        if isinstance(first_c, Mapping):
            lp_res = first_c.get("logprobsResult")
            if isinstance(lp_res, Mapping):
                chosen = lp_res.get("chosenCandidates")
                top_cands = lp_res.get("topCandidates")
                if isinstance(chosen, Sequence) and not isinstance(chosen, (str, bytes)):
                    for pos, ch in enumerate(chosen):
                        if not isinstance(ch, Mapping):
                            continue
                        lp = _as_finite_float(ch.get("logProbability"))
                        if lp is None:
                            continue
                        tok_str = str(ch.get("token") or "")
                        top_lps = []
                        if (
                            isinstance(top_cands, Sequence)
                            and pos < len(top_cands)
                            and isinstance(top_cands[pos], Mapping)
                        ):
                            c_list = top_cands[pos].get("candidates")
                            if isinstance(c_list, Sequence):
                                for cand in c_list:
                                    if isinstance(cand, Mapping):
                                        clp = _as_finite_float(cand.get("logProbability"))
                                        if clp is not None:
                                            top_lps.append(clp)
                        tokens_out.append((tok_str, lp, top_lps))
                    if tokens_out:
                        return tokens_out

            avg_lp = _as_finite_float(first_c.get("avgLogprobs"))
            if avg_lp is not None:
                tokens_out.append(("<turn_avg>", avg_lp, []))

    return tokens_out


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Logprobs target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def analyze_logprobs(
    target: Cassette | Path | str,
    *,
    min_mean_prob: float = 0.50,
    min_token_prob: float = 0.10,
    encryption_key: str | bytes | None = None,
) -> LogprobReport:
    """Compute perplexity, Shannon entropy, top-2 margin, and confidence spikes from logprobs."""
    mp_obj: object = min_mean_prob
    if (
        isinstance(mp_obj, bool)
        or not math.isfinite(min_mean_prob)
        or not (0.0 < min_mean_prob <= 1.0)
    ):
        raise ValueError("min_mean_prob must be in (0.0, 1.0].")
    tp_obj: object = min_token_prob
    if (
        isinstance(tp_obj, bool)
        or not math.isfinite(min_token_prob)
        or not (0.0 <= min_token_prob <= 1.0)
    ):
        raise ValueError("min_token_prob must be in [0.0, 1.0].")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    turn_stats: list[LogprobTurnStats] = []
    spikes: list[LogprobTokenSpike] = []
    all_lps: list[float] = []
    low_turn_detected = False

    global_turn_idx = 0
    for cas in cassettes:
        for inter in cas.interactions:
            tok_entries = _extract_token_logprobs(inter)
            if tok_entries:
                lps: list[float] = []
                min_p = 1.0
                turn_low_count = 0

                for tok_idx, (tok_str, lp, top_lps) in enumerate(tok_entries):
                    prob = _lp_to_prob(lp)
                    lps.append(lp)
                    all_lps.append(lp)
                    min_p = min(min_p, prob)

                    if prob < min_token_prob and tok_str.strip():
                        turn_low_count += 1
                        margin, ent = _compute_margin_and_entropy(top_lps)
                        spikes.append(
                            LogprobTokenSpike(
                                turn_index=global_turn_idx,
                                token_index=tok_idx,
                                token=tok_str,
                                probability=prob,
                                logprob=lp,
                                top2_margin=margin,
                                entropy_bits=ent,
                            )
                        )

                mean_lp = sum(lps) / len(lps)
                geom_prob = _lp_to_prob(mean_lp)
                perplexity = min(1_000_000.0, math.exp(min(13.8155, max(0.0, -mean_lp))))
                if geom_prob < min_mean_prob:
                    low_turn_detected = True

                turn_stats.append(
                    LogprobTurnStats(
                        turn_index=global_turn_idx,
                        token_count=len(lps),
                        mean_logprob=mean_lp,
                        geometric_mean_prob=geom_prob,
                        perplexity=perplexity,
                        min_token_prob=min_p,
                        low_confidence_tokens=turn_low_count,
                    )
                )
            global_turn_idx += 1

    overall_ppl = (
        min(
            1_000_000.0,
            math.exp(min(13.8155, max(0.0, -(sum(all_lps) / len(all_lps))))),
        )
        if all_lps
        else 1.0
    )
    min_mean_obs = min((t.geometric_mean_prob for t in turn_stats), default=1.0)
    passed = (not low_turn_detected) and (not spikes)

    return LogprobReport(
        target=target_label,
        turns_with_logprobs=len(turn_stats),
        overall_perplexity=overall_ppl,
        min_mean_prob_observed=min_mean_obs,
        turns=tuple(turn_stats),
        spikes=tuple(spikes),
        passed=passed,
    )


def render_logprobs_text(report: LogprobReport) -> str:
    """Format LogprobReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Logprob Uncertainty Audit: {status}",
        f"  Target            : {report.target}",
        f"  Turns w/ Logprobs : {report.turns_with_logprobs}",
        f"  Overall Perplexity: {report.overall_perplexity:.3f}",
        f"  Min Mean Prob     : {report.min_mean_prob_observed:.3f}",
        f"  Uncertainty Spikes: {len(report.spikes)}",
    ]
    for s in report.spikes:
        lines.append(
            f"  - turn {s.turn_index} tok[{s.token_index}] {s.token!r}: "
            f"p={s.probability:.4f} (lp={s.logprob:.3f})"
        )
    return "\n".join(lines)


def render_logprobs_markdown(report: LogprobReport) -> str:
    """Format LogprobReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Logprob Uncertainty Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Turns with Logprobs**: {report.turns_with_logprobs}",
        f"- **Overall Perplexity**: `{report.overall_perplexity:.3f}`",
        f"- **Minimum Mean Token Prob**: `{report.min_mean_prob_observed:.3f}`",
        f"- **Uncertainty Spikes**: {len(report.spikes)}",
    ]
    if report.spikes:
        lines.extend(
            [
                "",
                "| Turn | Token Idx | Token | Prob | Logprob | Top2 Margin | Entropy (bits) |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in report.spikes:
            margin_s = "-" if s.top2_margin is None else f"{s.top2_margin:.4f}"
            ent_s = "-" if s.entropy_bits is None else f"{s.entropy_bits:.3f}"
            lines.append(
                f"| {s.turn_index} | {s.token_index} | `{s.token}` | "
                f"{s.probability:.4f} | {s.logprob:.3f} | {margin_s} | {ent_s} |"
            )
    return "\n".join(lines)


def run_logprobs_cli(
    target: Path,
    *,
    min_mean_prob: float = 0.50,
    min_token_prob: float = 0.10,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute token logprob uncertainty analysis from CLI."""
    report = analyze_logprobs(
        target,
        min_mean_prob=min_mean_prob,
        min_token_prob=min_token_prob,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_logprobs_markdown(report)
    else:
        rendered = render_logprobs_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1
