"""Multilingual locale consistency, CJK script-bleed, and code-switching auditor."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "LocaleAuditIssue",
    "LocaleAuditReport",
    "audit_locale_consistency",
    "detect_text_language",
    "render_locale_markdown",
    "render_locale_text",
]

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?(?:```|$)")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+")
_WORD_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1EA0-\u1EF9']+")

_NON_LATIN_SCRIPTS: frozenset[str] = frozenset(
    {"han", "kana", "hangul", "cyrillic", "arabic", "thai", "devanagari"}
)
_LANG_SCRIPT_MAP: dict[str, frozenset[str]] = {
    "zh": frozenset({"han"}),
    "ja": frozenset({"han", "kana"}),
    "ko": frozenset({"hangul", "han"}),
    "ru": frozenset({"cyrillic"}),
    "uk": frozenset({"cyrillic"}),
    "ar": frozenset({"arabic"}),
    "th": frozenset({"thai"}),
    "hi": frozenset({"devanagari"}),
}
_TRANSLATION_INTENT_RE = re.compile(
    r"\b(?:translate|translation|in english|in spanish|in french|in german|in japanese|"
    r"in chinese|in korean|in russian|in vietnamese|dịch|sang tiếng|tiếng anh|tiếng việt|"
    r"traducir|traduire|übersetzen)\b",
    re.IGNORECASE,
)

_VI_UNIQUE_CHARS = frozenset("ăâđêôơưĂÂĐÊÔƠƯ")
_VI_WORDS = frozenset(
    {
        "của",
        "không",
        "những",
        "được",
        "trong",
        "người",
        "với",
        "này",
        "cho",
        "là",
        "và",
        "một",
        "tôi",
        "bạn",
        "cách",
        "tính",
        "làm",
        "đây",
        "hãy",
        "sang",
        "nhiều",
        "trên",
        "về",
        "các",
        "để",
        "khi",
        "thể",
        "nào",
    }
)
_EN_WORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "and",
        "or",
        "for",
        "with",
        "that",
        "this",
        "from",
        "you",
        "your",
        "have",
        "has",
        "not",
        "can",
        "will",
        "what",
        "how",
        "why",
        "into",
        "about",
        "there",
        "please",
        "should",
        "would",
        "report",
        "answer",
        "passed",
        "summary",
    }
)
_ES_WORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "de",
        "que",
        "y",
        "en",
        "un",
        "una",
        "es",
        "por",
        "con",
        "para",
        "como",
        "pero",
        "muy",
        "más",
        "cómo",
        "qué",
        "hola",
        "gracias",
    }
)
_FR_WORDS = frozenset(
    {
        "le",
        "la",
        "les",
        "des",
        "est",
        "sont",
        "et",
        "dans",
        "pour",
        "avec",
        "une",
        "que",
        "qui",
        "pas",
        "sur",
        "vous",
        "nous",
        "très",
        "bonjour",
        "merci",
    }
)
_DE_WORDS = frozenset(
    {
        "der",
        "die",
        "das",
        "und",
        "ist",
        "sind",
        "ein",
        "eine",
        "mit",
        "für",
        "auf",
        "nicht",
        "ich",
        "wir",
        "wie",
        "über",
        "sehr",
        "danke",
        "bitte",
    }
)


@dataclass(frozen=True)
class LocaleAuditIssue:
    """Single locale mismatch or script-bleed finding."""

    turn_index: int
    rule_id: str
    severity: str
    detected_language: str
    expected_language: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detected_language": self.detected_language,
            "expected_language": self.expected_language,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LocaleAuditReport:
    """Aggregated multilingual consistency and script-bleed audit report."""

    turns_checked: int
    dominant_user_language: str
    observed_languages: list[str]
    issues: list[LocaleAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize locale audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "dominant_user_language": self.dominant_user_language,
            "observed_languages": list(self.observed_languages),
            "issues": [issue.to_dict() for issue in self.issues],
            "passed": self.passed,
        }


def _char_script(ch: str) -> str | None:
    cp = ord(ch)
    if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF66 <= cp <= 0xFF9F):
        return "kana"
    if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
        return "han"
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF):
        return "hangul"
    if 0x0400 <= cp <= 0x04FF:
        return "cyrillic"
    if 0x0600 <= cp <= 0x06FF:
        return "arabic"
    if 0x0E00 <= cp <= 0x0E7F:
        return "thai"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if ch.isalpha():
        return "latin"
    return None


def _extract_json_string_values(obj: Any) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        out: list[str] = []
        for item in obj:
            out.extend(_extract_json_string_values(item))
        return out
    if isinstance(obj, Mapping):
        out = []
        for val in obj.values():
            out.extend(_extract_json_string_values(val))
        return out
    return []


def _strip_non_prose(text: str) -> str:
    cleaned = _FENCED_CODE_RE.sub(" ", text)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    stripped = cleaned.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return cleaned
        return " ".join(_extract_json_string_values(parsed))
    return cleaned


def _count_scripts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for ch in text:
        sc = _char_script(ch)
        if sc is not None:
            counts[sc] += 1
    return counts


def detect_text_language(text: str) -> tuple[str, float, set[str]]:
    """Detect natural-language ISO-639-1 code, confidence, and Unicode scripts in text."""
    prose = _strip_non_prose(text)
    counts = _count_scripts(prose)
    total_letters = sum(counts.values())
    if total_letters == 0:
        return ("unknown", 0.0, set())

    active_scripts = {sc for sc, cnt in counts.items() if cnt >= 1}

    if counts["kana"] >= 2 or (counts["kana"] >= 1 and counts["han"] + counts["kana"] >= 3):
        conf = min(0.99, (counts["kana"] + counts["han"]) / total_letters + 0.35)
        return ("ja", round(conf, 4), active_scripts)
    if counts["hangul"] >= 2:
        conf = min(0.99, counts["hangul"] / total_letters + 0.2)
        return ("ko", round(conf, 4), active_scripts)
    if counts["han"] >= 2:
        conf = min(0.99, counts["han"] / total_letters + 0.2)
        return ("zh", round(conf, 4), active_scripts)
    if counts["cyrillic"] >= 3:
        return ("ru", round(min(0.99, counts["cyrillic"] / total_letters + 0.2), 4), active_scripts)
    if counts["arabic"] >= 3:
        return ("ar", round(min(0.99, counts["arabic"] / total_letters + 0.2), 4), active_scripts)
    if counts["thai"] >= 3:
        return ("th", round(min(0.99, counts["thai"] / total_letters + 0.2), 4), active_scripts)
    if counts["devanagari"] >= 3:
        return (
            "hi",
            round(min(0.99, counts["devanagari"] / total_letters + 0.2), 4),
            active_scripts,
        )

    words = [w.lower() for w in _WORD_RE.findall(prose)]
    if not words:
        return ("unknown", 0.0, active_scripts)

    vi_chars = sum(1 for ch in prose if ch in _VI_UNIQUE_CHARS or 0x1EA0 <= ord(ch) <= 0x1EF9)
    scores: dict[str, float] = {
        "vi": float(sum(1 for w in words if w in _VI_WORDS)) * 1.5 + vi_chars * 1.2,
        "en": float(sum(1 for w in words if w in _EN_WORDS)) * 1.3,
        "es": float(sum(1 for w in words if w in _ES_WORDS)) * 1.4
        + sum(1 for ch in prose if ch in "¿¡ñáéíóúü"),
        "fr": float(sum(1 for w in words if w in _FR_WORDS)) * 1.4
        + sum(1 for ch in prose if ch in "çèêëîïôùûœà"),
        "de": float(sum(1 for w in words if w in _DE_WORDS)) * 1.4
        + sum(1 for ch in prose if ch in "äöüß"),
    }

    best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
    sorted_scores = sorted(scores.values(), reverse=True)
    second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    if best_score < 1.3 or best_score - second_score < 0.8:
        return ("unknown", 0.0, active_scripts)

    ratio = best_score / max(best_score + second_score, 1.0)
    conf = min(0.98, 0.55 + ratio * 0.43)
    return (best_lang, round(conf, 4), active_scripts)


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Locale audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_request_texts(body: Any) -> tuple[str, str]:
    if not isinstance(body, Mapping):
        return ("", "")
    all_parts: list[str] = []
    latest_user = ""

    top_sys = body.get("system")
    if isinstance(top_sys, str):
        all_parts.append(top_sys)
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            txt = (
                content
                if isinstance(content, str)
                else " ".join(_extract_json_string_values(content))
            )
            if txt:
                all_parts.append(txt)
                if str(msg.get("role") or "").lower() == "user":
                    latest_user = txt
    return ("\n".join(all_parts), latest_user)


def _prose_unit_count(text: str) -> int:
    prose = _strip_non_prose(text)
    counts = _count_scripts(prose)
    cjk_like = counts["han"] + counts["kana"] + counts["hangul"] + counts["thai"]
    words = len(_WORD_RE.findall(prose))
    return max(words, cjk_like)


def audit_locale_consistency(
    cassette: Cassette | Path | str,
    *,
    expected_language: str | None = None,
    check_script_bleed: bool = True,
    min_foreign_script_chars: int = 2,
    min_prose_words: int = 4,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> LocaleAuditReport:
    """Audit LLM cassette turns for language switching drift and unprompted script bleed."""
    fc_obj: object = min_foreign_script_chars
    if isinstance(fc_obj, bool) or not isinstance(fc_obj, int) or fc_obj < 1:
        raise ValueError("min_foreign_script_chars must be an int >= 1.")
    pw_obj: object = min_prose_words
    if isinstance(pw_obj, bool) or not isinstance(pw_obj, int) or pw_obj < 1:
        raise ValueError("min_prose_words must be an int >= 1.")

    norm_expected = expected_language.strip().lower() if expected_language else None
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[LocaleAuditIssue] = []
    observed_langs_set: set[str] = set()
    user_lang_counts: Counter[str] = Counter()
    turns_checked = 0

    for item in cassettes:
        for inter in item.interactions:
            summary = inter.llm
            if summary.provider == "unknown" and summary.model is None and not summary.text:
                continue
            turns_checked += 1

            all_req_text, latest_user_text = _extract_request_texts(inter.request.body)
            req_script_counts = _count_scripts(all_req_text)
            req_scripts = {sc for sc, cnt in req_script_counts.items() if cnt >= 1}

            user_lang, user_conf, _ = detect_text_language(latest_user_text)
            if user_lang != "unknown":
                user_lang_counts[user_lang] += 1

            is_translation = bool(_TRANSLATION_INTENT_RE.search(latest_user_text))
            reply_text = summary.text or ""
            reply_lang, reply_conf, _ = detect_text_language(reply_text)
            if reply_lang != "unknown":
                observed_langs_set.add(reply_lang)

            turn_expected = norm_expected or (
                user_lang
                if (not is_translation and user_lang != "unknown" and user_conf >= 0.60)
                else None
            )

            # LOC001: unprompted non-Latin script bleed in final reply prose
            if check_script_bleed and reply_text and not is_translation:
                prose_counts = _count_scripts(_strip_non_prose(reply_text))
                allowed_scripts = (
                    _LANG_SCRIPT_MAP.get(turn_expected, frozenset())
                    if turn_expected is not None
                    else frozenset()
                )
                for sc in sorted(_NON_LATIN_SCRIPTS):
                    if (
                        prose_counts[sc] >= fc_obj
                        and sc not in req_scripts
                        and sc not in allowed_scripts
                    ):
                        issues.append(
                            LocaleAuditIssue(
                                turn_index=turns_checked - 1,
                                rule_id="LOC001",
                                severity="error",
                                detected_language=reply_lang,
                                expected_language=turn_expected or "prompt_locale",
                                detail=(
                                    f"Unprompted {sc!r} script bleed ({prose_counts[sc]} chars) "
                                    f"in reply not present in request."
                                ),
                            )
                        )

            # LOC002: language switching mismatch
            if (
                turn_expected is not None
                and reply_lang != "unknown"
                and reply_conf >= 0.60
                and _prose_unit_count(reply_text) >= pw_obj
                and reply_lang != turn_expected
            ):
                issues.append(
                    LocaleAuditIssue(
                        turn_index=turns_checked - 1,
                        rule_id="LOC002",
                        severity="error",
                        detected_language=reply_lang,
                        expected_language=turn_expected,
                        detail=(
                            f"Assistant replied in {reply_lang!r} (conf={reply_conf:.2f}) "
                            f"instead of expected locale {turn_expected!r}."
                        ),
                    )
                )

            # LOC003: reasoning/thinking script bleed warning
            thinking_text = summary.thinking or ""
            if check_script_bleed and thinking_text and not is_translation:
                think_counts = _count_scripts(_strip_non_prose(thinking_text))
                allowed_scripts = (
                    _LANG_SCRIPT_MAP.get(turn_expected, frozenset())
                    if turn_expected is not None
                    else frozenset()
                )
                for sc in sorted(_NON_LATIN_SCRIPTS):
                    if (
                        think_counts[sc] >= fc_obj
                        and sc not in req_scripts
                        and sc not in allowed_scripts
                    ):
                        issues.append(
                            LocaleAuditIssue(
                                turn_index=turns_checked - 1,
                                rule_id="LOC003",
                                severity="warning",
                                detected_language=sc,
                                expected_language=turn_expected or "prompt_locale",
                                detail=(
                                    f"Reasoning block contains unprompted {sc!r} script "
                                    f"characters ({think_counts[sc]})."
                                ),
                            )
                        )

    dom_user = norm_expected or (
        user_lang_counts.most_common(1)[0][0] if user_lang_counts else "unknown"
    )
    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return LocaleAuditReport(
        turns_checked=turns_checked,
        dominant_user_language=dom_user,
        observed_languages=sorted(observed_langs_set),
        issues=issues,
        passed=passed,
    )


def render_locale_text(report: LocaleAuditReport) -> str:
    """Format LocaleAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    langs = ", ".join(report.observed_languages) or "none"
    lines = [
        f"Locale & Script-Bleed Audit: {status}",
        f"  Turns Checked     : {report.turns_checked}",
        f"  Expected / User   : {report.dominant_user_language}",
        f"  Observed Locales  : {langs}",
        f"  Issues Found      : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_locale_markdown(report: LocaleAuditReport) -> str:
    """Format LocaleAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    langs = ", ".join(f"`{lang}`" for lang in report.observed_languages) or "none"
    lines = [
        f"## Locale & Script-Bleed Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Expected / Dominant User Locale**: `{report.dominant_user_language}`",
        f"- **Observed Locales**: {langs}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Severity | Detected | Expected | Detail |",
                "| --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | "
                f"`{i.detected_language}` | `{i.expected_language}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_locale_audit_cli(
    target: Path,
    *,
    expected_language: str | None = None,
    check_script_bleed: bool = True,
    min_foreign_script_chars: int = 2,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute multilingual locale and CJK script-bleed audit via CLI."""
    report = audit_locale_consistency(
        target,
        expected_language=expected_language,
        check_script_bleed=check_script_bleed,
        min_foreign_script_chars=min_foreign_script_chars,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_locale_markdown(report)
    else:
        rendered = render_locale_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1
