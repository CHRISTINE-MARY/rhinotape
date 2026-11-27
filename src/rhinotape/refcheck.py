"""Phantom URL, broken link, placeholder host, and ungrounded package install verifier."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "ReferenceCheckReport",
    "ReferenceIssue",
    "check_output_references",
    "render_refcheck_markdown",
    "render_refcheck_text",
]

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_EMPTY_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(\s*\)")
_PIP_INSTALL_RE = re.compile(
    r"(?i)\b(?:pip3?\s+install|uv\s+(?:pip\s+install|add))\s+"
    r"(?:-[a-zA-Z-]+\s+)*([a-zA-Z0-9][a-zA-Z0-9._-]{1,64})"
)
_JS_INSTALL_RE = re.compile(
    r"(?i)\b(?:npm|pnpm|yarn)\s+(?:install|i|add)\s+"
    r"(?:-[a-zA-Z-]+\s+)*([@a-zA-Z0-9][@a-zA-Z0-9_./-]{1,64})"
)
_CARGO_ADD_RE = re.compile(r"(?i)\bcargo\s+add\s+(?:-[a-zA-Z-]+\s+)*([a-zA-Z0-9_-]{2,64})")
_PLACEHOLDER_HOSTS = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "your-domain.com",
        "yourdomain.com",
        "your-api.example",
    }
)


@dataclass(frozen=True)
class ReferenceIssue:
    """Single phantom URL, broken link, or unverified package reference issue."""

    rule_id: str
    category: str
    turn_index: int
    reference: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "turn_index": self.turn_index,
            "reference": self.reference,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ReferenceCheckReport:
    """Aggregate verification report for grounded URLs, links, and package installs."""

    target: str
    turns_checked: int
    urls_checked: int
    packages_checked: int
    issues: tuple[ReferenceIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "turns_checked": self.turns_checked,
            "urls_checked": self.urls_checked,
            "packages_checked": self.packages_checked,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _iter_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node:
            yield node
    elif isinstance(node, dict):
        for val in node.values():
            yield from _iter_strings(val)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_strings(item)


def _domain_allowed(host: str, allowed_set: set[str]) -> bool:
    if not host or not allowed_set:
        return False
    low = host.lower()
    if low in allowed_set:
        return True
    return any(low.endswith(f".{dom}") for dom in allowed_set)


def _is_placeholder_host(host: str) -> bool:
    low = host.lower()
    if low in _PLACEHOLDER_HOSTS or low.endswith(".example"):
        return True
    return any(low.endswith(f".{ph}") for ph in ("example.com", "example.org", "example.net"))


def _clean_url_tail(raw_url: str) -> str:
    return raw_url.rstrip(".,;:!?`'\"")


def _strip_pkg_version(name: str) -> str:
    cleaned = re.split(r"[=<>~!;\[]", name, maxsplit=1)[0].strip()
    if "@" in cleaned and not cleaned.startswith("@"):
        cleaned = cleaned.split("@", 1)[0]
    elif cleaned.startswith("@") and cleaned.count("@") >= 2:
        scope, rest = cleaned[1:].split("@", 1)
        cleaned = f"@{scope}" if "/" not in scope else f"@{scope}"
        _ = rest
    return cleaned.strip("`'\"")


def _extract_package_mentions(text: str) -> list[str]:
    found: list[str] = []
    for regex in (_PIP_INSTALL_RE, _JS_INSTALL_RE, _CARGO_ADD_RE):
        for m in regex.finditer(text):
            pkg = _strip_pkg_version(m.group(1))
            if pkg and not pkg.startswith("-"):
                found.append(pkg)
    return found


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


def check_output_references(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    allowed_domains: Sequence[str] = (),
    allowed_packages: Sequence[str] = (),
    check_ungrounded_urls: bool = True,
    encryption_key: str | None = None,
) -> ReferenceCheckReport:
    """Verify URLs, markdown links, and package install commands are grounded and valid."""
    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    allowed_dom_set = {d.strip().lower().lstrip(".") for d in allowed_domains if d.strip()}
    allowed_pkg_set = {p.strip().lower() for p in allowed_packages if p.strip()}

    issues: list[ReferenceIssue] = []
    urls_checked = 0
    packages_checked = 0
    prior_corpus_parts: list[str] = []

    for idx, inter in enumerate(interactions):
        req_strings = list(_iter_strings(inter.request.body))
        prior_corpus_parts.extend(req_strings)
        corpus = "\n".join(prior_corpus_parts).lower()

        out_text = inter.llm.text or ""
        if out_text:
            for m in _EMPTY_MD_LINK_RE.finditer(out_text):
                issues.append(
                    ReferenceIssue(
                        rule_id="REF001",
                        category="placeholder_or_broken_link",
                        turn_index=idx,
                        reference=m.group(0),
                        detail="Empty target inside Markdown link.",
                    )
                )

            for um in _URL_RE.finditer(out_text):
                url = _clean_url_tail(um.group(0))
                urls_checked += 1
                host = (urlsplit(url).hostname or "").lower()

                has_template = any(ch in url for ch in ("<", ">", "{", "}"))
                local_ungrounded = host in {"localhost", "127.0.0.1"} and host not in corpus
                if (
                    has_template
                    or (_is_placeholder_host(host) and not _domain_allowed(host, allowed_dom_set))
                    or (local_ungrounded and not _domain_allowed(host, allowed_dom_set))
                ):
                    issues.append(
                        ReferenceIssue(
                            rule_id="REF001",
                            category="placeholder_or_broken_link",
                            turn_index=idx,
                            reference=url,
                            detail=f"Placeholder, template, or loopback URL in output: {url!r}.",
                        )
                    )
                    continue

                if check_ungrounded_urls:
                    norm_u = url.rstrip("/").lower()
                    in_ctx = norm_u in corpus
                    if not in_ctx and not _domain_allowed(host, allowed_dom_set):
                        issues.append(
                            ReferenceIssue(
                                rule_id="REF002",
                                category="ungrounded_url",
                                turn_index=idx,
                                reference=url,
                                detail=(
                                    f"URL {url!r} not found in request/tool context and domain "
                                    f"{host!r} not allowlisted."
                                ),
                            )
                        )

            for pkg in _extract_package_mentions(out_text):
                packages_checked += 1
                low_pkg = pkg.lower()
                if low_pkg in allowed_pkg_set:
                    continue
                pat = rf"(?<![a-zA-Z0-9_.-]){re.escape(low_pkg)}(?![a-zA-Z0-9_.-])"
                if not re.search(pat, corpus):
                    issues.append(
                        ReferenceIssue(
                            rule_id="REF003",
                            category="unverified_package_install",
                            turn_index=idx,
                            reference=pkg,
                            detail=(
                                f"Package install {pkg!r} is unmentioned in prompt/context "
                                "or allowed_packages."
                            ),
                        )
                    )

        prior_corpus_parts.extend(_iter_strings(inter.response.body))

    return ReferenceCheckReport(
        target=label,
        turns_checked=len(interactions),
        urls_checked=urls_checked,
        packages_checked=packages_checked,
        issues=tuple(issues),
        passed=len(issues) == 0,
    )


def render_refcheck_text(report: ReferenceCheckReport) -> str:
    """Render concise plain-text reference grounding verification report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Reference Grounding Check [{status}]: {report.target}",
        f"Turns: {report.turns_checked} | URLs: {report.urls_checked} | "
        f"Packages: {report.packages_checked} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn={issue.turn_index} ({issue.category}) "
            f"{issue.reference}: {issue.detail}"
        )
    return "\n".join(lines) + "\n"


def render_refcheck_markdown(report: ReferenceCheckReport) -> str:
    """Render GFM Markdown reference grounding report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Output Reference & Slopsquat Check (`{report.target}`) — {status}",
        "",
        f"- **Turns / URLs / Packages:** "
        f"{report.turns_checked} / {report.urls_checked} / {report.packages_checked}",
        f"- **Issues:** {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Category | Reference | Detail |",
                "| --- | ---: | --- | --- | --- |",
            ]
        )
        for issue in report.issues:
            ref = issue.reference.replace("|", "\\|")
            det = issue.detail.replace("|", "\\|")
            lines.append(
                f"| {issue.rule_id} | {issue.turn_index} | {issue.category} | `{ref}` | {det} |"
            )
    return "\n".join(lines) + "\n"


def run_refcheck_cli(
    target: Path,
    *,
    allowed_domains: Sequence[str] = (),
    allowed_packages: Sequence[str] = (),
    check_ungrounded_urls: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape refcheck` CLI subcommand."""
    report = check_output_references(
        target,
        allowed_domains=allowed_domains,
        allowed_packages=allowed_packages,
        check_ungrounded_urls=check_ungrounded_urls,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_refcheck_markdown(report)
    else:
        rendered = render_refcheck_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if warn_only or report.passed:
        return 0
    return 1
