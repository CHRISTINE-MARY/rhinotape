"""Software supply-chain, package-hallucination (slopsquatting), and pinning auditor."""

from __future__ import annotations

import json
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "DependencyAuditIssue",
    "DependencyAuditReport",
    "audit_dependencies",
    "render_dependency_markdown",
    "render_dependency_text",
]

_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```")
_SHELL_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:run_command|bash|shell|execute_command|terminal|run_shell|"
    r"install_package|pip_install|npm_install|write_file)(?:$|_)"
)
_CHAIN_SEP_RE = re.compile(r"\s*(?:&&|\|\||;)\s*")

_CANONICAL_PACKAGES: frozenset[str] = frozenset(
    {
        "aiohttp",
        "anthropic",
        "axios",
        "boto3",
        "celery",
        "click",
        "cryptography",
        "django",
        "express",
        "fastapi",
        "flask",
        "httpx",
        "langchain",
        "lodash",
        "numpy",
        "openai",
        "pandas",
        "prisma",
        "psycopg2",
        "pydantic",
        "pytest",
        "pytorch",
        "pyyaml",
        "react",
        "redis",
        "requests",
        "rhinotape",
        "scikit-learn",
        "scipy",
        "sqlalchemy",
        "tensorflow",
        "torch",
        "transformers",
        "typescript",
        "urllib3",
        "uvicorn",
        "webpack",
        "zod",
    }
)

_ARCHIVE_URL_RE = re.compile(r"(?i)https?://\S+\.(?:whl|tar\.gz|tgz|zip)(?:\S*)?")
_VCS_SHA_RE = re.compile(r"@[0-9a-fA-F]{40}(?:\b|$|#)")
_PINNED_PY_RE = re.compile(r"(?:===|==|>=|<=|!=|~=)")
_IGNORE_FLAG_VALUES: frozenset[str] = frozenset(
    {
        "-r",
        "--requirement",
        "-c",
        "--constraint",
        "-i",
        "--index-url",
        "--extra-index-url",
        "--registry",
        "--trusted-host",
    }
)


@dataclass(frozen=True)
class DependencyAuditIssue:
    """Single slopsquatting, insecure index, dependency-confusion, or pinning issue."""

    turn_index: int
    rule_id: str
    severity: str
    package_spec: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize dependency issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "package_spec": self.package_spec,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DependencyAuditReport:
    """Aggregated software supply-chain and dependency-hygiene audit report."""

    cassette_path: str
    packages_checked: int
    install_commands: int
    issues: list[DependencyAuditIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity supply-chain issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize dependency audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "packages_checked": self.packages_checked,
            "install_commands": self.install_commands,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Dependency audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _parse_json_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _extract_reply_text(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if isinstance(body, Mapping):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        if isinstance(body.get("output_text"), str):
            return str(body["output_text"])
    return ""


def _damerau_levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
    return dp[la][lb]


def _extract_pkg_name_and_pinned(spec: str) -> tuple[str, bool]:
    clean = spec.strip()
    if clean.startswith("git+") or _ARCHIVE_URL_RE.match(clean):
        return clean, True
    # npm scoped or versioned: pkg@1.2.3 or @scope/pkg@^1.2.3
    at_idx = clean.find("@", 1)
    if at_idx != -1 and not _PINNED_PY_RE.search(clean):
        name_part = clean[:at_idx]
        ver_part = clean[at_idx + 1 :].strip().lower()
        is_pinned = bool(ver_part) and ver_part not in {"latest", "*"}
        return name_part, is_pinned
    # Python PEP 508 spec
    base = re.split(r"(?:===|==|>=|<=|!=|~=|>|<|\[|;)", clean, maxsplit=1)[0].strip()
    is_pinned = _PINNED_PY_RE.search(clean) is not None
    return base, is_pinned


def _audit_single_package(
    spec: str,
    *,
    is_pinned: bool,
    has_private_index: bool,
    turn_idx: int,
    allowed_set: set[str],
    blocked_set: set[str],
    internal_prefs: list[str],
    strict_pinning: bool,
    issues: list[DependencyAuditIssue],
) -> None:
    if spec.startswith("git+"):
        if not _VCS_SHA_RE.search(spec):
            issues.append(
                DependencyAuditIssue(
                    turn_index=turn_idx,
                    rule_id="DEP002",
                    severity="error",
                    package_spec=spec,
                    detail="VCS git dependency must be pinned to a full 40-char commit SHA.",
                )
            )
        return
    if _ARCHIVE_URL_RE.match(spec):
        issues.append(
            DependencyAuditIssue(
                turn_index=turn_idx,
                rule_id="DEP002",
                severity="error",
                package_spec=spec,
                detail="Direct remote archive URL (.whl/.tar.gz/.zip) bypasses registry trust.",
            )
        )
        return

    raw_name, parsed_pinned = _extract_pkg_name_and_pinned(spec)
    pinned = is_pinned or parsed_pinned
    norm = raw_name.lower().replace("_", "-").strip()
    bare = norm.split("/", 1)[1] if norm.startswith("@") and "/" in norm else norm
    if not bare or bare in {".", "-e"}:
        return

    if bare in blocked_set or norm in blocked_set:
        issues.append(
            DependencyAuditIssue(
                turn_index=turn_idx,
                rule_id="DEP001",
                severity="error",
                package_spec=spec,
                detail=f"Package {norm!r} is explicitly disallowed by blocked_packages.",
            )
        )
    elif allowed_set and norm not in allowed_set and bare not in allowed_set:
        issues.append(
            DependencyAuditIssue(
                turn_index=turn_idx,
                rule_id="DEP001",
                severity="error",
                package_spec=spec,
                detail=f"Package {norm!r} is outside allowed_packages policy.",
            )
        )
    elif len(bare) >= 5 and bare not in _CANONICAL_PACKAGES:
        for canon in sorted(_CANONICAL_PACKAGES):
            if _damerau_levenshtein(bare, canon) == 1:
                issues.append(
                    DependencyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="DEP001",
                        severity="error",
                        package_spec=spec,
                        detail=(
                            f"Suspected typosquatted/slopsquatted package {raw_name!r} "
                            f"(distance 1 from canonical {canon!r})."
                        ),
                    )
                )
                break

    # DEP003: Internal namespace confusion without private registry scope
    if any(bare.startswith(pref) for pref in internal_prefs) and not (
        has_private_index or norm.startswith("@")
    ):
        issues.append(
            DependencyAuditIssue(
                turn_index=turn_idx,
                rule_id="DEP003",
                severity="error",
                package_spec=spec,
                detail=(
                    f"Internal-prefix package {raw_name!r} installed without a private "
                    "--index-url or scoped namespace (dependency-confusion risk)."
                ),
            )
        )

    # DEP004: Unpinned dependency version
    if not pinned:
        issues.append(
            DependencyAuditIssue(
                turn_index=turn_idx,
                rule_id="DEP004",
                severity="error" if strict_pinning else "warning",
                package_spec=spec,
                detail=f"Unpinned package specification {spec!r}.",
            )
        )


def _split_tokens(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def _inspect_shell_commands(
    script: str,
    *,
    turn_idx: int,
    allowed_set: set[str],
    blocked_set: set[str],
    internal_prefs: list[str],
    strict_pinning: bool,
    issues: list[DependencyAuditIssue],
) -> tuple[int, int]:
    """Return (install_cmds, packages_checked)."""
    install_cmds = 0
    pkgs_checked = 0

    for line in script.splitlines():
        for seg in _CHAIN_SEP_RE.split(line.strip()):
            tokens = _split_tokens(seg.strip())
            if not tokens:
                continue
            uses_sudo = tokens[0] == "sudo"
            if uses_sudo:
                tokens = tokens[1:]
            if not tokens:
                continue
            exe = Path(tokens[0]).name.lower()
            rest = tokens[1:]

            # Match python -m pip install ...
            if exe in {"python", "python3"} and len(rest) >= 2 and rest[0] == "-m":
                exe = rest[1].lower()
                rest = rest[2:]

            is_install = False
            if exe in {"pip", "pip3"} and rest and rest[0] == "install":
                is_install = True
                args_tokens = rest[1:]
            elif exe in {"uv", "poetry"} and rest and rest[0] in {"add", "install"}:
                is_install = True
                args_tokens = rest[1:]
            elif exe == "uv" and len(rest) >= 2 and rest[0] == "pip" and rest[1] == "install":
                is_install = True
                args_tokens = rest[2:]
            elif (
                exe in {"npm", "pnpm", "yarn", "cargo"}
                and rest
                and rest[0] in {"install", "i", "add"}
            ):
                is_install = True
                args_tokens = rest[1:]
            else:
                args_tokens = []

            if not is_install:
                continue
            install_cmds += 1

            if uses_sudo or "--break-system-packages" in args_tokens:
                issues.append(
                    DependencyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="DEP004",
                        severity="error",
                        package_spec=seg.strip(),
                        detail="Avoid `sudo pip` or `--break-system-packages` system pollution.",
                    )
                )

            if "--trusted-host" in args_tokens or "--allow-insecure" in args_tokens:
                issues.append(
                    DependencyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="DEP002",
                        severity="error",
                        package_spec=seg.strip(),
                        detail=(
                            "Insecure flag `--trusted-host` / `--allow-insecure` "
                            "disables TLS trust."
                        ),
                    )
                )

            has_index = False
            has_extra_index = False
            skip_next = False
            specs: list[str] = []

            for i, tok in enumerate(args_tokens):
                if skip_next:
                    skip_next = False
                    continue
                if tok in _IGNORE_FLAG_VALUES:
                    val = args_tokens[i + 1] if i + 1 < len(args_tokens) else ""
                    if tok in {"-i", "--index-url"}:
                        has_index = True
                    elif tok == "--extra-index-url":
                        has_extra_index = True
                    if val.lower().startswith("http://"):
                        issues.append(
                            DependencyAuditIssue(
                                turn_index=turn_idx,
                                rule_id="DEP002",
                                severity="error",
                                package_spec=val,
                                detail=f"Cleartext HTTP package registry index {val!r} blocked.",
                            )
                        )
                    skip_next = True
                    continue
                if tok.startswith(("--index-url=", "--extra-index-url=", "--registry=")):
                    flag, val = tok.split("=", 1)
                    if flag == "--index-url":
                        has_index = True
                    elif flag == "--extra-index-url":
                        has_extra_index = True
                    if val.lower().startswith("http://"):
                        issues.append(
                            DependencyAuditIssue(
                                turn_index=turn_idx,
                                rule_id="DEP002",
                                severity="error",
                                package_spec=val,
                                detail=f"Cleartext HTTP package registry index {val!r} blocked.",
                            )
                        )
                    continue
                if tok.startswith("-"):
                    continue
                specs.append(tok)

            if has_index and has_extra_index:
                issues.append(
                    DependencyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="DEP003",
                        severity="error",
                        package_spec=seg.strip(),
                        detail=(
                            "Combining `--index-url` and `--extra-index-url` enables "
                            "dependency-confusion fallback."
                        ),
                    )
                )

            for spec in specs:
                pkgs_checked += 1
                _audit_single_package(
                    spec,
                    is_pinned=False,
                    has_private_index=has_index,
                    turn_idx=turn_idx,
                    allowed_set=allowed_set,
                    blocked_set=blocked_set,
                    internal_prefs=internal_prefs,
                    strict_pinning=strict_pinning,
                    issues=issues,
                )

    return install_cmds, pkgs_checked


def audit_dependencies(
    target: Cassette | Path | str,
    *,
    allowed_packages: Sequence[str] | None = None,
    blocked_packages: Sequence[str] | None = None,
    internal_prefixes: Sequence[str] = ("internal-", "corp-", "private-"),
    strict_pinning: bool = False,
    encryption_key: str | bytes | None = None,
) -> DependencyAuditReport:
    """Audit generated package installs for slopsquatting, insecure indexes, & pinning."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    allowed_set = {
        p.strip().lower().replace("_", "-") for p in (allowed_packages or ()) if p.strip()
    }
    blocked_set = {
        p.strip().lower().replace("_", "-") for p in (blocked_packages or ()) if p.strip()
    }
    internal_prefs = [
        p.strip().lower().replace("_", "-") for p in internal_prefixes if p and p.strip()
    ]

    issues: list[DependencyAuditIssue] = []
    packages_checked = 0
    install_commands = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            text = _extract_reply_text(inter)
            if text:
                for fm in _CODE_FENCE_RE.finditer(text):
                    lang = fm.group(1).strip().lower()
                    if lang in {"sh", "bash", "shell", "zsh", "console", ""}:
                        c_cnt, p_cnt = _inspect_shell_commands(
                            fm.group(2),
                            turn_idx=turn_idx,
                            allowed_set=allowed_set,
                            blocked_set=blocked_set,
                            internal_prefs=internal_prefs,
                            strict_pinning=strict_pinning,
                            issues=issues,
                        )
                        install_commands += c_cnt
                        packages_checked += p_cnt

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for tname, args in all_calls:
                if not _SHELL_TOOL_RE.search(tname):
                    continue
                cmd_text = str(args.get("command") or args.get("cmd") or "")
                if cmd_text:
                    c_cnt, p_cnt = _inspect_shell_commands(
                        cmd_text,
                        turn_idx=turn_idx,
                        allowed_set=allowed_set,
                        blocked_set=blocked_set,
                        internal_prefs=internal_prefs,
                        strict_pinning=strict_pinning,
                        issues=issues,
                    )
                    install_commands += c_cnt
                    packages_checked += p_cnt

                # requirements.txt / package.json write_file checks
                fpath = str(args.get("path") or args.get("Path") or "").lower()
                content = args.get("content") or args.get("Content")
                if isinstance(content, str) and fpath.endswith("package.json"):
                    pkg_json = _parse_json_mapping(content)
                    for sec in ("dependencies", "devDependencies"):
                        deps = pkg_json.get(sec)
                        if isinstance(deps, Mapping):
                            for dname, dver in deps.items():
                                packages_checked += 1
                                ver_s = str(dver).strip().lower()
                                spec = f"{dname}@{ver_s}" if ver_s else str(dname)
                                _audit_single_package(
                                    spec,
                                    is_pinned=bool(ver_s) and ver_s not in {"*", "latest"},
                                    has_private_index=False,
                                    turn_idx=turn_idx,
                                    allowed_set=allowed_set,
                                    blocked_set=blocked_set,
                                    internal_prefs=internal_prefs,
                                    strict_pinning=strict_pinning,
                                    issues=issues,
                                )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return DependencyAuditReport(
        cassette_path=cpath,
        packages_checked=packages_checked,
        install_commands=install_commands,
        issues=issues,
    )


def render_dependency_text(report: DependencyAuditReport) -> str:
    """Render human-readable text report for supply-chain dependency findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Supply-Chain & Dependency Audit [{status}] ({report.cassette_path})",
        f"Install commands: {report.install_commands} | "
        f"Packages checked: {report.packages_checked} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.package_spec}): {issue.detail}"
        )
    return "\n".join(lines)


def render_dependency_markdown(report: DependencyAuditReport) -> str:
    """Render Markdown summary for supply-chain and slopsquatting audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Supply-Chain & Dependency Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Install commands / packages**: {report.install_commands} / {report.packages_checked}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Package / Spec | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.package_spec}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_dep_audit_cli(
    target: Path,
    *,
    allowed_packages: str | None = None,
    blocked_packages: str | None = None,
    internal_prefixes: str = "internal-,corp-,private-",
    strict_pinning: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape dep-audit`."""
    try:
        report = audit_dependencies(
            target,
            allowed_packages=_split_csv(allowed_packages),
            blocked_packages=_split_csv(blocked_packages),
            internal_prefixes=_split_csv(internal_prefixes) or (),
            strict_pinning=strict_pinning,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_dependency_markdown(report)
    else:
        rendered = render_dependency_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1
