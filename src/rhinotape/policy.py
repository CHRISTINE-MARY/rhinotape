"""Declarative governance, budget, compliance, and security policy engine for LLM cassettes."""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape._version import __version__
from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.crypto import (
    is_encrypted_cassette_path,
    is_encrypted_envelope,
)
from rhinotape.eval_runner import _parse_toml
from rhinotape.models import TapeError, TapeNotFoundError
from rhinotape.pricing import get_deprecation_notice
from rhinotape.sarif import SARIF_SCHEMA_URL, SARIF_VERSION
from rhinotape.scrubbing import (
    BUILTIN_SECRET_PATTERNS,
    REDACTED,
    resolve_pii_patterns,
)

__all__ = [
    "PolicyReport",
    "PolicyViolation",
    "evaluate_policy",
    "load_policy",
    "render_policy_markdown",
    "render_policy_sarif",
    "render_policy_text",
]

_ALLOWED_POLICY_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "exclude_globs",
        "rule_severities",
        "allowed_providers",
        "forbidden_models",
        "forbid_deprecated_models",
        "max_call_cost_usd",
        "max_cassette_cost_usd",
        "max_suite_cost_usd",
        "max_call_tokens",
        "max_cassette_tokens",
        "max_call_latency_ms",
        "max_ttft_ms",
        "max_calls_per_cassette",
        "require_encryption",
        "require_signature",
        "forbid_pii",
        "forbid_secrets",
        "forbid_insecure_http",
        "forbid_prompt_patterns",
        "forbid_output_patterns",
        "max_age_days",
    }
)
_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_RULE_METADATA: dict[str, tuple[str, str]] = {
    "POL000": ("CassetteLoadError", "Cassette could not be loaded or parsed"),
    "POL001": ("DisallowedProvider", "LLM provider is not in allowed_providers"),
    "POL002": ("ForbiddenModel", "Model matches forbidden_models rule"),
    "POL003": ("DeprecatedModel", "Model is deprecated or retired"),
    "POL004": ("CallCostExceeded", "Single interaction cost exceeds max_call_cost_usd"),
    "POL005": ("CallTokensExceeded", "Single interaction tokens exceed max_call_tokens"),
    "POL006": ("CallLatencyExceeded", "Interaction latency exceeds max_call_latency_ms"),
    "POL007": ("TtftExceeded", "Stream TTFT exceeds max_ttft_ms"),
    "POL008": ("InsecureHttpEndpoint", "Non-localhost plaintext HTTP endpoint used"),
    "POL009": ("EncryptionRequired", "Cassette must be encrypted at rest"),
    "POL010": ("SignatureRequired", "Cassette must carry a valid HMAC-SHA256 signature"),
    "POL011": ("CassetteTooOld", "Cassette recorded_at exceeds max_age_days"),
    "POL012": ("UnredactedPii", "Cassette contains unredacted PII"),
    "POL013": ("UnredactedSecret", "Cassette contains potential API secret"),
    "POL014": ("ForbiddenPromptPattern", "Request prompt matched forbidden_prompt_patterns"),
    "POL015": ("ForbiddenOutputPattern", "Model output matched forbidden_output_patterns"),
    "POL016": ("SuiteCostExceeded", "Total suite cost exceeds max_suite_cost_usd"),
    "POL017": ("CassetteCostExceeded", "Cassette total cost exceeds max_cassette_cost_usd"),
    "POL018": ("CassetteTokensExceeded", "Cassette total tokens exceed max_cassette_tokens"),
    "POL019": ("CallsPerCassetteExceeded", "Call count exceeds max_calls_per_cassette"),
}


@dataclass(frozen=True)
class PolicyViolation:
    """Single governance, security, or budget rule violation."""

    rule_id: str
    severity: str
    cassette: str
    interaction_index: int | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "cassette": self.cassette,
            "interaction_index": self.interaction_index,
            "message": self.message,
        }


@dataclass(frozen=True)
class PolicyReport:
    """Aggregate result of evaluating a declarative compliance policy across cassettes."""

    policy_name: str
    cassettes_checked: int
    violations: list[PolicyViolation]

    @property
    def error_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "warning")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "cassettes_checked": self.cassettes_checked,
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "violations": [v.to_dict() for v in self.violations],
        }


def _req_non_neg_float(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Policy field {name!r} must be a non-negative number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"Policy field {name!r} must be finite and >= 0, got {val!r}")
    return fval


def _req_non_neg_int(name: str, val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Policy field {name!r} must be a non-negative int, got {val!r}")
    return val


def _req_str_seq(name: str, val: object) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise ValueError(f"Policy field {name!r} must be a list of non-empty strings.")
    return [x.strip() for x in val]


def _validate_policy_dict(raw: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(raw) - _ALLOWED_POLICY_KEYS)
    if unknown:
        raise ValueError(f"Unknown policy field(s): {', '.join(unknown)}.")
    cfg: dict[str, Any] = {}
    if "name" in raw:
        if not isinstance(raw["name"], str) or not raw["name"].strip():
            raise ValueError("Policy 'name' must be a non-empty string.")
        cfg["name"] = raw["name"].strip()
    else:
        cfg["name"] = "rhinotape-policy"

    for key in ("exclude_globs", "allowed_providers", "forbidden_models"):
        if key in raw:
            cfg[key] = _req_str_seq(key, raw[key])

    for key in (
        "forbid_deprecated_models",
        "require_encryption",
        "require_signature",
        "forbid_secrets",
        "forbid_insecure_http",
    ):
        if key in raw:
            if not isinstance(raw[key], bool):
                raise ValueError(f"Policy field {key!r} must be a bool.")
            cfg[key] = raw[key]

    for key in (
        "max_call_cost_usd",
        "max_cassette_cost_usd",
        "max_suite_cost_usd",
        "max_call_latency_ms",
        "max_ttft_ms",
        "max_age_days",
    ):
        if key in raw:
            cfg[key] = _req_non_neg_float(key, raw[key])

    for key in ("max_call_tokens", "max_cassette_tokens", "max_calls_per_cassette"):
        if key in raw:
            cfg[key] = _req_non_neg_int(key, raw[key])

    if "forbid_pii" in raw:
        fp = raw["forbid_pii"]
        if isinstance(fp, bool):
            cfg["forbid_pii"] = fp
        else:
            cfg["forbid_pii"] = _req_str_seq("forbid_pii", fp)

    for key in ("forbid_prompt_patterns", "forbid_output_patterns"):
        if key in raw:
            pats = _req_str_seq(key, raw[key])
            compiled: list[re.Pattern[str]] = []
            for p_str in pats:
                try:
                    compiled.append(re.compile(p_str))
                except re.error as exc:
                    raise ValueError(f"Invalid regex in {key} {p_str!r}: {exc}") from exc
            cfg[key] = compiled

    if "rule_severities" in raw:
        sevs = raw["rule_severities"]
        if not isinstance(sevs, dict):
            raise ValueError("Policy 'rule_severities' must be a dict/table.")
        norm_sevs: dict[str, str] = {}
        for rk, rv in sevs.items():
            if not isinstance(rv, str) or rv.strip().lower() not in {"error", "warning"}:
                raise ValueError(
                    f"rule_severities[{rk!r}] must be 'error' or 'warning', got {rv!r}"
                )
            norm_sevs[str(rk).strip()] = rv.strip().lower()
        cfg["rule_severities"] = norm_sevs
    else:
        cfg["rule_severities"] = {}

    return cfg


def load_policy(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load and validate a compliance policy from a .toml/.json file or dictionary."""
    if isinstance(source, dict):
        return _validate_policy_dict(source)
    path = Path(source)
    if not path.exists() or not path.is_file():
        raise TapeNotFoundError(f"Policy file not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in {".toml", ".json"}:
        raise ValueError(
            f"Unsupported policy file extension {path.suffix!r}; expected .toml or .json."
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TapeError(f"Failed to read policy file {path}: {exc}") from exc
    if suffix == ".json":
        try:
            data = json.loads(
                text,
                parse_constant=lambda c: (_ for _ in ()).throw(
                    ValueError(f"Non-finite constant {c!r} in policy")
                ),
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Malformed JSON policy {path}: {exc}") from exc
    else:
        data = _parse_toml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Policy file {path} must contain a mapping/table.")
    return _validate_policy_dict(data)


def _is_cassette_encrypted_on_disk(path: Path) -> bool:
    if is_encrypted_cassette_path(path.name):
        return True
    try:
        with path.open("rb") as f:
            prefix = f.read(4096)
    except OSError:
        return False
    return is_encrypted_envelope(prefix)


def _recorded_datetime(cassette: Cassette, path: Path) -> datetime:
    if cassette.recorded_at:
        raw = cassette.recorded_at
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _interaction_scan_blobs(cassette: Cassette) -> list[tuple[int, str]]:
    blobs: list[tuple[int, str]] = []
    for idx, inter in enumerate(cassette.interactions):
        parts: list[str] = [inter.request.url]
        for k, v in inter.request.headers.items():
            if v != REDACTED:
                parts.append(f"{k}: {v}")
        if inter.request.body is not None:
            parts.append(
                inter.request.body
                if isinstance(inter.request.body, str)
                else json.dumps(inter.request.body, ensure_ascii=False)
            )
        for k, v in inter.response.headers.items():
            if v != REDACTED:
                parts.append(f"{k}: {v}")
        if inter.response.body is not None:
            parts.append(
                inter.response.body
                if isinstance(inter.response.body, str)
                else json.dumps(inter.response.body, ensure_ascii=False)
            )
        if inter.response.stream_chunks:
            parts.append("".join(inter.response.stream_chunks))
        if inter.llm.text:
            parts.append(inter.llm.text)
        blobs.append((idx, "\n".join(parts)))
    return blobs


def evaluate_policy(
    target: str | Path,
    policy: str | Path | dict[str, Any],
    *,
    encryption_key: str | bytes | None = None,
    signing_key: str | bytes | None = None,
) -> PolicyReport:
    """Evaluate all cassettes under `target` against a declarative compliance `policy`."""
    cfg = load_policy(policy)
    root = Path(target)
    if not root.exists():
        raise TapeNotFoundError(f"Policy target not found: {root}")
    if root.is_file():
        files = [root]
        base_dir = root.parent
    else:
        files = iter_cassette_files(root)
        base_dir = root

    excludes: list[str] = cfg.get("exclude_globs", [])
    sevs: dict[str, str] = cfg.get("rule_severities", {})

    def _sev(rule_id: str, rule_key: str, default: str = "error") -> str:
        return sevs.get(rule_id) or sevs.get(rule_key) or default

    violations: list[PolicyViolation] = []
    checked_count = 0
    suite_cost = 0.0
    now_utc = datetime.now(timezone.utc)

    pii_cfg = cfg.get("forbid_pii")
    pii_patterns = resolve_pii_patterns(pii_cfg) if pii_cfg else ()
    secret_patterns = BUILTIN_SECRET_PATTERNS if cfg.get("forbid_secrets") else ()
    allowed_provs = (
        {p.lower() for p in cfg["allowed_providers"]} if "allowed_providers" in cfg else None
    )
    forbidden_models: list[str] = [m.lower() for m in cfg.get("forbidden_models", [])]

    for file_path in files:
        try:
            rel_label = file_path.relative_to(base_dir).as_posix()
        except ValueError:
            rel_label = file_path.as_posix()
        if any(fnmatch.fnmatchcase(rel_label, pat) for pat in excludes):
            continue

        checked_count += 1
        if cfg.get("require_encryption") and not _is_cassette_encrypted_on_disk(file_path):
            violations.append(
                PolicyViolation(
                    rule_id="POL009",
                    severity=_sev("POL009", "require_encryption"),
                    cassette=rel_label,
                    interaction_index=None,
                    message="Cassette is not encrypted at rest (require_encryption=true).",
                )
            )

        try:
            cassette = Cassette.load(file_path, encryption_key=encryption_key)
        except (TapeError, OSError, ValueError) as exc:
            violations.append(
                PolicyViolation(
                    rule_id="POL000",
                    severity=_sev("POL000", "cassette_load"),
                    cassette=rel_label,
                    interaction_index=None,
                    message=f"Failed to load cassette: {exc}",
                )
            )
            continue

        if cfg.get("require_signature"):
            sig_ok = False
            try:
                sig_ok = cassette.verify_signature(signing_key)
            except TapeError:
                sig_ok = False
            if not sig_ok:
                violations.append(
                    PolicyViolation(
                        rule_id="POL010",
                        severity=_sev("POL010", "require_signature"),
                        cassette=rel_label,
                        interaction_index=None,
                        message=(
                            "Missing or invalid HMAC-SHA256 signature (require_signature=true)."
                        ),
                    )
                )

        if "max_age_days" in cfg:
            age_days = (now_utc - _recorded_datetime(cassette, file_path)).total_seconds() / 86400.0
            if age_days > cfg["max_age_days"]:
                violations.append(
                    PolicyViolation(
                        rule_id="POL011",
                        severity=_sev("POL011", "max_age_days"),
                        cassette=rel_label,
                        interaction_index=None,
                        message=(
                            f"Cassette age {age_days:.2f}d exceeds "
                            f"max_age_days={cfg['max_age_days']}."
                        ),
                    )
                )

        if (
            "max_calls_per_cassette" in cfg
            and len(cassette.interactions) > cfg["max_calls_per_cassette"]
        ):
            violations.append(
                PolicyViolation(
                    rule_id="POL019",
                    severity=_sev("POL019", "max_calls_per_cassette"),
                    cassette=rel_label,
                    interaction_index=None,
                    message=(
                        f"Call count {len(cassette.interactions)} > "
                        f"max_calls_per_cassette={cfg['max_calls_per_cassette']}."
                    ),
                )
            )

        cas_cost = 0.0
        cas_tokens = 0
        scan_blobs = _interaction_scan_blobs(cassette) if (pii_patterns or secret_patterns) else []
        blobs_by_idx = dict(scan_blobs)

        for idx, inter in enumerate(cassette.interactions):
            cost = (
                inter.llm.estimated_cost_usd if math.isfinite(inter.llm.estimated_cost_usd) else 0.0
            )
            cas_cost += cost
            tokens = inter.llm.usage.total_tokens
            cas_tokens += tokens

            if allowed_provs is not None and inter.llm.provider.lower() not in allowed_provs:
                violations.append(
                    PolicyViolation(
                        rule_id="POL001",
                        severity=_sev("POL001", "allowed_providers"),
                        cassette=rel_label,
                        interaction_index=idx,
                        message=(
                            f"Provider {inter.llm.provider!r} is not in "
                            f"allowed_providers={cfg['allowed_providers']!r}."
                        ),
                    )
                )

            model_lower = (inter.llm.model or "").lower()
            if forbidden_models and inter.llm.model:
                for pat in forbidden_models:
                    if fnmatch.fnmatchcase(model_lower, pat):
                        violations.append(
                            PolicyViolation(
                                rule_id="POL002",
                                severity=_sev("POL002", "forbidden_models"),
                                cassette=rel_label,
                                interaction_index=idx,
                                message=(
                                    f"Model {inter.llm.model!r} matched forbidden pattern {pat!r}."
                                ),
                            )
                        )
                        break

            if cfg.get("forbid_deprecated_models") and inter.llm.model:
                notice = get_deprecation_notice(inter.llm.model)
                if notice is not None:
                    violations.append(
                        PolicyViolation(
                            rule_id="POL003",
                            severity=_sev("POL003", "forbid_deprecated_models"),
                            cassette=rel_label,
                            interaction_index=idx,
                            message=f"Deprecated model {inter.llm.model!r}: {notice}",
                        )
                    )

            if "max_call_cost_usd" in cfg and cost > cfg["max_call_cost_usd"]:
                violations.append(
                    PolicyViolation(
                        rule_id="POL004",
                        severity=_sev("POL004", "max_call_cost_usd"),
                        cassette=rel_label,
                        interaction_index=idx,
                        message=(
                            f"Call cost ${cost:.6f} > "
                            f"max_call_cost_usd=${cfg['max_call_cost_usd']:.6f}."
                        ),
                    )
                )

            if "max_call_tokens" in cfg and tokens > cfg["max_call_tokens"]:
                violations.append(
                    PolicyViolation(
                        rule_id="POL005",
                        severity=_sev("POL005", "max_call_tokens"),
                        cassette=rel_label,
                        interaction_index=idx,
                        message=f"Call tokens {tokens} > max_call_tokens={cfg['max_call_tokens']}.",
                    )
                )

            if (
                "max_call_latency_ms" in cfg
                and math.isfinite(inter.latency_ms)
                and inter.latency_ms > cfg["max_call_latency_ms"]
            ):
                violations.append(
                    PolicyViolation(
                        rule_id="POL006",
                        severity=_sev("POL006", "max_call_latency_ms"),
                        cassette=rel_label,
                        interaction_index=idx,
                        message=(
                            f"Call latency {inter.latency_ms:.1f}ms > "
                            f"max_call_latency_ms={cfg['max_call_latency_ms']:.1f}ms."
                        ),
                    )
                )

            if (
                "max_ttft_ms" in cfg
                and inter.llm.ttft_ms is not None
                and inter.llm.ttft_ms > cfg["max_ttft_ms"]
            ):
                violations.append(
                    PolicyViolation(
                        rule_id="POL007",
                        severity=_sev("POL007", "max_ttft_ms"),
                        cassette=rel_label,
                        interaction_index=idx,
                        message=(
                            f"TTFT {inter.llm.ttft_ms:.1f}ms > "
                            f"max_ttft_ms={cfg['max_ttft_ms']:.1f}ms."
                        ),
                    )
                )

            if cfg.get("forbid_insecure_http"):
                parsed_url = urlsplit(inter.request.url)
                host = (parsed_url.hostname or "").lower()
                if parsed_url.scheme.lower() == "http" and host not in _LOCAL_HOSTS:
                    violations.append(
                        PolicyViolation(
                            rule_id="POL008",
                            severity=_sev("POL008", "forbid_insecure_http"),
                            cassette=rel_label,
                            interaction_index=idx,
                            message=(
                                f"Plaintext non-local HTTP URL forbidden: {inter.request.url!r}."
                            ),
                        )
                    )

            blob = blobs_by_idx.get(idx, "")
            if pii_patterns and any(p.search(blob) for p in pii_patterns):
                violations.append(
                    PolicyViolation(
                        rule_id="POL012",
                        severity=_sev("POL012", "forbid_pii"),
                        cassette=rel_label,
                        interaction_index=idx,
                        message="Unredacted PII pattern matched inside interaction.",
                    )
                )

            if secret_patterns:
                for sec_name, sec_re in secret_patterns:
                    if sec_re.search(blob):
                        violations.append(
                            PolicyViolation(
                                rule_id="POL013",
                                severity=_sev("POL013", "forbid_secrets"),
                                cassette=rel_label,
                                interaction_index=idx,
                                message=(
                                    f"Unredacted secret ({sec_name}) matched inside interaction."
                                ),
                            )
                        )
                        break

            if cfg.get("forbid_prompt_patterns"):
                req_blob = (
                    inter.request.body
                    if isinstance(inter.request.body, str)
                    else json.dumps(inter.request.body, ensure_ascii=False)
                )
                for pat in cfg["forbid_prompt_patterns"]:
                    if pat.search(req_blob):
                        violations.append(
                            PolicyViolation(
                                rule_id="POL014",
                                severity=_sev("POL014", "forbid_prompt_patterns"),
                                cassette=rel_label,
                                interaction_index=idx,
                                message=(
                                    f"Request prompt matched forbidden pattern {pat.pattern!r}."
                                ),
                            )
                        )
                        break

            if cfg.get("forbid_output_patterns"):
                out_parts = [inter.llm.text]
                if inter.response.stream_chunks:
                    out_parts.append("".join(inter.response.stream_chunks))
                elif inter.response.body is not None:
                    out_parts.append(json.dumps(inter.response.body, ensure_ascii=False))
                out_blob = "\n".join(out_parts)
                for pat in cfg["forbid_output_patterns"]:
                    if pat.search(out_blob):
                        violations.append(
                            PolicyViolation(
                                rule_id="POL015",
                                severity=_sev("POL015", "forbid_output_patterns"),
                                cassette=rel_label,
                                interaction_index=idx,
                                message=f"Model output matched forbidden pattern {pat.pattern!r}.",
                            )
                        )
                        break

        suite_cost += cas_cost
        if "max_cassette_cost_usd" in cfg and cas_cost > cfg["max_cassette_cost_usd"]:
            violations.append(
                PolicyViolation(
                    rule_id="POL017",
                    severity=_sev("POL017", "max_cassette_cost_usd"),
                    cassette=rel_label,
                    interaction_index=None,
                    message=(
                        f"Cassette cost ${cas_cost:.6f} > "
                        f"max_cassette_cost_usd=${cfg['max_cassette_cost_usd']:.6f}."
                    ),
                )
            )
        if "max_cassette_tokens" in cfg and cas_tokens > cfg["max_cassette_tokens"]:
            violations.append(
                PolicyViolation(
                    rule_id="POL018",
                    severity=_sev("POL018", "max_cassette_tokens"),
                    cassette=rel_label,
                    interaction_index=None,
                    message=(
                        f"Cassette tokens {cas_tokens} > "
                        f"max_cassette_tokens={cfg['max_cassette_tokens']}."
                    ),
                )
            )

    if "max_suite_cost_usd" in cfg and suite_cost > cfg["max_suite_cost_usd"]:
        violations.append(
            PolicyViolation(
                rule_id="POL016",
                severity=_sev("POL016", "max_suite_cost_usd"),
                cassette=".",
                interaction_index=None,
                message=(
                    f"Suite cost ${suite_cost:.6f} > "
                    f"max_suite_cost_usd=${cfg['max_suite_cost_usd']:.6f}."
                ),
            )
        )

    return PolicyReport(
        policy_name=str(cfg["name"]),
        cassettes_checked=checked_count,
        violations=violations,
    )


def render_policy_text(report: PolicyReport) -> str:
    """Render a compact human-readable policy compliance summary."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Policy {report.policy_name!r}: {status} "
        f"({report.cassettes_checked} cassette(s), "
        f"{report.error_count} error(s), {report.warning_count} warning(s))",
    ]
    for v in report.violations:
        loc = f"#{v.interaction_index}" if v.interaction_index is not None else "*"
        lines.append(f"  [{v.severity.upper()}] {v.rule_id} {v.cassette} [{loc}]: {v.message}")
    return "\n".join(lines) + "\n"


def render_policy_markdown(report: PolicyReport) -> str:
    """Render a Markdown table summary of policy violations."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"### rhinotape Policy: {report.policy_name} ({status})",
        "",
        (
            f"Checked **{report.cassettes_checked}** cassette(s) | "
            f"Errors: **{report.error_count}** | Warnings: **{report.warning_count}**"
        ),
        "",
    ]
    if report.violations:
        lines.extend(
            [
                "| Severity | Rule | Cassette | Call | Message |",
                "| :---: | :--- | :--- | ---: | :--- |",
            ]
        )
        for v in report.violations:
            loc = str(v.interaction_index) if v.interaction_index is not None else "file"
            safe_msg = v.message.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {v.severity.upper()} | `{v.rule_id}` | `{v.cassette}` | {loc} | {safe_msg} |"
            )
    else:
        lines.append("All compliance checks passed cleanly.")
    return "\n".join(lines) + "\n"


def render_policy_sarif(report: PolicyReport) -> str:
    """Render OASIS SARIF v2.1.0 JSON output for policy compliance findings."""
    rules_arr = [
        {
            "id": rid,
            "name": name,
            "shortDescription": {"text": desc},
        }
        for rid, (name, desc) in sorted(_RULE_METADATA.items())
    ]
    results = [
        {
            "ruleId": v.rule_id,
            "level": "warning" if v.severity == "warning" else "error",
            "message": {"text": v.message},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": v.cassette}}}],
        }
        for v in report.violations
    ]
    doc = {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": f"rhinotape-policy:{report.policy_name}",
                        "version": __version__,
                        "rules": rules_arr,
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(doc, indent=2) + "\n"


def write_policy_output(output: Path, content: str) -> None:
    """Atomically write rendered policy report to `output`."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=f".{output.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, output)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
