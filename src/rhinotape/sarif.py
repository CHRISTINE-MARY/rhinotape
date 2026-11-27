"""OASIS SARIF v2.1.0 report renderer for `rhinotape verify` security & quality findings."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rhinotape._version import __version__

SARIF_SCHEMA_URL = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/"
    "sarif-2.1/schema/sarif-schema-2.1.0.json"
)
SARIF_VERSION = "2.1.0"

__all__ = [
    "SARIF_SCHEMA_URL",
    "SARIF_VERSION",
    "build_verify_sarif",
    "render_verify_sarif",
]

_RULES: list[dict[str, Any]] = [
    {
        "id": "RHINO001",
        "name": "UnredactedSecretInCassette",
        "shortDescription": {"text": "Unredacted API key or secret token in cassette"},
        "fullDescription": {
            "text": (
                "A recorded LLM cassette appears to contain an unredacted API key, bearer "
                "token, or private key."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "secrets"], "security-severity": "9.0"},
    },
    {
        "id": "RHINO002",
        "name": "UnredactedPIIInCassette",
        "shortDescription": {"text": "Unredacted personally identifiable information (PII)"},
        "fullDescription": {
            "text": (
                "A recorded LLM cassette matches a built-in PII pattern (email, phone, SSN, "
                "credit card, IPv4, or JWT)."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "privacy", "pii"], "security-severity": "7.5"},
    },
    {
        "id": "RHINO003",
        "name": "InvalidCassetteSchema",
        "shortDescription": {"text": "Corrupt or schema-invalid cassette"},
        "fullDescription": {
            "text": "The cassette could not be loaded or failed rhinotape v2 schema validation."
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["reliability", "schema"]},
    },
    {
        "id": "RHINO004",
        "name": "StaleCassette",
        "shortDescription": {"text": "Cassette exceeds maximum allowed age"},
        "fullDescription": {
            "text": "The cassette recorded_at timestamp is older than the configured --max-age."
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["maintainability", "staleness"]},
    },
    {
        "id": "RHINO005",
        "name": "DeprecatedLLMModel",
        "shortDescription": {"text": "Cassette references a deprecated or retired LLM model"},
        "fullDescription": {
            "text": (
                "The cassette records calls to a retired or deprecated LLM model identifier; "
                "plan a migration and re-record."
            )
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["maintainability", "model-lifecycle"]},
    },
    {
        "id": "RHINO006",
        "name": "InvalidCassetteSignature",
        "shortDescription": {"text": "Missing or invalid cassette HMAC integrity signature"},
        "fullDescription": {
            "text": "The cassette failed HMAC-SHA256 integrity signature verification."
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "integrity"], "security-severity": "8.0"},
    },
]


def _normalize_uri(raw_path: str) -> str:
    p = Path(raw_path)
    try:
        rel = p.resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except (OSError, ValueError):
        return p.as_posix().lstrip("/") or p.name


def _result(
    rule_id: str,
    level: str,
    message: str,
    raw_path: str,
    *,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "ruleId": rule_id,
        "level": level,
        "message": {"text": message},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {
                        "uri": _normalize_uri(raw_path),
                        "uriBaseId": "%SRCROOT%",
                    }
                }
            }
        ],
    }
    if properties:
        item["properties"] = properties
    return item


def build_verify_sarif(
    *,
    schema_errors: Sequence[Mapping[str, Any]] = (),
    secret_findings: Sequence[Mapping[str, Any]] = (),
    stale_findings: Sequence[Mapping[str, Any]] = (),
    deprecated_findings: Sequence[Mapping[str, Any]] = (),
    signature_errors: Sequence[Mapping[str, Any]] = (),
    fail_on_deprecated_models: bool = False,
) -> dict[str, Any]:
    """Build an OASIS SARIF v2.1.0 dictionary from `rhinotape verify` findings."""
    results: list[dict[str, Any]] = []

    for err in schema_errors:
        results.append(
            _result(
                "RHINO003",
                "error",
                f"Cassette validation error: {err.get('error', '')}",
                str(err.get("path", "")),
            )
        )

    for hit in secret_findings:
        pattern = str(hit.get("pattern", "secret"))
        is_pii = pattern.startswith("pii_")
        rule_id = "RHINO002" if is_pii else "RHINO001"
        location = str(hit.get("location", ""))
        results.append(
            _result(
                rule_id,
                "error",
                f"Detected {pattern} in cassette at {location}",
                str(hit.get("path", "")),
                properties={"pattern": pattern, "location": location},
            )
        )

    for stale in stale_findings:
        results.append(
            _result(
                "RHINO004",
                "error",
                (
                    f"Cassette recorded {stale.get('age_days')}d ago "
                    f"(exceeds --max-age {stale.get('max_age')})"
                ),
                str(stale.get("path", "")),
            )
        )

    dep_level = "error" if fail_on_deprecated_models else "warning"
    for dep in deprecated_findings:
        results.append(
            _result(
                "RHINO005",
                dep_level,
                f"Deprecated model {dep.get('model')}: {dep.get('notice')}",
                str(dep.get("path", "")),
            )
        )

    for sig in signature_errors:
        results.append(
            _result(
                "RHINO006",
                "error",
                f"Cassette signature verification failed: {sig.get('error', '')}",
                str(sig.get("path", "")),
            )
        )

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "rhinotape",
                        "version": __version__,
                        "informationUri": "https://github.com/Hoaiduc195/rhinotape",
                        "rules": _RULES,
                    }
                },
                "results": results,
            }
        ],
    }


def render_verify_sarif(**kwargs: Any) -> str:
    """Serialize `build_verify_sarif(...)` as strict formatted JSON."""
    payload = build_verify_sarif(**kwargs)
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
