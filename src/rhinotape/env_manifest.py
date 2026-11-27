"""Environment variable manifest inspector, .env template, and GitHub CI workflow generator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rhinotape.cas_store import LOCKFILE_NAME
from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.crypto import (
    ENCRYPTION_KEY_ENV,
    SIGNING_KEY_ENV,
    is_encrypted_cassette_path,
    is_encrypted_envelope,
)
from rhinotape.models import TapeNotFoundError
from rhinotape.pseudonymize import PSEUDO_SALT_ENV

__all__ = [
    "EnvManifestReport",
    "EnvRequirement",
    "inspect_env_requirements",
    "render_dotenv_template",
    "render_github_workflow_yaml",
]


@dataclass(frozen=True)
class EnvRequirement:
    """Single environment variable required for replay, verification, or live re-recording."""

    name: str
    required_for_replay: bool
    required_for_record: bool
    category: str
    description: str
    example_value: str
    detected_in: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "required_for_replay": self.required_for_replay,
            "required_for_record": self.required_for_record,
            "category": self.category,
            "description": self.description,
            "example_value": self.example_value,
            "detected_in": list(self.detected_in),
        }


@dataclass(frozen=True)
class EnvManifestReport:
    """Environment, cryptographic key, and CI secret requirements for a cassette suite."""

    target: str
    cassettes_scanned: int
    encrypted_cassettes: int
    signed_cassettes: int
    providers_detected: tuple[str, ...]
    requirements: tuple[EnvRequirement, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "cassettes_scanned": self.cassettes_scanned,
            "encrypted_cassettes": self.encrypted_cassettes,
            "signed_cassettes": self.signed_cassettes,
            "providers_detected": list(self.providers_detected),
            "requirements": [r.to_dict() for r in self.requirements],
        }


@dataclass
class _EnvAccumulator:
    name: str
    category: str
    description: str
    example_value: str
    required_for_replay: bool = False
    required_for_record: bool = False
    sources: list[str] = field(default_factory=list)


def _record_req(
    acc: dict[str, _EnvAccumulator],
    *,
    name: str,
    category: str,
    description: str,
    example_value: str,
    required_for_replay: bool,
    required_for_record: bool,
    source: str,
) -> None:
    entry = acc.get(name)
    if entry is None:
        entry = _EnvAccumulator(
            name=name,
            category=category,
            description=description,
            example_value=example_value,
        )
        acc[name] = entry
    entry.required_for_replay = entry.required_for_replay or required_for_replay
    entry.required_for_record = entry.required_for_record or required_for_record
    if source and source not in entry.sources:
        entry.sources.append(source)


def _register_provider_vars(
    provider_raw: str,
    url_raw: str,
    *,
    source: str,
    providers: set[str],
    acc: dict[str, _EnvAccumulator],
) -> None:
    prov = provider_raw.lower()
    url = url_raw.lower()
    if "openai.azure.com" in url:
        providers.add("azure_openai")
        _record_req(
            acc,
            name="AZURE_OPENAI_API_KEY",
            category="provider_auth",
            description="Azure OpenAI API key for live re-recording.",
            example_value="replace-with-azure-openai-key",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )
        return
    if "openai" in prov or "api.openai.com" in url:
        providers.add("openai")
        _record_req(
            acc,
            name="OPENAI_API_KEY",
            category="provider_auth",
            description="OpenAI API key for live re-recording.",
            example_value="sk-proj-replace-me",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )
    if "anthropic" in prov or "api.anthropic.com" in url:
        providers.add("anthropic")
        _record_req(
            acc,
            name="ANTHROPIC_API_KEY",
            category="provider_auth",
            description="Anthropic API key for live re-recording.",
            example_value="sk-ant-replace-me",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )
    if "gemini" in prov or "generativelanguage.googleapis.com" in url:
        providers.add("gemini")
        _record_req(
            acc,
            name="GEMINI_API_KEY",
            category="provider_auth",
            description="Google Gemini API key for live re-recording.",
            example_value="AIza-replace-me",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )
    if "bedrock" in prov or "amazonaws.com" in url:
        providers.add("bedrock")
        _record_req(
            acc,
            name="AWS_ACCESS_KEY_ID",
            category="provider_auth",
            description="AWS access key ID for Amazon Bedrock recording.",
            example_value="AKIA_REPLACE_ME",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )
        _record_req(
            acc,
            name="AWS_SECRET_ACCESS_KEY",
            category="provider_auth",
            description="AWS secret access key for Amazon Bedrock recording.",
            example_value="replace-with-aws-secret",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )
        _record_req(
            acc,
            name="AWS_REGION",
            category="provider_auth",
            description="AWS region for Amazon Bedrock endpoints.",
            example_value="us-east-1",
            required_for_replay=False,
            required_for_record=True,
            source=source,
        )


def inspect_env_requirements(
    target: Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> EnvManifestReport:
    """Inspect cassette(s) and lockfiles to enumerate required replay and record env vars."""
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Environment manifest target not found: {path}")

    files = [path] if path.is_file() else sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")

    acc: dict[str, _EnvAccumulator] = {}
    providers: set[str] = set()
    encrypted_count = 0
    signed_count = 0

    for fpath in files:
        fname = fpath.name
        raw_head = fpath.read_bytes()[:4096]
        is_enc = is_encrypted_cassette_path(fname) or is_encrypted_envelope(raw_head)
        if is_enc:
            encrypted_count += 1
            _record_req(
                acc,
                name=ENCRYPTION_KEY_ENV,
                category="crypto",
                description="Passphrase or key material used to decrypt encrypted cassettes.",
                example_value="replace-with-cassette-passphrase",
                required_for_replay=True,
                required_for_record=True,
                source=fname,
            )
            if encryption_key is None:
                continue

        cas = Cassette.load(fpath, encryption_key=encryption_key)
        if "signature" in cas.metadata:
            signed_count += 1
            _record_req(
                acc,
                name=SIGNING_KEY_ENV,
                category="signing",
                description="HMAC-SHA256 signing key to verify signed cassette integrity.",
                example_value="replace-with-hmac-signing-key",
                required_for_replay=True,
                required_for_record=True,
                source=fname,
            )
        if cas.metadata.get("pseudonymized") or "[PSEUDO:" in cas.to_json(indent=None):
            _record_req(
                acc,
                name=PSEUDO_SALT_ENV,
                category="crypto",
                description="Deterministic salt used to pseudonymize sensitive fixture values.",
                example_value="replace-with-pseudo-salt",
                required_for_replay=False,
                required_for_record=True,
                source=fname,
            )
        for inter in cas.interactions:
            _register_provider_vars(
                inter.llm.provider,
                inter.request.url,
                source=fname,
                providers=providers,
                acc=acc,
            )

    if path.is_dir():
        lock_path = path / LOCKFILE_NAME
        if lock_path.is_file():
            lock_txt = lock_path.read_text(encoding="utf-8")
            if "s3://" in lock_txt:
                for aws_var, desc, ex in (
                    (
                        "AWS_ACCESS_KEY_ID",
                        "AWS access key ID for S3 remote cassette store.",
                        "AKIA_REPLACE_ME",
                    ),
                    (
                        "AWS_SECRET_ACCESS_KEY",
                        "AWS secret access key for S3 remote cassette store.",
                        "replace-with-aws-secret",
                    ),
                ):
                    _record_req(
                        acc,
                        name=aws_var,
                        category="remote_store",
                        description=desc,
                        example_value=ex,
                        required_for_replay=True,
                        required_for_record=True,
                        source=LOCKFILE_NAME,
                    )
            if "http://" in lock_txt or "https://" in lock_txt:
                _record_req(
                    acc,
                    name="RHINOTAPE_CAS_TOKEN",
                    category="remote_store",
                    description="Bearer token for remote HTTP/CAS cassette storage.",
                    example_value="replace-with-cas-token",
                    required_for_replay=True,
                    required_for_record=True,
                    source=LOCKFILE_NAME,
                )

    _record_req(
        acc,
        name="RHINOTAPE_MODE",
        category="runtime",
        description="Replay mode override (`replay` in CI, `once` or `record` locally).",
        example_value="replay",
        required_for_replay=False,
        required_for_record=False,
        source="runtime",
    )

    category_order = {
        "crypto": 0,
        "signing": 1,
        "remote_store": 2,
        "provider_auth": 3,
        "runtime": 4,
    }
    ordered = sorted(
        acc.values(),
        key=lambda e: (category_order.get(e.category, 9), e.name),
    )
    reqs = tuple(
        EnvRequirement(
            name=e.name,
            required_for_replay=e.required_for_replay,
            required_for_record=e.required_for_record,
            category=e.category,
            description=e.description,
            example_value=e.example_value,
            detected_in=tuple(sorted(e.sources)),
        )
        for e in ordered
    )

    return EnvManifestReport(
        target=str(path),
        cassettes_scanned=len(files),
        encrypted_cassettes=encrypted_count,
        signed_cassettes=signed_count,
        providers_detected=tuple(sorted(providers)),
        requirements=reqs,
    )


def render_dotenv_template(report: EnvManifestReport, *, mode: str = "all") -> str:
    """Render a safe `.env.example` template filtered for `all`, `replay`, or `record`."""
    if mode not in {"all", "replay", "record"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of ('all', 'replay', 'record').")

    lines = [
        f"# rhinotape environment template for: {report.target}",
        f"# Mode filter: {mode} | Cassettes scanned: {report.cassettes_scanned}",
    ]

    if mode == "replay":
        selected = [
            r for r in report.requirements if r.required_for_replay or r.category == "runtime"
        ]
        lines.append("")
        lines.append("# --- Replay / CI ---")
        for req in selected:
            lines.append(f"# {req.description}")
            lines.append(f"{req.name}={req.example_value}")
        return "\n".join(lines) + "\n"

    if mode == "record":
        selected = [
            r for r in report.requirements if r.required_for_record or r.category == "runtime"
        ]
        lines.append("")
        lines.append("# --- Live Recording ---")
        for req in selected:
            lines.append(f"# {req.description}")
            lines.append(f"{req.name}={req.example_value}")
        return "\n".join(lines) + "\n"

    replay_reqs = [r for r in report.requirements if r.required_for_replay]
    record_only = [
        r for r in report.requirements if not r.required_for_replay and r.required_for_record
    ]
    runtime_reqs = [r for r in report.requirements if r.category == "runtime"]

    if replay_reqs:
        lines.append("")
        lines.append("# --- Replay / CI ---")
        for req in replay_reqs:
            lines.append(f"# {req.description}")
            lines.append(f"{req.name}={req.example_value}")

    if record_only:
        lines.append("")
        lines.append("# --- Live Recording Only ---")
        for req in record_only:
            lines.append(f"# {req.description}")
            lines.append(f"{req.name}={req.example_value}")

    if runtime_reqs:
        lines.append("")
        lines.append("# --- Runtime ---")
        for req in runtime_reqs:
            lines.append(f"# {req.description}")
            lines.append(f"{req.name}={req.example_value}")

    return "\n".join(lines) + "\n"


def render_github_workflow_yaml(report: EnvManifestReport) -> str:
    """Render a deterministic GitHub Actions CI workflow YAML wiring replay secrets."""
    replay_reqs = [r for r in report.requirements if r.required_for_replay]
    lines = [
        "name: rhinotape CI",
        "",
        "on:",
        "  push:",
        "  pull_request:",
        "",
        "jobs:",
        "  replay-tests:",
        "    runs-on: ubuntu-latest",
        "    steps:",
        "      - uses: actions/checkout@v4",
        "      - uses: astral-sh/setup-uv@v4",
        "      - name: Run replay test suite",
        "        env:",
        "          RHINOTAPE_MODE: replay",
    ]
    for req in replay_reqs:
        lines.append(f"          {req.name}: ${{{{ secrets.{req.name} }}}}")
    lines.append("        run: uv run pytest -q")
    return "\n".join(lines) + "\n"


def run_env_template_cli(
    target: Path,
    *,
    output_format: str = "dotenv",
    mode: str = "all",
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Generate .env or GitHub CI workflow manifests from cassette fixtures via CLI."""
    report = inspect_env_requirements(target, encryption_key=encryption_key)
    if output_format == "json":
        rendered = json.dumps(report.to_dict(), indent=2) + "\n"
    elif output_format == "github-workflow":
        rendered = render_github_workflow_yaml(report)
    else:
        rendered = render_dotenv_template(report, mode=mode)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered.rstrip("\n"))
    return 0
