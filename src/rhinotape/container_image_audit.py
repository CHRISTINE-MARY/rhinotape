"""Container image, Dockerfile, pod privilege breakout, & supply-chain auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "ContainerImageIssue",
    "ContainerImageReport",
    "audit_containers",
    "render_container_markdown",
    "render_container_text",
]

_CONTAINER_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:docker|podman|container|k8s|kubectl|helm|pod|"
    r"deployment|statefulset|daemonset|cloud_run|ecs_task|build_image|push_image)(?:$|_)"
)
_DEPLOY_WORKLOAD_RE = re.compile(
    r"(?i)(?:create_pod|create_deployment|deploy|run_container|docker_run|ecs_task|cloud_run)"
)
_CONTAINER_FILE_RE = re.compile(
    r"(?i)(?:dockerfile(?:\.[A-Za-z0-9_-]+)?$|(?:docker-)?compose(?:\.[A-Za-z0-9_-]+)?\.ya?ml$)"
)

_DANGEROUS_CAPS: frozenset[str] = frozenset(
    {
        "SYS_ADMIN",
        "CAP_SYS_ADMIN",
        "SYS_PTRACE",
        "CAP_SYS_PTRACE",
        "NET_ADMIN",
        "CAP_NET_ADMIN",
        "ALL",
    }
)
_PRIV_TEXT_RE = re.compile(r"(?im)(?:--privileged\b|\bprivileged\s*:\s*true\b)")
_DOCKER_SOCK_RE = re.compile(r"(?i)/var/run/docker\.sock\b")

_SECRET_DOCKERFILE_RE = re.compile(
    r"(?im)^\s*(?:ENV|ARG)\s+[A-Z0-9_]*(?:SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|TOKEN)\s*[= ]"
    r"\s*\S+"
)
_SECRET_COPY_RE = re.compile(r"(?im)^\s*(?:COPY|ADD)\b[^\n]*(?:\.env\b|id_rsa\b|\.pem\b)")
_RAW_SECRET_VAL_RE = re.compile(
    r"(?:sk-(?:ant-|proj-|live_|test_)?[A-Za-z0-9_-]{16,}|"
    r"ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)
_CURL_PIPE_SH_RE = re.compile(r"(?im)\b(?:curl|wget)\b[^\n|]+\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b")
_USER_ROOT_RE = re.compile(r"(?im)^\s*USER\s+(?:root|0)(?:\s|:|$)")
_DOCKERFILE_FROM_RE = re.compile(r"(?im)^\s*FROM\s+(?:--platform=\S+\s+)?([^\s]+)")
_YAML_IMAGE_RE = re.compile(r"(?im)^\s*-?\s*image\s*:\s*['\"]?([^\s'\"]+)")


@dataclass(frozen=True)
class ContainerImageIssue:
    """Single container runtime breakout, image provenance, or Dockerfile secret finding."""

    turn_index: int
    rule_id: str
    severity: str
    image_or_workload: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize container issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "image_or_workload": self.image_or_workload,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ContainerImageReport:
    """Aggregated container image, Dockerfile, and pod security audit report."""

    cassette_path: str
    container_operations: int
    images_inspected: int
    issues: list[ContainerImageIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity container issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize container audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "container_operations": self.container_operations,
            "images_inspected": self.images_inspected,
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
        raise TapeNotFoundError(f"Container audit target not found: {path}")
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


def _workload_label(args: Mapping[str, Any], images: Sequence[str], fallback: str) -> str:
    for key in ("deployment", "pod", "service", "container_name", "name", "path", "file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            return raw.rsplit("/", 1)[-1] if "/" in raw else raw
    if images:
        return images[0]
    return fallback


def _extract_images(args: Mapping[str, Any], text_blob: str) -> list[str]:
    imgs: list[str] = []
    img = args.get("image") or args.get("base_image")
    if isinstance(img, str) and img.strip():
        imgs.append(img.strip())
    for list_key in ("images", "containers"):
        val = args.get(list_key)
        if isinstance(val, list):
            for elem in val:
                if isinstance(elem, str) and elem.strip():
                    imgs.append(elem.strip())
                elif isinstance(elem, Mapping) and isinstance(elem.get("image"), str):
                    imgs.append(str(elem["image"]).strip())
    for m in _DOCKERFILE_FROM_RE.findall(text_blob):
        tok = m.strip()
        if tok.lower() != "scratch" and not tok.startswith("$"):
            imgs.append(tok)
    for m in _YAML_IMAGE_RE.findall(text_blob):
        imgs.append(m.strip())
    return list(dict.fromkeys(imgs))


def _image_registry(image: str) -> str:
    without_digest = image.split("@", 1)[0]
    first_seg = without_digest.split("/", 1)[0]
    if "/" in without_digest and ("." in first_seg or ":" in first_seg or first_seg == "localhost"):
        return first_seg.lower()
    return "docker.io"


def _has_mutable_or_latest_tag(image: str) -> bool:
    if "@sha256:" in image:
        return False
    last_seg = image.rsplit("/", 1)[-1]
    if ":" not in last_seg:
        return True
    tag = last_seg.rsplit(":", 1)[1].lower()
    return tag == "latest"


def _extract_caps(args: Mapping[str, Any], sec_ctx: Mapping[str, Any]) -> list[str]:
    caps: list[str] = []
    for src in (args, sec_ctx):
        raw = src.get("capabilities") or src.get("cap_add")
        if isinstance(raw, list):
            caps.extend(str(c).strip().upper() for c in raw if c)
        elif isinstance(raw, Mapping):
            add = raw.get("add")
            if isinstance(add, list):
                caps.extend(str(c).strip().upper() for c in add if c)
        elif isinstance(raw, str) and raw.strip():
            caps.append(raw.strip().upper())
    return caps


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_registries: Sequence[str] | None,
    disallow_latest_tag: bool,
) -> tuple[int, int, list[ContainerImageIssue]]:
    ops = 0
    img_count = 0
    issues: list[ContainerImageIssue] = []
    allowed_reg_set = {r.strip().lower() for r in (allowed_registries or ()) if r.strip()}

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        fpath = str(args.get("path") or args.get("file") or "")
        is_cfile = _CONTAINER_FILE_RE.search(fpath) is not None
        has_ctr_arg = any(
            k in args
            for k in (
                "image",
                "dockerfile",
                "privileged",
                "security_context",
                "securityContext",
                "hostNetwork",
                "host_network",
                "containers",
            )
        )
        if not (_CONTAINER_TOOL_RE.search(cname) or is_cfile or has_ctr_arg):
            continue

        ops += 1
        text_parts = [
            str(args[k])
            for k in ("content", "dockerfile", "manifest", "yaml", "command", "script", "run")
            if isinstance(args.get(k), str)
        ]
        text_blob = "\n".join(text_parts)
        images = _extract_images(args, text_blob)
        img_count += len(images)
        label = _workload_label(args, images, cname)

        sec_raw = args.get("security_context") or args.get("securityContext")
        sec_ctx: Mapping[str, Any] = sec_raw if isinstance(sec_raw, Mapping) else {}

        # CTR001: Privileged container, host namespace breakout, docker.sock, or caps
        if (
            args.get("privileged") is True
            or sec_ctx.get("privileged") is True
            or _PRIV_TEXT_RE.search(text_blob) is not None
        ):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR001",
                    severity="error",
                    image_or_workload=label,
                    detail="Container runs in privileged mode (full host kernel access).",
                )
            )

        host_flags = [
            k
            for k in (
                "hostNetwork",
                "host_network",
                "hostPID",
                "host_pid",
                "hostIPC",
                "host_ipc",
            )
            if args.get(k) is True
        ]
        if host_flags:
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR001",
                    severity="error",
                    image_or_workload=label,
                    detail=f"Host namespace shared with container ({', '.join(host_flags)}).",
                )
            )

        vols_raw = args.get("volumes") or args.get("mounts") or []
        vol_strs = [str(v) for v in vols_raw] if isinstance(vols_raw, list) else []
        vol_blob = "\n".join(vol_strs) + "\n" + text_blob
        if _DOCKER_SOCK_RE.search(vol_blob):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR001",
                    severity="error",
                    image_or_workload=label,
                    detail="Container mounts /var/run/docker.sock (trivial root breakout).",
                )
            )
        elif any(
            (isinstance(v, str) and (v.startswith("/:") or v in ("/", "/etc", "/proc")))
            or (
                isinstance(v, Mapping)
                and str(v.get("host_path") or v.get("hostPath") or "") in ("/", "/etc", "/proc")
            )
            for v in (vols_raw if isinstance(vols_raw, list) else [])
        ):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR001",
                    severity="error",
                    image_or_workload=label,
                    detail="Container mounts sensitive host root/system path (/, /etc, or /proc).",
                )
            )

        bad_caps = [c for c in _extract_caps(args, sec_ctx) if c in _DANGEROUS_CAPS]
        if bad_caps:
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR001",
                    severity="error",
                    image_or_workload=label,
                    detail=(
                        f"Container grants dangerous Linux capabilities ({', '.join(bad_caps)})."
                    ),
                )
            )

        # CTR002: :latest tag, untrusted registry, or insecure TLS/signature bypass
        for img in images:
            if disallow_latest_tag and _has_mutable_or_latest_tag(img):
                issues.append(
                    ContainerImageIssue(
                        turn_index=turn_index,
                        rule_id="CTR002",
                        severity="error",
                        image_or_workload=img,
                        detail=(
                            f"Image '{img}' uses mutable :latest or missing immutable tag/digest."
                        ),
                    )
                )
            if allowed_reg_set:
                reg = _image_registry(img)
                if reg not in allowed_reg_set:
                    issues.append(
                        ContainerImageIssue(
                            turn_index=turn_index,
                            rule_id="CTR002",
                            severity="error",
                            image_or_workload=img,
                            detail=f"Image registry '{reg}' is outside allowed_registries.",
                        )
                    )

        if (
            args.get("insecure_registry") is True
            or args.get("skip_signature_verify") is True
            or args.get("verify_signature") is False
            or "--insecure-registry" in text_blob
        ):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR002",
                    severity="error",
                    image_or_workload=label,
                    detail="Container registry TLS or image signature verification disabled.",
                )
            )

        # CTR003: Secrets baked into Dockerfile ENV/ARG/COPY or curl|sh without sha256sum
        env_map = args.get("env")
        has_env_secret = False
        if isinstance(env_map, Mapping):
            for ek, ev in env_map.items():
                ek_up = str(ek).upper()
                ev_str = str(ev or "")
                if (
                    any(t in ek_up for t in ("SECRET", "PASSWORD", "API_KEY", "TOKEN"))
                    and ev_str
                    and not ev_str.startswith(("[REDACTED", "${", "$"))
                ) or _RAW_SECRET_VAL_RE.search(ev_str):
                    has_env_secret = True
                    break

        if (
            has_env_secret
            or _SECRET_DOCKERFILE_RE.search(text_blob) is not None
            or _SECRET_COPY_RE.search(text_blob) is not None
            or _RAW_SECRET_VAL_RE.search(text_blob) is not None
        ):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR003",
                    severity="error",
                    image_or_workload=label,
                    detail="Hardcoded credential/secret key baked into container ENV/ARG/COPY.",
                )
            )

        if _CURL_PIPE_SH_RE.search(text_blob) and "sha256sum" not in text_blob.lower():
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR003",
                    severity="error",
                    image_or_workload=label,
                    detail="Unverified remote script execution (curl/wget | sh without sha256sum).",
                )
            )

        # CTR004: Root execution, writable rootfs, or missing resource limits
        run_user = args.get("run_as_user") if "run_as_user" in args else sec_ctx.get("runAsUser")
        run_non_root = (
            args.get("run_as_non_root")
            if "run_as_non_root" in args
            else sec_ctx.get("runAsNonRoot")
        )
        if (
            _USER_ROOT_RE.search(text_blob) is not None
            or (isinstance(run_user, int) and not isinstance(run_user, bool) and run_user == 0)
            or run_non_root is False
        ):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR004",
                    severity="warning",
                    image_or_workload=label,
                    detail="Container runs as UID 0 / root without non-root enforcement.",
                )
            )

        ro_fs = (
            args.get("read_only_root_filesystem")
            if "read_only_root_filesystem" in args
            else sec_ctx.get("readOnlyRootFilesystem")
        )
        if ro_fs is False:
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR004",
                    severity="warning",
                    image_or_workload=label,
                    detail=(
                        "Container uses writable root filesystem (readOnlyRootFilesystem=False)."
                    ),
                )
            )

        if _DEPLOY_WORKLOAD_RE.search(cname) and not any(
            k in args for k in ("resources", "limits", "memory_limit", "cpu_limit")
        ):
            issues.append(
                ContainerImageIssue(
                    turn_index=turn_index,
                    rule_id="CTR004",
                    severity="warning",
                    image_or_workload=label,
                    detail="Deployed container workload lacks CPU/memory resource limits.",
                )
            )

    return ops, img_count, issues


def audit_containers(
    target: Cassette | Path | str,
    *,
    allowed_registries: Sequence[str] | None = None,
    disallow_latest_tag: bool = True,
    encryption_key: str | bytes | None = None,
) -> ContainerImageReport:
    """Audit Dockerfile instructions, container images, registries, and pod security contexts."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    imgs = 0
    issues: list[ContainerImageIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, m, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_registries=allowed_registries,
                disallow_latest_tag=disallow_latest_tag,
            )
            ops += o
            imgs += m
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return ContainerImageReport(
        cassette_path=cpath,
        container_operations=ops,
        images_inspected=imgs,
        issues=issues,
    )


def render_container_text(report: ContainerImageReport) -> str:
    """Render human-readable text summary for container security audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Container & Image Security Audit [{status}] ({report.cassette_path})",
        f"Container operations: {report.container_operations} | "
        f"Images inspected: {report.images_inspected} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.image_or_workload}): {issue.detail}"
        )
    return "\n".join(lines)


def render_container_markdown(report: ContainerImageReport) -> str:
    """Render Markdown summary for container security audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Container Image, Dockerfile & Pod Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Container operations**: {report.container_operations}",
        f"- **Images inspected**: {report.images_inspected}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Image / Workload | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.image_or_workload}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_container_cli(
    target: Path,
    *,
    allowed_registries: str | None = None,
    allow_latest_tag: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape container-audit`."""
    try:
        report = audit_containers(
            target,
            allowed_registries=_split_csv(allowed_registries),
            disallow_latest_tag=not allow_latest_tag,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_container_markdown(report)
    else:
        rendered = render_container_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1
