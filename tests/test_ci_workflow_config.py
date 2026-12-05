"""Offline validation tests for CI workflow optimizations and dev dependencies."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _extract_indented_sections(text: str, indent: int) -> dict[str, str]:
    """Split YAML text into mapping sections at a fixed indentation depth."""
    prefix = " " * indent
    key_re = re.compile(rf"^{re.escape(prefix)}([A-Za-z0-9_-]+):(?:\s*(.*))?$")
    sections: dict[str, list[str]] = {}
    current_key: str | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if current_key is not None:
                sections[current_key].append(line)
            continue

        line_indent = len(line) - len(line.lstrip(" "))
        if line_indent < indent:
            current_key = None
            continue

        match = key_re.match(line)
        if match and line_indent == indent:
            current_key = match.group(1)
            sections[current_key] = [line]
        elif current_key is not None:
            sections[current_key].append(line)

    return {key: "\n".join(lines) for key, lines in sections.items()}


def _extract_job_steps(job_block: str) -> list[str]:
    """Extract individual `- ...` step blocks from a GitHub Actions job."""
    lines = job_block.splitlines()
    steps_start = None
    for idx, line in enumerate(lines):
        if line.rstrip() == "    steps:":
            steps_start = idx + 1
            break
    assert steps_start is not None, f"No steps: block found in job:\n{job_block}"

    steps: list[list[str]] = []
    for line in lines[steps_start:]:
        if line.startswith("      - "):
            steps.append([line])
        elif steps:
            steps[-1].append(line)
    return ["\n".join(step) for step in steps]


def _load_dev_dependencies() -> list[str]:
    text = PYPROJECT_PATH.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        parsed = tomllib.loads(text)
        dev_deps = parsed["project"]["optional-dependencies"]["dev"]
        assert isinstance(dev_deps, list)
        return [str(dep) for dep in dev_deps]

    match = re.search(r"^dev\s*=\s*\[(.*?)\]", text, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, "Could not locate dev optional-dependencies in pyproject.toml"
    return re.findall(r'"([^"]+)"', match.group(1))


def test_pyproject_declares_pytest_xdist_in_dev_dependencies() -> None:
    dev_deps = _load_dev_dependencies()
    xdist_specs = [dep for dep in dev_deps if dep.startswith("pytest-xdist")]
    assert xdist_specs == ["pytest-xdist>=3.5.0"]


def test_ci_concurrency_cancels_stale_prs_only() -> None:
    ci_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    top_sections = _extract_indented_sections(ci_text, indent=0)
    assert "concurrency" in top_sections

    concurrency_block = top_sections["concurrency"]
    assert (
        "group: ${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}"
        in concurrency_block
    )
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in concurrency_block
    assert "cancel-in-progress: true" not in concurrency_block


def test_ci_splits_dedicated_lint_job_and_enables_uv_cache() -> None:
    ci_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    top_sections = _extract_indented_sections(ci_text, indent=0)
    jobs = _extract_indented_sections(top_sections["jobs"], indent=2)
    assert set(jobs) == {"lint", "test"}

    lint_block = jobs["lint"]
    assert "runs-on: ubuntu-latest" in lint_block
    assert "ruff check src tests examples" in lint_block
    assert "ruff format --check src tests examples" in lint_block
    assert "mypy" in lint_block
    assert "rhinotape verify . --check-secrets --check-pii" in lint_block

    for job_name, job_block in jobs.items():
        uv_steps = [s for s in _extract_job_steps(job_block) if "astral-sh/setup-uv@v5" in s]
        assert len(uv_steps) == 1, f"Expected setup-uv@v5 step in {job_name}"
        assert "enable-cache: true" in uv_steps[0]

    # Static checks must not run redundantly across every OS/Python matrix leg
    test_block = jobs["test"]
    assert "ruff check" not in test_block
    assert "ruff format" not in test_block
    assert "mypy" not in test_block
    assert "rhinotape verify" not in test_block


def test_ci_test_matrix_uses_sysmon_coverage_on_linux_and_xdist_elsewhere() -> None:
    ci_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    jobs = _extract_indented_sections(
        _extract_indented_sections(ci_text, indent=0)["jobs"], indent=2
    )
    test_block = jobs["test"]

    assert "os: [ubuntu-latest, macos-latest, windows-latest]" in test_block
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in test_block

    steps = _extract_job_steps(test_block)
    cov_steps = [s for s in steps if "coverage run --source=rhinotape" in s]
    assert len(cov_steps) == 1
    cov_step = cov_steps[0]
    assert "if: matrix.os == 'ubuntu-latest'" in cov_step
    assert (
        "COVERAGE_CORE: ${{ (matrix.python-version == '3.12' || matrix.python-version == '3.13')"
        " && 'sysmon' || 'ctrace' }}" in cov_step
    )
    assert "pytest -q -W error" in cov_step
    assert "coverage report -m --fail-under=93" in cov_step

    xdist_steps = [s for s in steps if "pytest -n auto" in s]
    assert len(xdist_steps) == 1
    xdist_step = xdist_steps[0]
    assert "if: matrix.os == 'macos-latest'" in xdist_step
    assert "pytest -n auto --dist loadscope -q -W error" in xdist_step
    assert "coverage" not in xdist_step

    win_steps = [s for s in steps if "if: matrix.os == 'windows-latest'" in s]
    assert len(win_steps) == 1
    assert "pytest -q -W error" in win_steps[0]
    assert "coverage" not in win_steps[0]

    # Offline wheel build & smoke test remains intact on ubuntu-latest Python 3.12
    build_steps = [s for s in steps if "uv build" in s]
    assert len(build_steps) == 1
    assert "if: matrix.os == 'ubuntu-latest' && matrix.python-version == '3.12'" in build_steps[0]

    smoke_steps = [s for s in steps if "Offline wheel smoke test OK" in s]
    assert len(smoke_steps) == 1
    assert "if: matrix.os == 'ubuntu-latest' && matrix.python-version == '3.12'" in smoke_steps[0]
