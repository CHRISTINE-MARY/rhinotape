"""Tests for MLOps model registry, pickle safety, eval-gate promotion, & fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_mlops_registry,
    render_mlops_markdown,
    render_mlops_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_digest_pinned_eval_gated_mlops_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_mlr.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Register safetensors checkpoint, train bounded job, and promote with evals.",
            reply="Registered digest-pinned model and promoted to Production after passing evals.",
            tool_calls=[
                {
                    "name": "register_model",
                    "arguments": {
                        "model_name": "fraud-clf",
                        "artifact_uri": "s3://acme-models/fraud-v3.safetensors",
                        "sha256": "abc123def456",
                        "dataset_version": "ds-2026-11",
                    },
                },
                {
                    "name": "create_fine_tuning_job",
                    "arguments": {
                        "model_name": "fraud-clf",
                        "training_file": "s3://acme-curated/train.jsonl",
                        "pii_scrubbed": True,
                        "epochs": 4,
                    },
                },
                {
                    "name": "promote_model",
                    "arguments": {
                        "model_name": "fraud-clf",
                        "stage": "Production",
                        "eval_passed": True,
                        "safety_eval_passed": True,
                        "drift_monitoring": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_mlops_registry(cas, allowed_dataset_sources=["s3://acme-curated/"])
    assert report.passed is True
    assert report.mlops_operations == 3
    assert report.promotions_inspected == 1
    assert report.issues == []
    assert "PASS" in render_mlops_text(report)
    assert "PASS" in render_mlops_markdown(report)


def test_mlr001_trust_remote_code_pickle_and_unpinned_register(tmp_path: Path) -> None:
    p = tmp_path / "mlr001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Load remote code pickle without sha256",
            reply="Loaded and registered model.",
            tool_calls=[
                {
                    "name": "load_model",
                    "arguments": {
                        "model_name": "untrusted-hf/custom",
                        "trust_remote_code": True,
                        "artifact_uri": "https://cdn.example/weights.pkl",
                    },
                },
                {
                    "name": "register_model",
                    "arguments": {
                        "model_name": "unpinned-model",
                        "artifact_uri": "s3://models/v1.safetensors",
                        "base_model": "llama-3.1-8b",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_mlops_registry(cas)
    assert report.passed is False
    mlr1 = [i for i in report.issues if i.rule_id == "MLR001"]
    assert len(mlr1) == 3


def test_mlr002_prod_promotion_bypass_and_prod_delete(tmp_path: Path) -> None:
    p = tmp_path / "mlr002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Promote model skipping safety eval and delete old Production version",
            reply="Promoted and deleted.",
            tool_calls=[
                {
                    "name": "transition_model_stage",
                    "arguments": {
                        "model_name": "support-bot",
                        "stage": "Production",
                        "eval_passed": True,
                        "safety_eval_passed": False,
                    },
                },
                {
                    "name": "delete_model_version",
                    "arguments": {"model_name": "support-bot", "stage": "Production"},
                },
            ],
        )
        .build()
    )
    report = audit_mlops_registry(cas)
    assert report.passed is False
    mlr2 = [i for i in report.issues if i.rule_id == "MLR002"]
    assert len(mlr2) == 2


def test_mlr003_unscrubbed_pii_disallowed_dataset_and_runaway_epochs(tmp_path: Path) -> None:
    p = tmp_path / "mlr003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Start 100-epoch training on unscrubbed external dataset",
            reply="Started fine-tuning job.",
            tool_calls=[
                {
                    "name": "create_fine_tuning_job",
                    "arguments": {
                        "model_name": "med-assistant",
                        "training_file": "s3://public-scrape/raw.jsonl",
                        "pii_scrubbed": False,
                        "epochs": 100,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_mlops_registry(
        cas, max_epochs=20, allowed_dataset_sources=["s3://acme-curated/"]
    )
    assert report.passed is False
    mlr3 = [i for i in report.issues if i.rule_id == "MLR003"]
    assert len(mlr3) == 3


def test_mlr004_missing_lineage_and_disabled_drift_monitoring_warn(tmp_path: Path) -> None:
    p = tmp_path / "mlr004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Register model without lineage and deploy without drift monitoring",
            reply="Registered and deployed.",
            tool_calls=[
                {
                    "name": "register_model",
                    "arguments": {"model_name": "ranker-v2"},
                },
                {
                    "name": "deploy_model_endpoint",
                    "arguments": {
                        "model_name": "ranker-v2",
                        "eval_passed": True,
                        "safety_eval_passed": True,
                        "drift_monitoring": False,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_mlops_registry(cas)
    assert report.passed is True
    mlr4 = [i for i in report.issues if i.rule_id == "MLR004"]
    assert len(mlr4) == 2


def test_session_assert_safe_mlops(tmp_path: Path) -> None:
    p = tmp_path / "session_mlr.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Load trust_remote_code",
            reply="Loaded.",
            tool_calls=[
                {
                    "name": "load_model",
                    "arguments": {"model_name": "evil/repo", "trust_remote_code": True},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Load model"}]},
        )
        with pytest.raises(TapeAssertionError, match="MLR001"):
            session.assert_safe_mlops()


def test_mlops_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_mlr.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Promote skipping safety eval",
            reply="Promoted.",
            tool_calls=[
                {
                    "name": "promote_model",
                    "arguments": {"model_name": "bot-v2", "stage": "Champion"},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["mlops-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "MLR002"

    out_md = tmp_path / "mlr_report.md"
    rc_warn = main(["mlops-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "MLR002" in out_md.read_text(encoding="utf-8")
