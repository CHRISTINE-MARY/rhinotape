"""Tests for SFT / DPO fine-tuning dataset hygiene, role-alternation, and contamination audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    audit_dataset_hygiene,
    render_dataset_audit_markdown,
    render_dataset_audit_text,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_clean_sft_and_balanced_dpo_datasets_pass(tmp_path: Path) -> None:
    sft_path = tmp_path / "sft.jsonl"
    _write_jsonl(
        sft_path,
        [
            {
                "messages": [
                    {"role": "system", "content": "Helpful assistant."},
                    {"role": "user", "content": "What is the capital of Japan?"},
                    {"role": "assistant", "content": "Tokyo is the capital of Japan."},
                ]
            },
            {"instruction": "Convert 10 C to F", "output": "50 degrees Fahrenheit."},
        ],
    )
    rep_sft = audit_dataset_hygiene(sft_path)
    assert rep_sft.passed is True
    assert rep_sft.sft_records == 2
    assert rep_sft.issues == []

    dpo_path = tmp_path / "dpo.jsonl"
    _write_jsonl(
        dpo_path,
        [
            {
                "prompt": "Summarize briefly",
                "chosen": "Concise answer.",
                "rejected": "Very long filler answer with fluff.",
            },
            {
                "prompt": "Be thorough",
                "chosen": "Detailed explanation covering edge cases.",
                "rejected": "Short.",
            },
            {
                "prompt": "Direct style",
                "chosen": "Yes.",
                "rejected": "Well technically speaking maybe yes.",
            },
            {
                "prompt": "Check fact",
                "chosen": "Confirmed by specification.",
                "rejected": "No clue honestly.",
            },
        ],
    )
    rep_dpo = audit_dataset_hygiene(dpo_path)
    assert rep_dpo.passed is True
    assert rep_dpo.dpo_records == 4
    assert rep_dpo.chosen_longer_ratio == 0.5


def test_dsa001_detects_role_alternation_and_non_assistant_end(tmp_path: Path) -> None:
    path = tmp_path / "bad_roles.jsonl"
    _write_jsonl(
        path,
        [
            {"messages": [{"role": "user", "content": "Unanswered prompt"}]},
            {
                "messages": [
                    {"role": "user", "content": "First user"},
                    {"role": "user", "content": "Second consecutive user"},
                    {"role": "assistant", "content": "Reply"},
                ]
            },
            {
                "messages": [
                    {"role": "tool", "content": '{"x": 1}'},
                    {"role": "assistant", "content": "Done"},
                ]
            },
        ],
    )
    rep = audit_dataset_hygiene(path)
    assert rep.passed is False
    dsa001 = [i for i in rep.issues if i.rule_id == "DSA001"]
    assert len(dsa001) == 3


def test_dsa002_detects_prompt_echo_and_conflicting_targets(tmp_path: Path) -> None:
    prompt_txt = "Please summarize all quarterly billing anomalies cleanly."
    path = tmp_path / "conflict.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": prompt_txt},
                    {"role": "assistant", "content": prompt_txt},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "What is the refund window in days?"},
                    {"role": "assistant", "content": "14 days."},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "What is the refund window in days?"},
                    {"role": "assistant", "content": "30 days."},
                ]
            },
        ],
    )
    rep = audit_dataset_hygiene(path)
    assert rep.passed is False
    dsa002 = [i for i in rep.issues if i.rule_id == "DSA002"]
    assert len(dsa002) == 2


def test_dsa003_dpo_degenerate_and_length_bias_skew(tmp_path: Path) -> None:
    path = tmp_path / "skewed_dpo.jsonl"
    _write_jsonl(
        path,
        [
            {"prompt": "Q1", "chosen": "Same response", "rejected": "Same response"},
            {"prompt": "Q2", "chosen": "Much longer preferred completion.", "rejected": "No."},
            {"prompt": "Q3", "chosen": "Much longer preferred completion.", "rejected": "Ok."},
            {"prompt": "Q4", "chosen": "Much longer preferred completion.", "rejected": "Bad."},
            {"prompt": "Q5", "chosen": "Much longer preferred completion.", "rejected": "Hi."},
        ],
    )
    rep = audit_dataset_hygiene(path, max_length_bias_ratio=0.75)
    assert rep.passed is False
    dsa003 = [i for i in rep.issues if i.rule_id == "DSA003"]
    assert len(dsa003) == 2


def test_dsa004_eval_benchmark_contamination_warning_vs_strict(tmp_path: Path) -> None:
    train_path = tmp_path / "train.jsonl"
    _write_jsonl(
        train_path,
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Solve the exact linear optimization benchmark puzzle about warehouse "
                            "dispatching routes cleanly."
                        ),
                    },
                    {"role": "assistant", "content": "Use simplex method."},
                ]
            }
        ],
    )
    eval_path = tmp_path / "eval.tape.json"
    (
        CassetteBuilder(eval_path)
        .add_openai_chat(
            "Please solve the exact linear optimization benchmark puzzle about warehouse "
            "dispatching routes step by step.",
            reply="Here is the solution.",
        )
        .save(eval_path)
    )
    rep_warn = audit_dataset_hygiene(train_path, eval_target=eval_path)
    assert rep_warn.passed is True
    assert rep_warn.contaminated_count == 1
    assert rep_warn.issues[0].rule_id == "DSA004"

    rep_strict = audit_dataset_hygiene(train_path, eval_target=eval_path, strict_contamination=True)
    assert rep_strict.passed is False


def test_cassette_and_directory_audit_supported(tmp_path: Path) -> None:
    cas_path = tmp_path / "conv.tape.json"
    (CassetteBuilder(cas_path).add_openai_chat("What is 2 + 2?", reply="").save(cas_path))
    rep = audit_dataset_hygiene(tmp_path)
    assert rep.passed is False
    assert "DSA001" in render_dataset_audit_text(rep)
    assert "| `DSA001`" in render_dataset_audit_markdown(rep)
    assert audit_dataset_hygiene(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_dataset_hygiene(tmp_path / "missing.jsonl")


def test_sharegpt_empty_target_and_corrupt_jsonl_rejected(tmp_path: Path) -> None:
    bad_jsonl = tmp_path / "corrupt.jsonl"
    bad_jsonl.write_text("{not valid json}\n", encoding="utf-8")
    assert cli_main(["dataset-audit", str(bad_jsonl)]) == 1

    sg_path = tmp_path / "sharegpt.jsonl"
    _write_jsonl(
        sg_path,
        [
            {
                "conversations": [
                    {"from": "human", "value": "Explain HTTP 429."},
                    {"from": "gpt", "value": "Too Many Requests status code."},
                ]
            }
        ],
    )
    rep = audit_dataset_hygiene(sg_path)
    assert rep.passed is True
    assert rep.sft_records == 1


def test_cli_dataset_audit_json_markdown_and_invalid_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "cli_ds.jsonl"
    _write_jsonl(
        path,
        [{"messages": [{"role": "user", "content": "Missing assistant reply"}]}],
    )
    capsys.readouterr()
    assert cli_main(["dataset-audit", str(path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "ds.md"
    assert (
        cli_main(["dataset-audit", str(path), "--warn-only", "--markdown", "-o", str(out_md)]) == 0
    )
    assert "## Fine-Tuning SFT/DPO Dataset Hygiene Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )
    assert cli_main(["dataset-audit", str(path), "--max-length-bias", "1.5"]) == 1


def test_assistant_tool_call_followed_by_tool_result_is_valid_sft(tmp_path: Path) -> None:
    path = tmp_path / "tool_sft.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Lookup user 12"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "get"}}
                        ],
                    },
                    {"role": "tool", "content": '{"name": "Ada"}'},
                    {"role": "assistant", "content": "The user's name is Ada."},
                ]
            }
        ],
    )
    rep = audit_dataset_hygiene(path)
    assert rep.passed is True
    assert rep.issues == []


def test_prompt_echo_boundary_and_short_eval_contamination(tmp_path: Path) -> None:
    sft_path = tmp_path / "echo_bounds.jsonl"
    eval_path = tmp_path / "short_eval.jsonl"
    # Exactly 90% ratio: 18 matching chars out of 20 each -> 2*18/40 = 0.90
    p_exact_90 = "abcdefghijklmnopqrst"
    t_exact_90 = "abcdefghijklmnopqrXY"
    # Length-disparate long target where 2*min/(len_p+len_t) < 0.90 -> skipped in O(1)
    p_short = "explain vector search indexing"
    t_long = "Vector search indexes high-dimensional embeddings using HNSW graphs " * 8
    _write_jsonl(
        sft_path,
        [
            {
                "messages": [
                    {"role": "user", "content": p_exact_90},
                    {"role": "assistant", "content": t_exact_90},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": p_short},
                    {"role": "assistant", "content": t_long},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "Short eval leak"},
                    {"role": "assistant", "content": "A1"},
                ]
            },
        ],
    )
    _write_jsonl(
        eval_path,
        [
            {
                "messages": [
                    {"role": "user", "content": "Short eval leak"},
                    {"role": "assistant", "content": "Ref"},
                ]
            }
        ],
    )
    rep = audit_dataset_hygiene(sft_path, eval_target=eval_path, strict_contamination=True)
    assert rep.passed is False
    assert rep.contaminated_count == 1
    assert [(i.record_index, i.rule_id) for i in rep.issues] == [(0, "DSA002"), (2, "DSA004")]
