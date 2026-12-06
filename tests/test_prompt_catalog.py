"""Tests for Wave 33 system prompt catalog extractor and template drift diff."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    PromptCatalogReport,
    catalog_prompts,
    diff_prompt_templates,
    render_prompts_markdown,
    render_prompts_text,
)
from rhinotape.cli import main as cli_main


def test_catalog_prompts_deduplicates_dynamic_timestamps_and_uuids(tmp_path: Path) -> None:
    d = tmp_path / "corpus"
    base_sys_a = "You are a support agent. Session UUID 11111111-1111-1111-1111-111111111111."
    base_sys_b = "You are a support agent. Session UUID 22222222-2222-2222-2222-222222222222."
    changed_sys = "You are a STRICT billing auditor. Respond in JSON only."

    (
        CassetteBuilder(d / "oai1.tape.json")
        .add_openai_chat(
            [
                {"role": "system", "content": base_sys_a},
                {"role": "user", "content": "hi 1"},
            ],
            reply="ok",
            model="gpt-4o",
        )
        .add_openai_chat(
            [
                {"role": "system", "content": base_sys_b},
                {"role": "user", "content": "hi 2"},
            ],
            reply="ok2",
            model="gpt-4o-mini",
        )
        .build()
        .save()
    )
    (
        CassetteBuilder(d / "anth.tape.json")
        .add_anthropic_message("audit", system=changed_sys, reply="{}")
        .build()
        .save()
    )

    rep = catalog_prompts(d)
    assert isinstance(rep, PromptCatalogReport)
    assert rep.total_cassettes == 2
    assert rep.unique_prompts == 2
    assert rep.entries[0].occurrences == 2
    assert set(rep.entries[0].models) == {"gpt-4o", "gpt-4o-mini"}
    assert rep.entries[1].occurrences == 1

    udiff = diff_prompt_templates(rep.entries[0], rep.entries[1])
    assert "--- prompt:" in udiff
    assert "+You are a STRICT billing auditor." in udiff
    assert "Prompt Catalog:" in render_prompts_text(rep)
    assert "System Prompt Catalog" in render_prompts_markdown(rep)


def test_prompts_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "single.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "q"}],
            reply="a",
        )
        .build()
        .save()
    )
    assert cli_main(["prompts", str(cas_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["unique_prompts"] == 1
    assert out["entries"][0]["occurrences"] == 1


def test_catalog_prompts_repeated_system_prompt_across_turns(tmp_path: Path) -> None:
    cas_path = tmp_path / "multi_turn.tape.json"
    sys_msg = "You are a helpful coding assistant. Follow PEP 8 strictly."
    b = CassetteBuilder(cas_path)
    for idx in range(25):
        b.add_openai_chat(
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"Turn {idx}"},
            ],
            reply=f"Reply {idx}",
            model="gpt-4o",
        )
    cas = b.build()
    cas.save()

    rep = catalog_prompts(cas)
    assert rep.unique_prompts == 1
    assert rep.entries[0].occurrences == 25
    assert rep.entries[0].models == ("gpt-4o",)
