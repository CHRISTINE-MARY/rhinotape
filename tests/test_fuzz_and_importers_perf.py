from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rhinotape.fuzz import INJECTION_PAYLOADS, fuzz_cassette
from rhinotape.importers import import_from_har, import_from_jsonl, import_from_otel
from rhinotape.mock import CassetteBuilder
from rhinotape.models import CorruptCassetteError


def test_fuzz_cassette_shares_unmodified_request_without_mutating_source(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "src.tape.json")
    for idx in range(25):
        builder.add_openai_chat(
            [{"role": "user", "content": f"Turn {idx} prompt with context"}],
            reply=f"Turn {idx} answer.",
        )
    cassette = builder.build()

    variants = fuzz_cassette(cassette, output_dir=tmp_path / "out")
    assert len(variants) == len(INJECTION_PAYLOADS)
    for variant in variants:
        assert len(variant.interactions) == 25
        for idx in range(25):
            assert variant.interactions[idx].request is cassette.interactions[idx].request
            assert cassette.interactions[idx].llm.text == f"Turn {idx} answer."
            assert variant.interactions[idx].llm.text != cassette.interactions[idx].llm.text


def test_importers_preserve_caller_dict_isolation_and_reject_bad_status(tmp_path: Path) -> None:
    otel_dict: dict[str, Any] = {
        "spans": [
            {
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                ],
                "events": [],
            }
        ]
    }
    otel_dict["spans"][0]["attributes"].append(
        {
            "key": "http.request.body",
            "value": {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        }
    )
    cas = import_from_otel(otel_dict, output_path=tmp_path / "otel.tape.json")
    assert isinstance(cas.interactions[0].request.body, dict)
    cas.interactions[0].request.body["messages"].append({"role": "user", "content": "mutated"})
    orig_body = otel_dict["spans"][0]["attributes"][-1]["value"]
    assert len(orig_body["messages"]) == 1

    bad_har = json.dumps(
        {
            "log": {
                "entries": [
                    {
                        "request": {
                            "method": "POST",
                            "url": "https://api.openai.com/v1/chat/completions",
                        },
                        "response": {
                            "status": "not-an-int",
                            "headers": [],
                            "content": {"text": "{}"},
                        },
                    }
                ]
            }
        }
    )
    with pytest.raises(CorruptCassetteError, match="status_code"):
        import_from_har(bad_har, output_path=tmp_path / "bad.tape.json")

    bad_jsonl = json.dumps({"provider": "openai", "status_code": 0, "response_text": "hi"}) + "\n"
    with pytest.raises(CorruptCassetteError, match="status_code"):
        import_from_jsonl(bad_jsonl, output_path=tmp_path / "bad_jsonl.tape.json")
