"""Tests for image generation endpoint auditor (/images/generations, /images/edits)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import rhinotape
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.image_audit import audit_image_generations
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
)
from rhinotape.scrubbing import fingerprint_request
from rhinotape.session import tape


def _make_image_interaction(
    *,
    req_body: dict[str, Any],
    resp_body: dict[str, Any],
    url: str = "https://api.openai.com/v1/images/generations",
    status_code: int = 200,
) -> Interaction:
    headers = {"content-type": "application/json"}
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers=headers,
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body, headers=headers),
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers=headers,
            body=resp_body,
        ),
    )


def test_clean_b64_image_generation_passes(tmp_path: Path) -> None:
    inter = _make_image_interaction(
        req_body={
            "model": "gpt-image-1",
            "prompt": "Minimalist geometric fox mascot on crisp navy background",
            "n": 1,
            "size": "1024x1024",
        },
        resp_body={
            "data": [
                {
                    "b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
                    "revised_prompt": (
                        "A minimalist geometric fox mascot centered on a crisp navy background."
                    ),
                }
            ]
        },
    )
    rep = audit_image_generations(
        Cassette(path=tmp_path / "img_ok.tape.json", interactions=[inter])
    )
    assert rep.passed is True
    assert rep.image_turns == 1
    assert rep.total_images == 1
    assert rep.turns[0].has_b64 is True
    assert rep.turns[0].prompt_overlap is not None and rep.turns[0].prompt_overlap >= 0.6


def test_img001_detects_expiring_presigned_url_without_b64(tmp_path: Path) -> None:
    eph_url = (
        "https://dalleprodsec.blob.core.windows.net/private/img.png?"
        "se=2026-11-28T06:00:00Z&sig=abc123"
    )
    inter = _make_image_interaction(
        req_body={"model": "dall-e-3", "prompt": "Neon cityscape", "n": 1, "size": "1024x1024"},
        resp_body={"data": [{"url": eph_url}]},
    )
    rep = audit_image_generations(Cassette(path=tmp_path / "img1.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert rep.issues[0].rule_id == "IMG001"


def test_img002_detects_count_mismatch_and_missing_payload(tmp_path: Path) -> None:
    inter = _make_image_interaction(
        req_body={"model": "dall-e-2", "prompt": "Mountains", "n": 2, "size": "512x512"},
        resp_body={"data": [{}]},
    )
    rep = audit_image_generations(Cassette(path=tmp_path / "img2.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues] == ["IMG002", "IMG002"]


def test_img003_detects_revised_prompt_drift(tmp_path: Path) -> None:
    inter = _make_image_interaction(
        req_body={
            "model": "dall-e-3",
            "prompt": "Underwater coral reef with glowing jellyfish colonies",
            "n": 1,
        },
        resp_body={
            "data": [
                {
                    "b64_json": "AAAA",
                    "revised_prompt": "A vintage wooden train crossing a desert bridge.",
                }
            ]
        },
    )
    rep = audit_image_generations(
        Cassette(path=tmp_path / "img3.tape.json", interactions=[inter]),
        min_prompt_overlap=0.25,
    )
    assert rep.passed is False
    assert rep.issues[0].rule_id == "IMG003"


def test_img004_detects_invalid_size_and_count(tmp_path: Path) -> None:
    inter = _make_image_interaction(
        req_body={"model": "gpt-image-1", "prompt": "Logo", "n": 0, "size": "huge"},
        resp_body={"data": [{"b64_json": "AAAA"}]},
    )
    rep = audit_image_generations(Cassette(path=tmp_path / "img4.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues if i.rule_id == "IMG004"] == ["IMG004", "IMG004"]


def test_tape_session_assert_valid_image_generations(tmp_path: Path) -> None:
    bad_path = tmp_path / "session_img.tape.json"
    inter = _make_image_interaction(
        req_body={"model": "dall-e-3", "prompt": "Castle", "n": 1},
        resp_body={
            "data": [{"url": "https://s3.amazonaws.com/bucket/img.png?X-Amz-Expires=300&sig=xyz"}]
        },
    )
    Cassette(path=bad_path, interactions=[inter]).save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/images/generations", json={"prompt": "Castle"})
        with pytest.raises(TapeAssertionError, match="IMG001"):
            session.assert_valid_image_generations()


def test_image_audit_cli_and_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_img.tape.json"
    inter = _make_image_interaction(
        req_body={"model": "gpt-image-1", "prompt": "Tree", "n": 1, "size": "badsize"},
        resp_body={"data": [{"b64_json": "AAAA"}]},
    )
    Cassette(path=cas_path, interactions=[inter]).save()

    assert cli_main(["image-audit", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "IMG004"

    for sym in (
        "ImageGenAuditReport",
        "ImageGenIssue",
        "ImageGenTurnSummary",
        "audit_image_generations",
        "render_image_audit_markdown",
        "render_image_audit_text",
    ):
        assert sym in rhinotape.__all__
