"""Tests for cryptographic hash-chained cassette lineage and tamper verification."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    LINEAGE_METADATA_KEY,
    LineageReport,
    stamp_cassette_lineage,
    verify_cassette_lineage,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_multihop_stamp_fork_linkage_and_content_hash_invariance(tmp_path: Path) -> None:
    src_path = tmp_path / "base.tape.json"
    cas = (
        CassetteBuilder(src_path)
        .add_openai_chat("Summarize outage", reply="Root cause: DNS TTL")
        .add_openai_chat("Mitigation?", reply="Lower TTL and drain canary")
        .build()
    )
    orig_hash = cas.content_hash()

    hop0 = stamp_cassette_lineage(
        cas,
        action="record",
        actor="ci-recorder",
        git_sha="abc1234",
        note="Initial production capture",
    )
    assert hop0.content_hash() == orig_hash
    hop1 = stamp_cassette_lineage(hop0, action="scrub", actor="pii-scrubber")
    forked = hop1.fork(1, output_path=tmp_path / "forked.tape.json")
    forked_stamped = stamp_cassette_lineage(
        forked,
        action="fork",
        actor="qa-engineer",
        parent=hop1,
        note="Single-turn repro",
    )
    forked_stamped.save()

    rep = verify_cassette_lineage(forked_stamped, require_lineage=True)
    assert isinstance(rep, LineageReport)
    assert rep.chain_valid is True
    assert len(rep.hops) == 3
    assert rep.hops[1].prev_hop_digest == rep.hops[0].hop_digest
    assert rep.hops[2].parent_content_hash == orig_hash
    assert rep.forked_from is not None and rep.forked_from["fork_at"] == 1


def test_detects_post_stamp_interaction_tamper(tmp_path: Path) -> None:
    cas_path = tmp_path / "tamper_body.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("Hi", reply="Hello").build()
    stamped = stamp_cassette_lineage(cas, action="record", actor="alice")

    inter = stamped.interactions[0]
    tampered_resp = replace(inter.response, body={"mutated": True})
    stamped.interactions[0] = replace(inter, response=tampered_resp)
    stamped.save()

    rep = verify_cassette_lineage(cas_path, require_lineage=True)
    assert rep.chain_valid is False
    assert any("content_hash does not match" in issue for issue in rep.issues)


def test_detects_lineage_metadata_tamper_and_missing_required_lineage(tmp_path: Path) -> None:
    unstamped_path = tmp_path / "unstamped.tape.json"
    CassetteBuilder(unstamped_path).add_openai_chat("Ping", reply="Pong").build().save()

    rep_optional = verify_cassette_lineage(unstamped_path, require_lineage=False)
    assert rep_optional.chain_valid is True
    rep_required = verify_cassette_lineage(unstamped_path, require_lineage=True)
    assert rep_required.chain_valid is False

    cas = stamp_cassette_lineage(
        CassetteBuilder(tmp_path / "tamper_meta.tape.json")
        .add_openai_chat("Ping", reply="Pong")
        .build(),
        action="record",
        actor="bob",
    )
    cas.metadata[LINEAGE_METADATA_KEY]["hops"][0]["actor"] = "mallory"

    rep_tampered = verify_cassette_lineage(cas, require_lineage=True)
    assert rep_tampered.chain_valid is False
    assert any("digest mismatch" in issue for issue in rep_tampered.issues)


def test_lineage_cli_stamp_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_lineage.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Hello", reply="World").build().save()

    rc_fail = main(["lineage", "verify", str(cas_path), "--require-lineage"])
    assert rc_fail == 1
    _ = capsys.readouterr()

    rc_stamp = main(
        [
            "lineage",
            "stamp",
            str(cas_path),
            "--action",
            "approve",
            "--actor",
            "release-bot",
            "--git-sha",
            "deadbeef",
            "--json",
        ]
    )
    assert rc_stamp == 0
    stamped_payload = json.loads(capsys.readouterr().out)
    assert stamped_payload["hop_count"] == 1
    assert stamped_payload["chain_valid"] is True

    rc_ok = main(["lineage", "verify", str(cas_path), "--require-lineage", "--json"])
    assert rc_ok == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["hops"][0]["actor"] == "release-bot"
    assert verified["hops"][0]["git_sha"] == "deadbeef"
    assert "stamp_cassette_lineage" in rhinotape.__all__


def test_stamp_strips_stale_signature_without_mutating_signed_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    signing_key = "synthetic-signing-key"
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", signing_key)
    src_path = tmp_path / "signed_source.tape.json"
    cas = (
        CassetteBuilder(
            src_path,
            metadata={
                "project": "synthetic",
                "context": {"stage": "prod"},
                "signature_note": "keep",
            },
        )
        .add_openai_chat("Ping", reply="Pong")
        .build()
    )
    cas.sign(signing_key).save()
    orig_sig = cas.metadata["signature"]
    orig_json = cas.to_json()
    assert cas.verify_signature(signing_key) is True

    stamped = stamp_cassette_lineage(cas, action="record", actor="ci-recorder")
    assert "signature" not in stamped.metadata
    assert stamped.metadata["signature_note"] == "keep"
    assert stamped.verify_signature(signing_key) is False
    assert verify_cassette_lineage(stamped, require_lineage=True).chain_valid is True

    stamped.metadata["context"]["stage"] = "staging"
    assert cas.metadata["context"]["stage"] == "prod"
    assert cas.metadata["signature"] == orig_sig
    assert cas.to_json() == orig_json
    assert cas.verify_signature(signing_key) is True

    stamped.sign(signing_key)
    assert stamped.metadata["signature"] != orig_sig
    assert stamped.verify_signature(signing_key) is True
    assert verify_cassette_lineage(stamped, require_lineage=True).chain_valid is True

    cli_out = tmp_path / "cli_stamped.tape.json"
    rc = main(
        [
            "lineage",
            "stamp",
            str(src_path),
            "--action",
            "approve",
            "--actor",
            "release-bot",
            "-o",
            str(cli_out),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    loaded = rhinotape.Cassette.load(cli_out)
    assert "signature" not in loaded.metadata
    assert verify_cassette_lineage(loaded, require_lineage=True).chain_valid is True
    loaded.sign(signing_key).save()
    reloaded = rhinotape.Cassette.load(cli_out)
    assert reloaded.verify_signature(signing_key) is True
    assert verify_cassette_lineage(reloaded, require_lineage=True).chain_valid is True
    assert rhinotape.Cassette.load(src_path).verify_signature(signing_key) is True
