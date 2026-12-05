"""Tests for Wave 23 portable scrubbed repro bundles (.tar.gz)."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from rhinotape import (
    BundleManifest,
    CassetteBuilder,
    CorruptCassetteError,
    create_bundle,
    extract_bundle,
    verify_bundle,
)
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.scrubbing import MATCH_STRICT, fingerprint_request


def test_bundle_create_verify_extract_and_scrubs_pii(tmp_path: Path) -> None:
    cas_path = tmp_path / "incident.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Help alice@example.com with sk-ant-secret-token-1234567890",
            reply="Contact alice@example.com for ticket #42.",
            model="gpt-4o",
        )
        .build()
        .save()
    )
    bundle_path = tmp_path / "repro_incident.tar.gz"
    manifest = create_bundle(
        [cas_path],
        bundle_path,
        redact_pii=True,
        signing_key="bundle-signing-secret",
    )
    assert isinstance(manifest, BundleManifest)
    assert manifest.cassette_count == 1
    assert manifest.scrubbed_pii is True
    assert manifest.signature is not None

    verified = verify_bundle(bundle_path, signing_key="bundle-signing-secret")
    assert verified.entries == manifest.entries

    with pytest.raises(CorruptCassetteError):
        verify_bundle(bundle_path, signing_key="wrong-key")

    dest = tmp_path / "extracted"
    extract_bundle(bundle_path, dest, signing_key="bundle-signing-secret")
    extracted_cas = dest / "cassettes" / "001_incident.tape.json"
    assert extracted_cas.is_file()
    raw_txt = extracted_cas.read_text(encoding="utf-8")
    assert "alice@example.com" not in raw_txt
    assert "sk-ant-secret-token-1234567890" not in raw_txt
    assert (dest / "reports" / "trace_report.html").is_file()
    assert (dest / "repro" / "test_repro_001_incident.py").is_file()
    assert (dest / "diagnostics" / "environment.json").is_file()


def test_bundle_rejects_tarslip_symlink_and_tampering(tmp_path: Path) -> None:
    evil_path = tmp_path / "tarslip.tar.gz"
    with gzip.GzipFile(evil_path, mode="wb") as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            ti = tarfile.TarInfo(name="../../etc/passwd")
            ti.size = 4
            tf.addfile(ti, io.BytesIO(b"evil"))

    with pytest.raises(CorruptCassetteError):
        verify_bundle(evil_path)

    sym_path = tmp_path / "symlink.tar.gz"
    with gzip.GzipFile(sym_path, mode="wb") as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            ti = tarfile.TarInfo(name="cassettes/link.tape.json")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)

    with pytest.raises(CorruptCassetteError):
        extract_bundle(sym_path, tmp_path / "out_sym")


def test_bundle_cli_create_verify_extract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_bug.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("hello", reply="world").build().save()
    bpath = tmp_path / "cli.tar.gz"

    assert (
        cli_main(
            [
                "bundle",
                "create",
                str(cas_path),
                "-o",
                str(bpath),
                "--signing-key",
                "k1",
                "--json",
            ]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    assert created["cassette_count"] == 1

    assert cli_main(["bundle", "verify", str(bpath), "--signing-key", "k1"]) == 0
    assert "Verified" in capsys.readouterr().out

    out_dir = tmp_path / "unpacked"
    assert (
        cli_main(["bundle", "extract", str(bpath), "-o", str(out_dir), "--signing-key", "k1"]) == 0
    )
    assert (out_dir / "cassettes" / "001_cli_bug.tape.json").is_file()


def test_bundle_scrubs_nested_metadata_pii_and_strips_signature(tmp_path: Path) -> None:
    email = "alice" + "@" + "example.com"
    ssn = "123" + "-45-" + "6789"
    api_key = "sk-ant-" + "api03-" + "a" * 24

    cas_path = tmp_path / "meta_leak.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("hello", reply="world", model="gpt-4o").build()
    cas.metadata = {
        "reporter": f"User {email} ({api_key})",
        "ticket_id": "INC-42",
        "context": {
            "ssn": ssn,
            "notes": [f"cc {email}", f"token={api_key}"],
            "attempt": 2,
        },
    }
    cas.sign("orig-cassette-key")
    assert "signature" in cas.metadata
    cas.save()

    bundle_path = tmp_path / "meta_bundle.tar.gz"
    create_bundle([cas_path], bundle_path, redact_pii=True)
    dest = tmp_path / "extracted_meta"
    extract_bundle(bundle_path, dest)

    extracted_path = dest / "cassettes" / "001_meta_leak.tape.json"
    raw_txt = extracted_path.read_text(encoding="utf-8")
    assert email not in raw_txt
    assert ssn not in raw_txt
    assert api_key not in raw_txt

    extracted = Cassette.load(extracted_path)
    assert "signature" not in extracted.metadata
    assert extracted.metadata == {
        "reporter": "User [REDACTED] ([REDACTED])",
        "ticket_id": "INC-42",
        "context": {
            "ssn": "[REDACTED]",
            "notes": ["cc [REDACTED]", "token=[REDACTED]"],
            "attempt": 2,
        },
    }
    assert cli_main(["verify", str(dest), "--check-secrets", "--check-pii"]) == 0


def test_bundle_recomputes_request_fingerprint_when_scrubbed(tmp_path: Path) -> None:
    email_a = "alice" + "@" + "example.com"
    email_b = "bob" + "@" + "example.com"
    header_secret = "sk-ant-" + "api03-" + "b" * 24

    cas_path = tmp_path / "fp_leak.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat(f"Lookup {email_a}", reply="found", model="gpt-4o")
        .add_openai_chat(f"Lookup {email_b}", reply="found", model="gpt-4o")
        .add_openai_chat("Header check", reply="ok", model="gpt-4o")
        .add_openai_chat("Clean ping", reply="pong", model="gpt-4o")
        .build()
    )

    unredacted_fp_0 = cas.interactions[0].request.fingerprint
    unredacted_fp_1 = cas.interactions[1].request.fingerprint
    assert unredacted_fp_0 != unredacted_fp_1

    req2 = cas.interactions[2].request
    dirty_headers = {**req2.headers, "x-trace-context": header_secret}
    strict_fp_2 = fingerprint_request(
        req2.method, req2.url, req2.body, headers=dirty_headers, match_on=MATCH_STRICT
    )
    cas.interactions[2] = replace(
        cas.interactions[2],
        request=replace(req2, headers=dirty_headers, fingerprint=strict_fp_2),
    )

    custom_clean_fp = "custom_clean_fp_00000000"
    cas.interactions[3] = replace(
        cas.interactions[3],
        request=replace(cas.interactions[3].request, fingerprint=custom_clean_fp),
    )
    cas.save()

    bundle_path = tmp_path / "fp_bundle.tar.gz"
    create_bundle([cas_path], bundle_path, redact_pii=True)
    dest = tmp_path / "extracted_fp"
    extract_bundle(bundle_path, dest)

    extracted = Cassette.load(dest / "cassettes" / "001_fp_leak.tape.json")
    s_req0 = extracted.interactions[0].request
    s_req1 = extracted.interactions[1].request
    s_req2 = extracted.interactions[2].request
    s_req3 = extracted.interactions[3].request

    expected_fp_0 = fingerprint_request(
        s_req0.method, s_req0.url, s_req0.body, headers=s_req0.headers
    )
    assert s_req0.fingerprint == expected_fp_0
    assert s_req0.fingerprint != unredacted_fp_0
    assert s_req1.fingerprint == expected_fp_0
    assert s_req1.fingerprint != unredacted_fp_1

    expected_fp_2 = fingerprint_request(
        s_req2.method, s_req2.url, s_req2.body, headers=s_req2.headers
    )
    assert s_req2.fingerprint == expected_fp_2
    assert s_req2.fingerprint != strict_fp_2

    assert s_req3.fingerprint == custom_clean_fp
    assert len(extracted.deduplicate().interactions) == 3
