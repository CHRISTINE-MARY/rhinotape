"""Tests for Wave 23 portable scrubbed repro bundles (.tar.gz)."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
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
from rhinotape.cli import main as cli_main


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
