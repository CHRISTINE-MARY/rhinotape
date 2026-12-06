"""Regression tests for pytest skip/xfail and sibling setup failure handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


def test_skips_and_xfails_exit_zero_under_strict_unused_replay(
    pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tape_dir = tmp_path / "tapes"
    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        test_skip_replay="""
        import os
        import httpx
        import pytest
        from rhinotape import TapeTransport

        def _upstream() -> httpx.MockTransport:
            return httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                    },
                )
            )

        def _make_two_calls(rhinotape) -> None:
            with httpx.Client(transport=TapeTransport(rhinotape, upstream=_upstream())) as client:
                client.post("https://api.openai.com/v1/chat/completions", json={"step": 1})
                client.post("https://api.openai.com/v1/chat/completions", json={"step": 2})

        @pytest.fixture
        def maybe_skip_setup():
            if os.environ.get("RECORD_PHASE") != "1":
                pytest.skip("skipped inside setup fixture")

        @pytest.mark.tape(strict_unused=True)
        def test_skip_in_body(rhinotape):
            if os.environ.get("RECORD_PHASE") != "1":
                with httpx.Client(transport=TapeTransport(rhinotape)) as client:
                    client.post("https://api.openai.com/v1/chat/completions", json={"step": 1})
                pytest.skip("skipped mid-test in body")
            _make_two_calls(rhinotape)

        @pytest.mark.skipif(
            os.environ.get("RECORD_PHASE") != "1",
            reason="skipped via skipif marker",
        )
        @pytest.mark.tape(strict_unused=True)
        def test_skipif_marker(rhinotape):
            _make_two_calls(rhinotape)

        @pytest.mark.tape(strict_unused=True)
        def test_xfail_in_body(rhinotape):
            if os.environ.get("RECORD_PHASE") != "1":
                pytest.xfail("expected failure via pytest.xfail")
            _make_two_calls(rhinotape)

        @pytest.mark.xfail(
            os.environ.get("RECORD_PHASE") != "1",
            reason="expected failure via xfail marker",
        )
        @pytest.mark.tape(strict_unused=True)
        def test_xfail_marker(rhinotape):
            if os.environ.get("RECORD_PHASE") != "1":
                assert False, "known broken assertion"
            _make_two_calls(rhinotape)

        def test_skip_in_setup_fixture(rhinotape, maybe_skip_setup):
            _make_two_calls(rhinotape)
        """
    )

    monkeypatch.setenv("RECORD_PHASE", "1")
    rec_res = pytester.runpytest("--tape-mode=record", f"--tape-dir={tape_dir}")
    rec_res.assert_outcomes(passed=5)
    assert len(list(tape_dir.rglob("*.tape.json"))) == 5

    monkeypatch.setenv("RECORD_PHASE", "0")
    rep_res = pytester.runpytest(
        "--tape-mode=replay",
        "--tape-strict-unused",
        f"--tape-dir={tape_dir}",
    )
    assert rep_res.ret == pytest.ExitCode.OK
    rep_res.assert_outcomes(skipped=3, xfailed=2)


def test_skips_and_xfails_do_not_save_empty_recordings(
    pytester: pytest.Pytester, tmp_path: Path
) -> None:
    tape_dir = tmp_path / "tapes"
    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        test_skip_record="""
        import httpx
        import pytest
        from rhinotape import TapeTransport

        def _upstream() -> httpx.MockTransport:
            return httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    },
                )
            )

        @pytest.fixture
        def skip_setup():
            pytest.skip("setup skip")

        @pytest.mark.tape(strict_unused=True)
        def test_body_skip(rhinotape):
            pytest.skip("body skip")

        @pytest.mark.tape(mode="once", strict_unused=True)
        def test_partial_call_then_skip(rhinotape):
            with httpx.Client(transport=TapeTransport(rhinotape, upstream=_upstream())) as client:
                client.post("https://api.openai.com/v1/chat/completions", json={"step": 1})
            pytest.skip("skip after partial call")

        @pytest.mark.skipif(True, reason="skipif skip")
        @pytest.mark.tape(strict_unused=True)
        def test_skipif(rhinotape):
            raise AssertionError("unreachable")

        @pytest.mark.tape(strict_unused=True)
        def test_body_xfail(rhinotape):
            pytest.xfail("body xfail")

        def test_fixture_skip(rhinotape, skip_setup):
            raise AssertionError("unreachable")
        """
    )

    res = pytester.runpytest(
        "--tape-mode=record",
        "--tape-strict-unused",
        f"--tape-dir={tape_dir}",
    )
    assert res.ret == pytest.ExitCode.OK
    res.assert_outcomes(skipped=4, xfailed=1)
    assert list(tape_dir.rglob("*.tape.json")) == []


def test_sibling_setup_failure_does_not_write_or_overwrite_cassette_in_record_mode(
    pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tape_dir = tmp_path / "tapes"
    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        test_setup_err_record="""
        import os
        import httpx
        import pytest
        from rhinotape import TapeTransport

        @pytest.fixture
        def broken_sibling():
            if os.environ.get("FAIL_SETUP") == "1":
                raise RuntimeError("sibling setup boom")

        @pytest.mark.tape(mode="record", save_on_error=False)
        def test_fresh_cassette(rhinotape, broken_sibling):
            raise AssertionError("unreachable when setup fails")

        @pytest.mark.tape(mode="record", save_on_error=False)
        def test_existing_cassette(rhinotape, broken_sibling):
            upstream = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "saved"}}],
                    },
                )
            )
            with httpx.Client(transport=TapeTransport(rhinotape, upstream=upstream)) as client:
                client.post("https://api.openai.com/v1/chat/completions", json={"q": "hi"})
        """
    )

    # Seed an existing 1-interaction cassette for test_existing_cassette
    monkeypatch.setenv("FAIL_SETUP", "0")
    seed_res = pytester.runpytest("-k", "test_existing_cassette", f"--tape-dir={tape_dir}")
    seed_res.assert_outcomes(passed=1)

    existing_files = list(tape_dir.rglob("*test_existing_cassette.tape.json"))
    assert len(existing_files) == 1
    existing_path = existing_files[0]
    assert len(json.loads(existing_path.read_text(encoding="utf-8"))["interactions"]) == 1

    # Now fail during sibling fixture setup in record mode
    monkeypatch.setenv("FAIL_SETUP", "1")
    err_res = pytester.runpytest(f"--tape-dir={tape_dir}")
    err_res.assert_outcomes(errors=2)

    assert list(tape_dir.rglob("*test_fresh_cassette.tape.json")) == []
    preserved = json.loads(existing_path.read_text(encoding="utf-8"))
    assert len(preserved["interactions"]) == 1


def test_sibling_setup_failure_does_not_trigger_strict_unused_in_replay_mode(
    pytester: pytest.Pytester, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tape_dir = tmp_path / "tapes"
    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        test_setup_err_replay="""
        import os
        import httpx
        import pytest
        from rhinotape import TapeTransport

        @pytest.fixture
        def broken_sibling():
            if os.environ.get("FAIL_SETUP") == "1":
                raise RuntimeError("sibling setup boom")

        @pytest.mark.tape(strict_unused=True)
        def test_replay_with_setup_crash(rhinotape, broken_sibling):
            upstream = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    },
                )
            )
            with httpx.Client(transport=TapeTransport(rhinotape, upstream=upstream)) as client:
                client.post("https://api.openai.com/v1/chat/completions", json={"q": "hello"})
        """
    )

    monkeypatch.setenv("FAIL_SETUP", "0")
    rec_res = pytester.runpytest("--tape-mode=record", f"--tape-dir={tape_dir}")
    rec_res.assert_outcomes(passed=1)

    monkeypatch.setenv("FAIL_SETUP", "1")
    rep_res = pytester.runpytest(
        "--tape-mode=replay",
        "--tape-strict-unused",
        f"--tape-dir={tape_dir}",
    )
    rep_res.assert_outcomes(errors=1)
    output = rep_res.stdout.str() + rep_res.stderr.str()
    assert "sibling setup boom" in output
    assert "unused recorded interaction" not in output.lower()
    assert "TapeAssertionError" not in output
