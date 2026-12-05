"""Tests and benchmarks for UnmatchedRequestError diffs, repeat replay, and server indexing."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, overload

import httpx
import pytest

import rhinotape.session as session_mod
from rhinotape import (
    CassetteBuilder,
    Interaction,
    MemoryCassetteStore,
    RecordedRequest,
    TapeMode,
    TapeReplayServer,
    UnmatchedRequestError,
    tape,
)
from rhinotape.scrubbing import find_closest_request, format_request_diff


class _CountingCandidateSequence(Sequence[RecordedRequest]):
    """Sequence wrapper that counts candidate element accesses."""

    def __init__(self, items: list[RecordedRequest]) -> None:
        self._items = items
        self.access_count = 0

    def __len__(self) -> int:
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> RecordedRequest: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[RecordedRequest]: ...

    def __getitem__(self, index: int | slice) -> RecordedRequest | Sequence[RecordedRequest]:
        self.access_count += 1
        return self._items[index]

    def __iter__(self) -> Iterator[RecordedRequest]:
        for item in self._items:
            self.access_count += 1
            yield item


def test_format_request_diff_with_precomputed_closest_skips_candidate_scan() -> None:
    candidates = [
        RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": f"prompt {i}"}]},
            fingerprint=f"fp-{i}",
        )
        for i in range(40)
    ]
    incoming = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={"content-type": "application/json"},
        body={"model": "gpt-4o", "messages": [{"role": "user", "content": "prompt 37 updated"}]},
        fingerprint="fp-inc",
    )

    closest = find_closest_request(incoming, candidates)
    assert closest is candidates[37]

    counting = _CountingCandidateSequence(candidates)
    diff_with_closest = format_request_diff(incoming, counting, closest=closest)
    assert counting.access_count == 0
    assert "~ messages[0].content" in diff_with_closest
    assert "prompt 37" in diff_with_closest
    assert "prompt 37 updated" in diff_with_closest

    diff_without_closest = format_request_diff(incoming, candidates)
    assert diff_with_closest == diff_without_closest


def test_find_closest_request_endpoint_narrowing_and_fallbacks() -> None:
    # > 24 candidates across mixed methods/paths to exercise endpoint -> method -> all fallbacks
    mixed: list[RecordedRequest] = []
    for i in range(30):
        mixed.append(
            RecordedRequest(
                method="POST",
                url="https://api.openai.com/v1/embeddings",
                headers={},
                body={"model": "text-embedding-3-small", "input": f"doc {i}"},
                fingerprint=f"emb-{i}",
            )
        )
    target = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions?trace=old",
        headers={},
        body={"model": "gpt-4o", "nonce": "rec-nonce", "prompt": "alpha"},
        fingerprint="chat-0",
    )
    mixed.append(target)

    inc_same_endpoint = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions?trace=new",
        headers={},
        body={"model": "gpt-4o", "nonce": "inc-nonce", "prompt": "beta"},
        fingerprint="inc-1",
    )
    found = find_closest_request(
        inc_same_endpoint,
        mixed,
        ignore_fields=("nonce",),
        ignore_query_params=("trace",),
    )
    assert found is target

    # Same method, unseen path -> falls back to same method pool
    inc_unseen_path = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/responses",
        headers={},
        body={"model": "text-embedding-3-small", "input": "doc 19 revised"},
        fingerprint="inc-2",
    )
    found_method = find_closest_request(inc_unseen_path, mixed)
    assert found_method is mixed[19]

    # Unseen method -> falls back to full candidate pool
    inc_unseen_method = RecordedRequest(
        method="DELETE",
        url="https://api.openai.com/v1/files/file-1",
        headers={},
        body={"model": "gpt-4o", "prompt": "alpha"},
        fingerprint="inc-3",
    )
    found_all = find_closest_request(inc_unseen_method, mixed)
    assert found_all is target


def test_500_interaction_unmatched_request_error_under_150ms() -> None:
    store = MemoryCassetteStore()
    builder = CassetteBuilder("perf500.tape.json")
    for i in range(500):
        builder.add_openai_chat(
            f"System context block {i}: " + ("detailed prompt text " * 25) + f" question #{i}?",
            reply=f"Answer #{i}",
            model="gpt-4o",
        )
    store.save("perf500.tape.json", builder.build())

    miss_payload = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": (
                    "System context block 499: "
                    + ("detailed prompt text " * 25)
                    + " slightly modified question #499?"
                ),
            }
        ],
    }

    with (
        tape("perf500.tape.json", mode=TapeMode.REPLAY, store=store),
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client,
    ):
        t0 = time.perf_counter()
        with pytest.raises(UnmatchedRequestError) as exc_info:
            client.post("https://api.openai.com/v1/chat/completions", json=miss_payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    err = exc_info.value
    assert err.closest is not None
    assert "question #499?" in err.closest.body["messages"][0]["content"]
    assert "~ messages[0].content" in err.diff_text
    assert elapsed_ms < 150.0, f"Expected < 150ms for 500-candidate miss, took {elapsed_ms:.2f}ms"

    # Also verify custom_matcher miss uses single-pass closest diff
    with (
        tape(
            "perf500.tape.json",
            mode=TapeMode.REPLAY,
            store=store,
            custom_matcher=lambda _rec, _inc: False,
        ),
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client,
    ):
        t1 = time.perf_counter()
        with pytest.raises(UnmatchedRequestError) as cm_exc:
            client.post("https://api.openai.com/v1/chat/completions", json=miss_payload)
        cm_elapsed_ms = (time.perf_counter() - t1) * 1000.0

    assert cm_exc.value.closest is not None
    assert "question #499?" in cm_exc.value.closest.body["messages"][0]["content"]
    assert cm_elapsed_ms < 150.0


def test_allow_playback_repeats_skips_deepcopy_without_on_replay_and_isolates_with_on_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryCassetteStore()
    store.save(
        "repeat.tape.json",
        CassetteBuilder("repeat.tape.json")
        .add_openai_chat("ping", reply="clean-pong", model="gpt-4o-mini")
        .build(),
    )

    deepcopy_calls = 0
    orig_deepcopy = copy.deepcopy

    def _counting_deepcopy(val: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal deepcopy_calls
        if isinstance(val, Interaction):
            deepcopy_calls += 1
        return orig_deepcopy(val, *args, **kwargs)

    monkeypatch.setattr(session_mod.copy, "deepcopy", _counting_deepcopy)

    # 1. Without on_replay: zero Interaction deepcopies across repeated replays
    with (
        tape(
            "repeat.tape.json",
            mode=TapeMode.REPLAY,
            store=store,
            allow_playback_repeats=True,
        ) as sess_no_hook,
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client,
    ):
        deepcopy_calls = 0
        for _ in range(5):
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert resp.json()["choices"][0]["message"]["content"] == "clean-pong"
        assert deepcopy_calls == 0
        assert len(sess_no_hook.interactions) == 5
        assert sess_no_hook.interactions[0] is sess_no_hook.interactions[4]

    # 2. With on_replay mutating nested body/headers in place: subsequent repeats stay uncorrupted
    def _mutating_on_replay(inter: Interaction, call_idx: int) -> Interaction | None:
        if call_idx == 0:
            inter.response.body["choices"][0]["message"]["content"] = "mutated-call-0"
            inter.response.headers["x-mutated"] = "yes"
            return None
        if call_idx == 1:
            inter.response.body["choices"][0]["message"]["content"] = "mutated-call-1"
            return inter
        return None

    with (
        tape(
            "repeat.tape.json",
            mode=TapeMode.REPLAY,
            store=store,
            allow_playback_repeats=True,
            on_replay=_mutating_on_replay,
        ),
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client,
    ):
        deepcopy_calls = 0
        r0 = client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]},
        )
        r1 = client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]},
        )
        r2 = client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert deepcopy_calls == 3
        assert r0.json()["choices"][0]["message"]["content"] == "mutated-call-0"
        assert r0.headers.get("x-mutated") == "yes"
        assert r1.json()["choices"][0]["message"]["content"] == "mutated-call-1"
        assert "x-mutated" not in r1.headers
        assert r2.json()["choices"][0]["message"]["content"] == "clean-pong"
        assert "x-mutated" not in r2.headers


def test_session_defers_optional_feature_imports() -> None:
    src_root = str(Path(session_mod.__file__).resolve().parents[1])
    pkg_dir = str(Path(session_mod.__file__).resolve().parent)
    code = (
        "import sys, types\n"
        f"pkg = types.ModuleType('rhinotape')\n"
        f"pkg.__path__ = [{pkg_dir!r}]\n"
        "sys.modules['rhinotape'] = pkg\n"
        "import rhinotape.session\n"
        "optional = (\n"
        "    'rhinotape.jsonschema_validator',\n"
        "    'rhinotape.heal',\n"
        "    'rhinotape.mcp',\n"
        "    'rhinotape.sdk_adapters',\n"
        "    'rhinotape.bedrock_adapter',\n"
        "    'rhinotape.urllib_adapter',\n"
        ")\n"
        "loaded = [m for m in optional if m in sys.modules]\n"
        "assert loaded == [], f'Unexpectedly loaded optional modules: {loaded}'\n"
    )
    env = {**os.environ, "PYTHONPATH": src_root}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_tape_replay_server_300_interactions_order_repeats_reset_and_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tapes_dir = tmp_path / "tapes"
    main_path = tapes_dir / "main300.tape.json"
    alt_path = tapes_dir / "alt.tape.json"

    builder = CassetteBuilder(main_path)
    for i in range(300):
        builder.add_openai_chat(f"q-{i}", reply=f"ans-{i}", model="gpt-4o-mini")
    builder.save()

    CassetteBuilder(alt_path).add_openai_chat("alt-q", reply="alt-ans", model="gpt-4o-mini").save()

    with TapeReplayServer(
        main_path,
        cassette_dir=tapes_dir,
        mode=TapeMode.REPLAY,
        allow_playback_repeats=False,
    ) as srv:
        with httpx.Client(base_url=srv.url) as client:
            # 1. Replay all 300 in-order
            for i in range(300):
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": f"q-{i}"}],
                    },
                )
                assert r.status_code == 200
                assert r.json()["choices"][0]["message"]["content"] == f"ans-{i}"

            # Queue exhausted when allow_playback_repeats=False
            exhausted = client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "q-0"}]},
            )
            assert exhausted.status_code == 404

            assert (
                client.post(
                    "/__tape__/assert",
                    json={"call_count": 300, "no_unused_interactions": True},
                ).status_code
                == 200
            )

            # 2. /__tape__/reset rebuilds queues from cached fingerprints without recomputing fps
            fp_calls = 0
            orig_compute_fp = srv._compute_interaction_fp

            def _counting_fp(inter: Interaction) -> str:
                nonlocal fp_calls
                fp_calls += 1
                return orig_compute_fp(inter)

            monkeypatch.setattr(srv, "_compute_interaction_fp", _counting_fp)

            reset_resp = client.post("/__tape__/reset")
            assert reset_resp.status_code == 200
            assert reset_resp.json()["loaded_interactions"] == 300
            assert fp_calls == 0

            # 3. Replay all 300 in reverse-order without recomputing interaction fps
            for i in reversed(range(300)):
                r = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": f"q-{i}"}],
                    },
                )
                assert r.status_code == 200
                assert r.json()["choices"][0]["message"]["content"] == f"ans-{i}"
            assert fp_calls == 0

            # 4. /__tape__/load switches cassette cleanly and updates fingerprint index
            load_alt = client.post(
                "/__tape__/load",
                json={"cassette": "alt.tape.json", "mode": "replay"},
            )
            assert load_alt.status_code == 200
            assert load_alt.json()["loaded_interactions"] == 1
            assert fp_calls == 1

            r_alt = client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "alt-q"}]},
            )
            assert r_alt.status_code == 200
            assert r_alt.json()["choices"][0]["message"]["content"] == "alt-ans"

            # Reload main300.tape.json via /__tape__/load
            load_main = client.post(
                "/__tape__/load",
                json={"cassette": "main300.tape.json", "mode": "replay"},
            )
            assert load_main.status_code == 200
            assert load_main.json()["loaded_interactions"] == 300

    # 5. Replay 300 interactions with allow_playback_repeats=True + live response patching
    with TapeReplayServer(
        main_path,
        cassette_dir=tapes_dir,
        mode=TapeMode.REPLAY,
        allow_playback_repeats=True,
    ) as rep_srv:
        with httpx.Client(base_url=rep_srv.url) as client:
            for _ in range(3):
                r_rep = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": "q-150"}],
                    },
                )
                assert r_rep.status_code == 200
                assert r_rep.json()["choices"][0]["message"]["content"] == "ans-150"

            patch_resp = client.patch(
                "/__tape__/interactions/150",
                json={
                    "status_code": 200,
                    "body": {
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "patched-150"}}],
                    },
                },
            )
            assert patch_resp.status_code == 200

            r_patched = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "q-150"}],
                },
            )
            assert r_patched.status_code == 200
            assert r_patched.json()["choices"][0]["message"]["content"] == "patched-150"
