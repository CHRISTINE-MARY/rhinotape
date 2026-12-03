"""Directory replay sources must not be copied into the recording destination."""

from pathlib import Path

import httpx
import pytest

from rhinotape import Cassette, TapeReplayServer
from rhinotape.mock import CassetteBuilder


@pytest.mark.parametrize("existing_recording", [False, True])
def test_directory_new_episodes_saves_only_destination_interactions(
    tmp_path: Path, existing_recording: bool
) -> None:
    tapes = tmp_path / "tapes"
    original = tapes / "original.tape.json"
    CassetteBuilder(original).add_openai_chat("original", reply="original reply").save()
    original_bytes = original.read_bytes()
    recorded = tapes / "recorded.tape.json"
    expected = []
    if existing_recording:
        CassetteBuilder(recorded).add_openai_chat("previous", reply="previous reply").save()
        expected.append("previous")
    upstream_hits = []

    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_hits.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "new reply"}}]})

    def send(client: httpx.Client, prompt: str, reply: str) -> None:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == reply

    for session in range(2):
        with (
            TapeReplayServer(
                tapes,
                mode="new_episodes",
                upstream_url="https://api.openai.com",
                upstream_transport=httpx.MockTransport(upstream),
            ) as server,
            httpx.Client(base_url=server.url) as client,
        ):
            send(client, "original", "original reply")
            if existing_recording:
                send(client, "previous", "previous reply")
            prompt = f"new {session}"
            send(client, prompt, "new reply")
            expected.append(prompt)
            assert len(upstream_hits) == session + 1
            saved = Cassette.load(recorded)
            assert [
                i.request.body["messages"][0]["content"] for i in saved.interactions
            ] == expected
            export = tmp_path / "export.tape.json"
            _, count = server.save_cassette(export)
            assert count == len(expected) + 1
            assert len(Cassette.load(export).interactions) == count
            server.reset()
            send(client, "original", "original reply")
            send(client, prompt, "new reply")
            assert len(upstream_hits) == session + 1
        assert original.read_bytes() == original_bytes
        assert len(Cassette.load(recorded).interactions) == len(expected)


@pytest.mark.parametrize("seed_name", ["a-seed.tape.json", "z-seed.tape.json"])
@pytest.mark.parametrize("destination_empty", [False, True])
def test_directory_reset_preserves_replay_order(
    tmp_path: Path, seed_name: str, destination_empty: bool
) -> None:
    CassetteBuilder(tmp_path / seed_name).add_openai_chat("same", reply="seed").save()
    recorded = tmp_path / "recorded.tape.json"
    builder = CassetteBuilder(recorded)
    if not destination_empty:
        builder.add_openai_chat("same", reply="recorded")
    builder.save()
    upstream_hits = []

    def upstream(request: httpx.Request) -> httpx.Response:
        upstream_hits.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "new"}}]})

    with (
        TapeReplayServer(
            tmp_path,
            mode="new_episodes",
            allow_playback_repeats=False,
            upstream_url="https://api.openai.com",
            upstream_transport=httpx.MockTransport(upstream),
        ) as server,
        httpx.Client(base_url=server.url) as client,
    ):

        def send() -> str:
            response = client.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "same"}]},
            )
            assert response.status_code == 200
            return str(response.json()["choices"][0]["message"]["content"])

        expected = ["seed"]
        if not destination_empty:
            expected.insert(0 if seed_name.startswith("z") else 1, "recorded")
        assert [send() for _ in expected] == expected
        assert send() == "new"
        assert len(upstream_hits) == 1
        server.reset()
        expected = ["seed"]
        destination_replies = (["recorded"] if not destination_empty else []) + ["new"]
        insertion = 0 if seed_name.startswith("z") else 1
        expected[insertion:insertion] = destination_replies
        assert [send() for _ in expected] == expected
        assert len(upstream_hits) == 1
