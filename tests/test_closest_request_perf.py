from __future__ import annotations

import time

import httpx
import pytest

from rhinotape import TapeMode, UnmatchedRequestError, tape
from rhinotape.mock import CassetteBuilder
from rhinotape.stores import MemoryCassetteStore


def test_500_candidate_unmatched_request_stays_well_under_budget() -> None:
    store = MemoryCassetteStore()
    builder = CassetteBuilder("perf500_fast.tape.json")
    for idx in range(500):
        builder.add_openai_chat(
            f"System context block {idx}: " + ("detailed prompt text " * 25) + f" question #{idx}?",
            reply=f"Answer #{idx}",
            model="gpt-4o",
        )
    store.save("perf500_fast.tape.json", builder.build())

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
        tape("perf500_fast.tape.json", mode=TapeMode.REPLAY, store=store),
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))) as client,
    ):
        t0 = time.perf_counter()
        with pytest.raises(UnmatchedRequestError) as exc_info:
            client.post("https://api.openai.com/v1/chat/completions", json=miss_payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert exc_info.value.closest is not None
    assert "question #499?" in exc_info.value.closest.body["messages"][0]["content"]
    assert "~ messages[0].content" in exc_info.value.diff_text
    assert elapsed_ms < 80.0
