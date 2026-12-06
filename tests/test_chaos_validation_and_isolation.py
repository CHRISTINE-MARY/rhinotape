from __future__ import annotations

from pathlib import Path

import pytest

from rhinotape.chaos import (
    corrupt_json_body,
    fail_first,
    fail_nth,
    inject_latency,
    truncate_stream,
)
from rhinotape.mock import CassetteBuilder


def test_chaos_hooks_reject_booleans_and_isolate_fault_bodies(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n"):
        fail_nth(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k"):
        fail_first(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="extra_ms"):
        inject_latency(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nth"):
        inject_latency(10.0, nth=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nth"):
        corrupt_json_body(nth=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_chunks"):
        truncate_stream(False)  # type: ignore[arg-type]

    cas = CassetteBuilder(tmp_path / "c.tape.json").add_openai_chat("hi", reply="ok").build()
    inter = cas.interactions[0]
    hook = fail_first(2, body={"error": {"message": "transient"}})
    first = hook(inter, 0)
    assert first is not None
    first.response.body["error"]["message"] = "mutated_by_caller"
    second = hook(inter, 1)
    assert second is not None
    assert second.response.body["error"]["message"] == "transient"
