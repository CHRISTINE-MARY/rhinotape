import httpx
import pytest

from rhinotape import (
    TapeMode,
    TapeSession,
    match_all,
    match_any,
    match_last_user_message,
    match_model,
    match_system_prompt,
)
from rhinotape.models import RecordedRequest


def request(body, url="https://example.test/llm"):
    return RecordedRequest(
        method="POST", url=url, headers={}, body=body, fingerprint="synthetic-fingerprint"
    )


def test_models_match_across_json_and_provider_urls():
    body = request({"model": "Demo-v1"})
    gemini = request({}, "https://example.test/v1/models/demo-v1:generateContent")
    bedrock = request({}, "https://example.test/model/Demo%2Dv1/converse")
    assert match_model()(body, gemini)
    assert match_model("Demo-v1", case_sensitive=True)(body, bedrock)
    assert not match_model("another-model")(body, gemini)
    assert not match_model(case_sensitive=True)(body, gemini)
    assert not match_model()(request({}), request({}))


@pytest.mark.parametrize(
    "item",
    [
        {
            "messages": [
                {"role": "developer", "content": [{"type": "input_text", "text": "Be brief"}]}
            ]
        },
        {"input": [{"role": "system", "content": "Be brief"}]},
        {"instructions": "Be brief"},
        {"system": [{"type": "text", "text": "Be brief"}]},
        {"systemInstruction": {"parts": [{"text": "Be brief"}]}},
        {"preamble": "Be brief"},
    ],
)
def test_system_prompt_shapes(item):
    original = request({"messages": [{"role": "system", "content": "Be brief"}]})
    assert match_system_prompt()(original, request(item))
    assert not match_system_prompt()(original, request({"system": "Be verbose"}))
    assert not match_system_prompt()(original, request({"messages": []}))
    assert match_system_prompt(fuzzy_threshold=0.8)(original, request({"system": "Be brief."}))


@pytest.mark.parametrize(
    "body",
    [
        {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Explain RAG"}]}]},
        {"messages": [{"role": "user", "content": "Explain RAG"}]},
        {"contents": [{"role": "user", "parts": [{"text": "Explain"}, {"text": "RAG"}]}]},
        {"message": "Explain RAG"},
        {"prompt": "Explain RAG"},
    ],
)
def test_latest_user_turn_ignores_assistant_and_earlier_messages(body):
    multi = request(
        {
            "messages": [
                {"role": "user", "content": "Old request"},
                {"role": "user", "content": "Explain  RAG"},
                {"role": "assistant", "content": "Answer"},
            ]
        }
    )
    assert match_last_user_message()(multi, request(body))
    assert not match_last_user_message()(multi, request({"messages": []}))
    assert not match_last_user_message(normalize_whitespace=False)(multi, request(body))


def test_invalid_fuzzy_threshold():
    with pytest.raises(ValueError, match="fuzzy_threshold"):
        match_system_prompt(fuzzy_threshold=float("nan"))


def test_matchers_drive_offline_replay(tmp_path):
    path = tmp_path / "demo.json"
    url = "https://example.test/v1/chat/completions"
    first = {"model": "demo", "messages": [{"role": "user", "content": "Explain RAG"}]}

    def record(_):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Synthetic answer"}}]},
        )

    with TapeSession(path, mode=TapeMode.RECORD):
        with httpx.Client(transport=httpx.MockTransport(record)) as client:
            client.post(url, json=first).raise_for_status()

    def unexpected(_):
        raise AssertionError("A replay must not make a transport request")

    matcher = match_all(
        match_model("demo"), match_any(match_last_user_message(), match_system_prompt())
    )
    with TapeSession(path, mode=TapeMode.REPLAY, custom_matcher=matcher):
        with httpx.Client(transport=httpx.MockTransport(unexpected)) as client:
            res = client.post(url, json={"model": "DEMO", "input": "Explain  RAG"})
    assert res.json()["choices"][0]["message"]["content"] == "Synthetic answer"


def test_fuzzy_and_jaccard_bounds_and_turn_count_short_circuits():
    from rhinotape import match_fuzzy_text, match_token_jaccard, match_user_messages

    short_req = request({"prompt": "short query"})
    long_req = request({"prompt": "short query " + ("extra context words " * 40)})
    assert not match_fuzzy_text(threshold=0.85)(short_req, long_req)
    assert match_fuzzy_text(threshold=0.0)(short_req, long_req)
    assert match_fuzzy_text(threshold=0.90)(
        request({"prompt": "abcdefghijklmnopqrst"}),
        request({"prompt": "abcdefghijklmnopqrXY"}),
    )

    assert match_token_jaccard(threshold=0.80)(long_req, long_req)
    assert not match_token_jaccard(threshold=0.80)(short_req, long_req)
    assert match_token_jaccard(threshold=0.0)(request({"prompt": "!!!"}), short_req)
    assert not match_token_jaccard(threshold=0.5)(request({"prompt": "!!!"}), short_req)
    assert match_token_jaccard(threshold=0.95)(
        request({"prompt": "!!!"}), request({"prompt": "???"})
    )

    one_turn = request({"messages": [{"role": "user", "content": "hi"}]})
    two_turns = request(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "again"}]}
    )
    assert not match_user_messages(strip_dynamic=True)(one_turn, two_turns)
    assert match_user_messages(last_n=1, strip_dynamic=True)(
        request(
            {"messages": [{"role": "user", "content": "old"}, {"role": "user", "content": "hi"}]}
        ),
        one_turn,
    )
