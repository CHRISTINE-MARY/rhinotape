from __future__ import annotations

from rhinotape.parsers import parse_sse_events, redact_stream_chunks
from rhinotape.scrubbing import resolve_pii_patterns


def test_parse_sse_events_crlf_cr_lf_and_clean_stream_redaction_fastpath() -> None:
    sse = (
        "\ufeff: keepalive\r\nevent: content_block_delta\r\n"
        'data: {"type":"content_block_delta","delta":{"text":"hi"}}\r\n\r\n'
        'data: {"choices":[{"delta":{"content":" world"}}]}\r\r'
        "data: [DONE]\n\n"
    )
    evs = parse_sse_events(sse)
    assert len(evs) == 2
    assert evs[0][0] == "content_block_delta"
    assert evs[1][1]["choices"][0]["delta"]["content"] == " world"

    pii = resolve_pii_patterns("all")
    clean_chunks = [
        f'data: {{"choices":[{{"delta":{{"content":"tok_{i}"}}}}]}}\n\n' for i in range(50)
    ]
    assert redact_stream_chunks(clean_chunks, pii) == clean_chunks

    split_email = ['data: {"t":"alice@exam', 'ple.com"}\n\n']
    redacted = redact_stream_chunks(split_email, pii)
    assert len(redacted) == 2
    assert "alice@example.com" not in "".join(redacted)
    assert "[REDACTED]" in "".join(redacted)
