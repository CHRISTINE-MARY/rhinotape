"""Build and replay one synthetic response without credentials or network access.

From the repository root, run: uv run python examples/offline_cassette_builder.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from rhinotape import CassetteBuilder, TapeMode, TapeSession

URL = "https://api.openai.com/v1/chat/completions"
MODEL = "gpt-4o-mini"
PROMPT = "Name a primary color."
REPLY = "Blue."


def build_cassette(path: Path) -> None:
    CassetteBuilder(path).add_openai_chat(PROMPT, reply=REPLY, model=MODEL).save(path)


def refuse_upstream(request: httpx.Request) -> httpx.Response:
    """Fail loudly if strict replay ever delegates to a transport."""
    raise RuntimeError(f"Unexpected upstream request: {request.method} {request.url}")


def replay(path: Path, prompt: str = PROMPT) -> str:
    with (
        TapeSession(path, mode=TapeMode.REPLAY),
        httpx.Client(transport=httpx.MockTransport(refuse_upstream), trust_env=False) as client,
    ):
        response = client.post(
            URL,
            json={"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])


def main() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.tape.json"
        build_cassette(path)
        reply = replay(path)
    if reply != REPLY:
        raise RuntimeError(f"Unexpected replay response: {reply!r}")
    print(f"Offline replay: {reply}")


if __name__ == "__main__":
    main()
