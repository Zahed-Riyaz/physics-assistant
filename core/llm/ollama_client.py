"""
Ollama HTTP client.
Streams token-by-token from the local Ollama server.
"""
from __future__ import annotations

import json
from typing import Iterator

import httpx

from config import OLLAMA_BASE_URL, OLLAMA_MODEL


def stream_response(
    system_prompt: str,
    user_message: str,
    model: str = OLLAMA_MODEL,
    temperature: float = 0.3,
) -> Iterator[str]:
    """
    Yield text tokens from Ollama's streaming API.
    Raises httpx.ConnectError if Ollama is not running.
    """
    payload = {
        "model": model,
        "prompt": f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_message} [/INST]",
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_ctx": 4096,
        },
    }

    with httpx.stream(
        "POST",
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        timeout=120.0,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            token = data.get("response", "")
            if token:
                yield token
            if data.get("done", False):
                break


def complete(
    system_prompt: str,
    user_message: str,
    model: str = OLLAMA_MODEL,
    temperature: float = 0.3,
) -> str:
    """Non-streaming version. Returns full response string."""
    return "".join(stream_response(system_prompt, user_message, model, temperature))


def check_ollama() -> bool:
    """Returns True if Ollama server is reachable."""
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


def list_models() -> list[str]:
    """Return list of locally available Ollama model names."""
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []
