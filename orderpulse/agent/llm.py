"""LLM clients behind one tiny interface. The agent works with none of them (fallback)."""
from __future__ import annotations

import inspect
import os
from collections.abc import Awaitable, Callable
from typing import Protocol

import httpx

from orderpulse.agent.state import ResolutionDecision


class LLMError(Exception):
    """The provider failed (network, auth, rate limit ...)."""


class LLMClient(Protocol):
    async def complete(self, system: str, user: str) -> str: ...


class ScriptedLLM:
    """Test double: returns whatever `responder(system, user)` returns (sync or async)."""

    def __init__(self, responder: Callable[[str, str], str | Awaitable[str]]) -> None:
        self.responder = responder
        self.calls = 0

    async def complete(self, system: str, user: str) -> str:
        self.calls += 1
        out = self.responder(system, user)
        if inspect.isawaitable(out):
            out = await out
        return str(out)


class AnthropicLLM:
    """Anthropic Messages API over plain httpx. Needs LLM_API_KEY and MODEL_NAME."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, model: str, max_tokens: int = 500) -> None:
        self.api_key, self.model, self.max_tokens = api_key, model, max_tokens

    async def complete(self, system: str, user: str) -> str:
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.post(self.URL, headers=headers, json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"network error: {type(e).__name__}") from e
        if r.status_code != 200:
            raise LLMError(f"provider returned {r.status_code}")
        return "".join(b.get("text", "") for b in r.json().get("content", [])
                       if b.get("type") == "text")


class OllamaLLM:
    """Local model through Ollama (free). Start it first: `ollama run llama3.1:8b`."""

    def __init__(self, model: str = "llama3.1:8b", host: str = "http://localhost:11434") -> None:
        self.model, self.host = model, host

    async def complete(self, system: str, user: str) -> str:
        body = {"model": self.model, "stream": False, "format": "json",
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                r = await client.post(f"{self.host}/api/chat", json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"network error: {type(e).__name__}") from e
        if r.status_code != 200:
            raise LLMError(f"ollama returned {r.status_code}")
        return str(r.json()["message"]["content"])


def llm_from_env() -> LLMClient | None:
    """Pick a client from .env: LLM_PROVIDER (anthropic|ollama|none), LLM_API_KEY, MODEL_NAME."""
    from dotenv import load_dotenv

    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider == "none":
        return None
    if provider == "ollama":
        return OllamaLLM(os.getenv("MODEL_NAME", "llama3.1:8b"))
    key = os.getenv("LLM_API_KEY", "").strip()
    if key:
        return AnthropicLLM(key, os.getenv("MODEL_NAME", "claude-sonnet-5-5"))
    return None


def parse_decision(raw: str) -> ResolutionDecision:
    """Take the first {...} block of the reply (ignores ``` fences) and validate it."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the reply")
    return ResolutionDecision.model_validate_json(raw[start:end + 1])