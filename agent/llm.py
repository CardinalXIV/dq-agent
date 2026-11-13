"""Chat-model interface and the Ollama implementation.

The agent loop only depends on :class:`ChatModel`, so tests swap in a scripted
fake and never need Ollama.
"""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from .config import AgentConfig


class ModelError(RuntimeError):
    """The model backend could not produce a reply."""


class ChatModel(Protocol):
    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return the assistant message: ``{"content": str, "tool_calls": [...]}``.

        Each tool call is ``{"function": {"name": str, "arguments": dict}}``
        (Ollama's native shape).
        """
        ...


class OllamaChat:
    """Minimal client for Ollama's ``/api/chat`` endpoint (non-streaming)."""

    def __init__(
        self, config: AgentConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.config = config
        self._transport = transport  # tests inject httpx.MockTransport

    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        cfg = self.config
        payload = {
            "model": cfg.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"temperature": cfg.temperature, "seed": cfg.seed, "num_ctx": cfg.num_ctx},
        }
        try:
            async with httpx.AsyncClient(
                timeout=cfg.request_timeout, transport=self._transport
            ) as client:
                response = await client.post(f"{cfg.ollama_host}/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise ModelError(
                f"cannot reach Ollama at {cfg.ollama_host} - is `ollama serve` running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ModelError(f"Ollama did not answer within {cfg.request_timeout:.0f}s") from exc
        except httpx.HTTPError as exc:
            raise ModelError(f"Ollama request failed: {exc}") from exc

        if response.status_code != 200:
            try:
                detail = response.json().get("error", response.text)
            except ValueError:
                detail = response.text
            hint = f" - try `ollama pull {cfg.model}`" if response.status_code == 404 else ""
            raise ModelError(f"Ollama returned HTTP {response.status_code}: {detail}{hint}")
        try:
            message = response.json()["message"]
        except (ValueError, KeyError) as exc:
            raise ModelError("Ollama returned a reply without a message") from exc
        if not isinstance(message, dict):
            raise ModelError("Ollama returned a malformed message")
        return message


async def list_local_models(host: str, timeout: float = 5.0) -> list[str] | None:
    """Names of models pulled into Ollama, or None when Ollama is unreachable."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{host}/api/tags")
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def model_is_available(model: str, local: list[str]) -> bool:
    """Ollama treats ``name`` as ``name:latest``."""
    wanted = model if ":" in model else f"{model}:latest"
    return wanted in local or model in local
