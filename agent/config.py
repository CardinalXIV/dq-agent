"""Runtime configuration: defaults, overridable by environment variables and CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from typing import Any

DEFAULT_MODEL = "llama3.2:3b"


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL  # DQ_AGENT_MODEL
    ollama_host: str = "http://localhost:11434"  # OLLAMA_HOST
    max_steps: int = 20  # DQ_AGENT_MAX_STEPS - one step is one model turn
    temperature: float = 0.0  # DQ_AGENT_TEMPERATURE
    seed: int = 0  # DQ_AGENT_SEED
    # Context window requested from Ollama. 8192 tokens keeps a 3-4B model at
    # roughly 3-4 GB of memory; raise it only if you have headroom.
    num_ctx: int = 8192  # DQ_AGENT_NUM_CTX
    request_timeout: float = 300.0  # DQ_AGENT_TIMEOUT (seconds per model call)
    # Tool results longer than this are truncated before going back to the model
    # (the JSONL trace always keeps the full result).
    max_tool_result_chars: int = 6000  # DQ_AGENT_MAX_RESULT_CHARS
    # How many text-only replies in a row are answered with a reminder before giving up.
    max_nudges: int = 2

    @classmethod
    def from_env(cls, **overrides: Any) -> AgentConfig:
        """Defaults <- environment <- explicit overrides (None means "not given")."""
        env = {
            "model": os.environ.get("DQ_AGENT_MODEL"),
            "ollama_host": os.environ.get("OLLAMA_HOST"),
            "max_steps": os.environ.get("DQ_AGENT_MAX_STEPS"),
            "temperature": os.environ.get("DQ_AGENT_TEMPERATURE"),
            "seed": os.environ.get("DQ_AGENT_SEED"),
            "num_ctx": os.environ.get("DQ_AGENT_NUM_CTX"),
            "request_timeout": os.environ.get("DQ_AGENT_TIMEOUT"),
            "max_tool_result_chars": os.environ.get("DQ_AGENT_MAX_RESULT_CHARS"),
        }
        types = {f.name: type(getattr(cls, f.name)) for f in fields(cls)}
        values = {k: types[k](v) for k, v in env.items() if v}
        values.update({k: v for k, v in overrides.items() if v is not None})
        config = replace(cls(), **values)
        if not config.ollama_host.startswith("http"):
            config = replace(config, ollama_host=f"http://{config.ollama_host}")
        if config.max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        return config
