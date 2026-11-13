"""MCP client side: spawn the dq-agent server over stdio and call its tools."""

from __future__ import annotations

import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]

    def as_ollama_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool


class ToolServer:
    """Async context manager around one stdio MCP session.

    ``root`` is the only directory the server will read from; ``report_dir`` is
    where it writes reports.
    """

    def __init__(self, root: Path, report_dir: Path | None = None) -> None:
        env = dict(os.environ)
        env["DQ_AGENT_ROOT"] = str(root)
        if report_dir is not None:
            env["DQ_AGENT_REPORT_DIR"] = str(report_dir)
        self._params = StdioServerParameters(command=sys.executable, args=["-m", "server"], env=env)
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None
        self.tools: list[ToolSpec] = []

    async def __aenter__(self) -> ToolServer:
        try:
            read, write = await self._stack.enter_async_context(stdio_client(self._params))
            self._session = await self._stack.enter_async_context(ClientSession(read, write))
            await self._session.initialize()
            listed = await self._session.list_tools()
        except BaseException:
            await self._stack.aclose()
            raise
        self.tools = [
            ToolSpec(t.name, (t.description or "").strip(), dict(t.inputSchema))
            for t in listed.tools
        ]
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self._stack.aclose()

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        assert self._session is not None, "ToolServer used outside its context"
        result = await self._session.call_tool(name, arguments)
        text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
        return ToolResult(text=text, is_error=bool(result.isError))
