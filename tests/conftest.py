from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

ORDERS = """order_id,customer_id,order_date,quantity,price,status,coupon
1,C1,2024-01-05,2,10.50,shipped,
2,C2,2024-01-06,1,20.00,shipped,SAVE10
3,C1,06/01/2024,3,15.25,pending,
4,C9,2024-01-08,500,12.00,shipped,
5,,2024-01-09,1,abc,SHIPPED,
5,C2,2024-01-10,2,,delivered,
"""
CUSTOMERS = """customer_id,name
C1,Ana
C2,Ben
C3,Chloe
"""


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A folder with a small messy orders.csv and its customers.csv reference."""
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "orders.csv").write_text(ORDERS)
    (folder / "customers.csv").write_text(CUSTOMERS)
    return folder


@pytest.fixture
def orders_csv(data_dir: Path) -> str:
    return str(data_dir / "orders.csv")


class ScriptedModel:
    """Stand-in for Ollama: replays fixed assistant messages and records what it was sent."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.seen.append([dict(m) for m in messages])
        self.tools = tools
        if not self.replies:
            return {"role": "assistant", "content": "I am done."}
        return self.replies.pop(0)


def call(name: str, **arguments: Any) -> dict[str, Any]:
    """An assistant message carrying one tool call, in Ollama's shape."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }
