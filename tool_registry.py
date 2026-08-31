"""Runtime registry joining one declared tool contract to one allowed handler."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .contracts import TOOLS
from .tools import NorthwindTools


class ToolRegistry:
    """Only registered tools can be invoked by the Harness.

    `TOOLS` is the prompt-facing contract; this class is its runtime counterpart.
    Adding a tool requires both a declared contract and a registered handler.
    """

    def __init__(self, tools: NorthwindTools) -> None:
        self.specifications = {spec["name"]: spec for spec in TOOLS}
        self.handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "describe_schema": lambda args: tools.describe_schema(args.get("table")),
            "execute_readonly_sql": lambda args: tools.execute_readonly_sql(args["sql"]),
        }
        if set(self.handlers) - set(self.specifications):
            raise RuntimeError("A runtime tool handler has no declared tool contract.")

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = self.handlers.get(tool_name)
        if handler is None:
            return {"ok": False, "error": "tool_is_not_runtime_executable"}
        return handler(arguments)
