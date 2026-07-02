from __future__ import annotations

import time
from typing import Any, Dict

from tools.adapters import call_tool


class ToolExecutor:
    def __init__(self, tool_registry: Dict[str, Any]):
        self.tool_registry = tool_registry

    def execute(self, action_name: str, action_input: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        if action_name not in self.tool_registry:
            return {
                "success": False,
                "observation": None,
                "error": f"Unknown tool: {action_name}",
                "latency": None,
            }
        try:
            observation = call_tool(self.tool_registry[action_name], action_input)
            return {
                "success": True,
                "observation": observation,
                "error": None,
                "latency": time.perf_counter() - start,
            }
        except Exception as exc:
            return {
                "success": False,
                "observation": None,
                "error": f"Tool execution failed for {action_name}: {exc}",
                "latency": time.perf_counter() - start,
            }
