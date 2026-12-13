"""IoT tool library for the tool-using IoT agent (read-only / simulator-only / workspace-only).

Public interface lives in `registry`: ToolResult, Tool, TOOLS, ollama_tool_specs, call_tool, catalog_markdown.
"""
from .registry import TOOLS, Tool, ToolResult, call_tool, catalog_markdown, ollama_tool_specs  # noqa: F401
