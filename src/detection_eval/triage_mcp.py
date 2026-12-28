"""Read-only stdio MCP server. Share tool schemas and validation with TriageAgent."""
import json
import sys
from pathlib import Path

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from detection_eval.triage_tools import DEFAULT_REPORTS_DIR, TOOLS_SCHEMA, dispatch_tool


async def serve(reports: Path):
    server = Server("detection-triage")
    tools = [types.Tool(name=f["name"], description=f["description"],
                        inputSchema={**f["parameters"], "additionalProperties": False})
             for f in (item["function"] for item in TOOLS_SCHEMA)]

    @server.list_tools()
    async def list_tools():
        return tools

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        payload = dispatch_tool(name, arguments, reports_dir=reports)
        return [types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))]

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(serve, Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_REPORTS_DIR)
