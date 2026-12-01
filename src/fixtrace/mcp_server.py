"""The git-history tools as an MCP server, so any MCP client can use them.

`fixtrace mcp` speaks the Model Context Protocol over stdin/stdout. The five tools are the same
read-only ones the agent uses (same code, same schemas); `submit` is left out because the client
is the one doing the reasoning. The search window is the whole indexed history.
"""

from __future__ import annotations

from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .env import TOOLS, TaskEnv
from .repo import History
from .tasks import Task

EXPOSED = [t for t in TOOLS if t["name"] != "submit"]
INSTRUCTIONS = (
    "Read-only search over the merged-commit history of vLLM (github.com/vllm-project/vllm). "
    "Every merged pull request is one commit whose subject ends with its PR number, like "
    "'(#61234)'. To find the fix for a bug: search_commits with the distinctive words of the "
    "report, show_commit to check the files and diff, then first_release for the version that "
    "ships it."
)


def make_server(history: History) -> Server[Any]:
    # A task filed at the start of time: the window covers every indexed commit, nothing is masked.
    whole = Task(id="mcp", number=-1, title="", body="", created_at="1970-02-01T00:00:00Z", gold_pr=-1,
                 gold_sha="", gold_merged_at="", gold_release=None, split="mcp")
    env = TaskEnv(history, whole)
    names = {t["name"] for t in EXPOSED}
    read_only = types.ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

    async def list_tools(_ctx, _params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=t["name"], description=t["description"], input_schema=t["input_schema"],
                       annotations=read_only)
            for t in EXPOSED
        ])

    async def call_tool(_ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name not in names:
            text, bad = f"Error: unknown tool '{params.name}'. Available: {', '.join(sorted(names))}.", True
        else:
            # The tools shell out to git and score with numpy, so keep them off the event loop.
            text = await anyio.to_thread.run_sync(env.call, params.name, params.arguments or {})
            bad = text.startswith("Error:")
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=bad)

    return Server("fixtrace", version="0.1.0", instructions=INSTRUCTIONS,
                  on_list_tools=list_tools, on_call_tool=call_tool)


def serve_stdio(history: History) -> None:
    server = make_server(history)

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
