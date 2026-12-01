"""The MCP server, driven by a real MCP client connected in-process."""

from __future__ import annotations

import anyio
import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from fixtrace.mcp_server import make_server  # noqa: E402

from .test_core import history  # noqa: E402, F401 - pytest fixture


def run(history, fn):  # noqa: F811
    async def main():
        async with Client(make_server(history), raise_exceptions=True) as client:
            return await fn(client)

    return anyio.run(main)


def test_mcp_lists_the_read_only_tools_and_not_submit(history):  # noqa: F811
    tools = run(history, lambda c: c.list_tools()).tools
    assert [t.name for t in tools] == [
        "search_commits", "show_commit", "file_history", "find_files", "first_release"
    ]
    assert all(t.annotations.read_only_hint for t in tools)
    assert "query" in tools[0].input_schema["required"]


def test_mcp_search_then_release_finds_the_fix(history):  # noqa: F811
    async def flow(c):
        found = await c.call_tool("search_commits", {"query": "harmony parser crash"})
        rel = await c.call_tool("first_release", {"ref": "200"})
        return found, rel

    found, rel = run(history, flow)
    assert not found.is_error and "(#200)" in found.content[0].text
    assert "v0.32.0" in rel.content[0].text


def test_mcp_reports_bad_calls_as_tool_errors(history):  # noqa: F811
    async def flow(c):
        return [
            await c.call_tool("submit", {"pr_number": 1, "confidence": "high", "reason": "x"}),
            await c.call_tool("show_commit", {"ref": "no-such-commit"}),
            await c.call_tool("search_commits", {"query": "x", "after": "yesterday"}),
        ]

    out = run(history, flow)
    assert all(r.is_error for r in out)
    assert "unknown tool" in out[0].content[0].text
