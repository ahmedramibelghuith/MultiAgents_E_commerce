"""Calls to the shop MCP server on behalf of one user."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from .config import Settings
from .llm import Tool, to_json


@asynccontextmanager
async def shop_client(settings: Settings, token: str) -> AsyncIterator[Client]:
    async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=30) as http:
        async with Client(streamable_http_client(settings.mcp_url, http_client=http)) as client:
            yield client


async def call_shop(client: Client, name: str, arguments: dict[str, Any]) -> tuple[Any, bool]:
    """Returns (data, False), or (message, True) if the server refused the call."""
    result = await client.call_tool(name, arguments)
    if result.is_error:
        message = "\n".join(block.text for block in result.content if block.type == "text")
        return message.removeprefix(f"Error executing tool {name}: "), True
    return result.structured_content, False


async def shop_tools(client: Client, allowed: frozenset[str]) -> list[Tool]:
    """The server's tools as Claude tools, limited to `allowed` and in a stable order."""

    def bind(name: str):
        async def call(arguments: dict[str, Any]) -> tuple[str, bool]:
            data, failed = await call_shop(client, name, arguments)
            return (data, True) if failed else (to_json(data), False)

        return call

    listed = {tool.name: tool for tool in (await client.list_tools()).tools}
    missing = allowed - listed.keys()
    if missing:
        raise RuntimeError(f"MCP server lacks tools: {sorted(missing)}")
    return [
        Tool(name, listed[name].description or "", listed[name].input_schema, bind(name))
        for name in sorted(allowed)
    ]
