"""Session 03 - MCP client: connect to a server and use its tools.

Goal: start the server from session 02 as a subprocess (stdio), then
    1. list its tools, resources and prompts
    2. call tools
    3. read a resource
    4. fill a prompt
This is exactly what Claude Desktop / Cursor do when you add an MCP server.
Setup:  pip install fastmcp
Run:    python main.py
"""

import asyncio
from pathlib import Path

from fastmcp import Client

SERVER = Path(__file__).resolve().parents[1] / "02_fastmcp_server" / "main.py"


async def main() -> None:
    async with Client(SERVER) as client:          # launches: python <server> (stdio)
        print("Connected to:", client.server_info.name)

        print("\n=== Tools ===")
        for tool in await client.list_tools():
            print(f"- {tool.name}: {tool.description}")
            print(f"    input schema: {tool.input_schema['properties']}")

        print("\n=== Call tools ===")
        result = await client.call_tool("add", {"a": 7, "b": 35})
        print("add(7, 35) =", result.data)
        result = await client.call_tool("course_info", {"course_id": "agentic-ai"})
        print("course_info('agentic-ai') =", result.data)

        print("\n=== Resources ===")
        for res in await client.list_resources():
            print("-", res.uri)
        content = await client.read_resource("courses://agentic-ai/syllabus")
        print("syllabus:", content[0].text)

        print("\n=== Prompts ===")
        prompt = await client.get_prompt("explain_topic", {"topic": "MCP", "level": "manager"})
        print("filled prompt:", prompt.messages[0].content.text)


if __name__ == "__main__":
    asyncio.run(main())
