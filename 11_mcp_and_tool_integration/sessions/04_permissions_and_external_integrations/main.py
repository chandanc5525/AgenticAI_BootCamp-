"""Session 04 - Permissions and external integrations.

Giving an AI tools is powerful AND risky. This server shows four safety rules:
    1. Sandbox     - file tools can only touch one folder
    2. Read vs write - write tools are tagged and need approval
    3. Allow-list  - only approved external hosts can be called
    4. Audit log   - every call is recorded
Setup:  pip install fastmcp httpx
Run:
    python main.py            -> demo: calls the tools in-memory and prints results
    python main.py --serve    -> run as a real MCP server on stdio
"""

import asyncio
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastmcp import Client, FastMCP

SANDBOX = Path(__file__).parent / "sandbox"
SANDBOX.mkdir(exist_ok=True)
ALLOWED_HOSTS = {"api.github.com", "httpbin.org"}
APPROVED_WRITES = {"notes.txt"}           # pretend a human approved writing this file
AUDIT: list[dict] = []

mcp = FastMCP("secure-server")


def audit(tool: str, args: dict, allowed: bool) -> None:
    AUDIT.append({"time": time.strftime("%H:%M:%S"), "tool": tool, "args": args,
                  "allowed": allowed})


def safe_path(filename: str) -> Path:
    path = (SANDBOX / filename).resolve()
    if SANDBOX.resolve() not in path.parents:           # blocks ../../etc/passwd
        raise PermissionError("Path is outside the sandbox")
    return path


@mcp.tool(annotations={"readOnlyHint": True})
def read_file(filename: str) -> str:
    """Read a text file from the sandbox folder."""
    try:
        path = safe_path(filename)
        audit("read_file", {"filename": filename}, True)
        return path.read_text() if path.exists() else "File not found"
    except PermissionError as err:
        audit("read_file", {"filename": filename}, False)
        return f"DENIED: {err}"


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
def write_file(filename: str, content: str) -> str:
    """Write a text file in the sandbox. Needs prior human approval."""
    if filename not in APPROVED_WRITES:
        audit("write_file", {"filename": filename}, False)
        return "DENIED: write not approved by a human"
    safe_path(filename).write_text(content)
    audit("write_file", {"filename": filename}, True)
    return f"Wrote {len(content)} characters to {filename}"


@mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": True})
def fetch_url(url: str) -> str:
    """Fetch a URL, only from allow-listed hosts."""
    host = urlparse(url).hostname
    if host not in ALLOWED_HOSTS:
        audit("fetch_url", {"url": url}, False)
        return f"DENIED: {host} is not on the allow-list"
    audit("fetch_url", {"url": url}, True)
    try:
        return httpx.get(url, timeout=5).text[:200]
    except httpx.HTTPError as err:
        return f"Network error: {err}"


async def demo() -> None:
    async with Client(mcp) as client:                  # in-memory connection, no subprocess
        calls = [
            ("write_file", {"filename": "notes.txt", "content": "MCP is a standard."}),
            ("write_file", {"filename": "config.py", "content": "hack"}),
            ("read_file", {"filename": "notes.txt"}),
            ("read_file", {"filename": "../../../etc/passwd"}),
            ("fetch_url", {"url": "https://evil.example.com/steal"}),
        ]
        for name, args in calls:
            result = await client.call_tool(name, args)
            print(f"{name}({args})\n   -> {result.data}\n")

        print("Tool annotations the host app can show to users:")
        for tool in await client.list_tools():
            print(f"   {tool.name:11} {tool.annotations}")

    print("\nAudit log:")
    for entry in AUDIT:
        print("  ", json.dumps(entry))


if __name__ == "__main__":
    if "--serve" in sys.argv:
        mcp.run(show_banner=False)
    else:
        asyncio.run(demo())
