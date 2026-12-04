"""Session 05 - Project: an agent that uses MCP tools.

Goal: the agent does NOT know the tools in advance. It
    1. connects to an MCP server (notes_server.py)
    2. discovers the tools and their schemas
    3. lets the LLM choose a tool + arguments for each user request
    4. calls the tool through MCP and replies
Swap notes_server.py for ANY MCP server and the agent still works.
Setup:  pip install fastmcp httpx   (Ollama optional)
Run:    python main.py
"""

import asyncio
import json
import os
import re
from pathlib import Path

import httpx
from fastmcp import Client

try:                                    # read BASE_URL / API_KEY / MODEL from the repo's .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---- LLM settings: any OpenAI-compatible server (default: local Ollama) ----
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "qwen3:1.7b")


def chat_completion(messages: list[dict], **options) -> dict:
    """Call POST {BASE_URL}/chat/completions and return the assistant message."""
    r = httpx.post(f"{BASE_URL}/chat/completions", timeout=120,
                   headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": MODEL, "messages": messages, **options})
    r.raise_for_status()
    message = r.json()["choices"][0]["message"]
    # qwen3 may wrap its reasoning in <think>...</think>; keep only the answer
    text = message.get("content") or ""
    message["content"] = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return message


def ask_model(prompt: str, **options) -> str:
    """One user prompt -> answer text."""
    return chat_completion([{"role": "user", "content": prompt}], **options)["content"]
SERVER = Path(__file__).parent / "notes_server.py"


def mcp_tools_to_openai(tools) -> list[dict]:
    """Convert MCP tool descriptions into the OpenAI function-calling format."""
    return [{"type": "function", "function": {
        "name": t.name, "description": t.description, "parameters": t.input_schema}}
        for t in tools]


def choose_tool(request: str, tool_specs: list[dict]) -> tuple[str, dict] | None:
    try:
        message = chat_completion([{"role": "user", "content": request}], tools=tool_specs)
        calls = message.get("tool_calls")
        if not calls:
            return None
        fn = calls[0]["function"]
        return fn["name"], json.loads(fn["arguments"])
    except httpx.HTTPError:
        # Offline fallback: simple keyword rules instead of an LLM
        text = request.lower()
        if text.startswith("add"):
            return "add_task", {"title": request.split(":", 1)[-1].strip()}
        if "done" in text or "complete" in text:
            number = re.search(r"\d+", text)
            return "complete_task", {"task_id": int(number.group()) if number else 0}
        if "open" in text or "pending" in text:
            return "list_tasks", {"only_open": True}
        if "task" in text:
            return "list_tasks", {}
        return None


async def main() -> None:
    async with Client(SERVER) as client:
        tools = await client.list_tools()
        specs = mcp_tools_to_openai(tools)
        print("Discovered tools:", [t.name for t in tools], "\n")

        requests = [
            "Show me all my tasks",
            "Add a task: Record bootcamp intro video",
            "Mark task 1 as done",
            "What is still open?",
            "Tell me a joke",
        ]
        for request in requests:
            print("User:", request)
            choice = choose_tool(request, specs)
            if choice is None:
                print("Agent: (no tool needed - would answer directly)\n")
                continue
            name, args = choice
            print(f"   -> calling {name}({json.dumps(args)})")
            result = await client.call_tool(name, args)
            print("Agent:", json.dumps(result.data), "\n")


if __name__ == "__main__":
    asyncio.run(main())
