"""Session 01 - MCP protocol concepts.

MCP (Model Context Protocol) is a standard way for AI apps to talk to tools.
Under the hood it is just JSON-RPC 2.0 messages:
    client -> server : {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    server -> client : {"jsonrpc": "2.0", "id": 1, "result": {...}}
This file builds a tiny MCP-style server WITHOUT any library, so you can
see every message. Next session uses FastMCP, which does all this for you.
Run: python main.py
"""

import json


class TinyMCPServer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.tools = {}

    def tool(self, description: str, params: dict):
        def register(func):
            self.tools[func.__name__] = {"func": func, "description": description,
                                         "inputSchema": {"type": "object", "properties": params}}
            return func
        return register

    def handle(self, request: dict) -> dict:
        method, params = request["method"], request.get("params", {})
        if method == "initialize":
            result = {"protocolVersion": "2025-06-18", "serverInfo": {"name": self.name},
                      "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": [{"name": n, "description": t["description"],
                                 "inputSchema": t["inputSchema"]} for n, t in self.tools.items()]}
        elif method == "tools/call":
            tool = self.tools.get(params["name"])
            if tool is None:
                return {"jsonrpc": "2.0", "id": request["id"],
                        "error": {"code": -32602, "message": f"Unknown tool {params['name']}"}}
            output = tool["func"](**params.get("arguments", {}))
            result = {"content": [{"type": "text", "text": str(output)}]}
        else:
            return {"jsonrpc": "2.0", "id": request["id"],
                    "error": {"code": -32601, "message": "Method not found"}}
        return {"jsonrpc": "2.0", "id": request["id"], "result": result}


server = TinyMCPServer("tiny-server")


@server.tool("Multiply two numbers", {"a": {"type": "number"}, "b": {"type": "number"}})
def multiply(a: float, b: float) -> float:
    return a * b


@server.tool("Greet a person by name", {"name": {"type": "string"}})
def greet(name: str) -> str:
    return f"Hello, {name}!"


def send(request: dict) -> None:
    print("CLIENT ->", json.dumps(request))
    print("SERVER <-", json.dumps(server.handle(request)), "\n")


def main() -> None:
    print("The 4 messages of a typical MCP session:\n")
    send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
          "params": {"name": "multiply", "arguments": {"a": 6, "b": 7}}})
    send({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
          "params": {"name": "delete_all", "arguments": {}}})
    print("Key idea: the AI app (host) reads tools/list, shows the tools to the LLM,")
    print("and sends tools/call when the LLM decides to use one.")


if __name__ == "__main__":
    main()
