# Session 01 — MCP Protocol Concepts

## Learning objectives
- Read MCP JSON-RPC messages
- Understand initialize, tools/list, tools/call

## Key concepts
- MCP = a standard plug between AI apps and tools
- Requests have an id; responses echo it
- Errors use JSON-RPC error codes

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 11_mcp_and_tool_integration/sessions/01_mcp_protocol_concepts
python main.py
```

## Exercises
1. Add a `subtract` tool
2. Send a request with an unknown method

## Assignment
- Draw the message sequence between host, client and server.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
