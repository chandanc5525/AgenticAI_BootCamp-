# Session 05 — MCP Agent Project

## Learning objectives
- Discover tools from any MCP server
- Convert MCP schemas for the LLM
- Run an agent loop

## Key concepts
- The agent does not hard-code tools
- Same schema format works with Ollama function calling
- Swap servers without changing the agent

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 11_mcp_and_tool_integration/sessions/05_mcp_agent_project
python main.py
```
Uses `notes_server.py` in this folder.

## Exercises
1. Add a `delete_task` tool to the server
2. Point the agent at session 02's server

## Assignment
- Make the agent call two tools in a row for one request.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
