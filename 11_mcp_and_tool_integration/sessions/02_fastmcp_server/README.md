# Session 02 — FastMCP Server

## Learning objectives
- Build tools, resources and prompts with FastMCP
- Run over stdio or HTTP
- Test with the MCP Inspector

## Key concepts
- Type hints + docstrings become the tool schema
- Resources are read-only data
- Prompts are reusable templates

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 11_mcp_and_tool_integration/sessions/02_fastmcp_server
python main.py
```
`python main.py` waits for a client (session 03). `fastmcp dev main.py` opens the Inspector.

## Exercises
1. Add a `book_seat(course_id)` tool
2. Add a resource listing all levels

## Assignment
- Connect this server to Claude Desktop or Cursor and call a tool from chat.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
