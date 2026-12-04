# Session 04 — Permissions and External Integrations

## Learning objectives
- Sandbox file access
- Require approval for writes
- Allow-list external hosts

## Key concepts
- Resolve paths and check they stay in the sandbox
- Tool annotations tell hosts what is risky
- Log every call

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 11_mcp_and_tool_integration/sessions/04_permissions_and_external_integrations
python main.py
```
`python main.py --serve` runs it as an MCP server.

## Exercises
1. Add `delete_file` that is always denied
2. Allow `api.github.com` and fetch a repo

## Assignment
- Add a per-user permission table (read-only vs admin).

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
