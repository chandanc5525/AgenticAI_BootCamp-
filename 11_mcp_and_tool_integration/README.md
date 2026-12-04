# 11 · MCP and Tool Integration

**Agentic AI BootCamp**

## Module outcome
Use the Model Context Protocol to build tool servers once and use them from any AI app or agent.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [MCP Protocol Concepts](sessions/01_mcp_protocol_concepts/) | Read MCP JSON-RPC messages |
| 02 | [FastMCP Server](sessions/02_fastmcp_server/) | Build tools, resources and prompts with FastMCP |
| 03 | [MCP Client and Tools](sessions/03_mcp_client_and_tools/) | Launch a server from a client |
| 04 | [Permissions and External Integrations](sessions/04_permissions_and_external_integrations/) | Sandbox file access |
| 05 | [MCP Agent Project](sessions/05_mcp_agent_project/) | Discover tools from any MCP server |

## How to run
Each session is one runnable script:
```bash
cd 11_mcp_and_tool_integration/sessions/<session_folder>
python main.py
```
LLM scripts use any OpenAI-compatible server, set in the repo's `.env` file (default: local Ollama):
```env
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```
If no server is running, they fall back to a built-in demo reply, so every file still runs in class.

## Module deliverable
- An agent that discovers and uses tools from an MCP server.

## Review questions
1. What three things can an MCP server expose?
2. What does tools/list return?
3. Name three safety rules for MCP tools.
