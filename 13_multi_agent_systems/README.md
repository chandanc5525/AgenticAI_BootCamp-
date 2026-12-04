# 13 · Multi-Agent Systems

**Agentic AI BootCamp**

## Module outcome
Coordinate several specialised agents: pipelines, routers, supervisors, shared state and parallel work.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Multi Agent Patterns](sessions/01_multi_agent_patterns/) | Build pipeline, router and debate patterns |
| 02 | [Supervisor and Workers](sessions/02_supervisor_and_workers/) | Build a supervisor graph |
| 03 | [Delegation and Shared State](sessions/03_delegation_and_shared_state/) | Use a blackboard for shared facts |
| 04 | [Parallel Agents and Coordination](sessions/04_parallel_agents_and_coordination/) | Run agents concurrently |
| 05 | [Multi Agent Business Project](sessions/05_multi_agent_business_project/) | Combine qualification, research, writing and compliance |

## How to run
Each session is one runnable script:
```bash
cd 13_multi_agent_systems/sessions/<session_folder>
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
- A multi-agent sales assistant with qualification, writing, compliance and approval.

## Review questions
1. When is one agent better than many?
2. What does a supervisor decide?
3. How does LangGraph merge results from parallel workers?
