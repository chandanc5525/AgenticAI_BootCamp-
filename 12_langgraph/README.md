# 12 · LangGraph

**Agentic AI BootCamp**

## Module outcome
Build agents as graphs: state, nodes, conditional edges, loops, memory and human approval.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [StateGraph Nodes Edges](sessions/01_stategraph_nodes_edges/) | Define state with TypedDict |
| 02 | [Conditional Routing and Cycles](sessions/02_conditional_routing_and_cycles/) | Route with conditional edges |
| 03 | [Persistence and Checkpointing](sessions/03_persistence_and_checkpointing/) | Add a checkpointer |
| 04 | [Interrupts Human In Loop](sessions/04_interrupts_human_in_loop/) | Pause with `interrupt()` |
| 05 | [LangGraph Agent Project](sessions/05_langgraph_agent_project/) | Build the agent <-> tools loop |

## How to run
Each session is one runnable script:
```bash
cd 12_langgraph/sessions/<session_folder>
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
- A tool-using LangGraph agent with memory.

## Review questions
1. What does a node return?
2. How do you make a graph loop?
3. Why do interrupts need a checkpointer?
