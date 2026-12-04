# 10 · Agentic AI Fundamentals

**Agentic AI BootCamp**

## Module outcome
Understand how agents work: the ReAct loop, planning, tools, memory, reflection and retries.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Agent Architecture and ReAct](sessions/01_agent_architecture_and_react/) | Explain agent = LLM + tools + loop |
| 02 | [Planning and Task Decomposition](sessions/02_planning_and_task_decomposition/) | Ask an LLM for a plan |
| 03 | [Tools and Tool Selection](sessions/03_tools_and_tool_selection/) | Register tools with a decorator |
| 04 | [Memory Reflection and Retries](sessions/04_memory_reflection_and_retries/) | Use short- and long-term memory |
| 05 | [Research Agent](sessions/05_research_agent/) | Combine planning, tools and memory |

## How to run
Each session is one runnable script:
```bash
cd 10_agentic_ai_fundamentals/sessions/<session_folder>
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
- A research agent that plans, searches, takes notes and writes a cited report.

## Review questions
1. What are the three parts of an agent?
2. Why must an agent loop have a step limit?
3. What is the difference between short-term and long-term memory?
