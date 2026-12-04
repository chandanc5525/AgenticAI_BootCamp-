# 07 · Generative AI Applications

**Agentic AI BootCamp**

## Module outcome
Build reliable LLM features: better prompts, templates and chains, structured JSON output and tool calling.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Prompt Engineering](sessions/01_prompt_engineering/) | Write zero-shot, few-shot and role prompts |
| 02 | [Prompt Templates and Chains](sessions/02_prompt_templates_and_chains/) | Build a reusable template class |
| 03 | [Structured Outputs](sessions/03_structured_outputs/) | Define a Pydantic schema |
| 04 | [Tool and Function Calling](sessions/04_tool_and_function_calling/) | Describe tools with JSON schema |
| 05 | [GenAI Application](sessions/05_genai_application/) | Combine templates, schemas and validation |

## How to run
Each session is one runnable script:
```bash
cd 07_generative_ai_applications/sessions/<session_folder>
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
- A Meeting Notes Assistant that outputs validated JSON and Markdown.

## Review questions
1. When does few-shot prompting beat zero-shot?
2. Why validate LLM output with Pydantic?
3. Who actually runs the function in tool calling?
