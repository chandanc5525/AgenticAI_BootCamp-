# 14 · Evaluation and Security

**Agentic AI BootCamp**

## Module outcome
Make AI systems trustworthy: tests, evaluation sets, tracing, guardrails and reliability patterns.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Unit and Integration Testing](sessions/01_unit_and_integration_testing/) | Write unit tests with pytest |
| 02 | [Agent and RAG Evaluation](sessions/02_agent_and_rag_evaluation/) | Build a golden dataset |
| 03 | [Tracing and Observability](sessions/03_tracing_and_observability/) | Record spans with a decorator |
| 04 | [Guardrails Prompt Injection Security](sessions/04_guardrails_prompt_injection_security/) | Block injection attempts |
| 05 | [Reliability Project](sessions/05_reliability_project/) | Add retries, timeouts and fallbacks |

## How to run
Each session is one runnable script:
```bash
cd 14_evaluation_and_security/sessions/<session_folder>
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
- A reliability and security report for an AI service.

## Review questions
1. Why use a fake LLM in tests?
2. What is indirect prompt injection?
3. Name four reliability patterns.
