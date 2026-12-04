# 15 · Production Engineering

**Agentic AI BootCamp**

## Module outcome
Ship AI features as real services: APIs, databases, auth, Docker, CI/CD, logging, metrics and readiness checks.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [FastAPI and Pydantic](sessions/01_fastapi_and_pydantic/) | Build endpoints with FastAPI |
| 02 | [Databases and Authentication](sessions/02_databases_and_authentication/) | Store data in SQLite |
| 03 | [Docker and Compose](sessions/03_docker_and_compose/) | Write a Dockerfile |
| 04 | [CI/CD Logging Monitoring](sessions/04_cicd_logging_monitoring/) | Write JSON logs with request ids |
| 05 | [Production Readiness](sessions/05_production_readiness/) | Validate settings at startup |

## How to run
Each session is one runnable script:
```bash
cd 15_production_engineering/sessions/<session_folder>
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
- A containerised, monitored AI API with auth and rate limiting.

## Review questions
1. Why read settings from environment variables?
2. Why hash passwords with a salt?
3. What is the difference between /health and /ready?
