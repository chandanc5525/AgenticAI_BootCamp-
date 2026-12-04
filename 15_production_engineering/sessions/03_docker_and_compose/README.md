# Session 03 — Docker and Compose

## Learning objectives
- Write a Dockerfile
- Run API + Ollama with Compose
- Configure with env vars

## Key concepts
- Copy requirements first for layer caching
- Service names are hostnames inside Compose
- Do not run containers as root

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 15_production_engineering/sessions/03_docker_and_compose
python main.py
```
`docker compose up --build`, then `docker compose exec ollama ollama pull qwen3:1.7b`.

## Exercises
1. Change `MODEL` in compose and restart
2. Add a volume for logs

## Assignment
- Containerise your session 02 auth API.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
