# Session 03 — Ollama Local Inference

## Learning objectives
- Install and run a local model
- Use /api/generate and /api/chat
- Stream tokens

## Key concepts
- Ollama exposes a REST API on port 11434
- Chat endpoints need the full history every time
- Streaming improves perceived speed

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 05_llm_engineering/sessions/03_ollama_local_inference
python main.py
```
Needs Ollama: `ollama pull qwen3:1.7b`. Settings: `BASE_URL`, `API_KEY`, `MODEL`.

## Exercises
1. Pull a second model and compare answers
2. Add a system prompt that forces Hindi replies

## Assignment
- Build a terminal chatbot loop that keeps history until the user types `exit`.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
