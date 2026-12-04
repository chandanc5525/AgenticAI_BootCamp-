# Session 04 — Model Serving and Context

## Learning objectives
- Estimate tokens
- Trim chat history to a budget
- Serve an LLM with FastAPI

## Key concepts
- Every model has a context window
- Drop oldest turns first; keep the system prompt
- An API lets other apps reuse your LLM

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 05_llm_engineering/sessions/04_model_serving_and_context
python main.py
```
`python main.py --serve` starts the API.

## Exercises
1. Keep a short summary of trimmed messages instead of dropping them
2. Add a `/models` endpoint

## Assignment
- Add a `session_id` to the API so each user has their own trimmed history.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
