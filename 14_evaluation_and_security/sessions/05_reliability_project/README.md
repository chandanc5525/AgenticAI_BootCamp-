# Session 05 — Reliability Project

## Learning objectives
- Add retries, timeouts and fallbacks
- Build a circuit breaker
- Run a chaos test

## Key concepts
- Assume every external call can fail
- Validate output, not just status codes
- Circuit breakers stop wasting calls on a dead service

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 14_evaluation_and_security/sessions/05_reliability_project
python main.py
```

## Exercises
1. Raise the failure rate to 70%
2. Cache backup answers too

## Assignment
- Wrap your Ollama calls from module 07 in this ReliableClient.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
