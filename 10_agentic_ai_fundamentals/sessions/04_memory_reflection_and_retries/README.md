# Session 04 — Memory Reflection and Retries

## Learning objectives
- Use short- and long-term memory
- Retry with exponential backoff
- Add a critic loop

## Key concepts
- `deque(maxlen=n)` keeps recent turns
- Backoff avoids hammering failing APIs
- Reflection catches weak answers before users see them

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 10_agentic_ai_fundamentals/sessions/04_memory_reflection_and_retries
python main.py
```

## Exercises
1. Add a rule to the critic: must be under 60 words
2. Make retries give up after 3 attempts

## Assignment
- Store long-term memory in SQLite instead of JSON.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
