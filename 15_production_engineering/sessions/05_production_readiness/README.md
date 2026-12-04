# Session 05 — Production Readiness

## Learning objectives
- Validate settings at startup
- Rate-limit per client
- Hide internal errors

## Key concepts
- Fail fast on bad config
- Token bucket: capacity + refill rate
- Users get a safe message; logs get the details

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 15_production_engineering/sessions/05_production_readiness
python main.py
```

## Exercises
1. Set `RATE_LIMIT=abc` and run
2. Exclude /health from rate limiting logs

## Assignment
- Complete the two unchecked checklist items for your capstone.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
