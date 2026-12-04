# Session 01 — FastAPI and Pydantic

## Learning objectives
- Build endpoints with FastAPI
- Validate input with Pydantic
- Return clean errors

## Key concepts
- Pydantic rejects bad input with a 422
- `response_model` documents the output
- /docs is generated for free

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 15_production_engineering/sessions/01_fastapi_and_pydantic
python main.py
```
`python main.py --serve`

## Exercises
1. Add a `/summarize` endpoint
2. Limit `/sentiment` to 10 texts

## Assignment
- Expose your module 07 Meeting Notes Assistant as an API.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
