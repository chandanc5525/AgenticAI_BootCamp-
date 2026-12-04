# Session 03 — Structured Outputs

## Learning objectives
- Define a Pydantic schema
- Ask the LLM for JSON
- Retry with error feedback

## Key concepts
- `model_json_schema()` tells the LLM the shape
- `model_validate_json()` checks types and rules
- Feeding errors back fixes most bad outputs

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 07_generative_ai_applications/sessions/03_structured_outputs
python main.py
```

## Exercises
1. Add a `salary_range` field
2. Make `years_experience` optional

## Assignment
- Extract invoice fields (vendor, date, total, items) from 3 invoice texts.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
