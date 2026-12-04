# Session 05 — Enterprise RAG Project

## Learning objectives
- Enforce role-based access
- Filter by metadata
- Cache answers and write audit logs

## Key concepts
- Filter BEFORE the LLM sees anything
- Cache keys must include the user's role
- Audit logs answer 'who asked what, when'

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 09_advanced_rag/sessions/05_enterprise_rag_project
python main.py
```

## Exercises
1. Add an `it_admin` role
2. Expire cache entries after 10 minutes

## Assignment
- Add a FastAPI endpoint that takes the role from an API key.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
