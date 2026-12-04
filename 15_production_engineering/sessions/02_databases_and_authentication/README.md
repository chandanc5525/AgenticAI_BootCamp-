# Session 02 — Databases and Authentication

## Learning objectives
- Store data in SQLite
- Hash passwords
- Protect endpoints with bearer tokens

## Key concepts
- Use `?` placeholders to stop SQL injection
- PBKDF2 + salt for passwords
- `Depends(current_user)` guards an endpoint

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 15_production_engineering/sessions/02_databases_and_authentication
python main.py
```

## Exercises
1. Add a `/logout` endpoint that deletes the token
2. Add token expiry

## Assignment
- Replace the token table with JWT tokens (python-jose or PyJWT).

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
