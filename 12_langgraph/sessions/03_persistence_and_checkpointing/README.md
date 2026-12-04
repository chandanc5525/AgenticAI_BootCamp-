# Session 03 — Persistence and Checkpointing

## Learning objectives
- Add a checkpointer
- Use thread ids
- Inspect state history

## Key concepts
- `Annotated[list, operator.add]` appends instead of replacing
- One thread = one conversation
- History allows debugging and time travel

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 12_langgraph/sessions/03_persistence_and_checkpointing
python main.py
```

## Exercises
1. Add a third user
2. Switch to `SqliteSaver` so memory survives restarts

## Assignment
- Build a chatbot that remembers a user's favourite language across turns.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
