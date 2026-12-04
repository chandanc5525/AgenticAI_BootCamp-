# Session 04 — Interrupts Human In Loop

## Learning objectives
- Pause with `interrupt()`
- Resume with `Command(resume=...)`
- Route on the human decision

## Key concepts
- Pause before risky actions
- State is saved while waiting
- The human can approve, reject or edit

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 12_langgraph/sessions/04_interrupts_human_in_loop
python main.py
```
`python main.py` asks in the terminal; `--auto` approves automatically.

## Exercises
1. Let the human edit the draft text
2. Add a second approval for emails to more than 10 people

## Assignment
- Build a refund approval flow: amounts above 5,000 need a human.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
