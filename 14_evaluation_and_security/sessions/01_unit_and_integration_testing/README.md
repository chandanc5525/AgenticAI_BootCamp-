# Session 01 — Unit and Integration Testing

## Learning objectives
- Write unit tests with pytest
- Mock the LLM
- Test failure paths

## Key concepts
- Test tools fully; test LLM flows with mocks
- Parametrize to cover many cases
- Assert on behaviour, not exact LLM wording

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 14_evaluation_and_security/sessions/01_unit_and_integration_testing
python main.py
```
`pytest main.py -v` also works.

## Exercises
1. Add a test for division by zero
2. Test that the agent passes the question to the LLM

## Assignment
- Write 5 tests for your session 10 ReAct agent.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
