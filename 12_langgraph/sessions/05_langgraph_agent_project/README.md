# Session 05 — LangGraph Agent Project

## Learning objectives
- Build the agent <-> tools loop
- Use LLM function calling
- Keep memory per thread

## Key concepts
- Agent node decides; tools node acts
- Loop until no more tool calls
- Limit tool calls to avoid runaway loops

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 12_langgraph/sessions/05_langgraph_agent_project
python main.py
```

## Exercises
1. Add a `check_batch_dates` tool
2. Print the full message list at the end

## Assignment
- Rewrite this using LangGraph's prebuilt `create_react_agent` and compare.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
