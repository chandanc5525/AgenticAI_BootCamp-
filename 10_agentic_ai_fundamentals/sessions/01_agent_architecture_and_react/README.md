# Session 01 — Agent Architecture and ReAct

## Learning objectives
- Explain agent = LLM + tools + loop
- Run a ReAct loop
- Parse actions safely

## Key concepts
- Thought -> Action -> Observation, repeat
- Stop on 'Final Answer' or a step limit
- Bad formats become observations the LLM can fix

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 10_agentic_ai_fundamentals/sessions/01_agent_architecture_and_react
python main.py
```

## Exercises
1. Add a `wikipedia` tool with 3 fake facts
2. Set MAX_STEPS to 2 and see what happens

## Assignment
- Run the agent with Ollama on 3 of your own multi-step questions.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
