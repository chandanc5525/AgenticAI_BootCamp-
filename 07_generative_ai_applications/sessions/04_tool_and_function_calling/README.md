# Session 04 — Tool and Function Calling

## Learning objectives
- Describe tools with JSON schema
- Let the LLM choose a tool
- Run the tool safely

## Key concepts
- The LLM only suggests a call; your code runs it
- Validate every argument
- Never `eval` untrusted input without checks

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 07_generative_ai_applications/sessions/04_tool_and_function_calling
python main.py
```

## Exercises
1. Add a `get_stock_price` tool
2. Handle a city with no data gracefully

## Assignment
- Add a second LLM call that turns the tool result into a friendly sentence.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
