# Session 02 — Prompt Templates and Chains

## Learning objectives
- Build a reusable template class
- Chain LLM calls
- Validate missing variables

## Key concepts
- Templates separate the prompt from the data
- Output of step N = input of step N+1
- This is what LangChain's `prompt | llm` does

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 07_generative_ai_applications/sessions/02_prompt_templates_and_chains
python main.py
```

## Exercises
1. Add a 4th step: translate the tweet into Hindi
2. Rewrite the chain with LangChain

## Assignment
- Build a chain: job description -> required skills -> 5 interview questions.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
