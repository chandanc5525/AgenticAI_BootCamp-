# Session 04 — Retrieval and Prompting

## Learning objectives
- Retrieve top-k chunks
- Write a grounded prompt with citations
- Say 'I don't know'

## Key concepts
- A minimum score blocks irrelevant context
- Number the chunks so the LLM can cite them
- Grounding reduces hallucination

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 08_rag_fundamentals/sessions/04_retrieval_and_prompting
python main.py
```

## Exercises
1. Change `MIN_SCORE` and see what gets through
2. Ask the LLM to quote the exact sentence

## Assignment
- Write 10 questions (2 unanswerable) and check the system handles all correctly.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
