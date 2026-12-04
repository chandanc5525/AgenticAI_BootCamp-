# Session 05 — Mini GPT

## Learning objectives
- Combine token + position embeddings with blocks
- Train on next-character prediction
- Generate text with sampling

## Key concepts
- Targets are the inputs shifted by one
- Positional embeddings tell the model word order
- Generation feeds each new token back in

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 04_transformers_from_scratch/sessions/05_mini_gpt
python main.py
```
Takes about 30-60 seconds on CPU.

## Exercises
1. Train on your own paragraph
2. Add temperature to `generate`

## Assignment
- Train for 1000 steps on a longer text and share the best sample.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
