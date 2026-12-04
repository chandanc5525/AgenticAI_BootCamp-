# Session 02 — Tokenizers and Generation

## Learning objectives
- See how the next token is chosen
- Implement greedy, temperature, top-k and top-p

## Key concepts
- Low temperature = predictable, high = creative
- Top-k keeps the k best words
- Top-p keeps the smallest set covering probability p

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 05_llm_engineering/sessions/02_tokenizers_and_generation
python main.py
```

## Exercises
1. Set temperature to 0.05 and 5.0
2. Combine top-k and temperature

## Assignment
- Write `sample(logits, temperature, top_k, top_p)` that applies all three in order.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
