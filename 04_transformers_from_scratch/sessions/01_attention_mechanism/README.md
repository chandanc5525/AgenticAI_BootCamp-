# Session 01 — Attention Mechanism

## Learning objectives
- Compute scaled dot-product attention by hand
- Read an attention weight matrix
- Check against PyTorch's built-in function

## Key concepts
- Q = what I look for, K = what I contain, V = what I give
- softmax turns scores into weights that sum to 1
- Output = weighted mix of values

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 04_transformers_from_scratch/sessions/01_attention_mechanism
python main.py
```

## Exercises
1. Change the query for 'sat' and see how weights move
2. Remove the sqrt(d_k) scaling with large vectors

## Assignment
- Explain, using your printed matrix, which word each word pays most attention to.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
