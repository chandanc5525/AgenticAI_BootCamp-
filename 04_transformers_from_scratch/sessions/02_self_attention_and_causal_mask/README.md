# Session 02 — Self Attention and Causal Mask

## Learning objectives
- Add learnable Q, K, V projections
- Apply a causal mask
- Compare masked vs unmasked weights

## Key concepts
- Self-attention: Q, K and V all come from the same input
- `torch.tril` builds the lower-triangle mask
- Masked scores become -inf, so softmax gives 0

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 04_transformers_from_scratch/sessions/02_self_attention_and_causal_mask
python main.py
```

## Exercises
1. Use 6 tokens instead of 4
2. Print the mask for sequence length 8

## Assignment
- Write a function that returns the causal mask for any length and test it.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
