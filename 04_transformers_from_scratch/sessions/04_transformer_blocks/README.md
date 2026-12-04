# Session 04 — Transformer Blocks

## Learning objectives
- Build a feed-forward network
- Add layer norm and residual connections
- Stack blocks

## Key concepts
- Pre-norm block: x + Attn(LN(x)), then x + FF(LN(x))
- Residuals help gradients flow through deep stacks
- Shape never changes, so blocks stack

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 04_transformers_from_scratch/sessions/04_transformer_blocks
python main.py
```

## Exercises
1. Stack 6 blocks and count parameters
2. Replace GELU with ReLU

## Assignment
- Draw the block as a diagram and label each line of `forward`.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
