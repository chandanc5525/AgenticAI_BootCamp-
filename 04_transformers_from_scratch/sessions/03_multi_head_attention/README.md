# Session 03 — Multi Head Attention

## Learning objectives
- Split embeddings into heads
- Recombine heads
- Count parameters

## Key concepts
- Each head can learn a different relationship
- `head_dim = embed_dim / num_heads`
- One Linear layer can produce Q, K and V together

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 04_transformers_from_scratch/sessions/03_multi_head_attention
python main.py
```

## Exercises
1. Try 2 and 8 heads; does the parameter count change?
2. Return the attention weights from `forward`

## Assignment
- Verify your MultiHeadAttention output shape for batch=3, seq=10, embed=32, heads=4.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
