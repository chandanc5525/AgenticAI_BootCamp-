# Session 03 — Reranking and Context Compression

## Learning objectives
- Retrieve many, re-rank, keep few
- Compress chunks to relevant sentences

## Key concepts
- Cross-encoders read query and chunk together - slower but sharper
- Less context = fewer tokens and less noise
- Two-stage retrieval is standard in production

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 09_advanced_rag/sessions/03_reranking_and_context_compression
python main.py
```

## Exercises
1. Install sentence-transformers to use the cross-encoder
2. Keep the top 3 instead of 2

## Assignment
- Measure context size before/after compression on 5 queries.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
