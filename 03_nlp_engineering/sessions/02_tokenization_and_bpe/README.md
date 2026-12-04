# Session 02 — Tokenization and BPE

## Learning objectives
- Compare word and character tokens
- Train a BPE tokenizer from scratch
- Encode unseen words

## Key concepts
- BPE repeatedly merges the most frequent pair of symbols
- Unseen words still split into known pieces
- GPT models use byte-level BPE

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 03_nlp_engineering/sessions/02_tokenization_and_bpe
python main.py
```

## Exercises
1. Run 15 merges instead of 8. What tokens appear?
2. Add 'lowly' and 'newly' to the corpus

## Assignment
- Train BPE on a paragraph of your choice and report the vocabulary size after 20 merges.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
