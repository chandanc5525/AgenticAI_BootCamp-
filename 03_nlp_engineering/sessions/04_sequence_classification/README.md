# Session 04 — Sequence Classification

## Learning objectives
- Pad and encode sequences
- Build an LSTM classifier
- See why word order matters

## Key concepts
- Padding makes sentences the same length
- Left padding keeps the last LSTM step on a real word
- The final hidden state summarises the sentence

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 03_nlp_engineering/sessions/04_sequence_classification
python main.py
```

## Exercises
1. Swap `nn.LSTM` for `nn.GRU`
2. Add 4 new training sentences and test again

## Assignment
- Classify sentences as `command` ('open the door') vs `question`.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
