# Session 01 — Pretraining vs SFT

## Learning objectives
- Compare pre-training and SFT data
- Apply a chat template
- Mask prompt tokens in the loss

## Key concepts
- Pre-training learns language; SFT learns to follow instructions
- Labels of -100 are ignored by cross_entropy
- Templates must match at training and inference

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 06_finetuning_and_optimization/sessions/01_pretraining_vs_sft
python main.py
```

## Exercises
1. Format the second SFT example
2. Change the template to a chat-style `<|user|>` format

## Assignment
- Create 10 instruction/response pairs for your domain in JSONL format.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
