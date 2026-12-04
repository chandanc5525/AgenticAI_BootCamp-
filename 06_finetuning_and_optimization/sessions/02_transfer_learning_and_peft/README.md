# Session 02 — Transfer Learning and PEFT

## Learning objectives
- Freeze a pre-trained base
- Train only a new head
- Count trainable parameters

## Key concepts
- `requires_grad = False` freezes weights
- Related tasks share useful features
- PEFT = train a small part of a big model

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 06_finetuning_and_optimization/sessions/02_transfer_learning_and_peft
python main.py
```

## Exercises
1. Unfreeze the last base layer and compare
2. Make task B less related and see accuracy

## Assignment
- Explain in 5 lines when you would fine-tune fully vs freeze the base.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
