# Session 05 — NLP Project

## Learning objectives
- Build a full NLP pipeline
- Evaluate with precision/recall/F1
- Route new tickets automatically

## Key concepts
- Fit the vectorizer on training data only
- `classification_report` shows per-class quality
- Bigrams (`ngram_range=(1, 2)`) catch phrases like 'not working'

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 03_nlp_engineering/sessions/05_nlp_project
python main.py
```

## Exercises
1. Add a 4th team: `account`
2. Print the top 5 words the model uses for each team

## Assignment
- Replace the sample tickets with 50 real (anonymised) emails from your work and report F1.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
