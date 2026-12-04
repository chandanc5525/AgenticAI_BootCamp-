# Session 01 — Hugging Face Ecosystem

## Learning objectives
- Use `pipeline()` for quick tasks
- Tokenize text with AutoTokenizer
- Run a model with AutoModel

## Key concepts
- The Hub hosts thousands of ready models
- Tokenizer and model must come from the same checkpoint
- Logits -> softmax -> probabilities

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 05_llm_engineering/sessions/01_huggingface_ecosystem
python main.py
```
First run downloads about 250 MB of models.

## Exercises
1. Try the `summarization` pipeline
2. Tokenize a Hindi sentence and inspect the tokens

## Assignment
- Pick any text-classification model on huggingface.co and run it on 5 sentences.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
