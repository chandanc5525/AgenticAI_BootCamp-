# Session 03 — Datasets Dataloaders

## Learning objectives
- Write a custom `Dataset`
- Batch and shuffle with `DataLoader`
- Split data into train and test sets

## Key concepts
- `__len__` and `__getitem__` are all a Dataset needs
- Batches make training faster and more stable
- Always measure accuracy on data the model never saw

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 02_advanced_pytorch/sessions/03_datasets_dataloaders
python main.py
```

## Exercises
1. Change `batch_size` to 8 and 64. How many batches per epoch?
2. Add a second feature (attendance %) to the dataset

## Assignment
- Create a Dataset that reads a small CSV file (your own data) and trains a classifier on it.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
