# Session 02 — nn.Module and Training

## Learning objectives
- Build a model with `nn.Module`
- Write the 5-step training loop
- Read learned weights and predict

## Key concepts
- `forward()` defines how input becomes output
- Loop: forward, loss, zero_grad, backward, step
- `model.eval()` + `torch.no_grad()` for predictions

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 02_advanced_pytorch/sessions/02_nn_module_and_training
python main.py
```

## Exercises
1. Change the data to `y = -3x + 7` and retrain
2. Swap `SGD` for `Adam`; compare loss after 200 epochs

## Assignment
- Train a model to convert Celsius to Fahrenheit from 20 generated examples.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
