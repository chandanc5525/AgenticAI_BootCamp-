# Session 01 — Tensors and Autograd

## Learning objectives
- Create and reshape tensors
- Use autograd to compute gradients
- Write gradient descent by hand

## Key concepts
- A tensor is a NumPy-like array that can run on a GPU and track gradients
- `requires_grad=True` + `.backward()` gives d(loss)/d(parameter)
- Gradients must be cleared (`grad.zero_()`) every step

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 02_advanced_pytorch/sessions/01_tensors_and_autograd
python main.py
```

## Exercises
1. Find the minimum of `(w - 3)^2 + 2` by changing the loss in `gradient_descent_demo`
2. Try learning rates 0.01, 0.5 and 1.1. What happens to `w`?

## Assignment
- Use autograd to find the derivative of `y = x^3 - 4x` at x = 2 and check it by hand.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
