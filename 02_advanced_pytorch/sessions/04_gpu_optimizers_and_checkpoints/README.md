# Session 04 — GPU Optimizers and Checkpoints

## Learning objectives
- Write device-independent code (CPU/GPU)
- Compare SGD and Adam
- Save and load checkpoints

## Key concepts
- Move both model and data with `.to(device)`
- Adam adapts the learning rate per parameter
- Save `state_dict()`, not the whole model object

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 02_advanced_pytorch/sessions/04_gpu_optimizers_and_checkpoints
python main.py
```

## Exercises
1. Add `torch.optim.RMSprop` to the comparison
2. Save the epoch number in the checkpoint too

## Assignment
- Resume training from a checkpoint and show the loss keeps going down.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
