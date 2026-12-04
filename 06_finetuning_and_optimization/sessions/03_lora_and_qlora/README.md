# Session 03 — LoRA and QLoRA

## Learning objectives
- Implement LoRA from scratch
- Train only A and B
- Merge LoRA into the base weights

## Key concepts
- W + B @ A with rank r much smaller than d
- B starts at zero so training starts from the base model
- QLoRA stores the frozen base in 4-bit

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 06_finetuning_and_optimization/sessions/03_lora_and_qlora
python main.py
```

## Exercises
1. Try r = 1, 8, 32 and compare loss
2. Wrap both layers of a 2-layer MLP with LoRA

## Assignment
- Read the Hugging Face PEFT `LoraConfig` docs and map each field to this code.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
