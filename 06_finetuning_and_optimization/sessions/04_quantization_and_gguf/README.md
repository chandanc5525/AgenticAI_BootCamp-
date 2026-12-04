# Session 04 — Quantization and GGUF

## Learning objectives
- Quantize weights to int8 and int4
- Measure size and error
- Run a GGUF model in Ollama

## Key concepts
- scale = max|w| / max_int
- Fewer bits = smaller and faster, but less precise
- q4_K_M is a popular quality/size balance

## Guided implementation
- `main.py` — read the docstring at the top first, then run it and read the output.

```bash
cd 06_finetuning_and_optimization/sessions/04_quantization_and_gguf
python main.py
```

## Exercises
1. Quantize per row instead of the whole matrix
2. Try 2-bit and see the error

## Assignment
- Run the same prompt on a q4 and a q8 model in Ollama and compare speed and quality.

## Completion checklist
- [ ] Concept understood
- [ ] Code implemented and executed
- [ ] Output verified
- [ ] Notes updated
