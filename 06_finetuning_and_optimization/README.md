# 06 · Fine-tuning and Optimization

**Agentic AI BootCamp**

## Module outcome
Understand how models are adapted: SFT, transfer learning, LoRA and quantization.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Pretraining vs SFT](sessions/01_pretraining_vs_sft/) | Compare pre-training and SFT data |
| 02 | [Transfer Learning and PEFT](sessions/02_transfer_learning_and_peft/) | Freeze a pre-trained base |
| 03 | [LoRA and QLoRA](sessions/03_lora_and_qlora/) | Implement LoRA from scratch |
| 04 | [Quantization and GGUF](sessions/04_quantization_and_gguf/) | Quantize weights to int8 and int4 |
| 05 | [Fine Tuning Experiment](sessions/05_fine_tuning_experiment/) | Run a fair experiment |

## How to run
Each session is one runnable script:
```bash
cd 06_finetuning_and_optimization/sessions/<session_folder>
python main.py
```
LLM scripts use any OpenAI-compatible server, set in the repo's `.env` file (default: local Ollama):
```env
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```
If no server is running, they fall back to a built-in demo reply, so every file still runs in class.

## Module deliverable
- A comparison report of full fine-tuning vs LoRA.

## Review questions
1. Why is loss masked on the prompt tokens during SFT?
2. Why does LoRA train so few parameters?
3. What do we lose when we quantize to 4-bit?
