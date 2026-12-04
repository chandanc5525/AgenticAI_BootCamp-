# 04 · Transformers from Scratch

**Agentic AI BootCamp**

## Module outcome
Understand and implement every part of a transformer, ending with a tiny GPT that generates text.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Attention Mechanism](sessions/01_attention_mechanism/) | Compute scaled dot-product attention by hand |
| 02 | [Self Attention and Causal Mask](sessions/02_self_attention_and_causal_mask/) | Add learnable Q, K, V projections |
| 03 | [Multi Head Attention](sessions/03_multi_head_attention/) | Split embeddings into heads |
| 04 | [Transformer Blocks](sessions/04_transformer_blocks/) | Build a feed-forward network |
| 05 | [Mini GPT](sessions/05_mini_gpt/) | Combine token + position embeddings with blocks |

## How to run
Each session is one runnable script:
```bash
cd 04_transformers_from_scratch/sessions/<session_folder>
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
- A character-level mini GPT trained on your own text.

## Review questions
1. Why do we divide by sqrt(d_k) in attention?
2. What does the causal mask prevent, and why does GPT need it?
3. What are residual connections and layer norm for?
