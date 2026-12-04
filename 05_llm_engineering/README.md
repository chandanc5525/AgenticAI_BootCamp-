# 05 · LLM Engineering

**Agentic AI BootCamp**

## Module outcome
Use real LLMs: Hugging Face models, local models with Ollama, generation settings, context limits and experiments.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Hugging Face Ecosystem](sessions/01_huggingface_ecosystem/) | Use `pipeline()` for quick tasks |
| 02 | [Tokenizers and Generation](sessions/02_tokenizers_and_generation/) | See how the next token is chosen |
| 03 | [Ollama Local Inference](sessions/03_ollama_local_inference/) | Install and run a local model |
| 04 | [Model Serving and Context](sessions/04_model_serving_and_context/) | Estimate tokens |
| 05 | [LLM Experiments](sessions/05_llm_experiments/) | Run prompt x temperature experiments |

## How to run
Each session is one runnable script:
```bash
cd 05_llm_engineering/sessions/<session_folder>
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
- An LLM API with context management and a repeatable experiment log.

## Review questions
1. What is the difference between temperature and top-p?
2. Why must chat history be trimmed?
3. Why run LLMs locally with Ollama?
