# 03 · NLP Engineering

**Agentic AI BootCamp**

## Module outcome
Turn raw text into clean tokens and vectors, and build text classifiers from scratch and with scikit-learn.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Text Preprocessing](sessions/01_text_preprocessing/) | Clean messy text step by step |
| 02 | [Tokenization and BPE](sessions/02_tokenization_and_bpe/) | Compare word and character tokens |
| 03 | [Embeddings and Vectorization](sessions/03_embeddings_and_vectorization/) | Build one-hot and TF-IDF vectors |
| 04 | [Sequence Classification](sessions/04_sequence_classification/) | Pad and encode sequences |
| 05 | [NLP Project](sessions/05_nlp_project/) | Build a full NLP pipeline |

## How to run
Each session is one runnable script:
```bash
cd 03_nlp_engineering/sessions/<session_folder>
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
- A support-ticket router that classifies customer messages into teams.

## Review questions
1. Why do we use subword tokenizers like BPE instead of whole words?
2. What problem does TF-IDF solve that word counts do not?
3. Why does an LSTM handle word order better than bag-of-words?
