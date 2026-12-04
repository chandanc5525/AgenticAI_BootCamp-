# 08 · RAG Fundamentals

**Agentic AI BootCamp**

## Module outcome
Build Retrieval-Augmented Generation step by step: ingest, chunk, embed, store, retrieve, answer with citations.

## Architecture you will build

![RAG System Architecture](../RAG_Architecture.png)

| Stage | Session |
|---|---|
| Documents → chunks → **(3) document index** | [01 Ingestion](sessions/01_document_ingestion/) · [02 Chunking](sessions/02_chunking_and_metadata/) |
| **(2) Embedding model** + vector store | [03 Embeddings & Vector Stores](sessions/03_embeddings_and_vector_stores/) |
| **(4) Retriever** → **Top-K** → **augmented prompt** | [04 Retrieval & Prompting](sessions/04_retrieval_and_prompting/) |
| **(5) LLM** (`qwen3:1.7b` via Ollama) → **(6) response with sources** | [05 PDF RAG Assistant](sessions/05_pdf_rag_assistant/) |

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Document Ingestion](sessions/01_document_ingestion/) | Load .txt, .md and .pdf files |
| 02 | [Chunking and Metadata](sessions/02_chunking_and_metadata/) | Compare 3 chunking strategies |
| 03 | [Embeddings and Vector Stores](sessions/03_embeddings_and_vector_stores/) | Embed chunks |
| 04 | [Retrieval and Prompting](sessions/04_retrieval_and_prompting/) | Retrieve top-k chunks |
| 05 | [PDF RAG Assistant](sessions/05_pdf_rag_assistant/) | Put the full pipeline together |

## How to run
Each session is one runnable script:
```bash
cd 08_rag_fundamentals/sessions/<session_folder>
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
- A document Q&A assistant over PDFs/Markdown with source citations.

## Review questions
1. Why do we chunk documents?
2. What is cosine similarity measuring?
3. How do we stop the model from answering outside the documents?
