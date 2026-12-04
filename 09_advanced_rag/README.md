# 09 · Advanced RAG

**Agentic AI BootCamp**

## Module outcome
Improve RAG quality with hybrid search, query rewriting, re-ranking, compression, evaluation and enterprise features.

## Sessions
| # | Session | What you build |
|---|---|---|
| 01 | [Dense Sparse and Hybrid Search](sessions/01_dense_sparse_and_hybrid_search/) | Implement BM25 |
| 02 | [Query Rewriting and Multi Query](sessions/02_query_rewriting_and_multi_query/) | Rewrite vague questions |
| 03 | [Reranking and Context Compression](sessions/03_reranking_and_context_compression/) | Retrieve many, re-rank, keep few |
| 04 | [RAG Evaluation RAGAS & DeepEval](sessions/04_rag_evaluation_ragas_deepeval/) | Compute hit rate and MRR |
| 05 | [Enterprise RAG Project](sessions/05_enterprise_rag_project/) | Enforce role-based access |

## How to run
Each session is one runnable script:
```bash
cd 09_advanced_rag/sessions/<session_folder>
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
- An enterprise RAG service with access control, caching, audit logs and an evaluation report.

## Review questions
1. When does keyword search beat semantic search?
2. What does a re-ranker add?
3. Name two retrieval metrics and two answer metrics.
