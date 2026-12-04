<div align="center">

# 🤖 Agentic AI BootCamp

### From Python & PyTorch foundations to production-grade AI Agents in 16 hands-on modules

**75 runnable sessions · 0 API keys required · Runs on any laptop CPU**

[![GitHub stars](https://img.shields.io/github/stars/chandanc5525/AgenticAI_BootCamp-?style=social)](https://github.com/chandanc5525/AgenticAI_BootCamp-/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/chandanc5525/AgenticAI_BootCamp-?style=social)](https://github.com/chandanc5525/AgenticAI_BootCamp-/network/members)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agents-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![MCP](https://img.shields.io/badge/MCP-FastMCP-8A2BE2)](https://gofastmcp.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLMs-black)](https://ollama.com)
[![Qwen3](https://img.shields.io/badge/Model-qwen3%3A1.7b-615CED)](https://ollama.com/library/qwen3)
[![OpenAI compatible](https://img.shields.io/badge/API-OpenAI%20compatible-412991?logo=openai&logoColor=white)](https://platform.openai.com/docs/api-reference/chat)

**⭐ If this bootcamp helps you, please star the repo. It helps more learners find it.**

</div>

---

## 🚀 Why this bootcamp?

Most AI courses stop at calling an API. This one shows you **how everything works inside**, then how to **ship it to production**.

- 🧠 **Understand it from the ground up.** Write attention, a mini GPT, BPE, LoRA, BM25, a vector store and the ReAct agent loop yourself before you use a framework.
- 🛠️ **Learn the tools companies hire for.** PyTorch, Hugging Face, Ollama, RAG, LangGraph, MCP, multi-agent systems, FastAPI, Docker and CI/CD.
- 💻 **Free and offline-friendly.** No paid API keys. Every LLM script runs on **Qwen3 (`qwen3:1.7b`) via Ollama's OpenAI-compatible API**, or falls back to a built-in demo reply, so **all 75 sessions run in class on any laptop**.
- 📦 **One file per session.** Each lesson is a short, commented `main.py` you can read in 10 minutes and run in 10 seconds.
- 🏗️ **Projects in every module.** A ticket router, a mini GPT, a PDF RAG assistant, an enterprise RAG, a research agent, an MCP agent, a multi-agent sales team and a full capstone.
- 🔐 **Built for production.** Evaluation sets, tracing, guardrails against prompt injection, retries, circuit breakers, auth, rate limiting and monitoring.

## 👥 Who is it for?

| You are... | You will get... |
|---|---|
| 🎓 A student or fresher | A clear path from Python to a portfolio of AI agent projects |
| 👨‍💻 A software developer | The skills to add LLMs, RAG and agents to real products |
| 📊 A data scientist | The jump from ML models to GenAI and agentic systems |
| 🏢 A corporate team / trainer | A ready, session-by-session curriculum with exercises and assignments |

---

## 🗺️ Learning path

```mermaid
flowchart LR
    A["🐍 Foundations<br/>01 Python · 02 PyTorch"] --> B["📝 Language Models<br/>03 NLP · 04 Transformers<br/>05 LLMs · 06 Fine-tuning"]
    B --> C["✨ GenAI Apps<br/>07 Prompts & Tools<br/>08 RAG · 09 Advanced RAG"]
    C --> D["🤖 Agents<br/>10 Agent Basics · 11 MCP<br/>12 LangGraph · 13 Multi-Agent"]
    D --> E["🚢 Production<br/>14 Eval & Security<br/>15 Deployment"]
    E --> F["🏆 16 Capstone"]
```

## 📚 Course map

| Module | Topic | What you build |
|---|---|---|
| [01](01_python_for_ai_engineering/) | 🐍 Python for AI Engineering | Clean, modular Python foundations |
| [02](02_advanced_pytorch/) | 🔥 Advanced PyTorch | Training loops, DataLoaders, a text classifier |
| [03](03_nlp_engineering/) | 📝 NLP Engineering | BPE tokenizer, TF-IDF, LSTM, support-ticket router |
| [04](04_transformers_from_scratch/) | 🧩 Transformers from Scratch | Attention, transformer blocks, **a mini GPT** |
| [05](05_llm_engineering/) | 🦙 LLM Engineering | Hugging Face, Ollama, sampling, an LLM API |
| [06](06_finetuning_and_optimization/) | 🎯 Fine-tuning & Optimization | SFT data, **LoRA from scratch**, quantization |
| [07](07_generative_ai_applications/) | ✨ Generative AI Applications | Prompts, chains, structured output, tool calling |
| [08](08_rag_fundamentals/) | 📄 RAG Fundamentals | **A PDF Q&A assistant with citations** |
| [09](09_advanced_rag/) | 🔎 Advanced RAG | Hybrid search, re-ranking, RAG evaluation, enterprise RAG |
| [10](10_agentic_ai_fundamentals/) | 🤖 Agentic AI Fundamentals | ReAct loop, planning, memory, **a research agent** |
| [11](11_mcp_and_tool_integration/) | 🔌 MCP & Tool Integration | FastMCP servers, MCP clients, **an MCP agent** |
| [12](12_langgraph/) | 🕸️ LangGraph | Graphs, loops, memory, human-in-the-loop, agents |
| [13](13_multi_agent_systems/) | 👥 Multi-Agent Systems | Supervisor teams, delegation, parallel agents |
| [14](14_evaluation_and_security/) | 🛡️ Evaluation & Security | Tests, eval sets, tracing, guardrails, reliability |
| [15](15_production_engineering/) | 🚢 Production Engineering | FastAPI, auth, Docker, CI/CD, monitoring |
| [16](16_capstone/) | 🏆 Capstone | **An end-to-end HR Policy Assistant agent** |

---

## 🧭 RAG architecture: the heart of modules 08 & 09

![RAG System Architecture](RAG_Architecture.png)

Every box in this diagram is a session you code yourself:

| Stage in the diagram | Where you build it |
|---|---|
| **User query → (1) Input processing** | [08 / 04 Retrieval & Prompting](08_rag_fundamentals/sessions/04_retrieval_and_prompting/) |
| **(2) Embedding model** | [03 / 03 Embeddings](03_nlp_engineering/sessions/03_embeddings_and_vectorization/) · [08 / 03 Embeddings & Vector Stores](08_rag_fundamentals/sessions/03_embeddings_and_vector_stores/) |
| **(3) Vector database / document index** | [08 / 01 Ingestion](08_rag_fundamentals/sessions/01_document_ingestion/) → [08 / 02 Chunking](08_rag_fundamentals/sessions/02_chunking_and_metadata/) → [08 / 03 Vector Store](08_rag_fundamentals/sessions/03_embeddings_and_vector_stores/) |
| **(4) Retriever** | [08 / 04](08_rag_fundamentals/sessions/04_retrieval_and_prompting/) · [09 / 01 Hybrid Search](09_advanced_rag/sessions/01_dense_sparse_and_hybrid_search/) · [09 / 02 Multi-Query](09_advanced_rag/sessions/02_query_rewriting_and_multi_query/) |
| **Top-K documents** | [09 / 03 Re-ranking & Compression](09_advanced_rag/sessions/03_reranking_and_context_compression/) |
| **Augmented prompt** | [08 / 04](08_rag_fundamentals/sessions/04_retrieval_and_prompting/) (grounded prompt with citations) |
| **(5) LLM** (`qwen3:1.7b` via `BASE_URL`) | [05 / 03 Ollama Local Inference](05_llm_engineering/sessions/03_ollama_local_inference/) |
| **(6) Response** | [08 / 05 PDF RAG Assistant](08_rag_fundamentals/sessions/05_pdf_rag_assistant/) · checked by [09 / 04 RAG Evaluation](09_advanced_rag/sessions/04_rag_evaluation_ragas_deepeval/) |

Then you go further: [enterprise RAG](09_advanced_rag/sessions/05_enterprise_rag_project/) with access control, caching and audit logs, and agentic RAG inside the [capstone](16_capstone/).

---

## ⚡ Quick start (2 minutes)

```bash
git clone https://github.com/chandanc5525/AgenticAI_BootCamp-.git
cd AgenticAI_BootCamp-

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Run your first agent:

```bash
cd 10_agentic_ai_fundamentals/sessions/01_agent_architecture_and_react
python main.py
```

```text
--- step 1 ---
Thought: I need India's population.
Action: search[population of India]
Observation: India's population is about 1.43 billion (2023).
...
==> ANSWER: India has about 11.44 times Japan's population.
```

### 🦙 Connect a real LLM (free, local): Ollama + Qwen3

Every LLM script in the bootcamp uses the **OpenAI-compatible API**, configured with three settings:

```env
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```

1. Install Ollama from <https://ollama.com>
2. Pull the model: `ollama pull qwen3:1.7b` (about 1.4 GB, runs fine on a laptop CPU)
3. Copy the settings file: `cp .env.example .env` (Windows: `copy .env.example .env`)
4. Run any session. It loads `.env` automatically and now answers with Qwen3.

Check your setup:

```bash
cd 05_llm_engineering/sessions/03_ollama_local_inference
python main.py      # lists models, chats, streams tokens, then the same call with the OpenAI SDK
```

> 💡 **One codebase, any provider.** Because the code speaks the OpenAI API format, you can switch to OpenAI, Groq, Together, vLLM or LM Studio by changing only `BASE_URL`, `API_KEY` and `MODEL` in `.env`. No code changes.
>
> 🧠 Qwen3 is a "thinking" model. Any `<think>...</think>` reasoning is stripped automatically, so you only see the final answer.

**No LLM server running? No problem.** Every script falls back to a built-in demo reply, so all 75 sessions still run in class.

### Handy flags

| Flag | Meaning |
|---|---|
| `--serve` | Start a FastAPI / MCP server instead of the demo |
| `--auto` | Approve human-in-the-loop prompts automatically (module 12) |
| `--ask "question"` | Ask one question and exit (module 08 project) |

---

## 🎓 How every session is structured

```text
NN_module_name/
└── sessions/
    └── 01_session_name/
        ├── main.py      ← short, commented, runnable code
        └── README.md    ← objectives · key concepts · how to run · exercises · assignment
```

Teaching flow ([docs/SESSION_WORKFLOW.md](docs/SESSION_WORKFLOW.md)): **concept → architecture → code walkthrough → run → exercise → assignment**.
Track your progress in [progress/PROGRESS.md](progress/PROGRESS.md).

## 🏆 What you will have at the end

- ✅ A **mini GPT** you trained yourself
- ✅ A **RAG assistant** that answers from your own PDFs with citations
- ✅ **AI agents** that plan, use tools, remember and correct themselves
- ✅ An **MCP server and agent** that work with Claude Desktop, Cursor and other MCP apps
- ✅ **Multi-agent teams** built with LangGraph
- ✅ A **tested, secured, Dockerised** AI API
- ✅ A **capstone project** with charter, architecture, evaluation report and demo

## 🧰 Tech stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `scikit-learn` · `Ollama` · `Qwen3` · `OpenAI-compatible API` · `LangChain` · `LangGraph` · `FastMCP / MCP` · `Pydantic` · `FastAPI` · `SQLite` · `Docker` · `GitHub Actions` · `pytest`

---

## 🤝 Contribute & share

- ⭐ **Star** the repo to bookmark it and support the project
- 🍴 **Fork** it and add your own assignments or solutions
- 🐛 Found a bug or have an idea? **Open an issue**
- 📢 **Share** it with friends, colleagues and your LinkedIn network

## 👨‍🏫 About the author

**Chandan Chaudhari**: Generative & Agentic AI Expert · Data Science Consultant · Corporate Mentor · Business & Digital Transformation Consultant

Author of *FastAPI Mastery: From Fundamentals to Advanced Applications*.

🔗 GitHub: [@chandanc5525](https://github.com/chandanc5525)

> *Innovate. Transform. Empower.*

Available for **corporate training, bootcamps and AI consulting**. Reach out via GitHub.

## 📄 License

Released under the [MIT License](LICENSE). Free to learn from, use and share.

<div align="center">

**If you learned something, give it a ⭐. It keeps this bootcamp growing!**

</div>
