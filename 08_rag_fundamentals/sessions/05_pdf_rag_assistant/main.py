"""Session 05 - Project: PDF RAG assistant.

Goal: put the whole pipeline together in one small app:
    load (PDF / MD / TXT) -> chunk -> embed -> store -> retrieve -> answer with citations
Run:
    python main.py                       # uses the sample policy documents
    python main.py path/to/folder        # your own PDFs
    python main.py --ask "your question" # one question, no chat loop
"""

import os
import re
import sys
from pathlib import Path

import httpx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:                                    # read BASE_URL / API_KEY / MODEL from the repo's .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---- LLM settings: any OpenAI-compatible server (default: local Ollama) ----
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("API_KEY", "ollama")
MODEL = os.getenv("MODEL", "qwen3:1.7b")


def chat_completion(messages: list[dict], **options) -> dict:
    """Call POST {BASE_URL}/chat/completions and return the assistant message."""
    r = httpx.post(f"{BASE_URL}/chat/completions", timeout=120,
                   headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": MODEL, "messages": messages, **options})
    r.raise_for_status()
    message = r.json()["choices"][0]["message"]
    # qwen3 may wrap its reasoning in <think>...</think>; keep only the answer
    text = message.get("content") or ""
    message["content"] = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return message


def ask_model(prompt: str, **options) -> str:
    """One user prompt -> answer text."""
    return chat_completion([{"role": "user", "content": prompt}], **options)["content"]
DEFAULT_DOCS = Path(__file__).resolve().parents[3] / "data" / "raw" / "sample_docs"


# ---------- 1. Load ----------
def load_documents(folder: Path) -> list[dict]:
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            for n, page in enumerate(PdfReader(path).pages, 1):
                docs.append({"source": f"{path.name} p.{n}", "text": page.extract_text() or ""})
        elif path.suffix.lower() in {".md", ".txt"}:
            docs.append({"source": path.name, "text": path.read_text(encoding="utf-8")})
    return docs


# ---------- 2. Chunk ----------
def chunk(doc: dict, max_chars: int = 300) -> list[dict]:
    text = re.sub(r"^#+ .*$", "", doc["text"], flags=re.MULTILINE)   # drop markdown headings
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > max_chars and current:
            chunks.append(current.strip())
            current = ""
        current += s + " "
    if current.strip():
        chunks.append(current.strip())
    return [{"source": doc["source"], "text": c} for c in chunks]


# ---------- 3 & 4. Embed + store ----------
class Index:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    # ---------- 5. Retrieve ----------
    def search(self, query: str, k: int = 3) -> list[dict]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        top = scores.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": scores[i]} for i in top if scores[i] > 0.05]


# ---------- 6. Answer ----------
def answer(question: str, index: Index) -> str:
    hits = index.search(question)
    if not hits:
        return "I could not find this in the documents."
    context = "\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    prompt = (f"Use only this context to answer. Cite like [1].\n{context}\n\n"
              f"Question: {question}\nAnswer:")
    try:
        reply = ask_model(prompt, temperature=0)
    except httpx.HTTPError:
        reply = hits[0]["text"] + " [1]"
    sources = "\n".join(f"  [{i}] {h['source']} (score {h['score']:.2f})"
                        for i, h in enumerate(hits, 1))
    return f"{reply}\n\nSources:\n{sources}"


def main() -> None:
    args = sys.argv[1:]
    question = None
    if "--ask" in args:
        i = args.index("--ask")
        question = args[i + 1]
        args = args[:i] + args[i + 2:]
    folder = Path(args[0]) if args else DEFAULT_DOCS

    docs = load_documents(folder)
    chunks = [c for d in docs for c in chunk(d)]
    index = Index(chunks)
    print(f"Indexed {len(docs)} documents -> {len(chunks)} chunks from {folder.name}/\n")

    if question:
        print(answer(question, index))
        return

    demo = ["How many days can I work from home?", "When must I report a lost laptop?"]
    for q in demo:
        print("You:", q)
        print("Bot:", answer(q, index), "\n")

    if sys.stdin.isatty():
        print("Ask your own questions (type 'exit' to quit).")
        while (q := input("You: ").strip()).lower() not in {"exit", "quit", ""}:
            print("Bot:", answer(q, index), "\n")


if __name__ == "__main__":
    main()
