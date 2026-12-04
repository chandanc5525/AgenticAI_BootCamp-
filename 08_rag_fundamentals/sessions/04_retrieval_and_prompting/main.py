"""Session 04 - Retrieval and grounded prompting.

Goal: retrieve the best chunks for a question and build a prompt that
forces the LLM to answer ONLY from those chunks, with citations.
If nothing relevant is found, the system should say "I don't know".
Run: python main.py
"""

import os
import re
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
DOCS = Path(__file__).resolve().parents[3] / "data" / "raw" / "sample_docs"
MIN_SCORE = 0.1

PROMPT = """Answer the question using ONLY the context below.
Cite sources like [1], [2]. If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""


def load_chunks() -> list[dict]:
    chunks = []
    for path in sorted(DOCS.glob("*.md")):
        for block in re.split(r"\n(?=## )", path.read_text(encoding="utf-8")):
            lines = block.strip().splitlines()
            if len(lines) > 1 and lines[0].startswith("## "):
                chunks.append({"source": f"{path.name} > {lines[0][3:]}",
                               "text": " ".join(lines[1:])})
    return chunks


class Retriever:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def retrieve(self, question: str, k: int = 3) -> list[dict]:
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        ranked = sorted(zip(scores, self.chunks), key=lambda x: x[0], reverse=True)[:k]
        return [{**c, "score": float(s)} for s, c in ranked if s >= MIN_SCORE]


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n".join(f"[{i}] ({h['source']}) {h['text']}" for i, h in enumerate(hits, 1))
    return PROMPT.format(context=context, question=question)


def ask_llm(prompt: str, hits: list[dict]) -> str:
    try:
        return ask_model(prompt, temperature=0)
    except httpx.HTTPError:
        # Offline: return the best chunk as an "extractive" answer
        return f"{hits[0]['text']} [1]"


def answer(question: str, retriever: Retriever) -> str:
    hits = retriever.retrieve(question)
    if not hits:
        return "I don't know - nothing in the documents matches this question."
    for i, h in enumerate(hits, 1):
        print(f"   [{i}] score={h['score']:.2f}  {h['source']}")
    return ask_llm(build_prompt(question, hits), hits)


def main() -> None:
    retriever = Retriever(load_chunks())
    print(f"Indexed {len(retriever.chunks)} chunks\n")

    example = retriever.retrieve("How many sick days do I get?")
    print("Example of the grounded prompt:\n" + "-" * 40)
    print(build_prompt("How many sick days do I get?", example))
    print("-" * 40, "\n")

    for q in ["How many sick days do I get?", "What is the hotel limit in Mumbai?",
              "Who won the cricket world cup?"]:
        print("Q:", q)
        print("A:", answer(q, retriever), "\n")


if __name__ == "__main__":
    main()
