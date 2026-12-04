"""Session 05 - Project: Enterprise RAG.

Goal: add the features real companies need on top of basic RAG:
    - access control: users only see documents their role allows
    - metadata filters (department)
    - hybrid retrieval (keyword + TF-IDF)
    - caching repeated questions
    - audit log of every question
Run: python main.py
"""

import json
import os
import re
import time
from dataclasses import dataclass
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
AUDIT_LOG = Path(__file__).parent / "audit_log.jsonl"


@dataclass
class Chunk:
    text: str
    department: str
    access: str          # "all" or "hr" or "finance"


KNOWLEDGE = [
    Chunk("Employees get 24 days of annual leave per year.", "hr", "all"),
    Chunk("Salary bands for grade L5 are 18 to 24 lakh per year.", "hr", "hr"),
    Chunk("Expense claims must be submitted within 30 days.", "finance", "all"),
    Chunk("Q3 revenue was 42 crore, 8 percent above target.", "finance", "finance"),
    Chunk("Passwords must be at least 12 characters.", "it", "all"),
]

ROLE_ACCESS = {"employee": {"all"}, "hr_manager": {"all", "hr"},
               "finance_manager": {"all", "finance"}}


class EnterpriseRAG:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vec = TfidfVectorizer(stop_words="english").fit([c.text for c in chunks])
        self.matrix = self.vec.transform([c.text for c in chunks])
        self.cache: dict[tuple, str] = {}

    def retrieve(self, question: str, role: str, department: str | None, k: int = 2):
        allowed = ROLE_ACCESS[role]
        dense = cosine_similarity(self.vec.transform([question]), self.matrix)[0]
        q_words = set(question.lower().split())
        results = []
        for i, chunk in enumerate(self.chunks):
            if chunk.access not in allowed:                      # access control
                continue
            if department and chunk.department != department:    # metadata filter
                continue
            keyword = len(q_words & set(chunk.text.lower().split())) / len(q_words)
            score = 0.7 * dense[i] + 0.3 * keyword                # hybrid score
            if score > 0.05:
                results.append((score, chunk))
        return [c for _, c in sorted(results, key=lambda x: x[0], reverse=True)[:k]]

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        context = "\n".join(f"- {c.text}" for c in chunks)
        try:
            return ask_model(f"Answer only from:\n{context}\nQuestion: {question}")
        except httpx.HTTPError:
            return chunks[0].text

    def ask(self, question: str, user: str, role: str, department: str | None = None) -> str:
        key = (question.lower().strip(), role, department)
        cached = key in self.cache
        if not cached:
            chunks = self.retrieve(question, role, department)
            if chunks:
                self.cache[key] = self.generate(question, chunks)
            else:
                self.cache[key] = "No accessible document answers this."
        answer = self.cache[key]
        with AUDIT_LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"time": time.strftime("%H:%M:%S"), "user": user,
                                  "role": role, "question": question, "cached": cached}) + "\n")
        return answer


def main() -> None:
    AUDIT_LOG.unlink(missing_ok=True)
    rag = EnterpriseRAG(KNOWLEDGE)
    tests = [
        ("asha", "employee", "What are the salary bands for L5?"),
        ("meera", "hr_manager", "What are the salary bands for L5?"),
        ("asha", "employee", "How many days of annual leave?"),
        ("asha", "employee", "How many days of annual leave?"),       # cache hit
        ("vikram", "finance_manager", "What was Q3 revenue?"),
    ]
    for user, role, q in tests:
        print(f"[{role:15}] {q}\n   -> {rag.ask(q, user, role)}")

    print("\nFilter by department='it':",
          rag.ask("How long must passwords be?", "asha", "employee", department="it"))

    print("\nAudit log:")
    print(AUDIT_LOG.read_text())


if __name__ == "__main__":
    main()
