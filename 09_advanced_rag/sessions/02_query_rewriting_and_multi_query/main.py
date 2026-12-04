"""Session 02 - Query rewriting and multi-query retrieval.

Goal: users ask short or vague questions. We ask the LLM to rewrite the
question into several versions, search with each, and merge the results.
This finds documents a single query would miss.
Run: python main.py
"""

import os
import re
from collections import Counter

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

DOCS = [
    "Annual leave: employees receive 24 paid days each year.",
    "Unused leave up to 10 days can be carried forward.",
    "Work from home is allowed two days a week with approval.",
    "Expense claims must be filed within 30 days with receipts.",
    "Sick leave over 3 days requires a medical certificate.",
    "Hotel limit is 6,000 rupees per night in metro cities.",
]

REWRITE_PROMPT = """Rewrite the user question into 3 different search queries
that use different words. Return one query per line, nothing else.
Question: {question}"""

OFFLINE_REWRITES = {
    "holidays?": ["annual leave days per year", "paid vacation entitlement",
                  "carry forward unused leave"],
    "money back for trip": ["expense claim reimbursement", "travel claim receipts deadline",
                            "hotel cost limit"],
}


def rewrite(question: str) -> list[str]:
    try:
        reply = ask_model(REWRITE_PROMPT.format(question=question))
        lines = [line.strip("-*0123456789. ") for line in reply.splitlines()]
        return [line for line in lines if line][:3]
    except httpx.HTTPError:
        return OFFLINE_REWRITES.get(question, [question])


class Retriever:
    def __init__(self, docs: list[str]) -> None:
        self.docs = docs
        self.vec = TfidfVectorizer(stop_words="english")
        self.matrix = self.vec.fit_transform(docs)

    def search(self, query: str, k: int = 2) -> list[tuple[int, float]]:
        scores = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        top = scores.argsort()[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def multi_query_search(question: str, retriever: Retriever) -> list[str]:
    queries = [question, *rewrite(question)]
    votes: Counter = Counter()
    for q in queries:
        hits = retriever.search(q)
        print(f"   {q!r:42} -> {[i for i, _ in hits]}")
        for doc_id, score in hits:
            votes[doc_id] += score
    return [retriever.docs[i] for i, _ in votes.most_common(3)]


def main() -> None:
    retriever = Retriever(DOCS)
    for question in ["holidays?", "money back for trip"]:
        print(f"\nOriginal question: {question!r}")
        print("   Single query finds:", retriever.search(question) or "nothing")
        print("   Multi-query searches:")
        results = multi_query_search(question, retriever)
        print("   Merged results:")
        for doc in results:
            print("     -", doc)


if __name__ == "__main__":
    main()
