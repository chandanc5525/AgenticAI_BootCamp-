"""Session 03 - Re-ranking and context compression.

Goal:
    1. Retrieve many candidates fast (top 6), then RE-RANK them with a
       slower but smarter scorer and keep the best 2.
    2. COMPRESS each kept chunk to only the sentences relevant to the question,
       so the LLM gets less noise and fewer tokens.
Re-ranker: a cross-encoder if sentence-transformers is installed,
otherwise a simple keyword-overlap scorer.
Run: python main.py
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNKS = [
    "Passwords must be 12 characters. They expire every 90 days. Never share them.",
    "Laptops must be locked when unattended. Report lost laptops within 24 hours.",
    "Use the VPN on public Wi-Fi. The VPN client is on the software portal.",
    "Only install software from the company portal. Ask IT for new tools.",
    "Customer data must not be uploaded to public AI tools or personal storage.",
    "The IT help desk is open 9am to 6pm. Email it-help for urgent issues.",
]
STOPWORDS = {"the", "a", "to", "is", "my", "i", "do", "how", "what", "for", "on", "of", "must"}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def first_stage(query: str, k: int = 6) -> list[str]:
    vec = TfidfVectorizer().fit(CHUNKS)
    scores = cosine_similarity(vec.transform([query]), vec.transform(CHUNKS))[0]
    return [CHUNKS[i] for i in scores.argsort()[::-1][:k]]


def load_reranker():
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return "cross-encoder", lambda q, docs: model.predict([(q, d) for d in docs]).tolist()
    except Exception:
        def overlap(q, docs):
            qw = words(q)
            return [len(qw & words(d)) / (len(qw) or 1) for d in docs]
        return "keyword-overlap", overlap


def compress(query: str, chunk: str) -> str:
    """Keep only sentences that share a word with the query."""
    qw = words(query)
    sentences = re.split(r"(?<=[.!?])\s+", chunk)
    kept = [s for s in sentences if qw & words(s)]
    return " ".join(kept) or chunk


def main() -> None:
    query = "What do I do if my laptop is lost?"
    print("Query:", query, "\n")

    candidates = first_stage(query)
    print("Stage 1 - fast retrieval (top 6):")
    for c in candidates:
        print("   -", c)

    name, scorer = load_reranker()
    scores = scorer(query, candidates)
    ranked = sorted(zip(scores, candidates), reverse=True)
    reranked = [c for score, c in ranked if score > 0][:2] or [ranked[0][1]]
    print(f"\nStage 2 - re-ranked with {name} (top 2):")
    for c in reranked:
        print("   -", c)

    print("\nStage 3 - compressed context sent to the LLM:")
    before = sum(len(c) for c in reranked)
    compressed = [compress(query, c) for c in reranked]
    for c in compressed:
        print("   -", c)
    after = sum(len(c) for c in compressed)
    print(f"\nContext size: {before} -> {after} characters ({1 - after / before:.0%} smaller)")


if __name__ == "__main__":
    main()
