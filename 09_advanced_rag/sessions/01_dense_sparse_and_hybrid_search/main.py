"""Session 01 - Dense, sparse and hybrid search.

Goal:
    Sparse (BM25)  - matches exact keywords. Great for codes, names, numbers.
    Dense          - matches meaning, even with different words.
    Hybrid         - combine both rankings with Reciprocal Rank Fusion (RRF).
Run: python main.py
"""

import math
import re
from collections import Counter

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS = [
    "Error code E-401 means the user token has expired.",
    "To fix login problems, sign out and sign in again.",
    "Employees get 24 days of paid annual leave.",
    "Holiday entitlement: staff receive twenty four vacation days yearly.",
    "Reset your password from the account settings page.",
    "The VPN must be used on public Wi-Fi networks.",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", text.lower())


class BM25:
    """Sparse keyword search. k1 and b are the standard default values."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg_len = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(word for d in self.docs for word in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        result = []
        for doc in self.docs:
            tf = Counter(doc)
            score = 0.0
            for word in tokenize(query):
                if word in tf:
                    num = tf[word] * (self.k1 + 1)
                    den = tf[word] + self.k1 * (1 - self.b + self.b * len(doc) / self.avg_len)
                    score += self.idf[word] * num / den
            result.append(score)
        return result


class DenseSearch:
    """Small 'semantic' search: TF-IDF compressed with SVD (LSA).
    In real projects use sentence-transformers or an embedding API."""

    def __init__(self, docs: list[str]) -> None:
        self.tfidf = TfidfVectorizer().fit(docs)
        self.svd = TruncatedSVD(n_components=4, random_state=0)
        self.vectors = self.svd.fit_transform(self.tfidf.transform(docs))

    def scores(self, query: str) -> list[float]:
        q = self.svd.transform(self.tfidf.transform([query]))
        return cosine_similarity(q, self.vectors)[0].tolist()


def rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    fused: Counter = Counter()
    for ranking in rankings:
        for position, doc_id in enumerate(ranking):
            fused[doc_id] += 1 / (k + position + 1)
    return [doc_id for doc_id, _ in fused.most_common()]


def main() -> None:
    bm25, dense = BM25(DOCS), DenseSearch(DOCS)
    for query in ["E-401", "how many vacation days do staff get"]:
        sparse_rank = rank(bm25.scores(query))
        dense_rank = rank(dense.scores(query))
        hybrid_rank = reciprocal_rank_fusion([sparse_rank, dense_rank])
        print(f"\nQuery: {query!r}")
        print("  BM25   top:", DOCS[sparse_rank[0]])
        print("  Dense  top:", DOCS[dense_rank[0]])
        print("  Hybrid top 2:")
        for i in hybrid_rank[:2]:
            print("     -", DOCS[i])


if __name__ == "__main__":
    main()
