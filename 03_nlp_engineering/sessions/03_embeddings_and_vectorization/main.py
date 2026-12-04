"""Session 03 - Embeddings and vectorization.

Goal: turn text into numbers three ways - one-hot, TF-IDF,
and a learned embedding layer - and compare sentences with cosine similarity.
Run: python main.py
"""

import math
from collections import Counter

import torch

DOCS = [
    "python is great for machine learning",
    "pytorch is a deep learning library",
    "i cooked pasta for dinner",
]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def build_vocab(docs: list[str]) -> list[str]:
    return sorted({w for d in docs for w in d.split()})


def one_hot(word: str, vocab: list[str]) -> list[int]:
    return [1 if w == word else 0 for w in vocab]


def tfidf(docs: list[str], vocab: list[str]) -> list[list[float]]:
    n = len(docs)
    df = Counter(w for d in docs for w in set(d.split()))        # document frequency
    vectors = []
    for doc in docs:
        tf = Counter(doc.split())
        total = len(doc.split())
        vectors.append([(tf[w] / total) * math.log(n / df[w]) if w in tf else 0.0 for w in vocab])
    return vectors


def main() -> None:
    vocab = build_vocab(DOCS)
    print("Vocabulary:", vocab)

    print("\n=== One-hot ===")
    print("'python' ->", one_hot("python", vocab))
    print("Problem: every word is equally far from every other word.")

    print("\n=== TF-IDF ===")
    vectors = tfidf(DOCS, vocab)
    for i in range(len(DOCS)):
        for j in range(i + 1, len(DOCS)):
            print(f"doc{i} vs doc{j}: similarity = {cosine(vectors[i], vectors[j]):.3f}")
    print("Docs 0 and 1 share 'is' and 'learning', so they score higher than doc 2.")

    print("\n=== Learned embeddings (nn.Embedding) ===")
    torch.manual_seed(0)
    word_to_id = {w: i for i, w in enumerate(vocab)}
    embedding = torch.nn.Embedding(num_embeddings=len(vocab), embedding_dim=4)
    ids = torch.tensor([word_to_id["python"], word_to_id["pytorch"]])
    print("Vectors for 'python' and 'pytorch':\n", embedding(ids).detach())
    print("These start random; training moves similar words closer together.")


if __name__ == "__main__":
    main()
