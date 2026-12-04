"""Session 03 - Embeddings and a vector store from scratch.

Goal: turn chunks into vectors, store them, and search by meaning using
cosine similarity. This is what FAISS / Chroma do, just faster.
Embeddings: sentence-transformers if installed, otherwise TF-IDF.
Run: python main.py
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
STORE_FILE = HERE / "vector_store.json"

CHUNKS = [
    "Employees get 24 days of paid annual leave per year.",
    "Sick leave longer than 3 days needs a medical certificate.",
    "Passwords must be at least 12 characters long.",
    "Lost laptops must be reported within 24 hours.",
    "Hotel limit is 6,000 rupees per night in metro cities.",
    "Expense claims must be submitted within 30 days.",
]


class Embedder:
    def __init__(self, corpus: list[str]) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.kind = "sentence-transformers"
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer().fit(corpus)
            self.kind = "tf-idf"

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.kind == "tf-idf":
            return self.model.transform(texts).toarray()
        return self.model.encode(texts)


class VectorStore:
    def __init__(self) -> None:
        self.vectors: list[np.ndarray] = []
        self.texts: list[str] = []

    def add(self, texts: list[str], vectors: np.ndarray) -> None:
        self.texts.extend(texts)
        self.vectors.extend(vectors)

    def search(self, query_vector: np.ndarray, k: int = 3) -> list[tuple[float, str]]:
        matrix = np.array(self.vectors)
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
        scores = matrix @ query_vector / np.where(norms == 0, 1, norms)   # cosine similarity
        best = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), self.texts[i]) for i in best]

    def save(self, path: Path) -> None:
        data = {"texts": self.texts, "vectors": [v.tolist() for v in self.vectors]}
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        data = json.loads(path.read_text())
        store = cls()
        store.add(data["texts"], np.array(data["vectors"]))
        return store


def main() -> None:
    embedder = Embedder(CHUNKS)
    print("Embedding method:", embedder.kind)

    vectors = embedder.embed(CHUNKS)
    print("Vector shape per chunk:", vectors.shape[1:], "\n")

    store = VectorStore()
    store.add(CHUNKS, vectors)
    store.save(STORE_FILE)
    store = VectorStore.load(STORE_FILE)            # prove save/load works
    print(f"Saved and reloaded {len(store.texts)} vectors\n")

    for query in ["how many days of annual leave", "rules for password length",
                  "deadline to submit expense claims"]:
        print("Query:", query)
        for score, text in store.search(embedder.embed([query])[0], k=2):
            print(f"   {score:.3f}  {text}")
        print()

    STORE_FILE.unlink()


if __name__ == "__main__":
    main()
