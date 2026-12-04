"""Session 05 - Project: text classification with PyTorch.

Goal: classify short reviews as positive or negative using
a bag-of-words vector and a small neural network.
Run: python main.py
"""

import torch
from torch import nn

TRAIN_DATA = [
    ("I love this product", 1),
    ("Absolutely fantastic and great quality", 1),
    ("Very happy with the purchase", 1),
    ("Great value, works well", 1),
    ("Excellent service and fast delivery", 1),
    ("I hate this", 0),
    ("Terrible quality, very bad", 0),
    ("Worst purchase ever", 0),
    ("Not happy, it broke quickly", 0),
    ("Bad service and slow delivery", 0),
]


def build_vocab(sentences: list[str]) -> dict[str, int]:
    words = sorted({w for s in sentences for w in s.lower().replace(",", "").split()})
    return {word: i for i, word in enumerate(words)}


def to_vector(sentence: str, vocab: dict[str, int]) -> torch.Tensor:
    vec = torch.zeros(len(vocab))
    for word in sentence.lower().replace(",", "").split():
        if word in vocab:
            vec[vocab[word]] += 1
    return vec


class SentimentModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(vocab_size, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    torch.manual_seed(0)
    sentences = [s for s, _ in TRAIN_DATA]
    vocab = build_vocab(sentences)
    print("Vocabulary size:", len(vocab))

    x = torch.stack([to_vector(s, vocab) for s in sentences])
    y = torch.tensor([label for _, label in TRAIN_DATA])

    model = SentimentModel(len(vocab))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(100):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 25 == 0:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f}")

    print("\n=== Try new reviews ===")
    labels = {0: "negative", 1: "positive"}
    for review in ["great quality, love it", "very bad and slow", "happy with the service"]:
        with torch.no_grad():
            probs = torch.softmax(model(to_vector(review, vocab)), dim=0)
        pred = int(probs.argmax())
        print(f"{review!r:30} -> {labels[pred]} ({probs[pred]:.0%})")


if __name__ == "__main__":
    main()
