"""Session 04 - Sequence classification with an LSTM.

Goal: unlike bag-of-words, an LSTM reads words in order.
We train it to tell questions from statements.
Run: python main.py
"""

import torch
from torch import nn

DATA = [
    ("what is your name", 1), ("how are you today", 1), ("where do you live", 1),
    ("can you help me", 1), ("why is the sky blue", 1), ("when does it start", 1),
    ("my name is ravi", 0), ("i am fine today", 0), ("i live in mumbai", 0),
    ("you can help me", 0), ("the sky is blue", 0), ("it starts at nine", 0),
    ("where is the station", 1), ("what is the time", 1), ("is it raining today", 1),
    ("do you like tea", 1), ("how is the weather", 1), ("where is my phone", 1),
    ("the station is near", 0), ("the time is nine", 0), ("it is raining today", 0),
    ("you like tea", 0), ("the weather is nice", 0), ("my phone is here", 0),
]
PAD = "<pad>"
UNK = "<unk>"


def build_vocab(data: list[tuple[str, int]]) -> dict[str, int]:
    words = sorted({w for s, _ in data for w in s.split()})
    return {PAD: 0, UNK: 1, **{w: i + 2 for i, w in enumerate(words)}}


def encode(sentence: str, vocab: dict[str, int], max_len: int = 6) -> list[int]:
    ids = [vocab.get(w, vocab[UNK]) for w in sentence.split()][:max_len]
    # Pad on the LEFT so the LSTM's last step is a real word, not padding
    return [vocab[PAD]] * (max_len - len(ids)) + ids


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)              # (batch, seq, embed)
        _, (hidden, _) = self.lstm(embedded)      # last hidden state
        return self.fc(hidden[-1])                # (batch, 2)


def main() -> None:
    torch.manual_seed(0)
    vocab = build_vocab(DATA)
    x = torch.tensor([encode(s, vocab) for s, _ in DATA])
    y = torch.tensor([label for _, label in DATA])
    print("Encoded first sentence:", x[0].tolist())

    model = LSTMClassifier(len(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(150):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 30 == 0:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f}")

    print("\n=== Predictions ===")
    names = {0: "statement", 1: "question"}
    for s in ["where is the sky", "you live in mumbai", "can you start today"]:
        with torch.no_grad():
            pred = model(torch.tensor([encode(s, vocab)])).argmax().item()
        print(f"{s!r:22} -> {names[pred]}")


if __name__ == "__main__":
    main()
