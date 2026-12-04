"""Session 02 - Self-attention and the causal mask.

Goal: build a self-attention layer with learnable Q, K, V projections,
then add a causal mask so a word cannot "see" future words (needed for GPT).
Run: python main.py
"""

import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor, causal: bool = False):
        q, k, v = self.q(x), self.k(x), self.v(x)          # same input -> "self" attention
        scores = q @ k.transpose(-2, -1) / math.sqrt(x.shape[-1])
        if causal:
            seq_len = x.shape[1]
            mask = torch.tril(torch.ones(seq_len, seq_len))  # lower triangle of ones
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights @ v, weights


def show(weights: torch.Tensor, tokens: list[str]) -> None:
    print("        " + " ".join(f"{t:>6}" for t in tokens))
    for t, row in zip(tokens, weights[0]):
        print(f"{t:>6}  " + " ".join(f"{x:6.2f}" for x in row))


def main() -> None:
    torch.manual_seed(0)
    tokens = ["I", "love", "deep", "learning"]
    x = torch.randn(1, len(tokens), 8)                    # (batch=1, seq=4, embed=8)
    attn = SelfAttention(embed_dim=8)

    print("Causal mask:\n", torch.tril(torch.ones(4, 4)), "\n")

    _, w = attn(x, causal=False)
    print("Without mask (every word sees every word):")
    show(w.detach(), tokens)

    _, w = attn(x, causal=True)
    print("\nWith causal mask (zeros above the diagonal):")
    show(w.detach(), tokens)
    print("\n'I' can only look at itself; 'learning' can look at all previous words.")


if __name__ == "__main__":
    main()
