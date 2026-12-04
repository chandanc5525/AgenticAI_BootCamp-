"""Session 03 - Multi-head attention.

Goal: split the embedding into several "heads" so each head can
focus on a different kind of relationship, then join them back.
Run: python main.py
"""

import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must divide evenly by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)     # Q, K, V in one layer
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, embed = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # (batch, seq, embed) -> (batch, heads, seq, head_dim)
        def split(t):
            return t.view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(seq, seq, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        heads = weights @ v                                  # (batch, heads, seq, head_dim)

        # join the heads back together
        joined = heads.transpose(1, 2).contiguous().view(batch, seq, embed)
        return self.out(joined)


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)                 # batch of 2 sentences, 5 tokens, 16 dims
    mha = MultiHeadAttention(embed_dim=16, num_heads=4)
    y = mha(x)
    print("Input shape: ", tuple(x.shape))
    print("Output shape:", tuple(y.shape), "(same shape, now context-aware)")
    print("Each head works on", mha.head_dim, "dimensions")

    params = sum(p.numel() for p in mha.parameters())
    print("Trainable parameters:", params)

    builtin = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)
    out, _ = builtin(x, x, x)
    print("PyTorch nn.MultiheadAttention output shape:", tuple(out.shape))


if __name__ == "__main__":
    main()
