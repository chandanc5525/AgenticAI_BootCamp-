"""Session 04 - The transformer block.

Goal: put attention, a feed-forward network, layer norm and
residual connections together into one reusable block.
    x = x + Attention(LayerNorm(x))
    x = x + FeedForward(LayerNorm(x))
Run: python main.py
"""

import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),   # expand
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),   # shrink back
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ff = FeedForward(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = x.shape[1]
        causal_mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask)
        x = x + attn_out                     # residual connection 1
        x = x + self.ff(self.ln2(x))         # residual connection 2
        return x


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 6, 32)
    block = TransformerBlock(embed_dim=32, num_heads=4)
    y = block(x)
    print("One block   :", tuple(x.shape), "->", tuple(y.shape))

    stack = nn.Sequential(*[TransformerBlock(32, 4) for _ in range(3)])
    print("Three blocks:", tuple(x.shape), "->", tuple(stack(x).shape))
    print("Parameters in 3 blocks:", sum(p.numel() for p in stack.parameters()))
    print("\nBecause shape never changes, we can stack as many blocks as we like.")


if __name__ == "__main__":
    main()
