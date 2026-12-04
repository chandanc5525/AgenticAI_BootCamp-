"""Session 05 - Mini GPT.

Goal: build and train a tiny character-level GPT on a short text,
then let it generate new text one character at a time.
Run: python main.py   (takes about 30-60 seconds on CPU)
"""

import torch
from torch import nn
from torch.nn import functional as F

TEXT = (
    "agents plan. agents act. agents observe. agents learn. "
    "tools help agents act. memory helps agents learn. "
) * 20

BLOCK_SIZE = 32      # how many characters the model sees at once
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(EMBED_DIM)
        self.attn = nn.MultiheadAttention(EMBED_DIM, NUM_HEADS, batch_first=True)
        self.ln2 = nn.LayerNorm(EMBED_DIM)
        self.ff = nn.Sequential(nn.Linear(EMBED_DIM, 4 * EMBED_DIM), nn.GELU(),
                                nn.Linear(4 * EMBED_DIM, EMBED_DIM))

    def forward(self, x):
        seq = x.shape[1]
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask)[0]
        return x + self.ff(self.ln2(x))


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, EMBED_DIM)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, EMBED_DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(NUM_LAYERS)])
        self.ln = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, idx):
        positions = torch.arange(idx.shape[1])
        x = self.token_emb(idx) + self.pos_emb(positions)
        return self.head(self.ln(self.blocks(x)))          # logits for next char

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits = self(idx[:, -BLOCK_SIZE:])[:, -1, :]   # last position only
            next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def main() -> None:
    torch.manual_seed(0)
    chars = sorted(set(TEXT))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in TEXT])
    print("Vocabulary:", "".join(chars), "| size:", len(chars))

    def get_batch(batch_size=32):
        ix = torch.randint(len(data) - BLOCK_SIZE - 1, (batch_size,))
        x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix])
        y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix])   # shifted by 1
        return x, y

    model = MiniGPT(len(chars))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    for step in range(400):
        x, y = get_batch()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, len(chars)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step:3d} | loss {loss.item():.3f}")

    start = torch.tensor([[stoi["a"]]])
    out = model.generate(start, max_new_tokens=120)[0].tolist()
    print("\nGenerated text:\n", "".join(itos[i] for i in out))


if __name__ == "__main__":
    main()
