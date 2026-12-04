"""Session 05 - Fine-tuning experiment: full fine-tuning vs LoRA.

Goal: start from the same "pre-trained" model and adapt it to a new task
two ways. Compare accuracy, trainable parameters and training time.
Run: python main.py
"""

import copy
import time

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + x @ self.a.T @ self.b.T


def make_model() -> nn.Sequential:
    return nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 3))


def make_task(seed: int, n: int = 1500):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 20, generator=g)
    w = torch.randn(20, 3, generator=torch.Generator().manual_seed(seed + 100))
    y = (x @ w).argmax(1)
    return x[:1200], y[:1200], x[1200:], y[1200:]


def train(model, x, y, epochs=150, lr=1e-2):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    start = time.perf_counter()
    for _ in range(epochs):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return time.perf_counter() - start, sum(p.numel() for p in params)


def accuracy(model, x, y) -> float:
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def main() -> None:
    torch.manual_seed(0)
    pretrained = make_model()
    train(pretrained, *make_task(seed=1)[:2])           # "pre-training" on task 1

    x_tr, y_tr, x_te, y_te = make_task(seed=2)          # new task
    print(f"Pre-trained model on new task (no tuning): {accuracy(pretrained, x_te, y_te):.2%}\n")

    full = copy.deepcopy(pretrained)
    t_full, p_full = train(full, x_tr, y_tr)

    lora = copy.deepcopy(pretrained)
    for p in lora.parameters():
        p.requires_grad = False
    lora[0] = LoRALinear(lora[0])
    lora[2] = LoRALinear(lora[2])
    for p in lora[4].parameters():                      # also train the output head
        p.requires_grad = True
    t_lora, p_lora = train(lora, x_tr, y_tr)

    print(f"{'method':8} {'test acc':>9} {'trainable':>10} {'time (s)':>9}")
    print(f"{'full':8} {accuracy(full, x_te, y_te):9.2%} {p_full:10,} {t_full:9.2f}")
    print(f"{'lora':8} {accuracy(lora, x_te, y_te):9.2%} {p_lora:10,} {t_lora:9.2f}")
    print("\nLoRA reaches similar accuracy while training far fewer parameters.")


if __name__ == "__main__":
    main()
