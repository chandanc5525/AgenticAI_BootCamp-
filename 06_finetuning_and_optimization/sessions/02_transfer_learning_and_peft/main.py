"""Session 02 - Transfer learning and the idea behind PEFT.

Goal: "pre-train" a base model on task A, then reuse it for task B by
freezing the base and training only a small new head.
PEFT (Parameter-Efficient Fine-Tuning) pushes this idea further.
Run: python main.py
"""

import torch
from torch import nn

torch.manual_seed(0)


def make_task(weights: torch.Tensor, n: int = 400) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 10)
    y = (x @ weights > 0).long()
    return x, y


def train(model: nn.Module, x, y, epochs: int = 200) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=0.01)
    for _ in range(epochs):
        loss = nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def count(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def main() -> None:
    shared = torch.randn(10)
    task_a = make_task(shared)
    task_b = make_task(shared + 0.3 * torch.randn(10))      # related task

    base = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
    model_a = nn.Sequential(base, nn.Linear(64, 2))
    print(f"Task A accuracy (pre-training): {train(model_a, *task_a):.2%}")

    # Transfer: freeze base, add a fresh head for task B
    for p in base.parameters():
        p.requires_grad = False
    model_b = nn.Sequential(base, nn.Linear(64, 2))
    trainable, total = count(model_b)
    acc = train(model_b, *task_b, epochs=100)
    print(f"Task B accuracy (frozen base):  {acc:.2%}")
    print(f"Trainable params: {trainable} of {total} ({trainable / total:.1%})")

    print("\nKey idea: most knowledge stays in the frozen base;")
    print("we only train a tiny part. LoRA (next session) does this inside big LLMs.")


if __name__ == "__main__":
    main()
