"""Session 03 - LoRA from scratch.

Goal: instead of updating a big weight matrix W (d x d), LoRA learns two
small matrices A (r x d) and B (d x r) and uses  W + (B @ A) * scale.
With r much smaller than d, we train a tiny fraction of the parameters.
QLoRA = the same idea, but the frozen W is stored in 4-bit to save memory.
Run: python main.py
"""

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: int = 8) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False            # freeze original weights
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.lora_a = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))   # starts at zero
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def count(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def main() -> None:
    torch.manual_seed(0)
    d = 256
    base_layer = nn.Linear(d, d)
    lora_layer = LoRALinear(base_layer, r=4)

    trainable, total = count(lora_layer)
    print(f"Full layer params:  {d * d + d:,}")
    print(f"LoRA trainable:     {trainable:,}  ({trainable / total:.2%} of total)")

    x = torch.randn(8, d)
    print("At start, LoRA output == base output:",
          torch.allclose(lora_layer(x), base_layer(x)))

    # Fine-tune: teach the layer a new behaviour. Research shows fine-tuning
    # changes are usually "low rank", so we create a rank-4 change to learn.
    delta = (torch.randn(d, 4) @ torch.randn(4, d)) * 0.02
    data = torch.randn(512, d)
    with torch.no_grad():
        target = base_layer(data) + data @ delta.T

    optimizer = torch.optim.Adam([lora_layer.lora_a, lora_layer.lora_b], lr=1e-2)
    for step in range(301):
        loss = nn.functional.mse_loss(lora_layer(data), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step:3d} | loss {loss.item():.5f}")

    # Merge LoRA into W for fast inference
    merged = base_layer.weight + (lora_layer.lora_b @ lora_layer.lora_a) * lora_layer.scale
    print("\nMerged weight shape:", tuple(merged.shape), "- no extra cost at inference.")


if __name__ == "__main__":
    main()
