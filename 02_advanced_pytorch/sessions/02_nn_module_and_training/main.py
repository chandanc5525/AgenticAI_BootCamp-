"""Session 02 - nn.Module and the training loop.

Goal: build a tiny neural network that learns y = 2x + 1 from data.
Run: python main.py
"""

import torch
from torch import nn

torch.manual_seed(42)


class LinearModel(nn.Module):
    """A model with one layer: y = w * x + b."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(-5, 5, 100).unsqueeze(1)    # shape (100, 1)
    noise = torch.randn_like(x) * 0.3
    y = 2 * x + 1 + noise
    return x, y


def main() -> None:
    x, y = make_data()
    model = LinearModel()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # The 5-step training loop you will use in every project
    for epoch in range(200):
        y_pred = model(x)                # 1. forward pass
        loss = loss_fn(y_pred, y)        # 2. compute loss
        optimizer.zero_grad()            # 3. clear old gradients
        loss.backward()                  # 4. backward pass
        optimizer.step()                 # 5. update weights

        if epoch % 40 == 0:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f}")

    w = model.layer.weight.item()
    b = model.layer.bias.item()
    print(f"\nLearned: y = {w:.2f}x + {b:.2f}  (true: y = 2x + 1)")

    model.eval()
    with torch.no_grad():
        test = torch.tensor([[10.0]])
        print("Prediction for x=10:", round(model(test).item(), 2))


if __name__ == "__main__":
    main()
