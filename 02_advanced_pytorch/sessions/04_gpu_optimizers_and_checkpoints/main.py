"""Session 04 - Device (GPU/CPU), optimizers and checkpoints.

Goal: pick a device, compare SGD vs Adam, and save / load a model.
Run: python main.py
"""

from pathlib import Path

import torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = Path(__file__).parent / "model_checkpoint.pt"


def make_model() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    x = torch.rand(500, 2)
    y = (3 * x[:, :1] - 2 * x[:, 1:] + 0.5)          # a simple linear target
    return x.to(DEVICE), y.to(DEVICE)


def train(optimizer_name: str, epochs: int = 100) -> tuple[nn.Module, float]:
    torch.manual_seed(0)
    model = make_model().to(DEVICE)                    # move model to device
    x, y = make_data()
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, loss.item()


def main() -> None:
    print("Using device:", DEVICE)

    print("\n=== Compare optimizers (same model, same data) ===")
    _, sgd_loss = train("sgd")
    model, adam_loss = train("adam")
    print(f"SGD  final loss: {sgd_loss:.5f}")
    print(f"Adam final loss: {adam_loss:.5f}")

    print("\n=== Save a checkpoint ===")
    torch.save({"model_state": model.state_dict(), "loss": adam_loss}, CHECKPOINT)
    print("Saved to", CHECKPOINT.name)

    print("\n=== Load it into a fresh model ===")
    fresh = make_model().to(DEVICE)
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
    fresh.load_state_dict(checkpoint["model_state"])
    fresh.eval()

    sample = torch.tensor([[0.5, 0.5]], device=DEVICE)
    with torch.no_grad():
        print("Original model:", round(model(sample).item(), 4))
        print("Loaded model:  ", round(fresh(sample).item(), 4))
    print("Expected:       ", 3 * 0.5 - 2 * 0.5 + 0.5)

    CHECKPOINT.unlink()                                 # clean up the demo file


if __name__ == "__main__":
    main()
