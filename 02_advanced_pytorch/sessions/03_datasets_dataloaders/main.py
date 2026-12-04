"""Session 03 - Dataset and DataLoader.

Goal: wrap our own data in a Dataset class and load it in shuffled batches.
Run: python main.py
"""

import torch
from torch.utils.data import DataLoader, Dataset, random_split


class StudentMarksDataset(Dataset):
    """Hours studied -> pass (1) or fail (0)."""

    def __init__(self, n: int = 200) -> None:
        torch.manual_seed(0)
        self.hours = torch.rand(n, 1) * 10                    # 0 to 10 hours
        self.labels = (self.hours > 4).float()                # pass if > 4 hours

    def __len__(self) -> int:
        return len(self.hours)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.hours[idx], self.labels[idx]


def main() -> None:
    dataset = StudentMarksDataset()
    print("Total samples:", len(dataset))
    print("First sample (hours, label):", dataset[0])

    # Split into train and test sets
    train_set, test_set = random_split(dataset, [160, 40])
    print("Train:", len(train_set), "| Test:", len(test_set))

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=32)

    print("\nBatches in one epoch:")
    for i, (x_batch, y_batch) in enumerate(train_loader):
        print(f"  batch {i}: x {tuple(x_batch.shape)}, y {tuple(y_batch.shape)}")

    # Train a small classifier with the loader
    model = torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(30):
        for x_batch, y_batch in train_loader:
            loss = loss_fn(model(x_batch), y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    correct = 0
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            preds = (torch.sigmoid(model(x_batch)) > 0.5).float()
            correct += (preds == y_batch).sum().item()
    print(f"\nTest accuracy: {correct / len(test_set):.2%}")


if __name__ == "__main__":
    main()
