"""Session 01 - Tensors and Autograd.

Goal: create tensors, do basic maths on them, and let autograd find gradients.
Run: python main.py
"""

import torch


def tensor_basics() -> None:
    print("=== 1. Creating tensors ===")
    a = torch.tensor([1.0, 2.0, 3.0])          # from a Python list
    b = torch.zeros(2, 3)                       # 2 rows x 3 columns of zeros
    c = torch.rand(2, 3)                        # random numbers between 0 and 1
    print("a:", a)
    print("b shape:", b.shape)
    print("c:\n", c)

    print("\n=== 2. Tensor maths ===")
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print("x + 10:\n", x + 10)
    print("x * x (element-wise):\n", x * x)
    print("x @ x (matrix multiply):\n", x @ x)
    print("mean of x:", x.mean().item())

    print("\n=== 3. Reshaping ===")
    y = torch.arange(6)                         # 0,1,2,3,4,5
    print("y:", y)
    print("y as 2x3:\n", y.view(2, 3))


def autograd_demo() -> None:
    print("\n=== 4. Autograd: d/dx of y = x^2 + 3x ===")
    x = torch.tensor(2.0, requires_grad=True)  # ask PyTorch to track x
    y = x**2 + 3 * x
    y.backward()                                # compute dy/dx
    print("x =", x.item(), "| y =", y.item())
    print("dy/dx =", x.grad.item(), "(expected 2*x + 3 = 7)")


def gradient_descent_demo() -> None:
    print("\n=== 5. Use gradients to find the minimum of (w - 5)^2 ===")
    w = torch.tensor(0.0, requires_grad=True)
    lr = 0.1
    for step in range(30):
        loss = (w - 5) ** 2
        loss.backward()
        with torch.no_grad():                   # update without tracking
            w -= lr * w.grad
        w.grad.zero_()                          # clear old gradient
        if step % 5 == 0:
            print(f"step {step:2d} | w = {w.item():.4f} | loss = {loss.item():.4f}")
    print("final w:", round(w.item(), 3), "(target 5)")


def main() -> None:
    tensor_basics()
    autograd_demo()
    gradient_descent_demo()


if __name__ == "__main__":
    main()
