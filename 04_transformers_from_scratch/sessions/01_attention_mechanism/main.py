"""Session 01 - The attention mechanism.

Goal: compute scaled dot-product attention by hand:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
Run: python main.py
"""

import math

import torch


def scaled_dot_product_attention(q, k, v):
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)    # how well each query matches each key
    weights = torch.softmax(scores, dim=-1)              # turn scores into probabilities
    return weights @ v, weights                          # weighted mix of the values


def main() -> None:
    # Imagine 3 words, each represented by a 4-number vector
    words = ["the", "cat", "sat"]
    q = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    k = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    v = torch.tensor([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])

    output, weights = scaled_dot_product_attention(q, k, v)

    print("Attention weights (row = word looking, column = word looked at):")
    print("        " + "  ".join(f"{w:>5}" for w in words))
    for word, row in zip(words, weights):
        print(f"{word:>6}  " + "  ".join(f"{x:5.2f}" for x in row))

    print("\nEach row sums to 1:", weights.sum(dim=-1).tolist())
    print("\nOutput vectors (new context-aware word vectors):\n", output)

    print("\nCompare with PyTorch's built-in version:")
    builtin = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    print("Same result:", torch.allclose(output, builtin, atol=1e-6))


if __name__ == "__main__":
    main()
