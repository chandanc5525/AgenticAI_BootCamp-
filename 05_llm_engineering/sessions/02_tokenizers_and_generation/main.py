"""Session 02 - How LLMs pick the next token.

Goal: an LLM outputs a score (logit) for every word in its vocabulary.
We implement the four common ways to choose the next word:
greedy, temperature, top-k and top-p (nucleus) sampling.
Run: python main.py
"""

import math
import random

# Pretend the model just read "The agent decided to ..." and produced these logits
VOCAB = ["search", "plan", "stop", "sleep", "dance", "call", "write", "wait"]
LOGITS = [3.2, 2.9, 1.5, 0.2, -1.0, 2.0, 1.8, 0.5]


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def greedy(logits: list[float]) -> str:
    return VOCAB[logits.index(max(logits))]


def sample_with_temperature(logits: list[float], temperature: float) -> str:
    probs = softmax(logits, temperature)
    return random.choices(VOCAB, weights=probs)[0]


def top_k(logits: list[float], k: int) -> str:
    ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:k]
    probs = softmax([logits[i] for i in ranked])
    return VOCAB[random.choices(ranked, weights=probs)[0]]


def top_p(logits: list[float], p: float) -> str:
    probs = softmax(logits)
    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    keep, total = [], 0.0
    for i in ranked:                  # keep the smallest set whose probability >= p
        keep.append(i)
        total += probs[i]
        if total >= p:
            break
    return VOCAB[random.choices(keep, weights=[probs[i] for i in keep])[0]]


def main() -> None:
    random.seed(7)
    print("Probabilities at temperature 1.0:")
    for word, prob in zip(VOCAB, softmax(LOGITS)):
        print(f"  {word:7} {prob:.3f} " + "#" * int(prob * 50))

    print("\nGreedy (always the top word):", greedy(LOGITS))

    for t in (0.2, 1.0, 2.0):
        picks = [sample_with_temperature(LOGITS, t) for _ in range(10)]
        print(f"Temperature {t}: {picks}")
    print("-> low temperature = safe and repetitive, high = creative and random")

    print("\nTop-k (k=2):  ", [top_k(LOGITS, 2) for _ in range(10)])
    print("Top-p (p=0.8):", [top_p(LOGITS, 0.8) for _ in range(10)])


if __name__ == "__main__":
    main()
