"""Session 01 - Pre-training vs Supervised Fine-Tuning (SFT).

Goal: see the difference in the DATA and the LOSS.
    Pre-training: learn from raw text, predict every next token.
    SFT:          learn from (instruction, response) pairs, and only
                  count the loss on the response tokens.
Run: python main.py
"""

import torch
from torch.nn import functional as F

RAW_TEXT = "python is a programming language. pytorch is a python library."

SFT_EXAMPLES = [
    {"instruction": "What is Python?", "response": "A programming language."},
    {"instruction": "What is PyTorch?", "response": "A deep learning library."},
]

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n### Response:\n"


def pretraining_sample() -> None:
    print("=== Pre-training data ===")
    tokens = RAW_TEXT.split()
    for i in range(4):
        print(f"input: {' '.join(tokens[: i + 1]):40} -> target: {tokens[i + 1]}")
    print("Every position is a training signal.\n")


def sft_sample() -> None:
    print("=== SFT data (chat template) ===")
    ex = SFT_EXAMPLES[0]
    prompt = PROMPT_TEMPLATE.format(instruction=ex["instruction"])
    full = prompt + ex["response"]
    print(full)

    # Character-level tokens to keep it simple
    prompt_len = len(prompt)
    labels = [-100] * prompt_len + [ord(c) for c in ex["response"]]   # -100 = ignore
    print(f"\nTotal tokens: {len(full)} | ignored (prompt): {prompt_len} "
          f"| trained (response): {len(ex['response'])}")
    print("Labels start:", labels[prompt_len - 3: prompt_len + 5])


def masked_loss_demo() -> None:
    print("\n=== Why -100? cross_entropy ignores those positions ===")
    torch.manual_seed(0)
    vocab_size, seq_len = 10, 6
    logits = torch.randn(seq_len, vocab_size)
    labels_all = torch.tensor([1, 2, 3, 4, 5, 6])
    labels_sft = torch.tensor([-100, -100, -100, 4, 5, 6])   # only last 3 count
    print("loss on all tokens:     ", round(F.cross_entropy(logits, labels_all).item(), 4))
    print("loss on response tokens:",
          round(F.cross_entropy(logits, labels_sft, ignore_index=-100).item(), 4))


def main() -> None:
    pretraining_sample()
    sft_sample()
    masked_loss_demo()


if __name__ == "__main__":
    main()
