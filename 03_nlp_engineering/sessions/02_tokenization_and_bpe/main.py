"""Session 02 - Tokenization and Byte Pair Encoding (BPE).

Goal: compare word / character tokenization, then build a tiny
BPE tokenizer from scratch - the same idea GPT models use.
Run: python main.py
"""

from collections import Counter

CORPUS = ["low", "lower", "lowest", "newer", "newest", "wider", "widest"]


def word_tokenize(text: str) -> list[str]:
    return text.split()


def char_tokenize(text: str) -> list[str]:
    return list(text)


def get_pair_counts(words: dict[tuple[str, ...], int]) -> Counter:
    """Count how often each pair of neighbouring symbols appears."""
    pairs: Counter = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge_pair(pair: tuple[str, str], words: dict[tuple[str, ...], int]) -> dict:
    """Replace every occurrence of the pair with one merged symbol."""
    merged = {}
    for symbols, freq in words.items():
        new, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                new.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                new.append(symbols[i])
                i += 1
        merged[tuple(new)] = freq
    return merged


def train_bpe(corpus: list[str], num_merges: int) -> list[tuple[str, str]]:
    # Start: every word is a list of characters plus an end marker
    words = Counter(tuple(word) + ("</w>",) for word in corpus)
    merges = []
    for step in range(num_merges):
        pairs = get_pair_counts(words)
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        words = merge_pair(best, words)
        merges.append(best)
        print(f"merge {step + 1}: {best} -> {''.join(best)}")
    return merges


def bpe_encode(word: str, merges: list[tuple[str, str]]) -> list[str]:
    symbols = {tuple(word) + ("</w>",): 1}
    for pair in merges:
        symbols = merge_pair(pair, symbols)
    return list(next(iter(symbols)))


def main() -> None:
    sentence = "transformers are lowering costs"
    print("Word tokens:", word_tokenize(sentence))
    print("Char tokens:", char_tokenize("lower"))

    print("\n=== Training BPE ===")
    merges = train_bpe(CORPUS, num_merges=8)

    print("\n=== Encoding with learned merges ===")
    for word in ["lowest", "newer", "slower"]:
        print(f"{word:8} -> {bpe_encode(word, merges)}")
    print("\nNote: 'slower' was never seen, but BPE still splits it into known pieces.")


if __name__ == "__main__":
    main()
